import math

import torch

from .losses import dv_prediction_loss, prediction_loss
from .models.target_encoder import prepare_targets, update_target_encoder
from .regularizers.apply_regularization import apply_regularization


def train_step(encoder, predictor, target_encoder, optimizer,
               images, context_indices, target_indices, momentum, *,
               precision="fp32", accumulation_steps=1, update=True, zero_grad=True,
               mode="ema", regularizer="none", regularizer_weight=0.02,
               prediction_loss_type="smooth_l1"):
    """Backpropagate one microbatch; update optimizer and EMA on the last one.

    For K equally sized microbatches, pass accumulation_steps=K throughout,
    zero_grad=True only on the first and update=True only on the last.
    Returned loss is unscaled; grad_norm is None until the optimizer update.
    """
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if not isinstance(accumulation_steps, int) or accumulation_steps <= 0:
        raise ValueError("accumulation_steps must be a positive integer")
    if mode not in ("ema", "joint"):
        raise ValueError("mode must be ema or joint")
    if regularizer not in ("none", "sigreg", "visreg"):
        raise ValueError("regularizer must be none, sigreg or visreg")
    if not math.isfinite(regularizer_weight) or regularizer_weight < 0:
        raise ValueError("regularizer_weight must be finite and nonnegative")
    if mode == "ema" and (target_encoder is None or regularizer != "none"):
        raise ValueError("ema requires a target encoder and no regularizer")
    if mode == "joint" and target_encoder is not None:
        raise ValueError("joint uses the encoder without a separate target encoder")
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)

    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        targets, features, normalized = prepare_targets(
            encoder if mode == "joint" else target_encoder, images, target_indices,
            joint=mode == "joint", return_features=True,
        )
        context = encoder(images, context_indices)
        predictions = predictor(context, context_indices, target_indices)
        diagnostics = {}
        if prediction_loss_type == "dv":
            prediction, diagnostics = dv_prediction_loss(predictions, normalized, target_indices)
            raw = features.detach()
            diagnostics.update(feature_norm=raw.norm(dim=-1).mean(),
                               feature_std=raw.std(dim=0, unbiased=False).mean())
        else:
            prediction = prediction_loss(predictions, targets, loss_type=prediction_loss_type)
        regularization = apply_regularization(features, regularizer)
        loss = prediction + regularizer_weight * regularization
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss")

    (loss / accumulation_steps).backward()

    grad_norm = None
    if update:
        trainable_params = []
        for group in optimizer.param_groups:
            trainable_params.extend(group["params"])
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_norm=float("inf"), error_if_nonfinite=True,
            ).item()
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            bad_gradients = [
                f"{module_name}.{name}"
                for module_name, module in (("encoder", encoder), ("predictor", predictor))
                for name, parameter in module.named_parameters()
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            ]
            raise RuntimeError(
                f"Non-finite gradient norm: loss={loss.item():.6g}, "
                f"prediction={prediction.item():.6g}, "
                f"regularization={regularization.item() if regularizer != 'none' else 0:.6g}, "
                f"parameters={bad_gradients or 'individual gradients are finite'}"
            ) from error

        optimizer.step()
        if mode == "ema":
            update_target_encoder(encoder, target_encoder, momentum)

    metrics = {"loss": loss.item(), "grad_norm": grad_norm}
    if mode == "joint":
        metrics.update(
            prediction_loss=prediction.item(),
            regularization_loss=regularization.detach().item() if regularizer != "none" else 0.0,
        )
    metrics.update({key: value.item() for key, value in diagnostics.items()})
    return metrics

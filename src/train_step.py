import math

import torch
import torch.nn.functional as F

from .image_choice import image_choice_hits, shared_mask_logits, validate_image_choice
from .losses import CONDITIONAL_LOSSES, conditional_loss, prediction_loss
from .models.target_encoder import position_batch_norm, prepare_targets, update_target_encoder
from .models.token_selection import select_tokens
from .regularizers.apply_regularization import apply_regularization


def train_step(encoder, predictor, target_encoder, optimizer,
               images, context_indices, target_indices, momentum, *,
               precision="fp32", accumulation_steps=1, update=True, zero_grad=True,
               mode="ema", regularizer="none", regularizer_weight=0.02,
               predictor_noise="none", noise_std=0.0, noise_generator=None, loss_kind="smooth_l1",
               image_choice_weight=0.0, image_choice_temperature=0.1, image_choice_noise_std=0.0,
               image_choice_pool_images=None, image_choice_indices=None, overlap_sigma=None,
               position_bn=False):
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
    if predictor_noise not in ("none", "input", "output") or not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("invalid predictor noise location or standard deviation")
    if noise_std and (predictor_noise == "none" or noise_generator is None):
        raise ValueError("positive noise_std requires a predictor noise location and a dedicated generator")
    validate_image_choice(image_choice_weight, image_choice_temperature, image_choice_noise_std, len(images))
    conditional = loss_kind in CONDITIONAL_LOSSES
    if position_bn:
        if conditional or image_choice_weight:
            raise ValueError("position BatchNorm is supported for the regression objective")
        if len(images) < 2 or not torch.equal(context_indices, context_indices[:1].expand_as(context_indices)):
            raise ValueError("position BatchNorm needs at least two images with a shared context mask")
    if conditional:
        if mode != "joint" or regularizer != "none" or image_choice_weight or predictor_noise != "none":
            raise ValueError("conditional objectives require joint mode with no other training objective or noise")
        context_indices = context_indices[:1].expand(len(images), -1)
        block = target_indices[0] if isinstance(target_indices, list) else target_indices
        target_indices = block[:1].expand(len(images), -1)
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)

    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        targets, features = prepare_targets(
            encoder if mode == "joint" else target_encoder, images, target_indices,
            joint=mode == "joint", return_features=True, position_bn=position_bn,
        )
        context = encoder(images, context_indices)
        if position_bn:
            context = position_batch_norm(context)
        if predictor_noise == "input" and noise_std:
            context = context + torch.empty_like(context).normal_(std=noise_std, generator=noise_generator)
        predictions = predictor(context, context_indices, target_indices)
        if predictor_noise == "output" and noise_std:
            first = predictions[0] if isinstance(predictions, list) else predictions
            noise = first.new_empty(features.shape).normal_(std=noise_std, generator=noise_generator)
            if isinstance(target_indices, list):
                predictions = [p + select_tokens(noise, indices)
                               for p, indices in zip(predictions, target_indices, strict=True)]
            else:
                predictions = predictions + select_tokens(noise, target_indices)
        if conditional:
            prediction, regularization = conditional_loss(predictions, targets, loss_kind, overlap_sigma)
            loss = prediction + regularization
        else:
            prediction = prediction_loss(predictions, targets, loss_kind)
            regularization = apply_regularization(features, regularizer)
            loss = prediction + regularizer_weight * regularization
        if image_choice_weight:
            pool = images if image_choice_pool_images is None else image_choice_pool_images
            if (image_choice_pool_images is None) != (image_choice_indices is None):
                raise ValueError("image choice pool and indices must be provided together")
            scores = shared_mask_logits(encoder, predictor, pool, features, context_indices, target_indices,
                                        image_choice_temperature, image_choice_noise_std, noise_generator)
            labels = torch.arange(len(images), device=images.device).repeat(scores.shape[0])
            if image_choice_indices is not None:
                scores = scores.gather(-1, image_choice_indices.expand(scores.shape[0], -1, -1))
                labels = torch.zeros_like(labels)
            logits = scores.flatten(0, 1)
            choice = F.cross_entropy(logits, labels)
            loss = loss + image_choice_weight * choice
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
    if image_choice_weight:
        metrics.update(prediction_loss=prediction.item(), image_choice_loss=choice.item(),
                       image_choice_top1=100 * image_choice_hits(logits.detach(), labels).mean().item())
    if mode == "joint":
        metrics.update(
            prediction_loss=prediction.item(),
            regularization_loss=regularization.detach().item() if conditional or regularizer != "none" else 0.0,
        )
    return metrics

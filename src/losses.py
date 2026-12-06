import math

import torch
import torch.nn.functional as F


def prediction_loss(predictions, targets, loss_type="smooth_l1"):
    if loss_type not in ("smooth_l1", "mse"):
        raise ValueError("loss_type must be smooth_l1 or mse")
    criterion = F.mse_loss if loss_type == "mse" else F.smooth_l1_loss
    predictions = predictions if isinstance(predictions, list) else [predictions]
    targets = targets if isinstance(targets, list) else [targets]
    if not predictions or len(predictions) != len(targets):
        raise ValueError("predictions and targets must contain the same nonzero number of blocks")

    losses = []
    for prediction, target in zip(predictions, targets):
        if prediction.ndim != 3 or prediction.shape != target.shape:
            raise ValueError("each prediction and target must have matching shapes [B,Nt,D]")
        if prediction.numel() == 0:
            raise ValueError("prediction and target blocks must be nonempty")
        losses.append(criterion(prediction, target))
    return torch.stack(losses).mean()


def dv_prediction_loss(predictions, targets, target_indices):
    if targets.ndim != 3 or targets.shape[0] < 2 or min(targets.shape[1:]) < 1:
        raise ValueError("targets must have shape [B,P,D] with B >= 2 and P,D >= 1")
    predictions = predictions if isinstance(predictions, list) else [predictions]
    blocks = target_indices if isinstance(target_indices, list) else [target_indices]
    if not predictions or len(predictions) != len(blocks):
        raise ValueError("predictions and target_indices must contain the same nonzero number of blocks")

    with torch.autocast(targets.device.type, enabled=False):
        batch_size, _, dimension = targets.shape
        image_indices = torch.arange(batch_size, device=targets.device)
        negative_images = (image_indices + torch.randint(
            1, batch_size, (batch_size,), device=targets.device,
        )) % batch_size
        losses, statistics = [], []

        for prediction, indices in zip(predictions, blocks):
            if (indices.ndim != 2 or indices.shape[0] != batch_size or indices.shape[1] < 1
                    or prediction.shape != (batch_size, indices.shape[1], dimension)):
                raise ValueError("prediction must have shape [B,T,D] matching target_indices [B,T]")
            prediction = prediction.to(targets.dtype)
            target = targets[image_indices[:, None], indices]
            positive = (prediction - target).square().mean()

            negative_target = targets[negative_images[:, None], indices]
            negative = (prediction - negative_target).square().mean(dim=(1, 2))
            partition = torch.logsumexp(-negative, dim=0) - math.log(batch_size)
            losses.append(positive + partition)
            statistics.append(torch.stack((positive.detach(), negative.detach().mean(), partition.detach(),
                                           prediction.detach().norm(dim=-1).mean())))

        metrics = dict(zip(("positive_distance", "negative_distance", "dv_log_partition", "prediction_norm"),
                           torch.stack(statistics).mean(dim=0)))
        metrics["target_norm"] = targets.detach().norm(dim=-1).mean()
        return torch.stack(losses).mean(), metrics

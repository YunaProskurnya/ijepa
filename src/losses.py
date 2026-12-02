import math

import torch
import torch.nn.functional as F


CONDITIONAL_LOSSES = ("conditional_regression", "conditional_variance", "conditional_overlap")


def conditional_loss(prediction, target, kind, sigma=None):
    if kind not in CONDITIONAL_LOSSES or prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError("expected a conditional loss and matching [images, positions, features] tensors")
    if (kind == "conditional_overlap") != (sigma is not None):
        raise ValueError("overlap sigma is required only for conditional_overlap")
    if sigma is not None and (not math.isfinite(sigma) or sigma <= 0):
        raise ValueError("overlap sigma must be finite and positive")
    if len(target) < 2:
        raise ValueError("conditional loss requires at least two images")
    with torch.autocast(target.device.type, enabled=False):
        dtype = torch.float64 if target.dtype == torch.float64 else torch.float32
        radius = math.sqrt(target.shape[-1])
        prediction = radius * F.normalize(prediction.to(dtype), dim=-1)
        target = radius * F.normalize(target.to(dtype), dim=-1)
        error = (prediction - target).square().sum(-1).mean()
        if kind == "conditional_regression":
            return error, error.new_zeros(())
        centered = target - target.mean(0, keepdim=True)
        if kind == "conditional_variance":
            return error, -0.5 * centered.square().sum(-1).mean()
        points = centered.transpose(0, 1).contiguous()
        distances = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist").square()
        s = sigma ** 2
        log_overlap = torch.logsumexp(-distances / (8 * s), dim=(1, 2)) - 2 * math.log(len(target))
        return error, 2 * s * log_overlap.mean()


def prediction_loss(predictions, targets, kind="smooth_l1"):
    if kind not in ("smooth_l1", "squared_l2"):
        raise ValueError(f"unknown prediction loss: {kind}")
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
        if kind == "squared_l2":
            losses.append((prediction - target).square().sum(dim=(1, 2)).mean())
        else:
            losses.append(F.smooth_l1_loss(prediction, target, beta=1.0, reduction="mean"))
    return torch.stack(losses).mean()

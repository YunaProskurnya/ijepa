import math

import torch
import torch.nn.functional as F

from .models.target_encoder import normalize_targets
from .models.token_selection import select_tokens
from .transforms import IMAGENET_NORMALIZE


def validate_image_choice(weight, temperature, noise_std, batch_size):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("image-choice-weight must be finite and nonnegative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("image-choice-temperature must be finite and positive")
    if not math.isfinite(noise_std) or noise_std < 0 or (noise_std and not weight):
        raise ValueError("image-choice-noise-std must be nonnegative and requires an active choice loss")
    if weight and batch_size < 2:
        raise ValueError("image choice needs at least two images per microbatch")


def select_image_candidates(images, query_count, mode, generator=None):
    if images.ndim != 4 or images.shape[1] != 3 or not 2 <= query_count <= len(images):
        raise ValueError("expected an RGB pool with at least query_count >= 2 images")
    rgb = images.float().mean(dim=(2, 3)) * images.new_tensor(IMAGENET_NORMALIZE["std"])
    distances = (rgb[:query_count, None] - rgb[None]).square().sum(-1)
    if mode == "rgb":
        priorities = distances.clone()
    elif mode == "uniform" and generator is not None:
        priorities = torch.rand(distances.shape, device=images.device, generator=generator)
    else:
        raise ValueError("expected rgb or uniform with a dedicated generator")
    own = torch.arange(query_count, device=images.device)
    priorities[own, own] = torch.inf
    negatives = priorities.topk(query_count - 1, largest=False).indices
    return torch.cat((own[:, None], negatives), dim=1), distances.gather(1, negatives)


def image_choice_hits(scores, correct_indices=None):
    winners = scores == scores.amax(dim=-1, keepdim=True)
    correct = winners[..., 0] if correct_indices is None else winners.gather(-1, correct_indices.unsqueeze(-1)).squeeze(-1)
    return correct / winners.sum(dim=-1)


def image_choice_logits(predictions, targets, temperature, noise_std=0.0, generator=None):
    if predictions.ndim != 3 or targets.ndim != 3 or predictions.shape[1:] != targets.shape[1:]:
        raise ValueError("predictions and targets must have matching positions and features")
    width = predictions.shape[-1]
    with torch.autocast(predictions.device.type, enabled=False):
        candidates = F.normalize(predictions.float(), dim=-1) * math.sqrt(width)
        queries = F.normalize(targets.float(), dim=-1) * math.sqrt(width)
        if noise_std:
            if generator is None:
                raise ValueError("noisy image choice requires a dedicated generator")
            queries = queries + torch.empty_like(queries).normal_(std=noise_std, generator=generator)
        candidates = candidates.transpose(0, 1)
        products = torch.bmm(queries.transpose(0, 1), candidates.transpose(1, 2))
        candidate_norms = candidates.square().sum(dim=-1).unsqueeze(1)
        return (products - 0.5 * candidate_norms) / (width * temperature)


def shared_mask_logits(encoder, predictor, images, full_features, context_indices, target_indices,
                       temperature, noise_std=0.0, generator=None):
    block = target_indices[0] if isinstance(target_indices, list) else target_indices
    shared_context = context_indices[:1].expand(len(images), -1)
    shared_target = block[:1].expand(len(images), -1)
    predictions = predictor(encoder(images, shared_context), shared_context, shared_target)
    targets = normalize_targets(select_tokens(full_features, shared_target[:len(full_features)]))
    return image_choice_logits(predictions, targets, temperature, noise_std, generator)

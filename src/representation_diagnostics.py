import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from .transforms import make_evaluation_transform


CSV_FIELDS = ("epoch", "step", "images", "feature_dimension", "mean_variance",
              "singular_entropy", "effective_rank", "artifact")


def make_representation_loader(data, image_size, samples, seed, batch_size, device):
    dataset = datasets.ImageFolder(data, transform=make_evaluation_transform(image_size))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:samples].tolist()
    paths = [str(Path(dataset.samples[index][0]).resolve()) for index in indices]
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(seed))
    return paths, loader


def _entropy_rank(weights):
    positive = weights[weights > 0]
    if positive.numel() == 0:
        return 0.0, 0.0
    probabilities = positive / positive.sum()
    entropy = -(probabilities * probabilities.log()).sum().item()
    return entropy, math.exp(entropy)


def spectrum_statistics(features):
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must have shape [N, D], N >= 2")

    values = features.detach().double().cpu()
    if not torch.isfinite(values).all():
        raise ValueError("features must be finite")

    n, d = values.shape

    covariance = torch.from_numpy(np.atleast_2d(np.cov(values.numpy(), rowvar=False)))
    eigenvalues = torch.linalg.eigvalsh(covariance).flip(0)
    eigenvalues = eigenvalues[:min(n - 1, d)].clamp_min(0)
    singular_values = eigenvalues.sqrt()
    entropy, rank = _entropy_rank(singular_values)
    _, covariance_rank = _entropy_rank(eigenvalues)

    return {
        "singular_values": singular_values.float(),
        "singular_entropy": entropy,
        "effective_rank": rank,
        "covariance_effective_rank": covariance_rank,
        "mean_variance": covariance.diagonal().mean().item(),
        "images": n,
        "feature_dimension": d,
    }


def patchwise_spectrum_statistics(features):
    if features.ndim != 3 or features.shape[1] < 1:
        raise ValueError("features must have shape [N, P, D] with P >= 1")

    statistics = spectrum_statistics(features.mean(dim=1))
    per_position = [spectrum_statistics(patch) for patch in features.unbind(dim=1)]
    ranks = torch.tensor([s["effective_rank"] for s in per_position])
    covariance_ranks = torch.tensor([s["covariance_effective_rank"] for s in per_position], dtype=torch.float64)
    variances = torch.tensor([s["mean_variance"] for s in per_position], dtype=torch.float64)
    statistics.update(patch_effective_ranks=ranks, patch_variances=variances,
                      patch_covariance_effective_ranks=covariance_ranks,
                      patch_median_covariance_effective_rank=covariance_ranks.quantile(0.5).item(),
                      patch_mean_variance=variances.mean().item())
    return statistics


@torch.inference_mode()
def evaluate_representation(encoder, loader, device, bf16, *, patchwise=False):
    features = []
    for images, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            encoded = encoder(images.to(device, non_blocking=True)).float()
            features.append((encoded if patchwise else encoded.mean(dim=1)).cpu())

    values = torch.cat(features)
    return patchwise_spectrum_statistics(values) if patchwise else spectrum_statistics(values)


def save_representation(output, epoch, step, statistics):
    artifact = f"spectrum_{epoch}.pt"
    torch.save(statistics, output / artifact)
    row = {key: statistics[key] for key in CSV_FIELDS if key in statistics}
    row.update(epoch=epoch, step=step, artifact=artifact)
    with (output / "representations.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    if "patch_effective_ranks" in statistics:
        with (output / "patch_ranks.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("epoch", "step", "patch_index", "effective_rank"))
            writer.writerows(
                (epoch, step, position, rank.item())
                for position, rank in enumerate(statistics["patch_effective_ranks"])
            )

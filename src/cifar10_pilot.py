import copy
import json

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .linear_probe import evaluate_linear_probe
from .representation_diagnostics import evaluate_representation
from .transforms import IMAGENET_NORMALIZE


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def preceding_donor_indices(permutation, batch_index, batch_size, pool_size):
    if batch_size <= 0 or not 0 <= batch_index < len(permutation) // batch_size:
        raise ValueError("batch index must refer to a complete batch of the permutation")
    usable = len(permutation) // batch_size * batch_size
    if not batch_size < pool_size <= usable or pool_size % batch_size:
        raise ValueError("pool size must contain full distinct batches from the epoch")
    end = batch_index * batch_size
    start = end - (pool_size - batch_size)
    if start < 0:
        return permutation[usable + start:usable] + permutation[:end]
    return permutation[start:end]


class CIFAR10Pilot:
    image_size = 32
    patch_size = 4
    min_keep = 4
    split_seed = 2026

    def __init__(self, root):
        normalize = [transforms.ToTensor(), transforms.Normalize(**IMAGENET_NORMALIZE)]
        self.clean_transform = transforms.Compose(normalize)
        self.root = root
        clean = datasets.CIFAR10(root, train=True, transform=self.clean_transform)
        augmented = copy.copy(clean)
        augmented.transform = transforms.Compose([
            transforms.RandomCrop(self.image_size, padding=4), transforms.RandomHorizontalFlip(), *normalize,
        ])
        generator = torch.Generator().manual_seed(self.split_seed)
        labels = torch.tensor(clean.targets)
        train, validation, probe = [], [], []
        for label in range(len(clean.classes)):
            indices = torch.where(labels == label)[0]
            if len(indices) < 1200:
                raise ValueError("CIFAR-10 pilot requires at least 1200 train images per class")
            ordered = indices[torch.randperm(len(indices), generator=generator)].tolist()
            train.extend(ordered[:1000])
            validation.extend(ordered[1000:1200])
            probe.extend(ordered[:100])
        self.train = Subset(augmented, train)
        self.validation = Subset(clean, validation)
        self.probe_train = Subset(clean, probe)
        self.classes = clean.classes
        self.target_counts = torch.zeros((self.image_size // self.patch_size) ** 2, dtype=torch.long)

    def donor_views(self, indices, generator):
        source_ids = [self.train.indices[i] for i in indices]
        raw = torch.from_numpy(self.train.dataset.data[source_ids]).permute(0, 3, 1, 2)
        padded = torch.nn.functional.pad(raw, (4, 4, 4, 4)).permute(0, 2, 3, 1)
        count = len(indices)
        offsets = torch.randint(9, (2, count, 1), generator=generator)
        axis = torch.arange(self.image_size)
        rows = offsets[0] + axis
        flipped = torch.rand((count, 1), generator=generator) < 0.5
        cols = offsets[1] + torch.where(flipped, axis.flip(0), axis)
        cropped = padded[torch.arange(count)[:, None, None], rows[:, :, None], cols[:, None, :]]
        images = cropped.permute(0, 3, 1, 2).contiguous().float().div_(255)
        return transforms.functional.normalize(images, **IMAGENET_NORMALIZE, inplace=True)

    def prepare_output(self, output, step):
        manifest = dict(split_seed=self.split_seed, classes=self.classes, pretrain=self.train.indices,
                        validation=self.validation.indices, probe_train=self.probe_train.indices)
        path = output / "cifar10_splits.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("CIFAR-10 split indices differ from the saved run")
        if not path.exists():
            write_json(path, manifest)
        self.results_path = output / "clean_metrics.json"
        self.results = {"curve": []}
        if self.results_path.exists():
            saved = json.loads(self.results_path.read_text(encoding="utf-8"))
            self.results["curve"] = [row for row in saved["curve"] if row["step"] <= step]
            if "linear_probe" in saved and saved["linear_probe"]["step"] <= step:
                self.results["linear_probe"] = saved["linear_probe"]
        write_json(self.results_path, self.results)

    def clean_loader(self, dataset, device):
        return DataLoader(dataset, batch_size=128, pin_memory=device.type == "cuda",
                          generator=torch.Generator().manual_seed(self.split_seed))

    def evaluate_probe(self, encoder, device, precision):
        test = datasets.CIFAR10(self.root, train=False, transform=self.clean_transform)
        metrics = evaluate_linear_probe(encoder, self.clean_loader(self.probe_train, device),
                                        self.clean_loader(test, device), len(self.classes), device,
                                        epochs=30, lr=1e-3, batch_size=256, seed=0, precision=precision)
        return dict(train_images=metrics["train_images"], test_images=metrics["val_images"],
                    test_top1=metrics["val_top1"])

    def measure(self, encoder, device, precision, epoch, final_epoch, step):
        if epoch not in (0, 1, 5, 10, final_epoch):
            return
        if not any(row["epoch"] == epoch for row in self.results["curve"]):
            loader = self.clean_loader(self.validation, device)
            training = encoder.training
            encoder.eval()
            try:
                stats = evaluate_representation(encoder, loader, device, precision == "bf16", patchwise=True)
            finally:
                encoder.train(training)
            variances = stats["patch_variances"]
            covered = self.target_counts > 0
            row = dict(epoch=epoch, step=step, images=stats["images"],
                       patch_mean_variance=stats["patch_mean_variance"],
                       patch_median_covariance_effective_rank=stats["patch_median_covariance_effective_rank"],
                       patch_variances=variances.tolist(),
                       patch_covariance_effective_ranks=stats["patch_covariance_effective_ranks"].tolist(),
                       legacy_median_feature_rank=stats["patch_effective_ranks"].quantile(0.5).item(),
                       target_counts=self.target_counts.tolist(),
                       covered_patch_mean_variance=variances[covered].mean().item() if covered.any() else None)
            self.results["curve"].append(row)
            write_json(self.results_path, self.results)
            print(f"Clean encoder, epoch {epoch}: variance={row['patch_mean_variance']:.6g} "
                  f"median covariance rank={row['patch_median_covariance_effective_rank']:.3f}", flush=True)
        if epoch == final_epoch and "linear_probe" not in self.results:
            metrics = self.evaluate_probe(encoder, device, precision)
            self.results["linear_probe"] = dict(epoch=epoch, step=step, checkpoint="checkpoint.pt",
                                                **metrics)
            write_json(self.results_path, self.results)
            print(f"Final clean linear probe: test top-1={metrics['test_top1']:.2f}%", flush=True)

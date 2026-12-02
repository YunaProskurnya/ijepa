import argparse
import csv
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_cifar10_target_controls import (
    context_swap, evaluation_batches, read_json, same_weights, validation_probes, write_csv,
)
from scripts.evaluate_cifar10_ema import evaluate_run
from src.cifar10_pilot import CIFAR10Pilot
from src.image_choice import shared_mask_logits
from src.models.encoder import VisionTransformer
from src.models.predictor import VisionTransformerPredictor


@torch.inference_mode()
def clean_image_choice(encoder, teacher, predictor, batches):
    images_seen = queries = correct = 0
    ce_sum = 0.0
    for (images, _), (context,), targets in batches:
        if len(images) != 64:
            continue
        scores = shared_mask_logits(encoder, predictor, images, teacher(images), context, targets, temperature=0.1)
        labels = torch.arange(len(images)).repeat(scores.shape[0])
        logits = scores.flatten(0, 1)
        ce_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        queries += labels.numel()
        images_seen += len(images)
    return dict(choice_images=images_seen, choice_candidates=64, choice_queries=queries,
                choice_ce=ce_sum / queries, choice_top1_percent=100 * correct / queries)


def plot_curves(rows, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    figure = Figure(figsize=(11.2, 6.4))
    axes = figure.subplots(2, 2, sharex=True).flatten()
    panels = [("variance_ratio", "Дисперсия, % от начальной", 100),
              ("patch_median_covariance_effective_rank", "Эффективный ранг", 1),
              ("swap_increase_percent", "Рост MSE при подмене контекста, %", 1),
              ("choice_top1_percent", "Выбор своей картинки из 64, %", 1)]
    for name in dict.fromkeys(row["run"] for row in rows):
        curve = [row for row in rows if row["run"] == name]
        first = curve[0]
        label, color, marker = "Joint", "#596675", "o"
        if first["mode"] == "ema":
            label, color, marker = "EMA, ученик", "#2464a1", "^"
        elif first["image_choice_weight"]:
            sigma = first["image_choice_noise_std"]
            label = f"Выбор, σ = {sigma:g}".replace(".", ",")
            color, marker = ("#168262", "D") if sigma else ("#b9531e", "s")
        for axis, (key, title, scale) in zip(axes, panels, strict=True):
            values = [scale * row[key] if row[key] is not None else float("nan") for row in curve]
            axis.plot([row["epoch"] for row in curve], values,
                      marker=marker, ms=4.5, color=color, label=label, markerfacecolor="white")
            axis.set_title(title, fontsize=11)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes[0].axhline(1, ls="--", lw=0.9, color="#989898")
    axes[3].axhline(100 / 64, ls="--", lw=0.9, color="#989898")
    for axis in axes:
        axis.set_xticks([0, 1, 5, 10, 20])
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[2:]:
        axis.set_xlabel("Эпоха")
    figure.suptitle(f"ViT Tiny на CIFAR-10 · Smooth L1 · seed {rows[0]['seed']}", fontweight="bold")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0.065, 1, 0.98))
    figure.savefig(path, dpi=165)


def main():
    parser = argparse.ArgumentParser(description="Compare clean CIFAR-10 image choice, context swaps and linear probes")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/cifar10-tiny-seed0-none")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    pilot = CIFAR10Pilot(args.data)
    config = read_json(args.reference / "config.json")
    ref_curve = read_json(args.reference / "clean_metrics.json")["curve"]
    split = read_json(args.reference / "cifar10_splits.json")
    if (pilot.train.indices, pilot.validation.indices, pilot.probe_train.indices) != (
            split["pretrain"], split["validation"], split["probe_train"]):
        parser.error("CIFAR-10 split differs from the reference")
    initial = torch.load(args.reference / "checkpoint_init.pt", map_location="cpu", weights_only=True)
    train, validation, masked = evaluation_batches(pilot, config["masks"])
    encoder = VisionTransformer(**config["encoder"]).eval()
    teacher = VisionTransformer(**config["encoder"]).eval()
    predictor = VisionTransformerPredictor(**config["predictor"]).eval()
    rows = []
    for run in args.runs:
        run_config = read_json(run / "config.json")
        results = read_json(run / "clean_metrics.json")
        if any(run_config[k] != config[k] for k in ("seed", "masks", "encoder", "predictor", "batch_size",
                                                    "epochs", "collator", "preprocessing", "total_steps")):
            parser.error(f"{run}: reference configuration differs")
        if read_json(run / "cifar10_splits.json") != split or run_config["objective"]["loss"] != "smooth_l1":
            parser.error(f"{run}: splits or loss differ")
        if results.get("linear_probe", {}).get("step") != run_config["total_steps"]:
            parser.error(f"{run}: final probe missing")
        ema = run_config["mode"] == "ema"
        if ema:
            path = run / "ema_comparison.csv"
            if not path.exists():
                evaluate_run(run, args.data)
            with path.open(encoding="utf-8") as stream:
                students = {int(r["epoch"]): r for r in csv.DictReader(stream) if r["encoder"] == "student"}
        for row, ref in zip(results["curve"], ref_curve, strict=True):
            epoch = row["epoch"]
            if epoch != ref["epoch"] or row["target_counts"] != ref["target_counts"]:
                parser.error(f"{run}: epoch or sampled targets differ at step {row['step']}")
            filename = "checkpoint_init.pt" if epoch == 0 else f"checkpoint_{epoch - 1}.pt"
            ck = torch.load(run / filename, map_location="cpu", weights_only=True)
            if (ck["step"], ck["next_epoch"], ck["next_batch"]) != (row["step"], epoch, 0):
                parser.error(f"{run}: metrics and weights differ at epoch {epoch}")
            if epoch == 0 and not all(same_weights(initial[k], ck[k]) for k in ("encoder", "predictor")):
                parser.error(f"{run}: initial weights differ")
            encoder.load_state_dict(ck["encoder"])
            predictor.load_state_dict(ck["predictor"])
            teacher.load_state_dict(ck["target_encoder"] if ema else ck["encoder"])
            stats = students[epoch] if ema else row
            variance = float(stats["patch_mean_variance"])
            raw_test = raw_val = rescaled_val = None
            if epoch == run_config["epochs"]:
                raw_test = float(stats["test_top1_percent"]) if ema else results["linear_probe"]["test_top1"]
                _, raw_val, rescaled_val = validation_probes(encoder, train, validation)
            rows.append(dict(run=run.name, seed=config["seed"], mode=run_config["mode"], epoch=epoch, step=row["step"],
                             image_choice_weight=run_config.get("image_choice_weight", 0),
                             image_choice_noise_std=run_config.get("image_choice_noise_std", 0),
                             images=row["images"], patch_mean_variance=variance,
                             variance_ratio=variance / ref_curve[0]["patch_mean_variance"],
                             patch_median_covariance_effective_rank=float(stats["patch_median_covariance_effective_rank"]),
                             test_top1_percent=raw_test, validation_top1_percent=raw_val,
                             rescaled_validation_top1_percent=rescaled_val,
                             **context_swap(encoder, teacher, predictor, masked),
                             **clean_image_choice(encoder, teacher, predictor, masked)))
        print(f"Evaluated {run.name}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"cifar10_tiny_image_choice_seed{config['seed']}"
    write_csv(args.output / f"{name}.csv", rows)
    plot_curves(rows, args.output / f"{name}.png")


if __name__ == "__main__":
    main()

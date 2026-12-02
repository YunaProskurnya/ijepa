import argparse
import csv
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_cifar10_ema import evaluate_run
from src.cifar10_pilot import CIFAR10Pilot
from src.datasets.imagenet100 import MaskCollator
from src.linear_probe import extract_features, fit_linear_head, score_linear_head
from src.models.encoder import VisionTransformer
from src.models.predictor import VisionTransformerPredictor
from src.models.target_encoder import prepare_targets


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def plot_curves(rows, seeds, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    figure = Figure(figsize=(max(6, 3.9 * len(seeds)), 6.2))
    axes = figure.subplots(2, len(seeds), squeeze=False, sharex=True, sharey="row")
    series = [("joint", "shared", "Joint", "#596675", "o", ":"),
              ("stopgrad", "shared", "Только stop-gradient", "#b4501f", "s", "-"),
              ("ema", "student", "EMA, ученик", "#2659a6", "^", "-"),
              ("ema", "teacher", "EMA, учитель", "#167964", "D", "--")]
    for column, seed in enumerate(seeds):
        spread, rank = axes[:, column]
        for mode, role, label, color, marker, style in series:
            curve = [r for r in rows if int(r["seed"]) == seed and (r["mode"], r["encoder"]) == (mode, role)]
            epochs = [int(r["epoch"]) for r in curve]
            variances = [100 * float(r["variance_ratio"]) for r in curve]
            ranks = [float(r["patch_median_covariance_effective_rank"]) for r in curve]
            for axis, values in ((spread, variances), (rank, ranks)):
                axis.plot(epochs, values, label=label, color=color, marker=marker, ls=style,
                          lw=1.7, ms=4.2, markerfacecolor="white", markeredgewidth=1.1)
        spread.set(title=f"Seed {seed}", yscale="log")
        spread.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        spread.axhline(1, lw=0.8, color="#979da4", ls="--")
        rank.set_xlabel("Эпоха")
        for axis in (spread, rank):
            axis.set_xticks([0, 1, 5, 10, 20])
            axis.grid(axis="y", alpha=0.17)
    axes[0, 0].set_ylabel("Дисперсия, % от начальной")
    axes[1, 0].set_ylabel("Эффективный ранг")
    figure.suptitle("CIFAR-10 · Tiny · Smooth L1 · без шума", fontweight="bold")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                  ncol=4 if len(seeds) > 1 else 2, frameon=False)
    figure.tight_layout(rect=(0, 0.09, 1, 0.97))
    figure.savefig(path, dpi=165)


def evaluation_batches(pilot, masks):
    options = dict(masks)
    options["M"] = options.pop("npred")
    del options["nenc"], options["allow_overlap"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        train = list(DataLoader(pilot.probe_train, batch_size=128))
        masked = list(DataLoader(pilot.validation, batch_size=64, shuffle=True,
                                 generator=torch.Generator().manual_seed(731), collate_fn=MaskCollator(**options)))
    validation = list(pilot.clean_loader(pilot.validation, torch.device("cpu")))
    return train, validation, masked


def validation_probes(encoder, train, validation):
    device = torch.device("cpu")
    x, labels = extract_features(encoder, train, device)
    v, val_labels = extract_features(encoder, validation, device)
    center = x.double().mean(0)
    scale = (x.double() - center).square().mean().sqrt().item()
    divisor = scale if scale > 0 else 1.0
    scaled_train = ((x.double() - center) / divisor).float()
    scaled_validation = ((v.double() - center) / divisor).float()
    scores = []
    for features, val_features in ((x, v), (scaled_train, scaled_validation)):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            head = fit_linear_head(features, labels, 10, device, epochs=30, lr=1e-3, batch_size=256, seed=0)
        scores.append(score_linear_head(head, val_features, val_labels, device, 256)["top1"])
    return scale, scores[0], scores[1]


@torch.inference_mode()
def context_swap(encoder, teacher, predictor, masked):
    errors = torch.zeros(3, dtype=torch.float64)
    count = 0
    for (images, _), (context,), blocks in masked:
        target = torch.cat(prepare_targets(teacher, images, blocks), dim=1).double()
        for i, shift in enumerate((0, 1, len(images) // 2)):
            source = images.roll(shift, dims=0) if shift else images
            prediction = torch.cat(predictor(encoder(source, context), context, blocks), dim=1)
            errors[i] += (prediction.double() - target).square().sum()
        count += target.numel()
    clean, shift_one, shift_half = (errors / count).tolist()
    increase = 100 * ((shift_one + shift_half) / (2 * clean) - 1) if clean > 0 else None
    return dict(true_mse=clean, swapped_mse_shift1=shift_one, swapped_mse_shift_half=shift_half,
                swap_increase_percent=increase)


def same_weights(first, second):
    return first.keys() == second.keys() and all(torch.equal(v, second[k]) for k, v in first.items())


def compare_seed(runs, seed, pilot, batches):
    train, validation, masked = batches
    baseline = runs / f"cifar10-tiny-seed{seed}-none"
    ema_run = runs / f"cifar10-tiny-ema-seed{seed}"
    ema_metrics = ema_run / "ema_comparison.csv"
    if not ema_metrics.exists():
        evaluate_run(ema_run, pilot.root)
    with ema_metrics.open(encoding="utf-8") as stream:
        ema = {(int(row["epoch"]), row["encoder"]): row for row in csv.DictReader(stream)}
    baseline_init = torch.load(baseline / "checkpoint_init.pt", map_location="cpu", weights_only=True)
    reference_config = read_json(baseline / "config.json")
    reference_curve = read_json(baseline / "clean_metrics.json")["curve"]
    reference_split = read_json(baseline / "cifar10_splits.json")
    if (reference_split["pretrain"], reference_split["probe_train"], reference_split["validation"]) != (
            pilot.train.indices, pilot.probe_train.indices, pilot.validation.indices):
        raise ValueError(f"data split differs from seed {seed}")

    encoder = VisionTransformer(**reference_config["encoder"]).eval()
    teacher = VisionTransformer(**reference_config["encoder"]).eval()
    predictor = VisionTransformerPredictor(**reference_config["predictor"]).eval()
    curves, swaps = [], []
    for mode, run in (("joint", baseline), ("stopgrad", runs / f"cifar10-tiny-stopgrad-seed{seed}"), ("ema", ema_run)):
        config = read_json(run / "config.json")
        metrics = read_json(run / "clean_metrics.json")
        if mode == "joint":
            correct_update = config["mode"] == "joint"
        else:
            momentum = (0, 0) if mode == "stopgrad" else (0.996, 1)
            correct_update = config["mode"] == "ema" and (config["ema_start"], config["ema_end"]) == momentum
        if not correct_update or (config["seed"], config["objective"]["loss"], config["predictor_noise"],
                                  config["regularizer"], config["noise_std"]) != (seed, "smooth_l1", "none", "none", 0):
            raise ValueError(f"unexpected training condition in {run}")
        if metrics.get("linear_probe", {}).get("step") != 3120 or [r["epoch"] for r in metrics["curve"]] != [0, 1, 5, 10, 20]:
            raise ValueError(f"incomplete run: {run}")
        if read_json(run / "cifar10_splits.json") != reference_split or config["masks"] != reference_config["masks"]:
            raise ValueError(f"split or masking differs in {run}")
        for row, reference in zip(metrics["curve"], reference_curve, strict=True):
            epoch, step = row["epoch"], row["step"]
            filename = "checkpoint_init.pt" if epoch == 0 else f"checkpoint_{epoch - 1}.pt"
            ck = torch.load(run / filename, map_location="cpu", weights_only=True)
            if (ck["step"], ck["next_epoch"], ck["next_batch"]) != (step, epoch, 0) or step != 156 * epoch:
                raise ValueError(f"checkpoint differs from metric step in {run}: {filename}")
            if row["target_counts"] != reference["target_counts"]:
                raise ValueError(f"sampled targets differ in {run}: {filename}")
            if not epoch and not all(same_weights(ck[k], baseline_init[k]) for k in ("encoder", "predictor")):
                raise ValueError(f"initial weights differ in {run}")
            target_weights = ck["encoder"] if mode == "joint" else ck["target_encoder"]
            if (mode == "stopgrad" or epoch == 0) and not same_weights(ck["encoder"], target_weights):
                raise ValueError(f"teacher differs from student in {run}: {filename}")
            encoder.load_state_dict(ck["encoder"])
            teacher.load_state_dict(target_weights)
            predictor.load_state_dict(ck["predictor"])
            stage = dict(seed=seed, mode=mode, epoch=epoch, step=step)
            swaps.append(dict(**stage, images=len(pilot.validation), **context_swap(encoder, teacher, predictor, masked)))
            raw_test = ema[0, "teacher"]["test_top1_percent"] if epoch == 0 else ""
            if epoch == 20:
                raw_test = metrics["linear_probe"]["test_top1"]
            measured = [("shared", encoder, row, raw_test)]
            if mode == "ema":
                if (float(ema[epoch, "teacher"]["patch_mean_variance"]) != row["patch_mean_variance"] or
                        any(int(ema[epoch, role]["step"]) != step for role in ("student", "teacher"))):
                    raise ValueError(f"EMA evaluation differs from training metrics in {run}: {filename}")
                measured = [(role, net, ema[epoch, role], ema[epoch, role]["test_top1_percent"])
                            for role, net in (("student", encoder), ("teacher", teacher))]
            for role, net, values, test_top1 in measured:
                scale, raw, rescaled = validation_probes(net, train, validation) if epoch in (0, 20) else ("", "", "")
                variance = float(values["patch_mean_variance"])
                curves.append(dict(**stage, encoder=role, images=row["images"], patch_mean_variance=variance,
                                   variance_ratio=variance / reference_curve[0]["patch_mean_variance"],
                                   patch_median_covariance_effective_rank=float(values["patch_median_covariance_effective_rank"]),
                                   test_top1_percent=test_top1, validation_top1_percent=raw,
                                   rescaled_validation_top1_percent=rescaled, centered_train_rms=scale))
    return curves, swaps


def main():
    parser = argparse.ArgumentParser(description="Compare the completed CIFAR-10 Tiny target-update controls")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    pilot = CIFAR10Pilot(args.data)
    config = read_json(args.runs / f"cifar10-tiny-seed{args.seeds[0]}-none" / "config.json")
    batches = evaluation_batches(pilot, config["masks"])
    curves, swaps = [], []
    for seed in args.seeds:
        seed_curves, seed_swaps = compare_seed(args.runs, seed, pilot, batches)
        curves.extend(seed_curves)
        swaps.extend(seed_swaps)
        print(f"Evaluated seed {seed}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "cifar10_tiny_target_controls.csv", curves)
    write_csv(args.output / "cifar10_tiny_context_swap.csv", swaps)
    plot_curves(curves, args.seeds, args.output / "cifar10_tiny_target_controls.png")


if __name__ == "__main__":
    main()

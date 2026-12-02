import argparse
import csv
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cifar10_pilot import CIFAR10Pilot
from src.models.encoder import VisionTransformer
from src.representation_diagnostics import evaluate_representation


def evaluate_run(run, data=None, device="cpu"):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    results = json.loads((run / "clean_metrics.json").read_text(encoding="utf-8"))
    probe = results.get("linear_probe", {})
    if config["dataset"] != "cifar10-pilot" or config["mode"] != "ema":
        raise ValueError("run must use cifar10-pilot and EMA")
    if probe.get("step") != config["total_steps"] or probe.get("epoch") != config["epochs"]:
        raise ValueError("complete training and the final teacher probe first")

    pilot = CIFAR10Pilot(data or config["data"])
    manifest = json.loads((run / "cifar10_splits.json").read_text(encoding="utf-8"))
    if (pilot.validation.indices != manifest["validation"] or pilot.probe_train.indices != manifest["probe_train"]
            or pilot.classes != manifest["classes"]):
        raise ValueError("CIFAR-10 evaluation split differs from the saved run")

    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = VisionTransformer(**config["encoder"]).to(device).eval()
    loader = pilot.clean_loader(pilot.validation, device)
    precision = config["precision"]
    rows = []
    for teacher in results["curve"]:
        epoch, step = teacher["epoch"], teacher["step"]
        filename = "checkpoint_init.pt" if epoch == 0 else f"checkpoint_{epoch - 1}.pt"
        checkpoint = torch.load(run / filename, map_location="cpu", weights_only=True)
        if (checkpoint["step"], checkpoint["next_epoch"], checkpoint["next_batch"]) != (step, epoch, 0):
            raise ValueError(f"checkpoint and metric epochs differ: {filename}")
        encoder.load_state_dict(checkpoint["encoder"])
        if epoch == 0:
            if not all(torch.equal(v, checkpoint["target_encoder"][k]) for k, v in checkpoint["encoder"].items()):
                raise ValueError("initial teacher and student differ")
            student = teacher
        else:
            student = evaluate_representation(encoder, loader, device, precision == "bf16", patchwise=True)
        student_top1 = teacher_top1 = None
        if epoch in (0, config["epochs"]):
            student_top1 = pilot.evaluate_probe(encoder, device, precision)["test_top1"]
            teacher_top1 = student_top1 if epoch == 0 else probe["test_top1"]
        for name, metrics, top1 in (("student", student, student_top1), ("teacher", teacher, teacher_top1)):
            rows.append(dict(encoder=name, epoch=epoch, step=step, images=metrics["images"],
                             patch_mean_variance=metrics["patch_mean_variance"],
                             patch_median_covariance_effective_rank=metrics["patch_median_covariance_effective_rank"],
                             test_top1_percent=top1))
    path = run / "ema_comparison.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Compare CIFAR-10 EMA teacher, student and initialization")
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        print(evaluate_run(args.run, args.data, args.device))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

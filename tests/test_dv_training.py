from contextlib import redirect_stderr
from io import StringIO
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from scripts import train


ROOT = Path(__file__).resolve().parents[1]


class TestDVTraining(unittest.TestCase):
    def test_cli_and_json_select_loss_without_implicit_regularization(self):
        _, defaults = train.parse_args(["--smoke-test"])
        self.assertEqual(defaults.prediction_loss, "smooth_l1")
        self.assertEqual(train.parse_args(["--smoke-test", "--mode", "joint"])[1].regularizer, "sigreg")
        _, args = train.parse_args(["--smoke-test", "--mode", "joint", "--prediction-loss", "dv"])
        self.assertEqual(args.regularizer, "none")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            train.parse_args(["--smoke-test", "--prediction-loss", "dv", "--batch-size", "1"])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(dict(smoke_test=True, mode="joint", prediction_loss="dv")))
            _, args = train.parse_args(["--config", str(path)])
            self.assertEqual((args.prediction_loss, args.regularizer), ("dv", "none"))

    def test_smoke_resume_metrics_and_objective_compatibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            arguments = [sys.executable, str(ROOT / "tests/run_training.py"), "--smoke-test",
                         "--mode", "joint", "--prediction-loss", "dv", "--regularizer", "none",
                         "--batch-size", "4", "--output", str(output)]
            for step in (1, 2):
                command = [*arguments, "--max-steps", str(step)]
                if step == 2:
                    command.extend(("--resume", str(output / "checkpoint.pt")))
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["regularizer"], "none")
            self.assertEqual(config["objective"]["loss"], "dv")
            self.assertEqual(config["objective"]["negative_pairs"],
                             "one uniformly sampled different image per context in the microbatch")
            checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
            self.assertNotIn("target_encoder", checkpoint)
            self.assertEqual(checkpoint["step"], 2)
            self.assertEqual(checkpoint["config"], config)
            uninterrupted = Path(temporary) / "uninterrupted"
            result = subprocess.run([*arguments, "--output", str(uninterrupted), "--max-steps", "2"],
                                    cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reference = torch.load(uninterrupted / "checkpoint.pt", map_location="cpu", weights_only=True)
            for component in ("encoder", "predictor"):
                for name, value in checkpoint[component].items():
                    torch.testing.assert_close(value, reference[component][name], rtol=0, atol=0)
            with (output / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in rows], [1, 2])
            for row in rows:
                for name in ("loss", "positive_distance", "negative_distance", "dv_log_partition",
                             "prediction_norm", "target_norm", "feature_norm", "feature_std"):
                    self.assertTrue(math.isfinite(float(row[name])))
                self.assertAlmostEqual(float(row["loss"]), float(row["positive_distance"])
                                       + float(row["dv_log_partition"]), places=5)
                self.assertEqual(float(row["regularization_loss"]), 0)
                self.assertGreater(float(row["grad_norm"]), 0)
            changed = subprocess.run(
                [*arguments, "--max-steps", "3", "--resume", str(output / "checkpoint.pt"),
                 "--prediction-loss", "mse"], cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("resume configuration differs", changed.stderr)
            checkpoint["config"]["objective"]["negative_pairs"] = "all ordered pairs of different images in the microbatch"
            torch.save(checkpoint, output / "checkpoint.pt")
            old_sampling = subprocess.run(
                [*arguments, "--max-steps", "3", "--resume", str(output / "checkpoint.pt")],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertNotEqual(old_sampling.returncode, 0)
            self.assertIn("resume configuration differs: objective", old_sampling.stderr)

    def test_legacy_checkpoint_without_new_options_still_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            arguments = [sys.executable, str(ROOT / "tests/run_training.py"), "--smoke-test", "--output", str(output)]
            first = subprocess.run([*arguments, "--max-steps", "1"], cwd=ROOT,
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
            checkpoint["config"].pop("prediction_loss")
            torch.save(checkpoint, output / "checkpoint.pt")
            (output / "config.json").write_text(json.dumps(checkpoint["config"]))
            resumed = subprocess.run([*arguments, "--max-steps", "2", "--resume", str(output / "checkpoint.pt")],
                                     cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)


if __name__ == "__main__":
    unittest.main()

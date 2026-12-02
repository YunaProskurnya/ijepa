import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.utils.data import Subset

from scripts import train
from src.cifar10_pilot import CIFAR10Pilot
from src.losses import prediction_loss
from src.models.target_encoder import prepare_targets
from src.models.token_selection import select_tokens
from src.train_step import train_step


ROOT = Path(__file__).resolve().parents[1]


class TestCIFAR10Pilot(unittest.TestCase):
    def test_resume_and_probe_only_after_the_last_epoch(self):
        class Fixture:
            classes = list(range(10))

            def __init__(self, root, train, transform):
                self.transform = transform
                self.targets = list(range(10)) * (1200 if train else 2)

            def __len__(self):
                return len(self.targets)

            def __getitem__(self, i):
                image = Image.new("RGB", (32, 32), (i % 255, (i * 17) % 250, self.targets[i] * 25))
                return self.transform(image), self.targets[i]

        def miniature(root):
            pilot = CIFAR10Pilot(root)
            for name, per_class in (("train", 1000), ("validation", 200), ("probe_train", 100)):
                subset = getattr(pilot, name)
                indices = [i for start in range(0, len(subset), per_class) for i in subset.indices[start:start + 2]]
                setattr(pilot, name, Subset(subset.dataset, indices))
            return pilot

        def launch(output, *options):
            config = ROOT / "configs/cifar10_tiny_noise_input.json"
            argv = ["train.py", "--config", str(config), "--output", str(output), "--batch-size", "10",
                    "--device", "cpu", "--epochs", "2", *options]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, COMET_API_KEY="test-key"), \
                    patch.object(train, "start"), patch.object(train, "log_model"), \
                    patch.object(train, "CIFAR10Pilot", side_effect=miniature), \
                    patch("src.cifar10_pilot.datasets.CIFAR10", side_effect=Fixture) as datasets:
                train.main()
            used_test = any(not call.kwargs["train"] for call in datasets.call_args_list)
            return json.loads((output / "clean_metrics.json").read_text()), used_test

        with tempfile.TemporaryDirectory() as directory:
            interrupted, continuous = (Path(directory) / name for name in ("interrupted", "continuous"))
            partial, used_test = launch(interrupted, "--max-steps", "1")
            self.assertFalse(used_test)
            self.assertNotIn("linear_probe", partial)
            resumed, used_test = launch(interrupted, "--resume", str(interrupted / "checkpoint.pt"))
            self.assertTrue(used_test)
            reference, _ = launch(continuous)
            self.assertEqual(resumed, reference)
            self.assertEqual([(x["epoch"], x["step"]) for x in resumed["curve"]], [(0, 0), (1, 2), (2, 4)])
            probe = resumed["linear_probe"]
            self.assertEqual((probe["step"], probe["epoch"], probe["train_images"], probe["test_images"]), (4, 2, 20, 20))
            self.assertTrue(0 <= probe["test_top1"] <= 100)
            for key in ("encoder", "predictor"):
                actual = torch.load(interrupted / "checkpoint.pt", weights_only=True)[key]
                expected = torch.load(continuous / "checkpoint.pt", weights_only=True)[key]
                self.assertTrue(all(torch.equal(value, expected[name]) for name, value in actual.items()))

    @unittest.skipUnless((ROOT / "data/cifar-10-batches-py").is_dir(), "requires official CIFAR-10 under data/")
    def test_first_real_batch(self):
        batches = []

        def observe(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options):
            location = options["predictor_noise"]
            self.assertIsNone(teacher)
            self.assertEqual((options["mode"], options["regularizer"]), ("joint", "none"))
            self.assertTrue(any(row.unique().numel() < row.numel() for row in torch.cat(blocks, dim=1)))
            with torch.no_grad():
                clean_context = encoder(images, context)
                clean_targets = prepare_targets(encoder, images, blocks, joint=True)
                clean_output = predictor(clean_context, context, blocks)
            batch = [images, context, *blocks, clean_context, *clean_targets, *clean_output]
            if batches:
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(batch, batches[0])))
            else:
                batches.append(batch)
            inputs, outputs = [], []
            noise = None
            if location != "none":
                generator = torch.Generator().set_state(options["noise_generator"].get_state())
                shape = clean_context.shape if location == "input" else (len(images), encoder.num_patches, encoder.embed_dim)
                noise = torch.empty(shape).normal_(std=options["noise_std"], generator=generator)

            def inspect_loss(predictions, targets, kind):
                self.assertEqual((len(inputs), len(outputs)), (4, 4))
                expected_input = clean_context + noise if location == "input" else clean_context
                self.assertTrue(all(torch.equal(x, expected_input) for x in inputs))
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(targets, clean_targets)))
                for raw, value, indices in zip(outputs, predictions, blocks):
                    expected = raw + select_tokens(noise, indices) if location == "output" else raw
                    self.assertTrue(torch.equal(value, expected))
                self.assertEqual(all(torch.equal(x, y) for x, y in zip(outputs, clean_output)), location != "input")
                input_rms = (inputs[0] - clean_context).square().mean().sqrt()
                output_rms = (torch.cat(predictions, dim=1) - torch.cat(outputs, dim=1)).square().mean().sqrt()
                prediction_change = (torch.cat(outputs, dim=1) - torch.cat(clean_output, dim=1)).square().mean().sqrt()
                print(f"{location}: input delta RMS={input_rms.item():.8f}, output delta RMS={output_rms.item():.8f}, "
                      f"predictor response delta RMS={prediction_change.item():.8f}, "
                      f"clean context RMS={clean_context.square().mean().sqrt().item():.8f}, "
                      f"clean prediction RMS={torch.cat(clean_output, dim=1).square().mean().sqrt().item():.8f}")
                if location == "output":
                    parameters = [p for module in (encoder, predictor) for p in module.parameters() if p.requires_grad]
                    terms = [select_tokens(noise, indices) for indices in blocks]
                    for loss_name in ("smooth_l1", "squared_l2"):
                        gradients = []
                        for sign in (0, 1, -1):
                            loss = prediction_loss([p + sign * z for p, z in zip(outputs, terms)], targets, loss_name)
                            grads = torch.autograd.grad(loss, parameters, retain_graph=True)
                            gradients.append(torch.cat([g.flatten() for g in grads]))
                        clean, plus, minus = gradients
                        error = ((plus + minus) / 2 - clean).norm() / clean.norm()
                        print(f"{loss_name}: relative antithetic gradient error={error.item():.8g}")
                        if loss_name == "squared_l2":
                            self.assertLess(error.item(), 1e-5)
                return prediction_loss(predictions, targets, kind)

            state = torch.get_rng_state()
            with predictor.predictor_embed.register_forward_pre_hook(lambda m, a: inputs.append(a[0])), \
                    predictor.predictor_proj.register_forward_hook(lambda m, a, y: outputs.append(y)), \
                    patch("src.train_step.prediction_loss", side_effect=inspect_loss):
                metrics = train_step(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            return metrics

        baseline = None
        initial_weights = None
        with tempfile.TemporaryDirectory() as directory:
            for location in ("none", "output", "input"):
                output = Path(directory) / location
                config = ROOT / f"configs/cifar10_tiny_noise_{location}.json"
                argv = ["train.py", "--config", str(config), "--data", str(ROOT / "data"), "--max-steps", "1",
                        "--output", str(output), "--device", "cpu"]
                with patch.object(sys, "argv", argv), patch.dict(os.environ, COMET_API_KEY="test-key"), \
                        patch.object(train, "start"), patch.object(train, "log_model"), \
                        patch.object(train, "train_step", side_effect=observe):
                    train.main()
                results = json.loads((output / "clean_metrics.json").read_text())
                self.assertEqual([(x["epoch"], x["images"]) for x in results["curve"]], [(0, 2000)])
                self.assertNotIn("linear_probe", results)
                manifest = json.loads((output / "cifar10_splits.json").read_text())
                self.assertEqual(len(set(manifest["pretrain"])), 10000)
                self.assertEqual(len(set(manifest["probe_train"])), 1000)
                self.assertTrue(set(manifest["pretrain"]).isdisjoint(manifest["validation"]))
                self.assertTrue(set(manifest["probe_train"]).issubset(manifest["pretrain"]))
                initial = torch.load(output / "checkpoint_init.pt", weights_only=True)
                if baseline is None:
                    baseline = (results, manifest)
                    initial_weights = initial
                else:
                    self.assertEqual((results, manifest), baseline)
                    for key in ("encoder", "predictor"):
                        self.assertTrue(all(torch.equal(value, initial_weights[key][name])
                                            for name, value in initial[key].items()))

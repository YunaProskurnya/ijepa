import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from scripts import train
from src.cifar10_pilot import preceding_donor_indices
from src.image_choice import image_choice_hits, image_choice_logits, select_image_candidates
from src.losses import prediction_loss
from src.models.target_encoder import prepare_targets
from src.train_step import train_step


ROOT = Path(__file__).resolve().parents[1]


class TestImageChoice(unittest.TestCase):
    def test_tied_retrieval_scores_share_credit(self):
        self.assertEqual(image_choice_hits(torch.zeros(3, 64)).mean().item(), 1 / 64)
        scores = torch.tensor([[0.0, 1.0, 1.0], [3.0, 2.0, 1.0]])
        columns = torch.tensor([2, 1])
        torch.testing.assert_close(image_choice_hits(scores, columns), torch.tensor([0.5, 0.0]))

    def test_pool_negative_sampling(self):
        images = torch.linspace(0, 1, 24).view(-1, 1, 1, 1).expand(-1, 3, 4, 4)
        generator = torch.Generator().manual_seed(123)
        uniform, uniform_dist = select_image_candidates(images, 6, "uniform", generator)
        hard, hard_dist = select_image_candidates(images, 6, "rgb")
        for indices in (uniform, hard):
            self.assertTrue(torch.equal(indices[:, 0], torch.arange(6)))
            self.assertTrue(all(len(set(row.tolist())) == 6 for row in indices))
        self.assertLess(hard_dist.mean(), uniform_dist.mean())
        for q in range(6):
            other = [i for i in range(24) if i != q]
            expected = sorted(abs(i - q) for i in other)[:5]
            self.assertEqual(sorted(abs(i - q) for i in hard[q, 1:].tolist()), expected)

        permutation = torch.randperm(53, generator=generator).tolist()
        for batch in range(8):
            own = permutation[batch * 6:(batch + 1) * 6]
            extras = preceding_donor_indices(permutation, batch, 6, 24)
            self.assertEqual(len(set(own + extras)), 24)
            self.assertFalse(set(own + extras) & set(permutation[48:]))

    @unittest.skipUnless((ROOT / "data/cifar-10-batches-py/data_batch_1").exists(), "local CIFAR-10 required")
    def test_pool_on_first_real_batch(self):
        from src.image_choice import shared_mask_logits

        outputs = []

        def observe(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options):
            pool = options["image_choice_pool_images"]
            indices = options["image_choice_indices"]
            self.assertEqual(pool.shape, (256, 3, 32, 32))
            self.assertTrue(torch.equal(pool[:64], images))
            self.assertTrue(torch.equal(indices[:, 0], torch.arange(64)))
            with torch.no_grad():
                scores = shared_mask_logits(encoder, predictor, pool, encoder(images), context, blocks, 0.1)
                logits = scores.gather(-1, indices.expand(scores.shape[0], -1, -1)).flatten(0, 1)
                expected = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long))
            outputs.append((pool.clone(), scores.clone(), indices.clone()))
            shared_masks = []

            def check_masks(module, args):
                if args[0].shape[0] == len(pool):
                    shared_masks.append((args[1], args[2]))

            with predictor.register_forward_pre_hook(check_masks):
                metrics = train_step(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options)
            self.assertEqual(len(shared_masks), 1)
            self.assertTrue(torch.equal(shared_masks[0][0], context[:1].expand(len(pool), -1)))
            self.assertTrue(torch.equal(shared_masks[0][1], blocks[0][:1].expand(len(pool), -1)))
            self.assertAlmostEqual(expected.item(), metrics["image_choice_loss"], places=6)
            return metrics

        with tempfile.TemporaryDirectory() as temp:
            for mode in ("uniform", "rgb"):
                argv = ["train.py", "--config", str(ROOT / "configs/cifar10_tiny_image_choice.json"),
                        "--data", str(ROOT / "data"), "--output", str(Path(temp) / mode), "--max-steps", "1",
                        "--image-choice-pool", "256", "--image-choice-negatives", mode]
                with patch.object(sys, "argv", argv), patch.dict(os.environ, COMET_API_KEY="test-key"), \
                        patch.object(train, "start"), patch.object(train, "log_model"), \
                        patch.object(train, "train_step", side_effect=observe):
                    train.main()
        self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
        self.assertTrue(torch.equal(outputs[0][1], outputs[1][1]))
        self.assertFalse(torch.equal(outputs[0][2], outputs[1][2]))

    def test_distances_compare_images_within_each_position_and_noise_only_queries(self):
        rng = torch.Generator().manual_seed(72)
        p = torch.randn(4, 3, 7, generator=rng, requires_grad=True)
        t = torch.randn(4, 3, 7, generator=rng, requires_grad=True)
        for sigma in (0, 0.1):
            rng.manual_seed(97)
            logits = image_choice_logits(p, t, 0.1, sigma, rng)
            rng.manual_seed(97)
            candidates = p / p.square().mean(-1, keepdim=True).sqrt()
            queries = t / t.square().mean(-1, keepdim=True).sqrt() + sigma * torch.randn(t.shape, generator=rng)
            differences = queries.transpose(0, 1).unsqueeze(2) - candidates.transpose(0, 1).unsqueeze(1)
            expected = -differences.square().mean(-1) / (2 * 0.1)
            torch.testing.assert_close(logits.log_softmax(-1), expected.log_softmax(-1), atol=4e-6, rtol=1e-5)
            labels = torch.arange(4).repeat(3)
            loss = F.cross_entropy(logits.flatten(0, 1), labels)
            gradients = torch.autograd.grad(loss, (p, t))
            self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients))
            collapsed = image_choice_logits(p[:1].expand_as(p), t, 0.1, sigma, rng)
            self.assertAlmostEqual(F.cross_entropy(collapsed.flatten(0, 1), labels).item(), math.log(4), places=5)

    def test_noisy_choice_resumes_at_the_same_step(self):
        def run(output, *extra):
            argv = ["train.py", "--smoke-test", "--output", str(output), "--mode", "joint", "--regularizer", "none",
                    "--image-choice-weight", "1", "--image-choice-noise-std", "0.1", *extra]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, COMET_API_KEY="test-key"), \
                    patch.object(train, "start"), patch.object(train, "log_model"):
                train.main()

        with tempfile.TemporaryDirectory() as temp:
            resumed, continuous = Path(temp) / "resumed", Path(temp) / "continuous"
            run(resumed, "--max-steps", "1")
            checkpoint = resumed / "checkpoint.pt"
            with self.assertRaises(SystemExit):
                run(resumed, "--resume", str(checkpoint), "--image-choice-noise-std", "0")
            run(resumed, "--resume", str(checkpoint), "--max-steps", "2")
            run(continuous, "--max-steps", "2")
            actual = torch.load(checkpoint, weights_only=True)
            reference = torch.load(continuous / "checkpoint.pt", weights_only=True)
            self.assertEqual((actual["step"], reference["step"]), (2, 2))
            for key in ("encoder", "predictor"):
                self.assertTrue(all(torch.equal(v, reference[key][k]) for k, v in actual[key].items()))

    @unittest.skipUnless((ROOT / "data/cifar-10-batches-py/data_batch_1").exists(), "local CIFAR-10 required")
    def test_choice_on_first_real_training_batch(self):
        first = []

        def observe(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options):
            sigma = options["image_choice_noise_std"]
            generator = None
            if sigma:
                generator = torch.Generator().set_state(options["noise_generator"].get_state())
            with torch.no_grad():
                ordinary = predictor(encoder(images, context), context, blocks)
                clean_targets = prepare_targets(encoder, images, blocks)
                smooth = prediction_loss(ordinary, clean_targets)
                shared_context = context[:1].expand_as(context)
                shared_target = blocks[0][:1].expand_as(blocks[0])
                p = predictor(encoder(images, shared_context), shared_context, shared_target)
                t = prepare_targets(encoder, images, shared_target)
                scores = image_choice_logits(p, t, options["image_choice_temperature"], sigma, generator)
                labels = torch.arange(len(images)).repeat(shared_target.shape[1])
                expected = F.cross_entropy(scores.flatten(0, 1), labels)
                batch = [images, context, *blocks, *ordinary, *clean_targets, p, t]
                if first:
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, batch, strict=True)))
                else:
                    first.extend(batch)
            used_masks = []

            def record(module, args):
                if len(args) == 3 and isinstance(args[2], torch.Tensor):
                    used_masks.append((args[1], args[2]))

            state = torch.get_rng_state()
            with predictor.register_forward_pre_hook(record):
                metrics = train_step(encoder, predictor, teacher, optimizer, images, context, blocks, momentum, **options)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertTrue(torch.equal(used_masks[-1][0], shared_context))
            self.assertTrue(torch.equal(used_masks[-1][1], shared_target))
            self.assertAlmostEqual(metrics["prediction_loss"], smooth.item(), places=6)
            self.assertAlmostEqual(metrics["image_choice_loss"], expected.item(), places=6)
            self.assertAlmostEqual(metrics["loss"], smooth.item() + options["image_choice_weight"] * expected.item(), places=6)
            print(f"sigma={sigma:g}, images={len(images)}, shared positions={shared_target.shape[1]}, "
                  f"Smooth L1={smooth.item():.8f}, choice CE={expected.item():.8f}")
            return metrics

        with tempfile.TemporaryDirectory() as temp:
            for sigma in (0, 0.1):
                argv = ["train.py", "--config", str(ROOT / "configs/cifar10_tiny_image_choice.json"),
                        "--data", str(ROOT / "data"), "--output", str(Path(temp) / str(sigma)), "--max-steps", "1",
                        "--image-choice-noise-std", str(sigma)]
                with patch.object(sys, "argv", argv), patch.dict(os.environ, COMET_API_KEY="test-key"), \
                        patch.object(train, "start"), patch.object(train, "log_model"), \
                        patch.object(train, "train_step", side_effect=observe):
                    train.main()

import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from src.losses import dv_prediction_loss, prediction_loss


class TestDVLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.features = torch.randn(3, 5, 4, dtype=torch.float64, requires_grad=True)
        self.indices = [torch.tensor([[0, 2], [1, 1], [3, 0]]), torch.tensor([[4], [2], [1]])]
        self.predictions = [torch.randn(3, indices.shape[1], 4, dtype=torch.float64, requires_grad=True)
                            for indices in self.indices]

    def test_matches_sampled_image_pairs_and_gradients(self):
        full = F.layer_norm(self.features, (4,), eps=1e-5)
        with patch("src.losses.torch.randint", return_value=torch.tensor([2, 1, 2])):
            actual, metrics = dv_prediction_loss(self.predictions, full, self.indices)
        negative_images = [2, 2, 1]
        expected, positives, negatives = [], [], []
        for prediction, indices in zip(self.predictions, self.indices):
            positive, negative = [], []
            for image in range(3):
                positive.append((prediction[image] - full[image, indices[image]]).square().mean())
                negative.append((prediction[image] - full[negative_images[image], indices[image]]).square().mean())
            positive, negative = torch.stack(positive), torch.stack(negative)
            expected.append(positive.mean() + torch.logsumexp(-negative, 0) - math.log(3))
            positives.append(positive.mean())
            negatives.append(negative.mean())
        expected = torch.stack(expected).mean()
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(metrics["positive_distance"], torch.stack(positives).mean())
        torch.testing.assert_close(metrics["negative_distance"], torch.stack(negatives).mean())
        inputs = (self.features, *self.predictions)
        gradients = torch.autograd.grad(actual, inputs, retain_graph=True)
        reference = torch.autograd.grad(expected, inputs)
        for gradient, wanted in zip(gradients, reference):
            torch.testing.assert_close(gradient, wanted, rtol=1e-10, atol=1e-12)

    def test_one_negative_per_image_without_self_pairs(self):
        for batch_size in (2, 8):
            with self.subTest(batch_size=batch_size):
                features = torch.eye(batch_size)[:, None, :]
                indices = torch.zeros(batch_size, 1, dtype=torch.long)
                with patch("src.losses.torch.logsumexp", wraps=torch.logsumexp) as partition:
                    dv_prediction_loss(features, features, indices)
                negative = -partition.call_args.args[0]
                self.assertEqual(negative.shape, (batch_size,))
                torch.testing.assert_close(negative, torch.full((batch_size,), 2 / batch_size))

    def test_negatives_use_anchor_positions_with_different_masks(self):
        features = self.features[:1].detach().expand(3, -1, -1).clone().requires_grad_()
        full = F.layer_norm(features, (4,), eps=1e-5)
        predictions = [full.gather(1, indices[..., None].expand(-1, -1, 4)) for indices in self.indices]
        loss, metrics = dv_prediction_loss(predictions, full, self.indices)
        self.assertAlmostEqual(loss.item(), 0, places=12)
        self.assertAlmostEqual(metrics["negative_distance"].item(), 0, places=12)

    def test_separated_matching_pairs_beat_collapse_and_wrong_pairs(self):
        features = torch.eye(4, dtype=torch.float64)[:, None, :]
        indices = torch.zeros(4, 1, dtype=torch.long)
        predictions = F.layer_norm(features, (4,), eps=1e-5)
        matching, _ = dv_prediction_loss(predictions, predictions, indices)
        wrong, _ = dv_prediction_loss(predictions.roll(1, 0), predictions, indices)
        collapsed, _ = dv_prediction_loss(torch.zeros_like(predictions), torch.zeros_like(features), indices)
        self.assertLess(matching.item(), collapsed.item())
        self.assertLess(matching.item(), wrong.item())
        self.assertEqual(collapsed.item(), 0)

    def test_collapse_is_stationary(self):
        features = torch.zeros(3, 2, 4, requires_grad=True)
        predictions = torch.zeros(3, 1, 4, requires_grad=True)
        indices = torch.zeros(3, 1, dtype=torch.long)
        loss, _ = dv_prediction_loss(predictions, features, indices)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(features.grad.abs().sum().item(), 0)
        self.assertEqual(predictions.grad.abs().sum().item(), 0)

    def test_joint_image_permutation_preserves_loss(self):
        permutation = torch.tensor([2, 0, 1])
        full = F.layer_norm(self.features, (4,), eps=1e-5)
        with patch("src.losses.torch.randint", side_effect=[torch.tensor([2, 1, 2]), torch.tensor([2, 2, 1])]):
            expected, _ = dv_prediction_loss(self.predictions, full, self.indices)
            actual, _ = dv_prediction_loss([value[permutation] for value in self.predictions],
                                         full[permutation], [value[permutation] for value in self.indices])
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_bf16_autocast_and_extreme_scores_stay_finite(self):
        features = self.features.detach().to(torch.bfloat16).requires_grad_()
        predictions = [value.detach().to(torch.bfloat16).requires_grad_() for value in self.predictions]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            full = F.layer_norm(features.float(), (4,), eps=1e-5)
            loss, metrics = dv_prediction_loss(predictions, full, self.indices)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        for value in (features, *predictions):
            self.assertTrue(torch.isfinite(value.grad).all())
        self.assertTrue(all(torch.isfinite(value) for value in metrics.values()))
        large = [value.detach().float().mul(1000).requires_grad_() for value in predictions]
        extreme, _ = dv_prediction_loss(large, full.detach(), self.indices)
        self.assertTrue(torch.isfinite(extreme))
        extreme.backward()
        self.assertTrue(all(torch.isfinite(value.grad).all() for value in large))

    def test_rejects_invalid_batches_and_block_shapes(self):
        with self.assertRaises(ValueError):
            dv_prediction_loss(self.predictions, self.features[:1], self.indices)
        with self.assertRaises(ValueError):
            dv_prediction_loss([], self.features, [])
        with self.assertRaises(ValueError):
            dv_prediction_loss(self.predictions[:1], self.features, self.indices)
        with self.assertRaises(ValueError):
            dv_prediction_loss(self.predictions, self.features, [self.indices[0][:, :1], self.indices[1]])

    def test_mse_baseline_averages_blocks(self):
        predictions = [torch.ones(1, 1, 1), torch.full((1, 3, 1), 2.0)]
        targets = [torch.zeros_like(value) for value in predictions]
        self.assertEqual(prediction_loss(predictions, targets, loss_type="mse").item(), 2.5)


if __name__ == "__main__":
    unittest.main()

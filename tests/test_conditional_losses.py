import math
import unittest

import torch
import torch.nn.functional as F

from src.losses import CONDITIONAL_LOSSES, conditional_loss


class TestConditionalLosses(unittest.TestCase):
    def test_per_position_value_and_both_gradients(self):
        rng = torch.Generator().manual_seed(17)
        x, y = [torch.randn(5, 3, 8, generator=rng, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        p, t = [math.sqrt(8) * F.normalize(z, dim=-1) for z in (x, y)]
        a = (p - t).square().sum(-1).mean()
        v = t.var(0, unbiased=False).sum(-1).mean()
        kernels = []
        for position in range(3):
            batch = t[:, position]
            dist = (batch[:, None] - batch[None]).square().sum(-1)
            kernels.append(torch.exp(-dist / 8).mean().log())
        expected = (a, a - v / 2, a + 2 * torch.stack(kernels).mean())
        for kind, reference in zip(CONDITIONAL_LOSSES, expected, strict=True):
            total = sum(conditional_loss(x, y, kind, 1.0 if kind == "conditional_overlap" else None))
            torch.testing.assert_close(total, reference)
            for actual, wanted in zip(torch.autograd.grad(total, (x, y), retain_graph=True),
                                      torch.autograd.grad(reference, (x, y), retain_graph=True), strict=True):
                torch.testing.assert_close(actual, wanted)

    def test_per_position_collapse_including_self_pairs(self):
        codes = torch.eye(3, dtype=torch.float64).expand(5, -1, -1)
        for kind in CONDITIONAL_LOSSES:
            x, y = [codes.clone().requires_grad_() for _ in range(2)]
            total = sum(conditional_loss(x, y, kind, 1.0 if kind == "conditional_overlap" else None))
            self.assertAlmostEqual(total.item(), 0.0, places=12)
            for g in torch.autograd.grad(total, (x, y)):
                torch.testing.assert_close(g, torch.zeros_like(g))

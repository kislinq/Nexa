"""Run with python -m unittest training.test_blocked."""
import unittest
import torch

from core.nexa import _attention, _blocked_attention


class BlockedAttentionTests(unittest.TestCase):
    def test_reference_parity(self):
        gen = torch.Generator().manual_seed(24)
        for length in (1, 127, 128, 129, 300, 512):
            with self.subTest(length=length):
                inputs = [torch.randn(1, length, 8, 64, generator=gen)
                          .transpose(1, 2).requires_grad_() for _ in range(3)]
                expected = _attention(*inputs, 0, False)
                actual = _blocked_attention(*inputs)
                grad = torch.randn(expected.shape, generator=gen)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                           torch.autograd.grad(expected, inputs, grad),
                                           atol=2e-5, rtol=2e-4)

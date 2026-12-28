"""Unit tests for GatedRMSNormRecurrence and TemporalLatentCell."""

from __future__ import annotations

import unittest

import torch

from spotless_latent.adapter import SpotlessLatentAdapter
from spotless_latent.temporal import GatedRMSNormRecurrence, TemporalLatentCell


class TemporalRecurrenceTests(unittest.TestCase):
    def test_gated_rmsnorm_bounded_unroll(self) -> None:
        adapter = SpotlessLatentAdapter(d=256, bottleneck=64)
        gated = GatedRMSNormRecurrence(adapter, d_model=256, init_alpha=0.1)
        h0 = torch.randn(2, 1, 256)
        hk, tel = gated.unroll(h0, k_steps=4, track_drift=True)
        self.assertEqual(tuple(hk.shape), (2, 1, 256))
        self.assertEqual(len(tel), 4)
        for row in tel:
            self.assertLess(row["norm"], 100.0)
            self.assertGreater(row["cos_to_prev"], 0.9)

    def test_temporal_latent_cell_persistence(self) -> None:
        cell = TemporalLatentCell(d_model=128, hidden_dim=64)
        h0 = torch.randn(3, 1, 128)
        f0, m0 = cell(h0, None)
        self.assertEqual(tuple(f0.shape), (3, 1, 128))
        self.assertEqual(tuple(m0.shape), (3, 64))
        f1, m1 = cell(h0, m0)
        self.assertFalse(torch.allclose(m0, m1))


if __name__ == "__main__":
    unittest.main()

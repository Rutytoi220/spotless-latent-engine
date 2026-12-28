"""Unit tests for v4 causal step-diverse recurrence and noisy stateful GUI traces."""

from __future__ import annotations

import unittest

import torch

from spotless_latent.adapter import SpotlessLatentAdapter
from train_latent_v4_causal import StepDiverseRMSNormRecurrence, bench_noisy_temporal_gui_trace


class LatentV4CausalTests(unittest.TestCase):
    def test_step_diverse_unroll_and_skip_ablation(self) -> None:
        torch.manual_seed(0)
        ad = SpotlessLatentAdapter(d=64, bottleneck=16)
        rec = StepDiverseRMSNormRecurrence(ad, d_model=64, max_steps=4, init_alpha=0.35).eval()
        h0 = torch.randn(2, 1, 64)
        with torch.no_grad():
            h_full, tel = rec.unroll(h0, k_steps=4, track_drift=True)
            h_skip, _ = rec.unroll(h0, k_steps=4, skip_step=2)
        self.assertEqual(len(tel), 4)
        self.assertIn("rel_shift", tel[-1])
        self.assertGreater(tel[-1]["rel_shift"], 0.0)
        self.assertFalse(torch.allclose(h_full, h_skip))

    def test_noisy_temporal_gui_beats_stateless(self) -> None:
        rep = bench_noisy_temporal_gui_trace(d_model=64, steps=120, eval_n=100)
        self.assertGreater(rep["temporal_latent_cell_acc"], rep["stateless_acc"])


if __name__ == "__main__":
    unittest.main()

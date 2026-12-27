"""Unit tests for spotless-latent-engine Phase 3 (multi-tier, controls, eval_suite_v2)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from eval_suite_v2 import build_eval_suite_v2, run_python_sandboxed, score_prediction
from spotless_latent.adapter import (
    AdaptiveKGate,
    CheckpointMeta,
    PauseTokenControl,
    SpotlessLatentAdapter,
    load_adapter_compat,
    resolve_tier_config,
    save_adapter_v2,
)


class LatentEngineTests(unittest.TestCase):
    def test_tier_configs_and_legacy_roundtrip(self) -> None:
        self.assertEqual(resolve_tier_config("1b").d_model, 1024)
        self.assertEqual(resolve_tier_config("2b").d_model, 2048)
        self.assertEqual(resolve_tier_config("4b").d_model, 2560)
        self.assertEqual(resolve_tier_config("7-9b").d_model, 4096)
        self.assertEqual(resolve_tier_config("legacy").bottleneck, 448)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "adapter_v2.pt"
            a = SpotlessLatentAdapter(d=2048, bottleneck=256).eval()
            save_adapter_v2(a, p, CheckpointMeta(tier="2b", base_model_id="Qwen/Qwen3.5-2B", d_model=2048, bottleneck=256))
            loaded, meta = load_adapter_compat(p)
            self.assertEqual(meta.schema_version, 2)
            self.assertEqual(meta.tier, "2b")
            x = torch.randn(1, 1, 2048)
            with torch.no_grad():
                self.assertTrue(torch.allclose(a.verbalize(a.refine(x)), loaded.verbalize(loaded.refine(x)), atol=1e-6))

        legacy_path = Path(__file__).resolve().parents[1] / "best_latent_adapter.pt"
        if legacy_path.is_file():
            loaded_leg, meta_leg = load_adapter_compat(legacy_path)
            self.assertEqual(meta_leg.d_model, 3584)
            self.assertEqual(meta_leg.bottleneck, 448)
            self.assertEqual(loaded_leg.d, 3584)

    def test_pause_control_and_adaptive_k_gate(self) -> None:
        pause = PauseTokenControl(d=1024, max_k=4)
        emb = pause.get_pause_step(2, batch_size=2)
        self.assertEqual(tuple(emb.shape), (2, 1, 1024))

        gate = AdaptiveKGate(d=1024, cosine_delta_threshold=0.05)
        h = torch.randn(1, 1, 1024)
        halt_same, delta_same, _ = gate.should_halt(h, h)
        self.assertTrue(halt_same)
        self.assertLess(delta_same, 1e-5)

    def test_eval_suite_v2_and_sandbox(self) -> None:
        items = build_eval_suite_v2(seed=123, per_category=4)
        self.assertEqual(len(items), 16)
        for it in items:
            self.assertTrue(score_prediction(it, it.expected))

        bad = run_python_sandboxed("import time\ntime.sleep(5)\n", timeout_sec=0.3)
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["timed_out"])


if __name__ == "__main__":
    unittest.main()

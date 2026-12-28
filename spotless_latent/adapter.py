"""Dimension-agnostic latent adapter, pause-token control, and adaptive-K early-halt gate."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class TierConfig:
    key: str
    primary_model_id: str
    fallback_text_id: str
    d_model: int
    bottleneck: int
    preferred_quant: str


TIER_CONFIGS: Dict[str, TierConfig] = {
    "1b": TierConfig("1b", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B", 1024, 128, "bf16"),
    "2b": TierConfig("2b", "Qwen/Qwen3.5-2B", "Qwen/Qwen3-1.7B", 2048, 256, "bf16"),
    "4b": TierConfig("4b", "Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B", 2560, 320, "nf4"),
    "9b": TierConfig("9b", "Qwen/Qwen3.5-9B", "Qwen/Qwen3-8B", 4096, 512, "nf4"),
    "legacy": TierConfig("legacy", "Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct", 3584, 448, "nf4"),
}


def resolve_tier_config(tier: str = "legacy") -> TierConfig:
    t = (tier or "legacy").strip().lower()
    if t in ("7-9b", "7b", "8b", "max"):
        t = "9b"
    elif t in ("0.8b", "tiny"):
        t = "1b"
    elif t in ("1.7b", "light"):
        t = "2b"
    elif t in ("3b", "mid"):
        t = "4b"
    if t not in TIER_CONFIGS:
        raise ValueError(f"Unknown tier {tier!r}. Valid: {sorted(TIER_CONFIGS)}")
    return TIER_CONFIGS[t]


def resolve_default_adapter_path(filename: str = "best_latent_adapter.pt") -> Path:
    env_dir = os.environ.get("SPOTLESS_CHECKPOINT_DIR")
    if env_dir:
        return Path(env_dir).expanduser() / filename
    return Path(__file__).resolve().parents[1] / filename


class SpotlessLatentAdapter(nn.Module):
    """Dimension-agnostic two-phase residual MLP adapter (refiner + verbalizer)."""

    def __init__(self, d: int = 3584, bottleneck: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = int(d)
        self.bottleneck = int(bottleneck) if bottleneck is not None else max(64, self.d // 8)
        self.dropout_p = float(dropout)
        self.refiner = nn.Sequential(
            nn.Linear(self.d, self.bottleneck),
            nn.GELU(),
            nn.Linear(self.bottleneck, self.d),
        )
        self.verbalizer = nn.Sequential(
            nn.Linear(self.d, self.bottleneck),
            nn.GELU(),
            nn.Linear(self.bottleneck, self.d),
        )
        self.dropout = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        for m in (self.refiner, self.verbalizer):
            nn.init.normal_(m[0].weight, std=0.01)
            nn.init.zeros_(m[0].bias)
            nn.init.normal_(m[2].weight, std=0.01)
            nn.init.zeros_(m[2].bias)

    def _run_block(self, block: nn.Sequential, h: torch.Tensor) -> torch.Tensor:
        h_c = h.to(block[0].weight.dtype)
        z = block[1](block[0](h_c))
        if self.dropout_p > 0.0 and self.training:
            z = self.dropout(z)
        return h_c + block[2](z)

    def refine(self, h: torch.Tensor) -> torch.Tensor:
        return self._run_block(self.refiner, h)

    def verbalize(self, h: torch.Tensor) -> torch.Tensor:
        return self._run_block(self.verbalizer, h)


class PauseTokenControl(nn.Module):
    """Pause-as-thought ablation control: fixed learned pause embeddings, NO recycled hidden states."""

    def __init__(self, d: int = 3584, max_k: int = 4) -> None:
        super().__init__()
        self.d = int(d)
        self.max_k = int(max_k)
        self.pause_embeds = nn.Parameter(torch.randn(max_k, self.d) * 0.02)

    def get_pause_step(self, step_idx: int, batch_size: int = 1) -> torch.Tensor:
        idx = min(max(0, step_idx), self.max_k - 1)
        return self.pause_embeds[idx].view(1, 1, self.d).expand(batch_size, 1, self.d)


class AdaptiveKGate(nn.Module):
    """Early-halt gate combining cosine-delta stabilization and a learned linear halt probe."""

    def __init__(self, d: int = 3584, cosine_delta_threshold: float = 0.03) -> None:
        super().__init__()
        self.d = int(d)
        self.cosine_delta_threshold = float(cosine_delta_threshold)
        self.halt_probe = nn.Linear(self.d, 1)
        nn.init.zeros_(self.halt_probe.weight)
        nn.init.constant_(self.halt_probe.bias, -1.0)

    def should_halt(
        self,
        h_prev: torch.Tensor,
        h_curr: torch.Tensor,
        prob_threshold: float = 0.5,
    ) -> Tuple[bool, float, float]:
        """Return ``(halt, cosine_delta, halt_prob)``."""
        with torch.no_grad():
            hp = h_prev.float().reshape(1, -1)
            hc = h_curr.float().reshape(1, -1)
            cos = torch.nn.functional.cosine_similarity(hp, hc, dim=-1).item()
            delta = 1.0 - cos
            prob = torch.sigmoid(self.halt_probe(h_curr.to(self.halt_probe.weight.dtype))).mean().item()
            return (delta <= self.cosine_delta_threshold) or (prob >= prob_threshold), delta, prob


@dataclass
class CheckpointMeta:
    schema_version: int = SCHEMA_VERSION
    tier: str = "legacy"
    base_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    d_model: int = 3584
    bottleneck: int = 448
    mode: str = "reason"
    metrics: Dict[str, Any] = field(default_factory=dict)


def save_adapter_v2(adapter: SpotlessLatentAdapter, path: str | Path, meta: CheckpointMeta) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "metadata": asdict(meta),
            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        },
        target,
    )
    return target


def load_adapter_compat(
    path: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[SpotlessLatentAdapter, CheckpointMeta]:
    raw = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "schema_version" in raw and "state_dict" in raw:
        sd = raw["state_dict"]
        meta = CheckpointMeta(**raw.get("metadata", {}))
    else:
        sd = raw
        bn, d = int(sd["refiner.0.weight"].shape[0]), int(sd["refiner.0.weight"].shape[1])
        meta = CheckpointMeta(schema_version=1, tier="legacy" if d == 3584 else "custom", d_model=d, bottleneck=bn)
    adapter = SpotlessLatentAdapter(d=meta.d_model, bottleneck=meta.bottleneck)
    adapter.load_state_dict(sd, strict=True)
    return adapter.to(device=device, dtype=dtype), meta

"""Residual-gated RMSNorm latent recurrence + TemporalLatentCell for persistent memory.

Fixes the K=4 divergence found in v2 (2% on 4B, 0% on 8B):
  h_{k+1} = RMSNorm(h_k + alpha * adapter(h_k))
with learnable small-init gate alpha (default 0.1) keeping trajectories strictly bounded
near the identity manifold across K=1..4 recurrent steps!

TemporalLatentCell: tiny GRU-gated persistent state cell carrying intent + sub-goal +
visual context across consecutive frames (bridges directly into spotless-arms).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedRMSNormRecurrence(nn.Module):
    """Wraps a latent adapter with bounded residual-gated RMSNorm recurrence."""

    def __init__(self, adapter: nn.Module, d_model: int, init_alpha: float = 0.1) -> None:
        super().__init__()
        self.adapter = adapter
        self.d_model = int(d_model)
        # Learnable per-dimension or scalar gate initialized small for manifold stability
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
        self.rms_norm = nn.RMSNorm(self.d_model)

    def step(self, h: torch.Tensor) -> torch.Tensor:
        """One bounded recurrent step: RMSNorm(h + alpha * (refine(h) - h))."""
        h_f = h.float()
        delta = self.adapter.refine(h_f.to(next(self.adapter.parameters()).dtype)).float() - h_f
        a = self.alpha.float().clamp(-1.0, 1.0)
        return self.rms_norm(h_f + a * delta).to(h.dtype)

    def unroll(
        self,
        h0: torch.Tensor,
        k_steps: int = 4,
        track_drift: bool = False,
    ) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
        """Run K bounded steps and optionally record per-step norm & cosine drift."""
        h = h0
        telemetry: List[Dict[str, float]] = []
        h0_flat = h0.float().reshape(h0.shape[0], -1)
        for k in range(1, max(0, int(k_steps)) + 1):
            h_prev = h
            h = self.step(h)
            if track_drift:
                hc = h.float().reshape(h.shape[0], -1)
                hp = h_prev.float().reshape(h_prev.shape[0], -1)
                cos_prev = float(F.cosine_similarity(hp, hc, dim=-1).mean().item())
                cos_h0 = float(F.cosine_similarity(h0_flat, hc, dim=-1).mean().item())
                norm_val = float(hc.norm(p=2, dim=-1).mean().item())
                telemetry.append(
                    {
                        "k": k,
                        "norm": round(norm_val, 4),
                        "cos_to_prev": round(cos_prev, 5),
                        "cos_to_h0": round(cos_h0, 5),
                        "alpha": round(float(self.alpha.detach().item()), 5),
                    }
                )
        return h, telemetry


class TemporalLatentCell(nn.Module):
    """Tiny GRU-gated persistent state cell carrying intent + visual context across frames."""

    def __init__(self, d_model: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim or min(512, max(128, d_model // 4)))
        self.in_proj = nn.Linear(self.d_model, self.hidden_dim)
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.d_model)
        self.gate = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.constant_(self.gate.bias, -1.0)

    def init_state(self, batch_size: int = 1, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)

    def forward(
        self,
        h_curr: torch.Tensor,
        mem_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse current frame latent h_curr [B, 1, D] or [B, D] with persistent memory."""
        squeezed = h_curr.ndim == 3
        hc = h_curr[:, -1, :] if squeezed else h_curr
        dt = self.in_proj.weight.dtype
        if mem_prev is None:
            mem_prev = self.init_state(batch_size=hc.shape[0], device=hc.device, dtype=dt)
        x = F.gelu(self.in_proj(hc.to(dt)))
        mem_next = self.gru(x, mem_prev.to(dt))
        g = torch.sigmoid(self.gate(mem_next))
        fused = hc.to(dt) + g * self.out_proj(mem_next)
        if squeezed:
            fused = fused.unsqueeze(1)
        return fused.to(h_curr.dtype), mem_next

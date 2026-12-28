# Spotless v4 Report (`spotless-latent-engine`, `feat/spotless-v4`)

Mirror of `spotless-arms/V4_REPORT.md` — see that report for full grounding, CUDA Graph, settled moving-target, and joint soak results.

- **Timestamp:** `2026-12-28 12:06 CET`
- **Branch:** `feat/spotless-v4` (branched off `feat/continuous-spotless`, base `1ae284c`)
- **Zelyr isolation:** `~/Projects/Zelyr` untouched on `main`.

---

## Uncapped `text_cot` Audit, Causal Step-Ablation & Noisy Temporal Memory

Sources: `reports/tier_{2b,4b}_latent_v4_causal.json` (`eval_items = 115`, `text_cot` subset `n = 8`, `max_new_tokens = 2048`, `noisy_temporal_gui_trace` `n = 200`, `occlusion_prob = 0.35`):

| Tier (Peak VRAM) | `text_cot (2048)` (trunc / `</think>` closed) | `k0 / k1 / k2 / k4` | `k4` Latency | `skip_k1..k4` Causal Drop | `TemporalLatentCell` vs FIFO Buf vs Stateless |
|---|---:|---:|---:|---:|---:|
| **2B** (`Qwen3.5-2B`, 4.19 GB) | 25.0% (100% / 0%, 50.6 s) | **33.9%** / 33.9% / 33.9% / 33.9% | 86.2 ms (**588× faster**) | **0.0 pp** (all 4 steps) | **99.0%** vs 54.5% vs 26.5% (**+44.5 pp**) |
| **4B** (`Qwen3.5-4B` NF4, 3.23 GB) | **87.5%** (12.5% / **100%**, 46.0 s) | 34.8% / 34.8% / 34.8% / 34.8% | 167.0 ms (**275× faster**) | **0.0 pp** (all 4 steps) | **99.0%** vs 54.5% vs 26.5% (**+44.5 pp**) |

### Honest Takeaways
1. **True teacher ceiling found:** Uncapping `text_cot` from `1024 → 2048` on Tier 4B jumped accuracy from **`55.0% → 87.5%`** (`think_closed_rate = 100%`, `truncation = 12.5%`, mean `1173` tokens).
2. **Causal step-ablation verdict:** Although the diversity loss pushed **train-time** `cos_to_h0` down (`0.756` on 2B, `0.907` on 4B), **held-out** `cos_to_h0` stayed `>= 0.998` and dropping any step `k=1..4` changed accuracy by **`0.00 pp`**. A shallow MLP adapter trained on final-answer CE does **not** perform causal multi-step reasoning on single-turn OOD tasks (`34.8%` vs `87.5%` CoT).
3. **Where latent state clearly wins:** On the noisy, occluded 6-frame stateful GUI trace (`n=200`), `TemporalLatentCell` scored **`99.0%`**, crushing both a simple FIFO mean-history buffer (**`54.5%`, +44.5 pp**) and a stateless baseline (**`26.5%`, +72.5 pp**).

### Verification
- `tests/test_temporal.py`, `tests/test_v4_causal.py`: **4/4 PASS** (`5.519s`).

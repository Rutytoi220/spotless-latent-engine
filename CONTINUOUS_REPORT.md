# Continuous Full-Duplex Spotless Report (`spotless-latent-engine`)

Mirror of `spotless-arms/CONTINUOUS_REPORT.md` — see that report for full `wlr-screencopy`, full-duplex visual servoing, moving-target chase, and equivariant grounder results.

- **Timestamp:** `2026-12-28 09:05 CET`
- **Branch:** `feat/continuous-spotless` (branched off `feat/overnight-spotless-tiers`, base `1df3128`)
- **Zelyr isolation:** `~/Projects/Zelyr` untouched on `main` (`37e67dd`).
- **Peak VRAM:** strictly `< 7.2 GB` on RTX 4060 Laptop GPU (8 GB).

---

## Latent Thinking Upgrade (`v3` Unrolled `GatedRMSNormRecurrence` + `TemporalLatentCell`)

Added `spotless_latent/temporal.py` and `train_latent_v3_unrolled.py`:
- **`GatedRMSNormRecurrence`:** `h_{k+1} = RMSNorm(h_k + alpha * delta)` with learnable gate `alpha` (init `0.1`), trained with unrolled curriculum `K=1 -> 2 -> 4`.
- **`TemporalLatentCell`:** GRU-gated persistent state cell carrying intent/context across consecutive frames.

Sources: `reports/tier_{1b,2b,4b}_latent_v3_unrolled.json` (`eval_items = 70`, `text_cot` subset `n = 20`, `max_new_tokens = 1024`, `TemporalLatentCell` `n = 100`):

| Tier (Model, Peak VRAM) | `k0_direct` | `text_cot (1024)` (trunc%) | Unrolled `k1 / k2 / k4` | `k4` Latency / Tokens | `k4` Norm Drift (`h1→h4`) | `k4` `cos_to_h0` | `TemporalLatentCell` vs No-Mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1B** (`Qwen3.5-0.8B`, 1.64 GB) | 0.0% `[0.0%, 5.2%]` | 10.0% (trunc 100%, 22.1 s) | **28.6% / 28.6% / 28.6%** | 61.1 ms / 2.46 tok | 31.999 → 32.008 | 0.9960 | **100% vs 24%** (+76 pp) |
| **2B** (`Qwen3.5-2B`, 4.19 GB) | 32.9% `[23.0%, 44.5%]` | 0.0% (trunc 100%, 25.0 s) | **30.0% / 28.6% / 28.6%** | 97.6 ms / 3.07 tok | 45.257 → 45.279 | 0.9785 | **100% vs 26%** (+74 pp) |
| **4B** (`Qwen3.5-4B` NF4, 3.23 GB) | **38.6%** `[28.1%, 50.3%]` | **55.0%** (trunc 65%, 36.2 s) | **32.9% / 31.4% / 31.4%** *(was 2% in v2!)* | 171.6 ms / 3.29 tok | 50.601 → 50.613 | 0.9947 | **100% vs 30%** (+70 pp) |

### Key Honest Takeaways
1. **`1B k0_direct = 0%` audit:** Genuine zero-shot arithmetic failure by `0.8B` (e.g., `"1400"` vs `"973"`, `"31 + 3 = 34"`), **not** an eval parser bug.
2. **`text_cot` truncation audit:** At `1024` tokens, `Qwen3.5` `<think>` blocks truncated **100%** of the time on 1B/2B and **65%** on 4B.
3. **Unrolled `K=4` stability:** `GatedRMSNormRecurrence` completely fixed the v2 `K=4` collapse on Tier 4B (`2% → 31.4%`), keeping norms bounded and `cos_to_h0 >= 0.978` across all tiers.
4. **Honest reasoning verdict:** On single-turn `eval_suite_v2`, `4B text_cot (55%)` and `k0_direct (38.6%)` still outperform `k1–k4 (31.4–32.9%)`. The demonstrated wins are **~210×–360× latency reduction vs `text_cot`**, **bounded `K=4` stability**, and **persistent `TemporalLatentCell` memory (`100% vs 24–30%`)** on stateful GUI sequences.

### Tests
- `tests/test_temporal.py`: **2/2 PASS** (`0.083s`, CPU).

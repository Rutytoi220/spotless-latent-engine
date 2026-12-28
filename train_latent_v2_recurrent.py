"""Full-recurrence Coconut Latent Engine trainer & honest ablation suite (v2).

Fixes BOTH bugs identified in Pass 1 / Round 2:
  1. FIXED pause_k4 control: appends K fixed pause token embeddings INTO the transformer
     KV cache while preserving the full prompt context (NO recycled hidden states!).
  2. TRUE transformer-layer recurrence: feeds e_lat = (adapter.refine(h)/||.||)*embed_norm
     back through the transformer layers (use_cache=True) for K=1, 2, 4 recurrent passes!
  3. Expanded eval_suite_v2: n >= 120 OOD items with 95% Wilson confidence intervals.
  4. Supports ALL 4 tiers including 7-9B fallback (Qwen/Qwen3-8B / Qwen2.5-Coder-7B-Instruct).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_suite_v2 import EvalItem, build_eval_suite_v2, score_prediction
from spotless_latent.adapter import (
    AdaptiveKGate,
    CheckpointMeta,
    PauseTokenControl,
    SpotlessLatentAdapter,
    resolve_tier_config,
    save_adapter_v2,
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _get_lm_parts(model: nn.Module) -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Return (backbone_for_embeds, embed_tokens, final_norm, lm_head)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        return lm, lm.embed_tokens, lm.norm, model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model, model.model.embed_tokens, model.model.norm, model.lm_head
    embed = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()
    return model, embed, nn.Identity(), lm_head


def _load_model(model_id: str, quant: str = "bf16", device: str = "cuda:0") -> Tuple[nn.Module, Any, int]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    torch.backends.cuda.matmul.allow_tf32 = True
    kwargs: Dict[str, Any] = {
        "device_map": {"": device},
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if quant == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    is_vlm = "3.5" in model_id.lower() or "vl" in model_id.lower() or "minicpm" in model_id.lower()
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    try:
        model = loader.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = loader.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    cfg = model.config
    d = getattr(cfg, "hidden_size", None)
    if d is None and hasattr(cfg, "text_config"):
        d = getattr(cfg.text_config, "hidden_size", None)
    return model, processor, int(d or 2048)


def _format_prompt(tokenizer: Any, prompt: str, cot: bool = False) -> str:
    sys_msg = (
        "Think step by step briefly, then give the final answer."
        if cot
        else "Answer directly and concisely with only the requested final value."
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    kw = {"enable_thinking": cot} if "qwen3" in tokenizer.name_or_path.lower() else {}
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _generate_text(model: nn.Module, tokenizer: Any, prompt: str, max_tokens: int, cot: bool) -> Tuple[str, float, int]:
    text = _format_prompt(tokenizer, prompt, cot=cot)
    ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda:0")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    ms = (time.perf_counter() - t0) * 1000.0
    gen = out[0, ids.shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), ms, int(gen.shape[0])


def _generate_kv_recurrent(
    model: nn.Module,
    tokenizer: Any,
    adapter: SpotlessLatentAdapter | None,
    pause_ctrl: PauseTokenControl | None,
    embed_norm: float,
    prompt: str,
    k_steps: int,
    adaptive_gate: AdaptiveKGate | None = None,
    max_new_tokens: int = 16,
) -> Tuple[str, float, int, int]:
    """TRUE KV-cache recurrence (or fixed pause-token injection) keeping FULL prompt context!"""
    lm, embed, norm, lm_head = _get_lm_parts(model)
    text = _format_prompt(tokenizer, prompt, cot=False)
    ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda:0")
    model_dtype = embed.weight.dtype

    t0 = time.perf_counter()
    k_used = 0
    with torch.no_grad():
        p_embeds = embed(ids)
        out = lm(inputs_embeds=p_embeds, use_cache=True)
        pkv = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        del p_embeds, out

        for step in range(max(0, k_steps)):
            k_used += 1
            h_prev = h
            if pause_ctrl is not None:
                # FIXED pause-as-thought control: inject learned pause vector into KV cache
                # while keeping FULL prompt context (NO hidden-state recycling!)
                e_step = pause_ctrl.get_pause_step(step, batch_size=1).to(device="cuda:0", dtype=model_dtype)
                nval = e_step.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                e_step = ((e_step / nval) * embed_norm).to(model_dtype)
            else:
                assert adapter is not None
                h_ref = adapter.refine(h)
                nval = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                e_step = ((h_ref / nval) * embed_norm).to(model_dtype)

            out = lm(inputs_embeds=e_step, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            del e_step, out

            if adaptive_gate is not None and step >= 1:
                halt, _, _ = adaptive_gate.should_halt(h_prev, h)
                if halt:
                    break

        if adapter is not None and pause_ctrl is None:
            h_verb = adapter.verbalize(h).to(model_dtype)
        else:
            h_verb = h.to(model_dtype)

        normed = norm(h_verb)
        logits = lm_head(normed.to(lm_head.weight.dtype))[:, -1, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        tokens = [int(next_tok.item())]

        for _ in range(max_new_tokens - 1):
            if int(next_tok.item()) == tokenizer.eos_token_id:
                break
            emb = embed(next_tok)
            out = lm(inputs_embeds=emb, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            logits = lm_head(norm(out.last_hidden_state[:, -1:, :]).to(lm_head.weight.dtype))[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tokens.append(int(next_tok.item()))
            del emb, out, logits

    ms = (time.perf_counter() - t0) * 1000.0
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), ms, len(tokens), k_used


def _build_train_items(n: int = 160, seed: int = 1337) -> List[Tuple[str, str]]:
    """Strictly disjoint training templates (different seed/words from eval_suite_v2)."""
    rng = random.Random(seed)
    items: List[Tuple[str, str]] = []
    words = ["banana", "pepper", "success", "balloon", "letter", "tomorrow", "coffee", "glasses"]
    for _ in range(n):
        kind = rng.choice(["arith", "count", "logic"])
        if kind == "arith":
            a, b, c = rng.randint(10, 45), rng.randint(2, 9), rng.randint(5, 60)
            items.append((f"Compute {a} * {b} + {c}. Reply with the integer only.", str(a * b + c)))
        elif kind == "count":
            w = rng.choice(words)
            ch = rng.choice(list(set(w)))
            items.append((f"How many '{ch}' are in '{w}'? Reply with the integer only.", str(w.count(ch))))
        else:
            items.append(("If P implies Q and Q implies R, and P holds, does R hold? Answer yes or no.", "yes"))
    return items


def train_latent_and_pause(
    model: nn.Module,
    tokenizer: Any,
    d_model: int,
    bottleneck: int,
    embed_norm: float,
    steps: int = 120,
    lr: float = 3e-4,
) -> Tuple[SpotlessLatentAdapter, PauseTokenControl]:
    """Train BOTH SpotlessLatentAdapter (recurrent) AND PauseTokenControl fairly on same budget."""
    lm, embed, norm, lm_head = _get_lm_parts(model)
    model_dtype = embed.weight.dtype
    train_items = _build_train_items(n=steps, seed=1337)

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    pause_ctrl = PauseTokenControl(d=d_model, max_k=4).to("cuda:0", dtype=torch.float32)
    opt_a = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    opt_p = torch.optim.AdamW(pause_ctrl.parameters(), lr=lr, weight_decay=1e-2)

    adapter.train()
    pause_ctrl.train()
    for prompt, target_str in train_items:
        text = _format_prompt(tokenizer, prompt, cot=False)
        ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda:0")
        tgt_ids = tokenizer(target_str, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
        if tgt_ids.numel() == 0:
            continue
        first_tgt = tgt_ids[0, 0:1]

        # 1. Train pause control fairly (gradient through pause_embeds -> transformer -> lm_head)
        p_embeds = embed(ids).detach()
        pause_seq = pause_ctrl.pause_embeds[:4].unsqueeze(0).to(model_dtype)
        full_p = torch.cat([p_embeds, pause_seq], dim=1)
        out_p = lm(inputs_embeds=full_p, use_cache=False)
        hp = norm(out_p.last_hidden_state[:, -1:, :])
        logits_p = lm_head(hp.to(lm_head.weight.dtype)).float()[:, -1, :]
        loss_p = F.cross_entropy(logits_p, first_tgt)
        opt_p.zero_grad(set_to_none=True)
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(pause_ctrl.parameters(), 1.0)
        opt_p.step()
        del out_p, full_p, pause_seq, logits_p, loss_p

        # 2. Train SpotlessLatentAdapter using TRUE transformer-layer recurrence
        #    Use concatenated inputs_embeds (use_cache=False) during training so Qwen3.5's
        #    chunked Gated DeltaNet kernel runs (fused_recurrent backward is unimplemented in fla!).
        with torch.no_grad():
            out0 = lm(inputs_embeds=p_embeds, use_cache=False)
            h0 = out0.last_hidden_state[:, -1:, :].detach()
            del out0

        h_ref = adapter.refine(h0.float())
        nv = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        e_lat = ((h_ref / nv) * embed_norm).to(model_dtype)
        full_a = torch.cat([p_embeds, e_lat], dim=1)
        out1 = lm(inputs_embeds=full_a, use_cache=False)
        h1 = out1.last_hidden_state[:, -1:, :].float()
        hv = adapter.verbalize(h1)
        logits_a = lm_head(norm(hv.to(model_dtype)).to(lm_head.weight.dtype)).float()[:, -1, :]
        loss_a = F.cross_entropy(logits_a, first_tgt)
        opt_a.zero_grad(set_to_none=True)
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt_a.step()
        del out1, full_a, e_lat, h1, hv, logits_a, loss_a, p_embeds

    adapter.eval()
    pause_ctrl.eval()
    return adapter, pause_ctrl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--model-id", type=str, default="")
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--per-category", type=int, default=30, help="30*4 = 120 OOD items")
    parser.add_argument("--train-steps", type=int, default=120)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="/home/rutytoi/Projects/spotless-arms/checkpoints")
    args = parser.parse_args()

    cfg = resolve_tier_config(args.tier)
    model_id = args.model_id or cfg.primary_model_id
    quant = args.quant or cfg.preferred_quant
    t0 = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = _load_model(model_id, quant=quant, device="cuda:0")
    tokenizer = getattr(processor, "tokenizer", processor)
    _, embed, _, _ = _get_lm_parts(model)
    embed_norm = float(embed.weight.data.norm(p=2, dim=-1).float().mean().item())

    items = build_eval_suite_v2(seed=20261227, per_category=args.per_category)
    adapter, pause_ctrl = train_latent_and_pause(model, tokenizer, d_model, cfg.bottleneck, embed_norm, steps=args.train_steps)
    gate = AdaptiveKGate(d=d_model, cosine_delta_threshold=0.03).to("cuda:0", dtype=torch.float32)

    modes = ["text_cot", "k0_direct", "pause_k4", "latent_k1", "latent_k2", "latent_k4", "adaptive_k"]
    results: Dict[str, Any] = {}
    for mode in modes:
        ok, ms_sum, tok_sum, k_sum = 0, 0.0, 0, 0
        for it in items:
            if mode == "text_cot":
                txt, ms, toks = _generate_text(model, tokenizer, it.prompt, max_tokens=256, cot=True)
                ku = 0
            elif mode == "k0_direct":
                txt, ms, toks = _generate_text(model, tokenizer, it.prompt, max_tokens=24, cot=False)
                ku = 0
            elif mode == "pause_k4":
                txt, ms, toks, ku = _generate_kv_recurrent(model, tokenizer, None, pause_ctrl, embed_norm, it.prompt, k_steps=4)
            elif mode == "latent_k1":
                txt, ms, toks, ku = _generate_kv_recurrent(model, tokenizer, adapter, None, embed_norm, it.prompt, k_steps=1)
            elif mode == "latent_k2":
                txt, ms, toks, ku = _generate_kv_recurrent(model, tokenizer, adapter, None, embed_norm, it.prompt, k_steps=2)
            elif mode == "latent_k4":
                txt, ms, toks, ku = _generate_kv_recurrent(model, tokenizer, adapter, None, embed_norm, it.prompt, k_steps=4)
            else:
                txt, ms, toks, ku = _generate_kv_recurrent(model, tokenizer, adapter, None, embed_norm, it.prompt, k_steps=4, adaptive_gate=gate)

            ok += int(score_prediction(it, txt))
            ms_sum += ms
            tok_sum += toks
            k_sum += ku

        n = len(items)
        lo, hi = wilson_ci(ok, n)
        results[mode] = {
            "accuracy": round(ok / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "correct": ok,
            "total": n,
            "mean_latency_ms": round(ms_sum / n, 2),
            "mean_tokens": round(tok_sum / n, 2),
            "mean_k_used": round(k_sum / n, 2),
        }
        print(f"  [{args.tier} {mode:10s}] {ok:3d}/{n} ({ok/n:.3f}, 95%CI [{lo:.2f},{hi:.2f}]) lat={ms_sum/n:.1f}ms tok={tok_sum/n:.1f}", flush=True)

    cot_ms = max(1e-3, results["text_cot"]["mean_latency_ms"])
    for mode in results:
        results[mode]["speedup_vs_cot"] = round(cot_ms / max(1e-3, results[mode]["mean_latency_ms"]), 2)

    save_adapter_v2(
        adapter,
        Path(args.ckpt_dir) / f"spotless_{args.tier}_reason_kv_recurrent.pt",
        CheckpointMeta(tier=args.tier, base_model_id=model_id, d_model=d_model, bottleneck=cfg.bottleneck, mode="reason", metrics={m: results[m]["accuracy"] for m in results}),
    )

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    report = {
        "tier": args.tier,
        "model_id": model_id,
        "quant": quant,
        "d_model": d_model,
        "eval_items": len(items),
        "train_steps": args.train_steps,
        "true_kv_recurrence": True,
        "fixed_pause_control": True,
        "peak_vram_gb": round(peak_vram, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ablations": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE-V2-LATENT] tier={args.tier} model={model_id} vram={peak_vram:.2f}GB n={len(items)}", flush=True)

    del model, processor, adapter, pause_ctrl
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

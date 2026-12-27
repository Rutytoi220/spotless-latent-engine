"""Multi-tier Spotless Latent Engine trainer & ablation runner on eval_suite_v2.

Runs honest ablations on the same unified backbone per tier:
  - text_cot      (baseline no adapter, prompt encourages step-by-step)
  - k0_direct     (baseline no adapter, direct answer)
  - pause_k4      (fixed learned pause embeddings, NO recycled hidden states)
  - latent_k1/2/4 (recurrent SpotlessLatentAdapter)
  - adaptive_k    (cosine-delta early halt gate)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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


def _get_lm_and_head(model: nn.Module) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Return (embed_tokens, final_norm, lm_head) for Qwen3.5 / Qwen3 / generic causal LMs."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
    elif hasattr(model, "language_model"):
        lm = model.language_model
    elif hasattr(model, "model"):
        lm = model.model
    else:
        lm = model
    embed = getattr(lm, "embed_tokens", None) or model.get_input_embeddings()
    norm = getattr(lm, "norm", None) or nn.Identity()
    lm_head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    return embed, norm, lm_head


def _load_model(model_id: str, quant: str = "bf16", device: str = "cuda:0") -> Tuple[nn.Module, Any, int]:
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    torch.backends.cuda.matmul.allow_tf32 = True
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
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
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    cfg = model.config
    d = getattr(cfg, "hidden_size", None)
    if d is None and hasattr(cfg, "text_config"):
        d = getattr(cfg.text_config, "hidden_size", None)
    return model, processor, int(d or 2048)


def _generate_text_mode(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 32,
    cot: bool = False,
    device: str = "cuda:0",
) -> Tuple[str, float, int]:
    sys_msg = (
        "Think step by step briefly, then put the final answer at the end."
        if cot
        else "Answer directly and concisely with only the requested final value."
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        **({"enable_thinking": cot} if "qwen3" in tokenizer.name_or_path.lower() else {}),
    )
    ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    gen = out[0, ids.shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), latency_ms, int(gen.shape[0])


def _generate_latent_mode(
    model: nn.Module,
    tokenizer: Any,
    adapter: SpotlessLatentAdapter,
    embed_norm: float,
    prompt: str,
    k_steps: int = 4,
    pause_control: PauseTokenControl | None = None,
    adaptive_gate: AdaptiveKGate | None = None,
    max_new_tokens: int = 16,
    device: str = "cuda:0",
) -> Tuple[str, float, int, int]:
    embed, norm, lm_head = _get_lm_and_head(model)
    msgs = [
        {"role": "system", "content": "Answer directly and concisely with only the requested final value."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        **({"enable_thinking": False} if "qwen3" in tokenizer.name_or_path.lower() else {}),
    )
    ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    t0 = time.perf_counter()
    k_used = 0
    with torch.no_grad():
        # Extract h0 cleanly via single full forward
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1][:, -1:, :].to(torch.bfloat16)
        del out

        for step in range(max(0, k_steps)):
            k_used += 1
            h_prev = h
            if pause_control is not None:
                # Pause-as-thought control: replace thought with fixed learned pause vector (NO recycling)
                h = pause_control.get_pause_step(step, batch_size=1).to(device=device, dtype=torch.bfloat16)
            else:
                h_ref = adapter.refine(h)
                nval = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                h = (h_ref / nval) * embed_norm
            if adaptive_gate is not None and step >= 1:
                halt, _, _ = adaptive_gate.should_halt(h_prev, h)
                if halt:
                    break

        h_verb = adapter.verbalize(h) if pause_control is None else h
        normed = norm(h_verb.to(next(norm.parameters()).dtype)) if list(norm.parameters()) else h_verb
        first_logits = lm_head(normed.to(next(lm_head.parameters()).dtype))[:, -1, :]
        next_tok = first_logits.argmax(dim=-1, keepdim=True)
        tokens = [int(next_tok.item())]

        # Continue greedy decode from prompt + first predicted token
        curr_ids = torch.cat([ids, next_tok], dim=-1)
        for _ in range(max_new_tokens - 1):
            if int(next_tok.item()) == tokenizer.eos_token_id:
                break
            out = model(input_ids=curr_ids, use_cache=False)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tokens.append(int(next_tok.item()))
            curr_ids = torch.cat([curr_ids, next_tok], dim=-1)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), latency_ms, len(tokens), k_used


def train_reason_adapter(
    model: nn.Module,
    tokenizer: Any,
    d_model: int,
    bottleneck: int,
    embed_norm: float,
    steps: int = 80,
    lr: float = 5e-4,
    device: str = "cuda:0",
    seed: int = 777,
) -> SpotlessLatentAdapter:
    """Anti-overfitting training of SpotlessLatentAdapter on disjoint synthetic items."""
    import random

    rng = random.Random(seed)
    embed, norm, lm_head = _get_lm_and_head(model)
    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=bottleneck, dropout=0.1).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)

    # Strictly disjoint training seeds/templates (different from eval_suite_v2 seed=20261227)
    train_items: List[Tuple[str, str]] = []
    for _ in range(steps):
        kind = rng.choice(["arith", "count", "logic"])
        if kind == "arith":
            a, b, c = rng.randint(10, 40), rng.randint(2, 9), rng.randint(5, 50)
            train_items.append((f"Compute {a} * {b} + {c}. Reply with the integer only.", str(a * b + c)))
        elif kind == "count":
            w = rng.choice(["banana", "pepper", "success", "balloon", "letter", "tomorrow"])
            ch = rng.choice(list(set(w)))
            train_items.append((f"How many '{ch}' are in '{w}'? Reply with the integer only.", str(w.count(ch))))
        else:
            train_items.append(("If X implies Y and Y implies Z, and X is true, is Z true? Answer yes or no.", "yes"))

    adapter.train()
    for prompt, target_str in train_items:
        msgs = [
            {"role": "system", "content": "Answer directly and concisely with only the requested final value."},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            **({"enable_thinking": False} if "qwen3" in tokenizer.name_or_path.lower() else {}),
        )
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        tgt_ids = tokenizer(target_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        if tgt_ids.numel() == 0:
            continue
        first_tgt = tgt_ids[0, 0:1]

        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h0 = out.hidden_states[-1][:, -1:, :].detach().float()
            del out

        opt.zero_grad(set_to_none=True)
        h = h0
        for _ in range(4):
            h_ref = adapter.refine(h)
            nval = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
            h = (h_ref / nval) * embed_norm
        h_verb = adapter.verbalize(h)
        normed = norm(h_verb.to(next(norm.parameters()).dtype)).float() if list(norm.parameters()) else h_verb
        logits = lm_head(normed.to(next(lm_head.parameters()).dtype)).float()[:, -1, :]
        loss = F.cross_entropy(logits, first_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()

    adapter.eval()
    return adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--model-id", type=str, default="")
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=80)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    cfg = resolve_tier_config(args.tier)
    model_id = args.model_id or cfg.primary_model_id
    quant = args.quant or cfg.preferred_quant
    t_start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = _load_model(model_id, quant=quant, device="cuda:0")
    tokenizer = getattr(processor, "tokenizer", processor)
    embed, _, _ = _get_lm_and_head(model)
    embed_norm = float(embed.weight.data.norm(p=2, dim=-1).float().mean().item())

    items = build_eval_suite_v2(seed=20261227, per_category=args.per_category)
    adapter = train_reason_adapter(
        model=model,
        tokenizer=tokenizer,
        d_model=d_model,
        bottleneck=cfg.bottleneck,
        embed_norm=embed_norm,
        steps=args.train_steps,
    )
    pause_ctrl = PauseTokenControl(d=d_model, max_k=4).to("cuda:0", dtype=torch.bfloat16)
    gate = AdaptiveKGate(d=d_model, cosine_delta_threshold=0.03).to("cuda:0", dtype=torch.float32)

    results: Dict[str, Any] = {}
    modes = ["text_cot", "k0_direct", "pause_k4", "latent_k1", "latent_k2", "latent_k4", "adaptive_k"]
    for mode in modes:
        correct = 0
        total_ms = 0.0
        total_toks = 0
        total_k = 0
        for it in items:
            if mode == "text_cot":
                txt, ms, toks = _generate_text_mode(model, tokenizer, it.prompt, max_new_tokens=384, cot=True)
                ku = 0
            elif mode == "k0_direct":
                txt, ms, toks = _generate_text_mode(model, tokenizer, it.prompt, max_new_tokens=24, cot=False)
                ku = 0
            elif mode == "pause_k4":
                txt, ms, toks, ku = _generate_latent_mode(model, tokenizer, adapter, embed_norm, it.prompt, k_steps=4, pause_control=pause_ctrl)
            elif mode == "latent_k1":
                txt, ms, toks, ku = _generate_latent_mode(model, tokenizer, adapter, embed_norm, it.prompt, k_steps=1)
            elif mode == "latent_k2":
                txt, ms, toks, ku = _generate_latent_mode(model, tokenizer, adapter, embed_norm, it.prompt, k_steps=2)
            elif mode == "latent_k4":
                txt, ms, toks, ku = _generate_latent_mode(model, tokenizer, adapter, embed_norm, it.prompt, k_steps=4)
            else:
                txt, ms, toks, ku = _generate_latent_mode(model, tokenizer, adapter, embed_norm, it.prompt, k_steps=4, adaptive_gate=gate)

            if score_prediction(it, txt):
                correct += 1
            total_ms += ms
            total_toks += toks
            total_k += ku

        n = max(1, len(items))
        results[mode] = {
            "accuracy": round(correct / float(n), 4),
            "correct": correct,
            "total": len(items),
            "mean_latency_ms": round(total_ms / float(n), 2),
            "mean_tokens": round(total_toks / float(n), 2),
            "mean_k_used": round(total_k / float(n), 2),
        }

    cot_ms = max(1e-3, results["text_cot"]["mean_latency_ms"])
    for mode in results:
        results[mode]["speedup_vs_cot"] = round(cot_ms / max(1e-3, results[mode]["mean_latency_ms"]), 2)

    ckpt_path = Path(args.ckpt_dir) / f"spotless_{args.tier}_reason_adapter.pt"
    save_adapter_v2(
        adapter,
        ckpt_path,
        CheckpointMeta(
            tier=args.tier,
            base_model_id=model_id,
            d_model=d_model,
            bottleneck=cfg.bottleneck,
            mode="reason",
            metrics={m: results[m]["accuracy"] for m in results},
        ),
    )

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    report = {
        "tier": args.tier,
        "model_id": model_id,
        "quant": quant,
        "d_model": d_model,
        "bottleneck": cfg.bottleneck,
        "eval_items": len(items),
        "train_steps": args.train_steps,
        "peak_vram_gb": round(peak_vram, 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "ablations": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] latent tier={args.tier} peak_vram={peak_vram:.2f}GB "
          f"cot={results['text_cot']['accuracy']:.2f} k0={results['k0_direct']['accuracy']:.2f} "
          f"k4={results['latent_k4']['accuracy']:.2f} pause={results['pause_k4']['accuracy']:.2f}")

    del model, processor, adapter
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

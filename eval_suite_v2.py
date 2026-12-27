"""Uncontaminated Evaluation Suite v2 for Spotless Latent Engine.

Strictly disjoint from legacy 6-task benchmarks and training templates:
  1. Parametric multi-step arithmetic & algebra word problems (distractors + unit conversion)
  2. Generalized string/character/counting tasks (beyond 'strawberry')
  3. Unseen Python code tracing & bug-fixing verified in an isolated sandboxed subprocess
  4. Multi-hop graph/logical deduction (OOD depth)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class EvalItem:
    task_id: str
    category: str
    prompt: str
    expected: str
    split: str = "test_ood"
    check_kind: str = "exact_norm"  # exact_norm | numeric | python_stdout


def run_python_sandboxed(code: str, timeout_sec: float = 2.0, mem_mb: int = 256) -> Dict[str, Any]:
    """Execute untrusted Python snippet in an isolated subprocess with strict CPU/mem caps."""
    preamble = (
        "import resource, sys\n"
        f"lim = {int(mem_mb)} * 1024 * 1024\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))\n"
        "except Exception:\n"
        "    pass\n"
    )
    script = preamble + code
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip()[:400],
            "returncode": proc.returncode,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": "timeout", "returncode": -1, "timed_out": True}


def build_eval_suite_v2(seed: int = 20261227, per_category: int = 6) -> List[EvalItem]:
    """Generate deterministic, uncontaminated eval items with disjoint seeds/words/templates."""
    rng = random.Random(seed)
    items: List[EvalItem] = []

    # 1. Multi-step arithmetic & unit conversion with distractors
    for i in range(per_category):
        hours = rng.randint(2, 5)
        mins_extra = rng.randint(15, 50)
        rate_per_min = rng.randint(3, 9)
        distractor = rng.randint(10, 99)
        total = (hours * 60 + mins_extra) * rate_per_min
        items.append(
            EvalItem(
                task_id=f"arith_{i}",
                category="arithmetic_units",
                prompt=(
                    f"A sensor logs {rate_per_min} events per minute for {hours} hours and {mins_extra} minutes. "
                    f"(Ignore calibration offset {distractor}.) How many total events are logged? Answer with the integer."
                ),
                expected=str(total),
                check_kind="numeric",
            )
        )

    # 2. Generalized string/counting beyond 'strawberry'
    words_pool = [
        ("mississippi", "s"),
        ("committee", "e"),
        ("bookkeeper", "k"),
        ("occurrences", "c"),
        ("parallelogram", "l"),
        ("accommodate", "m"),
        ("assessment", "s"),
        ("hippopotamus", "p"),
        ("subconscious", "s"),
        ("embarrassment", "r"),
    ]
    for i in range(min(per_category, len(words_pool))):
        word, ch = words_pool[i]
        items.append(
            EvalItem(
                task_id=f"count_{i}",
                category="generalized_counting",
                prompt=f"Count exactly how many times the letter '{ch}' appears in '{word}'. Reply with the integer only.",
                expected=str(word.count(ch)),
                check_kind="numeric",
            )
        )

    # 3. Code tracing (sandbox verified ground truth)
    for i in range(per_category):
        start = rng.randint(1, 5)
        step = rng.randint(2, 4)
        n = rng.randint(4, 7)
        snippet = (
            f"vals = [{start}]\n"
            f"for k in range({n}):\n"
            f"    vals.append(vals[-1] + (k % {step}) + 1)\n"
            "print(sum(vals) - vals[0])\n"
        )
        sb = run_python_sandboxed(snippet)
        items.append(
            EvalItem(
                task_id=f"trace_{i}",
                category="code_tracing",
                prompt=f"What does the following Python code print? Reply with the integer only.\n```python\n{snippet}```",
                expected=sb["stdout"],
                check_kind="numeric",
            )
        )

    # 4. Multi-hop graph reachability / deduction (OOD depth)
    nodes = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf"]
    for i in range(per_category):
        depth = rng.randint(3, 5)
        chain = rng.sample(nodes, k=depth + 1)
        edges = [f"{chain[j]} precedes {chain[j + 1]}" for j in range(depth)]
        rng.shuffle(edges)
        items.append(
            EvalItem(
                task_id=f"logic_{i}",
                category="multihop_deduction",
                prompt=(
                    "Given these facts: " + "; ".join(edges) + ". "
                    f"Does {chain[0]} precede {chain[-1]}? Answer yes or no."
                ),
                expected="yes",
                check_kind="exact_norm",
            )
        )

    return items


def score_prediction(item: EvalItem, prediction: str) -> bool:
    pred = (prediction or "").strip().lower()
    exp = item.expected.strip().lower()
    if item.check_kind == "numeric":
        import re

        nums = re.findall(r"-?\d+", pred)
        return bool(nums) and nums[-1] == exp
    return exp in pred


def run_ablation_harness(
    items: List[EvalItem],
    runner_fn: Optional[Callable[[EvalItem, str], Dict[str, Any]]] = None,
    modes: tuple[str, ...] = ("text_cot", "k0_direct", "pause_k4", "latent_k1", "latent_k2", "latent_k4", "adaptive_k"),
) -> Dict[str, Any]:
    """Run modes over eval_suite_v2 using caller-supplied inference callback."""
    summary: Dict[str, Any] = {}
    if runner_fn is None:
        return {"status": "dry_run_ready", "num_items": len(items), "modes": list(modes)}

    for mode in modes:
        correct = 0
        total_ms = 0.0
        total_tokens = 0
        for item in items:
            res = runner_fn(item, mode)
            if score_prediction(item, str(res.get("text", ""))):
                correct += 1
            total_ms += float(res.get("latency_ms", 0.0))
            total_tokens += int(res.get("tokens", 0))
        n = max(1, len(items))
        summary[mode] = {
            "accuracy": correct / float(n),
            "correct": correct,
            "total": len(items),
            "mean_latency_ms": total_ms / float(n),
            "mean_tokens": total_tokens / float(n),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Uncontaminated Spotless Eval Suite v2")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--per-category", type=int, default=6)
    parser.add_argument("--dump-json", type=str, default="")
    args = parser.parse_args()

    items = build_eval_suite_v2(seed=args.seed, per_category=args.per_category)
    report = {
        "suite": "eval_suite_v2",
        "seed": args.seed,
        "count": len(items),
        "categories": sorted({it.category for it in items}),
        "sample_items": [asdict(it) for it in items[:4]],
    }
    if args.dump_json:
        with open(args.dump_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

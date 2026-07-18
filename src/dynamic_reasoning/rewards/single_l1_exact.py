"""L1-Exact reward — Equation 1 from the L1 paper (arxiv 2503.04697).

    r(y, y_gold, n_gold) = I(y = y_gold) - alpha * |n_gold - n_y|

Where:
  - I(y = y_gold)  : 0/1 correctness, from rewards.single (math_verify + fallbacks)
  - n_gold         : target generation length (in tokens), supplied per-prompt
                     via extra_info["n_gold"] — set at dataset-build time
  - n_y            : observed response length in tokens of the model's output
  - alpha          : penalty slope (env var L1_ALPHA, default 0.0003)

Per the paper, the prompt is augmented with "Think for n_gold tokens." at
dataset-build time (see scripts/build_dataset.py --l1-augment). This reward
function only reads n_gold from extra_info; it does NOT modify the prompt.

If extra_info has no n_gold (e.g. the parquet wasn't built with L1
augmentation), the reward degrades cleanly to plain correctness and logs
a warning. That way an accidental config mismatch shows up in wandb as
"reward looks like vanilla single.py" rather than crashing the run.

Tunable env vars:
    L1_ALPHA      penalty slope (default 0.0003)
    L1_TOKENIZER  HF id of tokenizer for counting n_y
                  (default: Qwen/Qwen2.5-Math-1.5B-Instruct)
"""

from __future__ import annotations

import os
import sys
import traceback
from functools import lru_cache
from typing import Any

L1_ALPHA = float(os.environ.get("L1_ALPHA", "0.0003"))
_TOKENIZER_ID = os.environ.get("L1_TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct")

_VERBOSE_CALLS = 10
_call_count = 0
_warned_no_n_gold = False


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log(f"[rewards/single_l1_exact.py] MODULE LOADED  alpha={L1_ALPHA}  tokenizer={_TOKENIZER_ID}")


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_TOKENIZER_ID)
        _log(f"[rewards/single_l1_exact.py] loaded tokenizer (vocab={len(tok)})")
        return tok
    except Exception:
        _log("[rewards/single_l1_exact.py] tokenizer load failed; using char/3.5 fallback:")
        traceback.print_exc(file=sys.stderr)
        return None


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    tok = _tokenizer()
    if tok is None:
        return int(len(text) / 3.5)
    try:
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return int(len(text) / 3.5)


# Reuse the multi-strategy correctness scorer from rewards.single so we stay
# bit-for-bit consistent with the existing baseline accuracy numbers.
from dynamic_reasoning.rewards.single import compute_score as _base_compute_score  # noqa: E402


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    global _call_count, _warned_no_n_gold
    _call_count += 1
    verbose = _call_count <= _VERBOSE_CALLS

    correctness = _base_compute_score(data_source, solution_str, ground_truth, extra_info)

    n_gold = None
    if isinstance(extra_info, dict):
        n_gold = extra_info.get("n_gold")

    if n_gold is None:
        if not _warned_no_n_gold:
            _log("[rewards/single_l1_exact.py] WARNING: no n_gold in extra_info — "
                 "reward degrades to plain correctness. Did you forget --l1-augment "
                 "when building the parquet?")
            _warned_no_n_gold = True
        return correctness

    try:
        n_gold_int = int(n_gold)
    except (TypeError, ValueError):
        if verbose:
            _log(f"[rewards/single_l1_exact.py] call#{_call_count}  bad n_gold={n_gold!r}; "
                 f"returning correctness only")
        return correctness

    n_y = _count_tokens(solution_str)
    penalty = L1_ALPHA * abs(n_gold_int - n_y)
    score = correctness - penalty

    if verbose:
        _log(
            f"[rewards/single_l1_exact.py] call#{_call_count}  "
            f"correct={correctness:.3f}  n_gold={n_gold_int}  n_y={n_y}  "
            f"|Δ|={abs(n_gold_int - n_y)}  penalty={penalty:.4f}  -> {score:.3f}"
        )
    return score

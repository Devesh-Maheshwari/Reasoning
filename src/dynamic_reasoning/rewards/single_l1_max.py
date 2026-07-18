"""L1-Max reward — Equation 2 from the L1 paper (arxiv 2503.04697).

    r(y, y_gold, n_gold) = I(y = y_gold) * clip( alpha * (n_gold - n_y) + delta, 0, 1 )

Where:
  - I(y = y_gold)  : 0/1 correctness, from rewards.single (math_verify + fallbacks)
  - n_gold         : MAX target length (in tokens), per-prompt via extra_info["n_gold"]
  - n_y            : observed response length in tokens
  - alpha          : penalty slope on length violations (env var L1_ALPHA, default 0.0003)
  - delta          : baseline correctness bonus (env var L1_DELTA, default 0.5)

Behavior summary (correct answers only — incorrect → 0 regardless of length):
  - n_y << n_gold  (well under budget) : bonus saturates to 1.0 (clipped)
  - n_y  = n_gold  (on budget)         : reward = delta = 0.5
  - n_y >> n_gold  (over budget)       : bonus drops, can clip to 0

The clip(_, 0, 1) ensures:
  (a) correct+overshooting answers still get SOME reward — gradient flows
      through the soft penalty rather than dying at a hard cutoff
  (b) correct+overshooting beats incorrect (delta=0.5 ensures this)
  (c) shorter correct answers are preferred over longer ones

Per paper: in L1-Max, the prompt CAN request an exact length (Eq 1 mode) or
no specific length (Eq 2 mode). This file implements only Eq 2; the prompt
augmentation that selects between modes is a dataset-build choice.

Tunable env vars:
    L1_ALPHA      penalty slope (default 0.0003)
    L1_DELTA      correctness bonus (default 0.5)
    L1_TOKENIZER  HF id of tokenizer for n_y counting
                  (default: Qwen/Qwen2.5-Math-1.5B-Instruct)
"""

from __future__ import annotations

import os
import sys
import traceback
from functools import lru_cache
from typing import Any

L1_ALPHA = float(os.environ.get("L1_ALPHA", "0.0003"))
L1_DELTA = float(os.environ.get("L1_DELTA", "0.5"))
_TOKENIZER_ID = os.environ.get("L1_TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct")

_VERBOSE_CALLS = 10
_call_count = 0
_warned_no_n_gold = False


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log(
    f"[rewards/single_l1_max.py] MODULE LOADED  alpha={L1_ALPHA}  delta={L1_DELTA}  "
    f"tokenizer={_TOKENIZER_ID}"
)


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_TOKENIZER_ID)
        _log(f"[rewards/single_l1_max.py] loaded tokenizer (vocab={len(tok)})")
        return tok
    except Exception:
        _log("[rewards/single_l1_max.py] tokenizer load failed; using char/3.5 fallback:")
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
            _log("[rewards/single_l1_max.py] WARNING: no n_gold in extra_info — "
                 "reward degrades to plain correctness. Did you forget --l1-augment "
                 "when building the parquet?")
            _warned_no_n_gold = True
        return correctness

    try:
        n_gold_int = int(n_gold)
    except (TypeError, ValueError):
        if verbose:
            _log(f"[rewards/single_l1_max.py] call#{_call_count}  bad n_gold={n_gold!r}; "
                 f"returning correctness only")
        return correctness

    n_y = _count_tokens(solution_str)
    bonus_raw = L1_ALPHA * (n_gold_int - n_y) + L1_DELTA
    bonus = max(0.0, min(1.0, bonus_raw))
    score = correctness * bonus

    if verbose:
        _log(
            f"[rewards/single_l1_max.py] call#{_call_count}  "
            f"correct={correctness:.3f}  n_gold={n_gold_int}  n_y={n_y}  "
            f"raw_bonus={bonus_raw:.3f}  clipped_bonus={bonus:.3f}  -> {score:.3f}"
        )
    return score

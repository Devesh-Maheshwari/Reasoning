"""Length-penalized quiz reward (the §5.5 ablation companion to single_lp).

    reward = #correct(y, g_{1..5})  -  alpha * (|y_tokens| / T) * (#correct / N)

Same penalty form as single_lp.py, but the correctness term is in
[0, 5] rather than [0, 1]. With alpha=1.0 the worst-case length cost
is 1.0, which is small relative to a max reward of 5 — i.e. the
penalty is a NUDGE on top of the quiz environment's existing implicit
budget pressure, not a dominant signal. This is intentional: the
ablation tests whether stacking explicit + implicit pressure adds
value, not whether explicit pressure alone matches implicit.

Kimi-style gating: the length penalty is scaled by the fraction of the
N sub-answers that were correct (#correct / N). A fully-wrong response
(0/N) therefore pays NO length penalty, so the model is never pushed
toward short give-ups; only (partially) correct responses are asked to
compress. This is the correctness-gated variant, not the full
group-relative Kimi k1.5 length reward.

Tunable via env vars:
    LP_ALPHA   (default 1.0)
    LP_T       (default 512)
    LP_TOKENIZER  HF id or resolved local model path for token counting
                  (set by the training launcher to the selected model)
"""

from __future__ import annotations

import os
import sys
import traceback
from functools import lru_cache
from typing import Any

LP_ALPHA = float(os.environ.get("LP_ALPHA", "1.0"))
LP_T = int(os.environ.get("LP_T", "512"))
# Use the tokenizer belonging to the policy being trained. The launcher
# resolves the model to a local snapshot before enabling offline mode and
# exports that path as LP_TOKENIZER for Ray reward-worker subprocesses.
_TOKENIZER_ID = os.environ.get("LP_TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct")

_VERBOSE_CALLS = 10
_call_count = 0


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log(
    f"[rewards/quiz_lp.py] MODULE LOADED  alpha={LP_ALPHA}  T={LP_T}  "
    f"tokenizer={_TOKENIZER_ID}"
)


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_TOKENIZER_ID)
        _log(f"[rewards/quiz_lp.py] loaded tokenizer (vocab={len(tok)})")
        return tok
    except Exception:
        _log("[rewards/quiz_lp.py] tokenizer load failed; using char/3.5 fallback:")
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


from dynamic_reasoning.rewards.quiz import compute_score as _base_compute_score  # noqa: E402


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    global _call_count
    _call_count += 1
    verbose = _call_count <= _VERBOSE_CALLS

    correctness = _base_compute_score(data_source, solution_str, ground_truth, extra_info)
    n_tok = _count_tokens(solution_str)
    penalty = LP_ALPHA * (n_tok / max(LP_T, 1))
    # Kimi-style gate: penalize length only in proportion to correctness, so a
    # fully-wrong response (0/N) is never length-penalized and won't collapse to
    # a short give-up. Scale by the fraction of the N sub-answers correct.
    n_q = (
        len(extra_info["ground_truths"])
        if isinstance(extra_info, dict) and extra_info.get("ground_truths")
        else 5
    )
    frac_correct = correctness / max(n_q, 1)
    eff_penalty = penalty * frac_correct
    score = correctness - eff_penalty

    if verbose:
        _log(
            f"[rewards/quiz_lp.py] call#{_call_count}  "
            f"correct={correctness:.3f}/{n_q}  n_tok={n_tok}  "
            f"penalty={penalty:.3f}  frac_correct={frac_correct:.3f}  "
            f"eff_penalty={eff_penalty:.3f}  -> {score:.3f}"
        )
    return score

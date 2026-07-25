"""Length-penalized single-question reward (the §5.5 baseline).

    reward = correctness(y, g)  -  alpha * (|y_tokens| / T) * correctness(y, g)

where T is the training-time response budget (default 512 tokens) and
alpha is a hyperparameter (default 1.0).

Kimi-style gating: the length penalty is applied only for correct
answers (correctness ∈ {0, 1}, so the penalty is multiplied by it).
Wrong answers are never length-penalized, so the model is not pushed
toward short give-ups. With the defaults the worst-case length cost is
commensurate with the correctness reward:

    budget-saturating wrong answer:   0 - 1.0*0    =  0.0
    budget-saturating correct answer: 1 - 1.0*1    =  0.0
    empty correct answer:             1 - 0        = +1.0

Implementation: wraps `rewards.single.compute_score` for the
correctness term and subtracts the length penalty. Tokenizer is loaded
lazily and cached.

Tunable via env vars:
    LP_ALPHA   (default 1.0)
    LP_T       (default 512)
    LP_TOKENIZER  HF id or resolved local model path for token counting
                  (set by the training launcher to the selected model)

This is the §5.5 "explicit length-penalized PPO single-question RL"
baseline, intended as a direct contrast to our quiz-format approach.
"""

from __future__ import annotations

import os
import sys
import traceback
from functools import lru_cache
from typing import Any

LP_ALPHA = float(os.environ.get("LP_ALPHA", "1.0"))
LP_T = int(os.environ.get("LP_T", "512"))
# Must be the resolved local snapshot path, not the bare HF repo id —
# AutoTokenizer.from_pretrained(repo_id) does a network HEAD request even
# when fully cached, which HF_HUB_OFFLINE blocks (LocalEntryNotFoundError)
# inside Ray reward-worker subprocesses. Same bug/fix as L1_TOKENIZER in
# single_l1_exact.py / single_l1_max.py (see train_grpo.sh / train_ppo.sh).
_TOKENIZER_ID = os.environ.get("LP_TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct")

_VERBOSE_CALLS = 10
_call_count = 0


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log(
    f"[rewards/single_lp.py] MODULE LOADED  alpha={LP_ALPHA}  T={LP_T}  "
    f"tokenizer={_TOKENIZER_ID}"
)


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(_TOKENIZER_ID)
        _log(f"[rewards/single_lp.py] loaded tokenizer (vocab={len(tok)})")
        return tok
    except Exception:
        _log("[rewards/single_lp.py] tokenizer load failed; using char/3.5 fallback:")
        traceback.print_exc(file=sys.stderr)
        return None


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    tok = _tokenizer()
    if tok is None:
        return int(len(text) / 3.5)  # crude fallback
    try:
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return int(len(text) / 3.5)


# Reuse the multi-strategy correctness scorer from rewards.single.
# Importing this way works inside the verl container after `pip install -e .`.
from dynamic_reasoning.rewards.single import compute_score as _base_compute_score  # noqa: E402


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
    # Kimi-style gate: penalize length only for correct answers.
    eff_penalty = penalty * correctness
    score = correctness - eff_penalty

    if verbose:
        _log(
            f"[rewards/single_lp.py] call#{_call_count}  "
            f"correct={correctness:.3f}  n_tok={n_tok}  "
            f"penalty={penalty:.3f}  eff_penalty={eff_penalty:.3f}  "
            f"-> {score:.3f}  gt={ground_truth!r}"
        )
    return score

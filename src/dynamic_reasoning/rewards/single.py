"""verl-compatible reward for single-question (one \\boxed{} answer) runs.

verl's `custom_reward_function` calls:
    compute_score(data_source, solution_str, ground_truth, extra_info) -> float

All scoring logic lives in rewards/_core.py (shared with quiz.py — single is
the N=1 case of the unified anchored scorer). With the unified prompt the
response should carry a "Question 1:" label; if it does, the segment from
that label is scored, otherwise the whole response is (the pre-unification
behavior, so scores stay comparable).

math_verify runs through rewards/_mv_safe.py — process-pool isolation with
timeouts and a memory cap (July 2026 post-mortem: unguarded sympy on
model-generated huge-number expressions froze/OOM'd 11 CHTC jobs). Do not
call math_verify directly here.

DIAGNOSTIC: first 10 calls are logged with the full strategy breakdown to
stdout+stderr (lands in chtc/logs/<run>/job.{out,err}); _core additionally
logs fallback events and periodic strategy summaries.
"""

from __future__ import annotations

import sys
from typing import Any

from dynamic_reasoning.rewards import _core

_VERBOSE_CALLS = 10
_call_count = 0


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log("[rewards/single.py] MODULE LOADED")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    global _call_count
    _call_count += 1
    verbose = _call_count <= _VERBOSE_CALLS

    if not solution_str or not ground_truth:
        if verbose:
            _log(f"[rewards/single.py] call#{_call_count}  early-zero (empty input) -> 0.0")
        return 0.0

    # Training reward: credit requires a BOXED answer (correctness AND format).
    # allow_raw_rescue=False disables the unboxed raw-text rescue rung; eval
    # (compute_eval_metrics.py) keeps it on to score correctness alone.
    q = _core.score_questions(solution_str, [str(ground_truth)], tag="single",
                              allow_raw_rescue=False)[0]

    if verbose:
        tail = solution_str[-200:].replace("\n", "\\n")
        _log(
            f"[rewards/single.py] call#{_call_count}  "
            f"gt={ground_truth!r}  len(sol)={len(solution_str)}  "
            f"pred={q.pred!r}  strategy={q.strategy}  -> {q.score:.3f}\n"
            f"  ...sol[-200:]={tail!r}"
        )
    return q.score

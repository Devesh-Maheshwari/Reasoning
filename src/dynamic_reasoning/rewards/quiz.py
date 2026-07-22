"""verl-compatible reward for quiz-format (N questions, N \\boxed{}) runs.

verl's `custom_reward_function` calls:
    compute_score(data_source, solution_str, ground_truth, extra_info) -> float

Reward = number of correctly answered questions, in [0, N] (N=5 for the
matched-quiz datasets). Ground truths come from extra_info["ground_truths"].

All scoring logic lives in rewards/_core.py, shared with single.py: greedy
PARTIAL "Question i" anchoring (a response that answers Q1..Qk properly then
drifts still gets credit for Q1..Qk), per-segment multi-strategy scoring,
positional rescue only when an unlabeled response has exactly N boxes, and
0 for unanswerable questions. Every fallback event is counted and logged —
see the module docstring of _core.py for the rollout evidence behind each
choice.

math_verify runs through rewards/_mv_safe.py (process-pool timeouts + memory
cap; July 2026 OOM post-mortem). Do not call math_verify directly here.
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


_log("[rewards/quiz.py] MODULE LOADED")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    global _call_count
    _call_count += 1
    _ = ground_truth  # per-question GTs come from extra_info["ground_truths"]
    verbose = _call_count <= _VERBOSE_CALLS

    if not isinstance(extra_info, dict):
        if verbose:
            _log(f"[rewards/quiz.py] call#{_call_count}  early-zero (extra_info not dict)")
        return 0.0
    gts = extra_info.get("ground_truths")
    if gts is None or len(gts) == 0:
        if verbose:
            _log(f"[rewards/quiz.py] call#{_call_count}  early-zero (no ground_truths)")
        return 0.0

    # Training reward: credit requires a BOXED answer (correctness AND format).
    # allow_raw_rescue=False disables the unboxed raw-text rescue rung; eval
    # (compute_eval_metrics.py) keeps it on to score correctness alone.
    qscores = _core.score_questions(
        solution_str or "", [str(g) for g in gts], tag="quiz",
        allow_raw_rescue=False)
    score = float(sum(1 for q in qscores if q.score > 0.5))

    if verbose:
        tail = (solution_str or "")[-200:].replace("\n", "\\n")
        per_q = [(q.pred, q.strategy, q.score) for q in qscores]
        _log(
            f"[rewards/quiz.py] call#{_call_count}  per-Q={per_q}  -> {score}\n"
            f"  ...sol[-200:]={tail!r}"
        )
    return score

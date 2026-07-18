# """verl-compatible reward for the single-question GSM8K GRPO/PPO run.

# verl's `custom_reward_function` calls:
#     compute_score(data_source, solution_str, ground_truth, extra_info) -> float

# Scoring strategy (multi-pass; return max):
#   1. `math_verify(raw)`  — handles LaTeX edge cases like `\\boxed{18 \\text{ dollars}}`.
#   2. `math_verify(last_\\boxed)` — defends against multi-`\\boxed{}` output that
#      Qwen produces at temperature=1.0 (math_verify picks the FIRST `\\boxed{}`,
#      which is usually the wrong "let me try…" attempt).
#   3. simple numeric compare against last `\\boxed{}` content — the same logic
#      used by `codebase/Utilities/analyze_evaluation_results.py`. Robust if
#      math_verify is unavailable or rejects.

# Why not just one of these:
#   - At eval (temperature=0) the model produces ONE `\\boxed{}`, so math_verify
#     on the raw response works (your existing 85% number).
#   - At training (temperature=1.0) the model rambles + self-corrects. Most
#     responses end up with multiple `\\boxed{}` values; only the LAST is the
#     final answer. Strategy 2 catches that.

# DIAGNOSTIC: log first 10 calls (full strategy breakdown) to BOTH stdout
# and stderr so the lines land in chtc/logs/<run>/job.out and job.err.
# """

# from __future__ import annotations

# import re
# import sys
# import traceback
# from typing import Any

# _VERBOSE_CALLS = 10
# _call_count = 0
# _first_mv_error_logged = False
# _mv_unavailable = False
# _mv_funcs = None  # lazily-initialized (parse, verify, gold_cfg, pred_cfg)

# _BOXED_PREFIX = "\\boxed{"
# _NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


# def _log(msg: str) -> None:
#     print(msg, flush=True)
#     print(msg, file=sys.stderr, flush=True)


# _log("[rewards/single.py] MODULE LOADED")


# def _init_math_verify():
#     """Build a THREAD-SAFE math-verify scorer by importing parse/verify directly.

#     We deliberately do NOT use verl.utils.reward_score.math_verify.compute_score:
#     it calls math_metric(), whose default timeout uses signal.alarm(), which only
#     works on the main thread. Inside verl's RewardLoopWorker (a worker thread) it
#     raises `ValueError: ... doesn't support threaded environment ...`, and verl's
#     wrapper swallows it with `except Exception: pass`, silently returning 0.0 for
#     EVERY non-numeric answer during training. Calling parse/verify with the
#     timeouts disabled (parsing_timeout=None / timeout_seconds=None) is math-verify's
#     documented multithreaded workaround and scores correctly off the main thread.
#     """
#     global _mv_funcs, _mv_unavailable, _first_mv_error_logged
#     if _mv_funcs is not None:
#         return _mv_funcs
#     try:
#         import logging
#         from math_verify import parse, verify
#         from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
#         # Silence the one-time "Timeout is disabled" warning from parser/grader.
#         logging.getLogger("math_verify").setLevel(logging.ERROR)
#         gold_cfg = [LatexExtractionConfig()]
#         pred_cfg = [ExprExtractionConfig(), LatexExtractionConfig()]
#         _mv_funcs = (parse, verify, gold_cfg, pred_cfg)
#     except Exception:
#         if not _first_mv_error_logged:
#             _log("[rewards/single.py] math_verify import failed — falling back:")
#             traceback.print_exc(file=sys.stderr)
#             _first_mv_error_logged = True
#         _mv_unavailable = True
#         _mv_funcs = None
#     return _mv_funcs


# def _math_verify_score(text: str, ground_truth: str) -> float | None:
#     """Thread-safe math-verify score; return None if unavailable / errored."""
#     global _first_mv_error_logged, _mv_unavailable
#     if _mv_unavailable or not text:
#         return None
#     funcs = _init_math_verify()
#     if funcs is None:
#         return None
#     parse, verify, gold_cfg, pred_cfg = funcs
#     try:
#         # verl wraps the ground truth in \boxed{} before verifying; do the same.
#         gold = parse("\\boxed{" + str(ground_truth) + "}",
#                      extraction_config=gold_cfg, parsing_timeout=None)
#         pred = parse(text, extraction_config=pred_cfg, parsing_timeout=None)
#         return 1.0 if verify(gold, pred, timeout_seconds=None) else 0.0
#     except Exception:
#         if not _first_mv_error_logged:
#             _log("[rewards/single.py] math_verify raised on a sample:")
#             traceback.print_exc(file=sys.stderr)
#             _first_mv_error_logged = True
#         return None


# def _last_boxed_slice(solution_str: str) -> str | None:
#     """Return the substring starting at the LAST `\\boxed{` to end-of-string,
#     or None if no `\\boxed{` is present. Used as a self-contained input to
#     math_verify so it sees only the model's final answer.
#     """
#     idx = solution_str.rfind(_BOXED_PREFIX)
#     if idx < 0:
#         return None
#     return solution_str[idx:]


# def _last_boxed_inner(solution_str: str) -> str | None:
#     """Best-effort extraction of the last `\\boxed{...}` content with
#     one-level nested-brace support (handles `\\boxed{18 \\text{ dollars}}`)."""
#     idx = solution_str.rfind(_BOXED_PREFIX)
#     if idx < 0:
#         return None
#     i = idx + len(_BOXED_PREFIX)
#     depth = 1
#     n = len(solution_str)
#     start = i
#     while i < n and depth > 0:
#         c = solution_str[i]
#         if c == "{":
#             depth += 1
#         elif c == "}":
#             depth -= 1
#             if depth == 0:
#                 return solution_str[start:i]
#         i += 1
#     return None  # unbalanced braces


# def _simple_score(solution_str: str, ground_truth: str) -> float:
#     """Numeric compare on the last `\\boxed{...}` content's first number."""
#     inner = _last_boxed_inner(solution_str)
#     if inner is None:
#         return 0.0
#     nums = _NUM_RE.findall(inner)
#     if not nums:
#         return 0.0
#     pred = nums[0].replace(",", "")
#     gt = str(ground_truth).replace(",", "").strip()
#     try:
#         return 1.0 if abs(float(pred) - float(gt)) < 1e-6 else 0.0
#     except (ValueError, TypeError):
#         return 1.0 if pred == gt else 0.0


# def compute_score(
#     data_source: str,
#     solution_str: str,
#     ground_truth: str,
#     extra_info: dict[str, Any] | None = None,
# ) -> float:
#     global _call_count
#     _call_count += 1
#     verbose = _call_count <= _VERBOSE_CALLS

#     if not solution_str or not ground_truth:
#         if verbose:
#             _log(f"[rewards/single.py] call#{_call_count}  early-zero (empty input) -> 0.0")
#         return 0.0

#     s_raw = _math_verify_score(solution_str, ground_truth)
#     last_chunk = _last_boxed_slice(solution_str)
#     s_last = _math_verify_score(last_chunk, ground_truth) if last_chunk else None
#     s_simple = _simple_score(solution_str, ground_truth)

#     candidates = [s for s in (s_raw, s_last, s_simple) if s is not None]
#     score = max(candidates) if candidates else 0.0

#     if verbose:
#         last_inner = _last_boxed_inner(solution_str)
#         tail = solution_str[-200:].replace("\n", "\\n")
#         _log(
#             f"[rewards/single.py] call#{_call_count}  "
#             f"gt={ground_truth!r}  len(sol)={len(solution_str)}  "
#             f"last_boxed_inner={last_inner!r}  "
#             f"raw={s_raw}  last={s_last}  simple={s_simple}  "
#             f"-> {score:.3f}\n"
#             f"  ...sol[-200:]={tail!r}"
#         )

#     return score


"""verl-compatible reward for the single-question GSM8K GRPO/PPO run.

verl's `custom_reward_function` calls:
    compute_score(data_source, solution_str, ground_truth, extra_info) -> float

Scoring strategy (multi-pass; return max):
  1. `math_verify(raw)`  — handles LaTeX edge cases like `\\boxed{18 \\text{ dollars}}`.
  2. `math_verify(last_\\boxed)` — defends against multi-`\\boxed{}` output that
     Qwen produces at temperature=1.0 (math_verify picks the FIRST `\\boxed{}`,
     which is usually the wrong "let me try…" attempt).
  3. simple numeric compare against last `\\boxed{}` content — the same logic
     used by `codebase/Utilities/analyze_evaluation_results.py`. Robust if
     math_verify is unavailable or rejects.

Why not just one of these:
  - At eval (temperature=0) the model produces ONE `\\boxed{}`, so math_verify
    on the raw response works (your existing 85% number).
  - At training (temperature=1.0) the model rambles + self-corrects. Most
    responses end up with multiple `\\boxed{}` values; only the LAST is the
    final answer. Strategy 2 catches that.

DIAGNOSTIC: log first 10 calls (full strategy breakdown) to BOTH stdout
and stderr so the lines land in chtc/logs/<run>/job.out and job.err.
"""

from __future__ import annotations

import re
import sys
from typing import Any

_VERBOSE_CALLS = 10
_call_count = 0

_BOXED_PREFIX = "\\boxed{"
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log("[rewards/single.py] MODULE LOADED")


def _math_verify_score(text: str, ground_truth: str) -> float | None:
    """Guarded math-verify score via rewards/_mv_safe.py (process pool with
    timeouts, a per-worker memory cap, and a flight recorder).

    HISTORY — this function is the site of two prior bugs, do not regress:
      1. verl's wrapper (math_metric) uses signal.alarm(), which is dead on
         verl's RewardLoopWorker threads -> silent 0.0 for every LaTeX answer.
      2. The first fix called parse/verify here with parsing_timeout=None /
         timeout_seconds=None (math-verify's documented threaded workaround).
         That scored correctly but removed the ONLY guardrail: sympy on
         model-generated huge-number expressions (\\boxed{2^{2^{...}}} etc.)
         ran unbounded, freezing jobs (24h holds) or eating host RAM until
         HTCondor's 200GB cgroup kill (July 2026 post-mortem, 11 held jobs).
    _mv_safe runs the same parse/verify calls in a sacrificial subprocess
    where the stock timeouts work, so scores match prior runs while bombs
    get logged to job.out ("[mv-safe] ...") and scored 0.0.

    Returns None if math-verify is unavailable or rejected the input — the
    caller then relies on _simple_score, exactly as before.
    """
    from dynamic_reasoning.rewards import _mv_safe

    return _mv_safe.score(text, ground_truth)


def _last_boxed_slice(solution_str: str) -> str | None:
    """Return the substring starting at the LAST `\\boxed{` to end-of-string,
    or None if no `\\boxed{` is present. Used as a self-contained input to
    math_verify so it sees only the model's final answer.
    """
    idx = solution_str.rfind(_BOXED_PREFIX)
    if idx < 0:
        return None
    return solution_str[idx:]


def _last_boxed_inner(solution_str: str) -> str | None:
    """Best-effort extraction of the last `\\boxed{...}` content with
    one-level nested-brace support (handles `\\boxed{18 \\text{ dollars}}`)."""
    idx = solution_str.rfind(_BOXED_PREFIX)
    if idx < 0:
        return None
    i = idx + len(_BOXED_PREFIX)
    depth = 1
    n = len(solution_str)
    start = i
    while i < n and depth > 0:
        c = solution_str[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return solution_str[start:i]
        i += 1
    return None  # unbalanced braces


def _simple_score(solution_str: str, ground_truth: str) -> float:
    """Numeric compare on the last `\\boxed{...}` content's first number."""
    inner = _last_boxed_inner(solution_str)
    if inner is None:
        return 0.0
    nums = _NUM_RE.findall(inner)
    if not nums:
        return 0.0
    pred = nums[0].replace(",", "")
    gt = str(ground_truth).replace(",", "").strip()
    try:
        return 1.0 if abs(float(pred) - float(gt)) < 1e-6 else 0.0
    except (ValueError, TypeError):
        return 1.0 if pred == gt else 0.0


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

    s_raw = _math_verify_score(solution_str, ground_truth)
    last_chunk = _last_boxed_slice(solution_str)
    s_last = _math_verify_score(last_chunk, ground_truth) if last_chunk else None
    s_simple = _simple_score(solution_str, ground_truth)

    candidates = [s for s in (s_raw, s_last, s_simple) if s is not None]
    score = max(candidates) if candidates else 0.0

    if verbose:
        last_inner = _last_boxed_inner(solution_str)
        tail = solution_str[-200:].replace("\n", "\\n")
        _log(
            f"[rewards/single.py] call#{_call_count}  "
            f"gt={ground_truth!r}  len(sol)={len(solution_str)}  "
            f"last_boxed_inner={last_inner!r}  "
            f"raw={s_raw}  last={s_last}  simple={s_simple}  "
            f"-> {score:.3f}\n"
            f"  ...sol[-200:]={tail!r}"
        )

    return score

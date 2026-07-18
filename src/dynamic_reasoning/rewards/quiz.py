# """verl-compatible reward for the quiz-format GSM8K GRPO/PPO run.

# Reuses the answer-extraction logic from
# `codebase/Quiz Format Pipeline/evaluate_quiz_rollout.py`: the i-th question's
# answer is the i-th `\\boxed{...}` in the response.

# Reward (matches your existing quiz_reward_function_matched.py):
#     reward = #correct boxed answers among the 5         in [0, 5]

# Per-answer scoring uses the same multi-strategy approach as
# `rewards/single.py` to defend against multi-`\\boxed{}` Qwen output at
# temperature=1.0:
#   1. math_verify on the raw chunk for question i (= i-th `\\boxed{}` block).
#   2. simple numeric compare on the i-th `\\boxed{}` content.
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

# _BOXED_PREFIX = "\\boxed{"
# _NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
# _GSM8K_FINAL_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")


# def _log(msg: str) -> None:
#     print(msg, flush=True)
#     print(msg, file=sys.stderr, flush=True)


# _log("[rewards/quiz.py] MODULE LOADED")


# def _math_verify_score(text: str, ground_truth: str) -> float | None:
#     global _first_mv_error_logged, _mv_unavailable
#     if _mv_unavailable or not text:
#         return None
#     try:
#         from verl.utils.reward_score.math_verify import compute_score as verl_score
#     except Exception:
#         if not _first_mv_error_logged:
#             _log("[rewards/quiz.py] math_verify import failed — falling back:")
#             traceback.print_exc(file=sys.stderr)
#             _first_mv_error_logged = True
#         _mv_unavailable = True
#         return None
#     try:
#         return float(verl_score(text, ground_truth))
#     except NameError:
#         # math-verify pypi package not installed; verl's wrapper uses an
#         # undefined name. This will fail on every call, so stop retrying.
#         if not _first_mv_error_logged:
#             _log("[rewards/quiz.py] math_verify raised NameError — "
#                  "math-verify package missing. Run: pip install math-verify>=0.5")
#             traceback.print_exc(file=sys.stderr)
#             _first_mv_error_logged = True
#         _mv_unavailable = True
#         return None
#     except Exception:
#         if not _first_mv_error_logged:
#             _log("[rewards/quiz.py] math_verify raised:")
#             traceback.print_exc(file=sys.stderr)
#             _first_mv_error_logged = True
#         return None


# def _extract_gt_number(answer_text: str) -> str:
#     """GSM8K answers terminate with `#### N`. Fall back to last number."""
#     m = _GSM8K_FINAL_RE.search(answer_text)
#     if m:
#         return m.group(1).replace(",", "")
#     nums = _NUM_RE.findall(answer_text)
#     return nums[-1].replace(",", "") if nums else ""


# def _all_boxed_with_inner(response: str) -> list[tuple[int, int, str]]:
#     """Find every `\\boxed{...}` with one-level brace-nesting support.
#     Returns list of (start_idx, end_idx_exclusive, inner_content).
#     """
#     out: list[tuple[int, int, str]] = []
#     n = len(response)
#     i = 0
#     while True:
#         idx = response.find(_BOXED_PREFIX, i)
#         if idx < 0:
#             break
#         j = idx + len(_BOXED_PREFIX)
#         depth = 1
#         start = j
#         end_excl = -1
#         while j < n and depth > 0:
#             c = response[j]
#             if c == "{":
#                 depth += 1
#             elif c == "}":
#                 depth -= 1
#                 if depth == 0:
#                     end_excl = j + 1
#                     break
#             j += 1
#         if end_excl > 0:
#             out.append((idx, end_excl, response[start:end_excl - 1]))
#             i = end_excl
#         else:
#             i = idx + len(_BOXED_PREFIX)  # skip malformed
#     return out


# def _score_boxed_chunk(
#     box: tuple[int, int, str] | None,
#     response: str,
#     gt_raw: str,
#     gt_num: str,
# ) -> tuple[float, str | None]:
#     """Score one resolved \\boxed{...} occurrence (or None) against a ground truth.

#     gt_raw : original GT string from the dataset (LaTeX or numeric) — passed to
#              math_verify so it can handle fractions, symbols, etc. correctly.
#     gt_num : numeric string extracted by _extract_gt_number — used only as a
#              fast numeric fallback when math_verify is unavailable/fails.
#     """
#     if box is None or not gt_raw:
#         return 0.0, None

#     start, end_excl, inner = box
#     boxed_chunk = response[start:end_excl]  # full "\boxed{...}" string

#     # Pass the RAW ground truth so math_verify can compare LaTeX correctly.
#     s_mv = _math_verify_score(boxed_chunk, gt_raw)

#     nums = _NUM_RE.findall(inner)
#     pred = nums[0].replace(",", "") if nums else None

#     # Simple numeric fallback: only meaningful when both sides are numeric.
#     s_simple = 0.0
#     if pred is not None and gt_num:
#         try:
#             s_simple = 1.0 if abs(float(pred) - float(gt_num)) < 1e-6 else 0.0
#         except (ValueError, TypeError):
#             s_simple = 1.0 if pred == gt_num else 0.0

#     candidates = [s for s in (s_mv, s_simple) if s is not None]
#     return (max(candidates) if candidates else 0.0), pred


# def _per_answer_score(
#     response: str,
#     boxed_blocks: list[tuple[int, int, str]],
#     q_idx_one_based: int,
#     gt_raw: str,
#     gt_num: str,
# ) -> tuple[float, str | None]:
#     """Fallback: q_idx-th \\boxed{} in the WHOLE response, purely positional.
#     Used only when 'Question N'/'QN' anchors aren't found for every question —
#     see _question_anchor_offsets. Fragile to mid-quiz retries (an extra
#     \\boxed{} anywhere before question N shifts every later question by one),
#     but preserves the original behavior for unlabeled/malformed responses.
#     """
#     if q_idx_one_based < 1 or q_idx_one_based > len(boxed_blocks):
#         return 0.0, None
#     return _score_boxed_chunk(boxed_blocks[q_idx_one_based - 1], response, gt_raw, gt_num)


# _ANCHOR_RE_TEMPLATE = r'(?:Question\s*{n}\b|Q\.?\s*{n}\b)'


# def _question_anchor_offsets(response: str, num_questions: int) -> list[int] | None:
#     """Find start offsets of 'Question N' / 'QN' markers for N=1..num_questions,
#     each required to appear strictly after the previous one. Returns None if any
#     anchor is missing — caller should fall back to positional boxed-index matching.
#     """
#     offsets = []
#     search_from = 0
#     for n in range(1, num_questions + 1):
#         pat = re.compile(_ANCHOR_RE_TEMPLATE.format(n=n), re.IGNORECASE)
#         m = pat.search(response, search_from)
#         if m is None:
#             return None
#         offsets.append(m.start())
#         search_from = m.end()
#     return offsets


# def _per_answer_score_anchored(
#     response: str,
#     boxed_blocks: list[tuple[int, int, str]],
#     anchors: list[int],
#     q_idx_one_based: int,
#     gt_raw: str,
#     gt_num: str,
# ) -> tuple[float, str | None]:
#     """Anchor-based: LAST \\boxed{} within this question's own text segment.
#     Defends against mid-question retries the same way single.py defends
#     against them globally — but scoped per question, so a retry on an
#     earlier question can't shift later questions' answers.
#     """
#     seg_start = anchors[q_idx_one_based - 1]
#     seg_end = anchors[q_idx_one_based] if q_idx_one_based < len(anchors) else len(response)
#     seg_boxes = [b for b in boxed_blocks if seg_start <= b[0] < seg_end]
#     return _score_boxed_chunk(seg_boxes[-1] if seg_boxes else None, response, gt_raw, gt_num)


# def compute_score(
#     data_source: str,
#     solution_str: str,
#     ground_truth: str,
#     extra_info: dict[str, Any] | None = None,
# ) -> float:
#     global _call_count
#     _call_count += 1
#     _ = ground_truth
#     verbose = _call_count <= _VERBOSE_CALLS

#     if not isinstance(extra_info, dict):
#         if verbose:
#             _log(f"[rewards/quiz.py] call#{_call_count}  early-zero (extra_info not dict)")
#         return 0.0
#     gts = extra_info.get("ground_truths")
#     if gts is None or len(gts) == 0:
#         if verbose:
#             _log(f"[rewards/quiz.py] call#{_call_count}  early-zero (no ground_truths)")
#         return 0.0

#     boxed_blocks = _all_boxed_with_inner(solution_str or "")
#     # If every question's "Question N"/"QN" marker is present and in order, use
#     # anchor-scoped scoring (robust to mid-quiz retries). Otherwise fall back
#     # to the original whole-response positional matching, unchanged.
#     anchors = _question_anchor_offsets(solution_str or "", len(gts))

#     correct = 0
#     per_q: list[tuple[str | None, str, float]] = []
#     for q_idx, gt_text in enumerate(gts, start=1):
#         gt_raw = str(gt_text)
#         gt_num = _extract_gt_number(gt_raw)
#         if anchors is not None:
#             s, pred = _per_answer_score_anchored(
#                 solution_str or "", boxed_blocks, anchors, q_idx, gt_raw, gt_num)
#         else:
#             s, pred = _per_answer_score(solution_str or "", boxed_blocks, q_idx, gt_raw, gt_num)
#         if s > 0.5:
#             correct += 1
#         if verbose:
#             per_q.append((pred, gt_num, s))

#     score = float(correct)
#     if verbose:
#         tail = (solution_str or "")[-200:].replace("\n", "\\n")
#         _log(
#             f"[rewards/quiz.py] call#{_call_count}  "
#             f"anchored={anchors is not None}  n_boxed_found={len(boxed_blocks)}  per-Q={per_q}  -> {score}\n"
#             f"  ...sol[-200:]={tail!r}"
#         )
#     return score



"""verl-compatible reward for the quiz-format GSM8K GRPO/PPO run.

Reuses the answer-extraction logic from
`codebase/Quiz Format Pipeline/evaluate_quiz_rollout.py`: the i-th question's
answer is the i-th `\\boxed{...}` in the response.

Reward (matches your existing quiz_reward_function_matched.py):
    reward = #correct boxed answers among the 5         in [0, 5]

Per-answer scoring uses the same multi-strategy approach as
`rewards/single.py` to defend against multi-`\\boxed{}` Qwen output at
temperature=1.0:
  1. math_verify on the raw chunk for question i (= i-th `\\boxed{}` block).
  2. simple numeric compare on the i-th `\\boxed{}` content.
"""

from __future__ import annotations

import re
import sys
from typing import Any

_VERBOSE_CALLS = 10
_call_count = 0

_BOXED_PREFIX = "\\boxed{"
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_GSM8K_FINAL_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


_log("[rewards/quiz.py] MODULE LOADED")


def _math_verify_score(text: str, ground_truth: str) -> float | None:
    """Guarded math-verify score via rewards/_mv_safe.py (process pool with
    timeouts, a per-worker memory cap, and a flight recorder).

    Replaces verl.utils.reward_score.math_verify.compute_score, which in
    v0.7.0 is thread-unsafe on verl's RewardLoopWorker threads, and — once
    the container patch in chtc/train_*.sh disabled its timeout — ran sympy
    UNBOUNDED on model-generated huge-number expressions. That is what OOM'd
    / froze the July 2026 math12k quiz jobs. _mv_safe restores the stock
    timeouts in a sacrificial subprocess; bombs are logged to job.out
    ("[mv-safe] ...") and scored 0.0. See rewards/_mv_safe.py.

    Returns None if math-verify is unavailable or rejected the input — the
    caller then relies on the numeric fallback, exactly as before.
    """
    from dynamic_reasoning.rewards import _mv_safe

    return _mv_safe.score(text, ground_truth)


def _extract_gt_number(answer_text: str) -> str:
    """GSM8K answers terminate with `#### N`. Fall back to last number."""
    m = _GSM8K_FINAL_RE.search(answer_text)
    if m:
        return m.group(1).replace(",", "")
    nums = _NUM_RE.findall(answer_text)
    return nums[-1].replace(",", "") if nums else ""


def _all_boxed_with_inner(response: str) -> list[tuple[int, int, str]]:
    """Find every `\\boxed{...}` with one-level brace-nesting support.
    Returns list of (start_idx, end_idx_exclusive, inner_content).
    """
    out: list[tuple[int, int, str]] = []
    n = len(response)
    i = 0
    while True:
        idx = response.find(_BOXED_PREFIX, i)
        if idx < 0:
            break
        j = idx + len(_BOXED_PREFIX)
        depth = 1
        start = j
        end_excl = -1
        while j < n and depth > 0:
            c = response[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end_excl = j + 1
                    break
            j += 1
        if end_excl > 0:
            out.append((idx, end_excl, response[start:end_excl - 1]))
            i = end_excl
        else:
            i = idx + len(_BOXED_PREFIX)  # skip malformed
    return out


def _score_boxed_chunk(
    box: tuple[int, int, str] | None,
    response: str,
    gt_raw: str,
    gt_num: str,
) -> tuple[float, str | None]:
    """Score one resolved \\boxed{...} occurrence (or None) against a ground truth.

    gt_raw : original GT string from the dataset (LaTeX or numeric) — passed to
             math_verify so it can handle fractions, symbols, etc. correctly.
    gt_num : numeric string extracted by _extract_gt_number — used only as a
             fast numeric fallback when math_verify is unavailable/fails.
    """
    if box is None or not gt_raw:
        return 0.0, None

    start, end_excl, inner = box
    boxed_chunk = response[start:end_excl]  # full "\boxed{...}" string

    # Pass the RAW ground truth so math_verify can compare LaTeX correctly.
    s_mv = _math_verify_score(boxed_chunk, gt_raw)

    nums = _NUM_RE.findall(inner)
    pred = nums[0].replace(",", "") if nums else None

    # Simple numeric fallback: only meaningful when both sides are numeric.
    s_simple = 0.0
    if pred is not None and gt_num:
        try:
            s_simple = 1.0 if abs(float(pred) - float(gt_num)) < 1e-6 else 0.0
        except (ValueError, TypeError):
            s_simple = 1.0 if pred == gt_num else 0.0

    candidates = [s for s in (s_mv, s_simple) if s is not None]
    return (max(candidates) if candidates else 0.0), pred


def _per_answer_score(
    response: str,
    boxed_blocks: list[tuple[int, int, str]],
    q_idx_one_based: int,
    gt_raw: str,
    gt_num: str,
) -> tuple[float, str | None]:
    """Fallback: q_idx-th \\boxed{} in the WHOLE response, purely positional.
    Used only when 'Question N'/'QN' anchors aren't found for every question —
    see _question_anchor_offsets. Fragile to mid-quiz retries (an extra
    \\boxed{} anywhere before question N shifts every later question by one),
    but preserves the original behavior for unlabeled/malformed responses.
    """
    if q_idx_one_based < 1 or q_idx_one_based > len(boxed_blocks):
        return 0.0, None
    return _score_boxed_chunk(boxed_blocks[q_idx_one_based - 1], response, gt_raw, gt_num)


_ANCHOR_RE_TEMPLATE = r'(?:Question\s*{n}\b|Q\.?\s*{n}\b)'


def _question_anchor_offsets(response: str, num_questions: int) -> list[int] | None:
    """Find start offsets of 'Question N' / 'QN' markers for N=1..num_questions,
    each required to appear strictly after the previous one. Returns None if any
    anchor is missing — caller should fall back to positional boxed-index matching.
    """
    offsets = []
    search_from = 0
    for n in range(1, num_questions + 1):
        pat = re.compile(_ANCHOR_RE_TEMPLATE.format(n=n), re.IGNORECASE)
        m = pat.search(response, search_from)
        if m is None:
            return None
        offsets.append(m.start())
        search_from = m.end()
    return offsets


def _per_answer_score_anchored(
    response: str,
    boxed_blocks: list[tuple[int, int, str]],
    anchors: list[int],
    q_idx_one_based: int,
    gt_raw: str,
    gt_num: str,
) -> tuple[float, str | None]:
    """Anchor-based: LAST \\boxed{} within this question's own text segment.
    Defends against mid-question retries the same way single.py defends
    against them globally — but scoped per question, so a retry on an
    earlier question can't shift later questions' answers.
    """
    seg_start = anchors[q_idx_one_based - 1]
    seg_end = anchors[q_idx_one_based] if q_idx_one_based < len(anchors) else len(response)
    seg_boxes = [b for b in boxed_blocks if seg_start <= b[0] < seg_end]
    return _score_boxed_chunk(seg_boxes[-1] if seg_boxes else None, response, gt_raw, gt_num)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    global _call_count
    _call_count += 1
    _ = ground_truth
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

    boxed_blocks = _all_boxed_with_inner(solution_str or "")
    # If every question's "Question N"/"QN" marker is present and in order, use
    # anchor-scoped scoring (robust to mid-quiz retries). Otherwise fall back
    # to the original whole-response positional matching, unchanged.
    anchors = _question_anchor_offsets(solution_str or "", len(gts))

    correct = 0
    per_q: list[tuple[str | None, str, float]] = []
    for q_idx, gt_text in enumerate(gts, start=1):
        gt_raw = str(gt_text)
        gt_num = _extract_gt_number(gt_raw)
        if anchors is not None:
            s, pred = _per_answer_score_anchored(
                solution_str or "", boxed_blocks, anchors, q_idx, gt_raw, gt_num)
        else:
            s, pred = _per_answer_score(solution_str or "", boxed_blocks, q_idx, gt_raw, gt_num)
        if s > 0.5:
            correct += 1
        if verbose:
            per_q.append((pred, gt_num, s))

    score = float(correct)
    if verbose:
        tail = (solution_str or "")[-200:].replace("\n", "\\n")
        _log(
            f"[rewards/quiz.py] call#{_call_count}  "
            f"anchored={anchors is not None}  n_boxed_found={len(boxed_blocks)}  per-Q={per_q}  -> {score}\n"
            f"  ...sol[-200:]={tail!r}"
        )
    return score

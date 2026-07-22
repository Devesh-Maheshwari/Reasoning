"""Shared scoring core for single- and quiz-format rewards.

One scoring model for both formats (the unified prompt labels every question
"Question i:", single included, so single is just the N=1 case):

    score_questions(response, ground_truths) -> [QuestionScore, ...]

Per question:
  1. ANCHORED (primary): find "Question i" / "Qi" markers greedily in order —
     PARTIAL matches allowed (rollout evidence: the dominant failure mode is
     "answered Q1..Qk properly, then drifted into code / got truncated"; the
     old all-or-nothing anchoring threw those k good answers away). Each
     anchored question's segment (its anchor -> next found anchor or EOS) is
     scored with the multi-strategy ladder below.
     MISSING MIDDLE: when a label between two FOUND anchors was dropped, the
     earlier anchor's span covers >1 question; scoring it whole would grade
     that question against the span's LAST box — i.e. the skipped question's
     answer. Instead, if the span has exactly as many boxes as questions it
     covers, boxes are assigned positionally within the span; otherwise the
     anchored question is scored only up to its FIRST box (it can never be
     graded against a later question's likely answer) and the label-less
     questions stay unanswered. The TRAILING span (last found anchor -> EOS)
     keeps whole-span scoring: rollout evidence says multi-question tails are
     truncation, and extra boxes there are the anchored question's own
     retries, which last-box scoring handles correctly.
  2. POSITIONAL RESCUE: only when NO anchor was found at all AND the response
     contains exactly num_questions boxes — the i-th box is question i's
     answer. Rollout evidence (11,416 responses, 1,180 unanchored): this
     aligns almost never (<=1 case/run); kept because it cannot misfire when
     the count matches exactly, and it is logged so it can be deleted with
     evidence.
  3. WHOLE-RESPONSE (N=1 only): a single-format response with no label is
     scored on the full text — byte-for-byte the pre-unification single.py
     behavior.
  4. Anything else scores 0 ("unanswered") — evidence says there is no signal
     to recover (truncation, code drift, or degenerate repetition).

Segment scoring ladder (ordered; first rung to credit wins):
  a. math_verify(last \\boxed slice) — the model's final committed answer
  b. numeric compare — ONLY when BOTH sides are plain numbers: the ground
     truth is a plain number AND the WHOLE last \\boxed inner parses as one.
     Both guards are load-bearing. GT side: against a LaTeX GT like
     \\frac{14}{2} the extractor returns its last literal ("2"), so crediting
     \\boxed{2} for a GT worth 7 (confirmed on math12k). Box side: a
     first-integer-in-box parse read \\boxed{\\frac{14}{3}} as "14" and
     false-matched a plain GT of 14 — so the box must be a bare number, not
     merely contain one.
  c. math_verify(raw segment) — ONLY when the segment contains no box at
     all: an unboxed-but-correct answer is credited; a committed (boxed)
     wrong answer is never rescued by stray text elsewhere in the segment.
math_verify runs through rewards/_mv_safe.py (process pool, timeouts, memory
cap — see the July 2026 post-mortem in that file). No verl dependency.

INSTRUMENTATION: every non-primary strategy event is counted, the first
_MAX_EXAMPLES occurrences are logged with the response tail, and a summary
line is emitted every _SUMMARY_EVERY calls — so fallback usage is measurable
from job.out in both training and eval, and unused fallbacks can be pruned
with rollout proof.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass

BOXED_PREFIX = "\\boxed{"
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
GSM8K_FINAL_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
# Leading \b is load-bearing: without it, the case-insensitive Q-alternative
# matched the "q 1" inside LaTeX operators (\neq 1, \leq 1, \geq 1), planting a
# false "Question 1" anchor mid-solution. \b requires a word boundary before Q,
# and in "\neq" the q is preceded by a letter (no boundary) so it no longer
# matches, while real anchors ("Question 1", "Q1", "Q. 1", "Q 1") are preserved.
_ANCHOR_RE_TEMPLATE = r"(?:\bQuestion\s*{n}\b|\bQ\.?\s*{n}\b)"

_MAX_EXAMPLES = 20     # per event class, per process
_SUMMARY_EVERY = 500   # calls between counter summaries

_events: Counter = Counter()
_example_counts: Counter = Counter()
_call_count = 0


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


def _record(event: str, tag: str, detail: str, response: str) -> None:
    """Count a fallback/strategy event; log the first _MAX_EXAMPLES with context."""
    _events[event] += 1
    if _example_counts[event] < _MAX_EXAMPLES:
        _example_counts[event] += 1
        tail = response[-300:].replace("\n", "\\n")
        _log(f"[rewards/core:{tag}] {event}  {detail}\n  ...resp[-300:]={tail!r}")


def _maybe_summary(tag: str) -> None:
    global _call_count
    _call_count += 1
    if _call_count % _SUMMARY_EVERY == 0 and _events:
        stats = "  ".join(f"{k}={v}" for k, v in sorted(_events.items()))
        _log(f"[rewards/core:{tag}] strategy summary after {_call_count} calls: {stats}")


# ---------- boxed extraction ----------

def all_boxed(text: str) -> list[tuple[int, int, str]]:
    """Every well-formed `\\boxed{...}` with brace-nesting support.
    Returns list of (start_idx, end_idx_exclusive, inner_content)."""
    out: list[tuple[int, int, str]] = []
    n = len(text)
    i = 0
    while True:
        idx = text.find(BOXED_PREFIX, i)
        if idx < 0:
            break
        j = idx + len(BOXED_PREFIX)
        depth, start, end_excl = 1, j, -1
        while j < n and depth > 0:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end_excl = j + 1
                    break
            j += 1
        if end_excl > 0:
            out.append((idx, end_excl, text[start:end_excl - 1]))
            i = end_excl
        else:
            i = idx + len(BOXED_PREFIX)  # skip malformed
    return out


def last_boxed_slice(text: str) -> str | None:
    """Substring from the LAST `\\boxed{` to end-of-string (self-contained
    input for math_verify), or None if no box is present."""
    idx = text.rfind(BOXED_PREFIX)
    return text[idx:] if idx >= 0 else None


def last_boxed_inner(text: str) -> str | None:
    """Content of the last `\\boxed{...}` with nested-brace support."""
    idx = text.rfind(BOXED_PREFIX)
    if idx < 0:
        return None
    i = idx + len(BOXED_PREFIX)
    depth, n, start = 1, len(text), idx + len(BOXED_PREFIX)
    while i < n and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None  # unbalanced braces


def extract_gt_number(answer_text: str) -> str:
    """GSM8K answers terminate with `#### N`. Fall back to last number."""
    m = GSM8K_FINAL_RE.search(answer_text)
    if m:
        return m.group(1).replace(",", "")
    nums = NUM_RE.findall(answer_text)
    return nums[-1].replace(",", "") if nums else ""


def _gt_is_plain_number(gt_raw: str) -> bool:
    """True when the GT is a plain number (or GSM8K's `#### N` form) — the
    only case where a bare numeric compare is sound. A LaTeX GT like
    `\\frac{14}{2}` must never take the numeric rung: extract_gt_number
    would return its last literal ("2"), crediting \\boxed{2} for a GT of 7."""
    if GSM8K_FINAL_RE.search(gt_raw):
        return True
    return NUM_RE.fullmatch(gt_raw.strip()) is not None


# Unit markers that carry no numeric value in MATH-style answers: the dataset
# stores a bare GT ("10" for a "by what percent" answer, "45" for degrees, $100
# for currency) while the model writes the unit ("10\\%", "45^\\circ", "\\$100").
# Stripping them before the whole-box numeric test mirrors the normalization the
# MATH / Minerva / Qwen-Math eval harnesses apply, so a units-only mismatch is
# not scored wrong — WITHOUT the old "first integer anywhere in the box" grab
# that mis-credited \\boxed{\\frac{14}{3}} against a plain GT of 14.
_LEAD_UNIT_RE = re.compile(r"^\\?\$")
_TRAIL_UNIT_RE = re.compile(r"(?:\\%|%|\^?\{?\\circ\}?|\\degrees?|\\,|\\!|\\?\$|\s)+$")


def box_as_plain_number(inner: str | None) -> str | None:
    """The box's numeric value iff the WHOLE box is a plain number once
    currency/percent/degree unit markers and separators are stripped; None for
    fractions, tuples, matrices, equations, or any expression that is not a
    bare number."""
    if not inner:
        return None
    s = _LEAD_UNIT_RE.sub("", inner.strip()).strip()
    s = _TRAIL_UNIT_RE.sub("", s).strip()
    return s.replace(",", "") if NUM_RE.fullmatch(s) else None


# ---------- segment scoring ----------

def _mv(text: str | None, ground_truth: str) -> float | None:
    """Guarded math-verify (process pool, timeouts, memory cap).
    None => unavailable/rejected; caller falls back to numeric compare."""
    if not text:
        return None
    from dynamic_reasoning.rewards import _mv_safe
    return _mv_safe.score(text, ground_truth)


def _numeric_match(pred: str | None, gt_num: str) -> float:
    if pred is None or not gt_num:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(gt_num)) < 1e-6 else 0.0
    except (ValueError, TypeError):
        return 1.0 if pred == gt_num else 0.0


def score_segment(segment: str, gt_raw: str, *,
                  tag: str = "reward",
                  allow_raw_rescue: bool = True) -> tuple[float, str | None, str]:
    """Multi-strategy score of one question's text segment.

    Returns (score, predicted_str, deciding_strategy) where deciding_strategy
    is which ladder rung produced the winning score:
      "mv_last_boxed" | "simple_numeric" | "mv_raw_rescue" | "none"
    (mv_raw_rescue = credited WITHOUT a boxed answer, box-less segments only —
    instrumented so its false-credit rate is measurable.)

    allow_raw_rescue: when False, the box-less raw-text rescue rung is skipped,
    so an answer is credited ONLY if it is boxed. Training rewards pass False
    (a correct answer must ALSO use the required \\boxed{} format); eval keeps
    the default True so correctness alone is scored (fair to the base model,
    which was never trained on the format).
    """
    if not segment or not gt_raw:
        return 0.0, None, "none"

    inner = last_boxed_inner(segment)
    # Reported prediction is the RAW box content (e.g. "\frac{14}{3}"), not the
    # first integer inside it. The old `nums[0]` mangled every non-integer
    # answer in the CSV/debug output: "\frac{14}{3}" -> "14",
    # "(3, \frac{\pi}{2})" -> "3", "\begin{pmatrix}-2\\-14\end{pmatrix}" -> "-2".
    # The numeric value the simple_numeric rung needs stays separate as
    # `pred_num`, so this reporting fix leaves scoring byte-for-byte unchanged.
    pred = inner.strip() if inner else None
    # Numeric fallback uses the box value ONLY when the WHOLE box is a plain
    # number (units normalized). The old `nums[0]` took the first integer
    # *anywhere* in the box, so \boxed{\frac{14}{3}} yielded "14" and
    # false-matched a plain GT of 14; box_as_plain_number returns None there.
    pred_num = box_as_plain_number(inner)

    if (_mv(last_boxed_slice(segment), gt_raw) or 0.0) > 0.5:
        return 1.0, pred, "mv_last_boxed"

    # Numeric compare only when BOTH sides are plain numbers (see docstring b):
    # a plain-number GT AND a box that is a bare number, not one that merely
    # contains a digit (\frac, tuples, matrices are excluded by pred_num=None).
    if pred_num is not None and _gt_is_plain_number(gt_raw) \
            and _numeric_match(pred_num, extract_gt_number(gt_raw)) > 0.5:
        return 1.0, pred, "simple_numeric"

    # Raw-text rescue only when the model committed NO boxed answer: an
    # unboxed-but-correct answer is credited; a wrong boxed answer is final.
    # Disabled in strict (training) mode: there, credit requires a boxed answer.
    if allow_raw_rescue and inner is None and (_mv(segment, gt_raw) or 0.0) > 0.5:
        _record("mv_raw_rescue", tag, "credited without a boxed answer", segment)
        return 1.0, pred, "mv_raw_rescue"
    return 0.0, pred, "none"


# ---------- anchoring ----------

def find_anchors_partial(response: str, num_questions: int) -> list[int | None]:
    """Greedy in-order anchor search; PARTIAL matches allowed.

    Returns one entry per question: the anchor's start offset, or None if
    'Question i'/'Qi' was not found after the previous found anchor.
    """
    offsets: list[int | None] = []
    search_from = 0
    for n in range(1, num_questions + 1):
        m = re.compile(_ANCHOR_RE_TEMPLATE.format(n=n), re.IGNORECASE).search(
            response, search_from)
        if m is None:
            offsets.append(None)
        else:
            offsets.append(m.start())
            search_from = m.end()
    return offsets


# ---------- unified entry point ----------

@dataclass
class QuestionScore:
    score: float          # 0.0 or 1.0
    pred: str | None      # extracted prediction (for eval CSVs / debugging)
    strategy: str         # "anchored:<rung>" | "whole_response:<rung>"
                          # | "positional:<rung>" | "unanswered"


def score_questions(
    response: str,
    ground_truths: list[str],
    *,
    tag: str = "reward",
    allow_raw_rescue: bool = True,
) -> list[QuestionScore]:
    """Score a response against N ground truths. Single format is N=1.

    allow_raw_rescue is forwarded to every segment score: training rewards pass
    False (credit requires a boxed answer), eval keeps the default True.
    """
    response = response or ""
    nq = len(ground_truths)
    anchors = find_anchors_partial(response, nq)
    n_found = sum(a is not None for a in anchors)
    results: list[QuestionScore] = []

    if n_found == 0:
        boxes = all_boxed(response)
        if nq == 1:
            # Pre-unification single.py behavior: score the whole response.
            s, pred, rung = score_segment(response, str(ground_truths[0]),
                                          tag=tag, allow_raw_rescue=allow_raw_rescue)
            _events["whole_response"] += 1
            results.append(QuestionScore(s, pred, f"whole_response:{rung}"))
        elif len(boxes) == nq:
            # Positional rescue: unlabeled but exactly N boxes -> i-th box is
            # question i. Rollout-verified to be rare; logged for pruning.
            _record("positional_rescue", tag, f"nq={nq} boxes={len(boxes)}", response)
            for i, gt in enumerate(ground_truths):
                chunk = response[boxes[i][0]:boxes[i][1]]
                s, pred, rung = score_segment(chunk, str(gt), tag=tag,
                                              allow_raw_rescue=allow_raw_rescue)
                results.append(QuestionScore(s, pred, f"positional:{rung}"))
        else:
            _record("no_anchor_zero", tag, f"nq={nq} boxes={len(boxes)}", response)
            results.extend(QuestionScore(0.0, None, "unanswered") for _ in ground_truths)
    else:
        if n_found < nq:
            _record("partial_anchor", tag, f"found={n_found}/{nq}", response)
        else:
            _events["fully_anchored"] += 1
        found = [(i, off) for i, off in enumerate(anchors) if off is not None]
        scored: dict[int, QuestionScore] = {}
        for k, (qi, off) in enumerate(found):
            is_last = k + 1 >= len(found)
            end = len(response) if is_last else found[k + 1][1]
            next_qi = nq if is_last else found[k + 1][0]
            span = response[off:end]
            covered = range(qi, next_qi)

            if is_last or len(covered) == 1:
                # Normal segment — or the TRAILING span. A multi-question tail
                # is truncation per rollout evidence, and extra boxes there are
                # qi's own retries: whole-span (last-box) scoring is correct.
                # Questions after qi stay unanswered.
                if is_last and len(covered) > 1:
                    _record("span_tail_multi", tag,
                            f"anchor=q{qi + 1} covered={len(covered)}", response)
                s, pred, rung = score_segment(span, str(ground_truths[qi]), tag=tag,
                                              allow_raw_rescue=allow_raw_rescue)
                scored[qi] = QuestionScore(s, pred, f"anchored:{rung}")
                continue

            # MISSING MIDDLE: labels between this anchor and the next were
            # dropped, so this span covers >1 question. Scoring it whole would
            # grade qi against the span's LAST box — the skipped question's
            # answer. Assign boxes positionally when the count matches exactly;
            # otherwise alignment is unknowable, so score qi only up to its
            # FIRST box (never against a later question's likely answer) and
            # leave the label-less questions unanswered (same as pre-fix).
            boxes = all_boxed(span)
            if len(boxes) == len(covered):
                _record("span_positional", tag,
                        f"anchor=q{qi + 1} covered={len(covered)} "
                        f"boxes={len(boxes)}", response)
                prev_end = 0
                for j, cq in enumerate(covered):
                    chunk = span[prev_end:boxes[j][1]]
                    prev_end = boxes[j][1]
                    s, pred, rung = score_segment(chunk, str(ground_truths[cq]),
                                                  tag=tag,
                                                  allow_raw_rescue=allow_raw_rescue)
                    prefix = "anchored" if cq == qi else "positional"
                    scored[cq] = QuestionScore(s, pred, f"{prefix}:{rung}")
            else:
                _record("span_ambiguous", tag,
                        f"anchor=q{qi + 1} covered={len(covered)} "
                        f"boxes={len(boxes)}", response)
                head = span[:boxes[0][1]] if boxes else span
                s, pred, rung = score_segment(head, str(ground_truths[qi]), tag=tag,
                                              allow_raw_rescue=allow_raw_rescue)
                scored[qi] = QuestionScore(s, pred, f"anchored:{rung}")
        results = [scored.get(qi, QuestionScore(0.0, None, "unanswered"))
                   for qi in range(nq)]

    _maybe_summary(tag)
    return results


def strategy_counters() -> dict[str, int]:
    """Snapshot of the per-process strategy/fallback counters (for eval summaries)."""
    return dict(_events)

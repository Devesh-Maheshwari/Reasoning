#!/usr/bin/env python3
"""Standalone smoke test for the reward functions.

Why this exists: when verl trains and `critic/score/mean` is exactly 0
for every step, you can't tell whether (a) verl never called the reward
fn, or (b) it called it and our fn returned 0. This script exercises
both reward fns on realistic inputs in pure Python — no verl trainer,
no Hydra. If THIS passes but verl shows reward=0 in wandb, the bug is
on the verl-integration side (path resolution, signature mismatch,
silent fallback). If THIS fails, the bug is in our reward code itself.

Exit code 0 = pass, 1 = fail. Run inside the verl container during
`train_*.sh` so the test exercises the same imports verl will see.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _print(msg: str) -> None:
    print(msg, flush=True)


def test_single() -> None:
    """Single-question reward should return ~1 for correct, ~0 for wrong."""
    from dynamic_reasoning.rewards.single import compute_score

    # Realistic Qwen2.5-Math-Instruct-style response.
    sol_correct = (
        "To solve this, I need to find Janet's daily revenue.\n"
        "She lays 16 eggs, eats 3, bakes with 4, sells 9 at $2 each.\n"
        "9 * 2 = 18.\n"
        "So the answer is \\boxed{18}."
    )
    sol_wrong = sol_correct.replace("\\boxed{18}", "\\boxed{99}")

    s_ok = compute_score("openai/gsm8k", sol_correct, "18",
                        {"index": 0, "split": "test"})
    s_bad = compute_score("openai/gsm8k", sol_wrong, "18",
                         {"index": 0, "split": "test"})

    _print(f"  single  correct->{s_ok:.3f}  wrong->{s_bad:.3f}")
    assert s_ok > 0.5, f"single reward returned {s_ok} for a CORRECT answer"
    assert s_bad < 0.5, f"single reward returned {s_bad} for a WRONG answer"

    # Critical regression: at temperature=1.0 Qwen produces MULTIPLE \boxed{}
    # values; the LAST is the final answer, but math_verify scores against the
    # FIRST. Make sure our reward catches the last one.
    sol_multi = (
        "Let me try \\boxed{20} first.\n"
        "Wait, let me reconsider. 16 - 3 - 4 = 9, then 9 * 2 = 18.\n"
        "So actually, the final answer is \\boxed{18}."
    )
    s_multi = compute_score("openai/gsm8k", sol_multi, "18", {"index": 0})
    _print(f"  single  multi-boxed (last is correct) -> {s_multi:.3f}")
    assert s_multi > 0.5, (
        f"multi-boxed regression: returned {s_multi} for response whose LAST "
        "boxed is the correct answer"
    )

    # And the inverse: last is wrong → must score 0 (don't reward intermediate).
    sol_multi_bad = (
        "Initial guess: \\boxed{18}. Hmm, actually let me redo: \\boxed{77}."
    )
    s_multi_bad = compute_score("openai/gsm8k", sol_multi_bad, "18", {"index": 0})
    _print(f"  single  multi-boxed (last is wrong) -> {s_multi_bad:.3f}")
    assert s_multi_bad < 0.5, (
        f"multi-boxed regression: returned {s_multi_bad} but last boxed is wrong"
    )

    # LaTeX GT tests — math12k has ~35% non-numeric ground truths.
    # These require math_verify; if it's unavailable they are skipped with a
    # warning rather than failing (numeric fallback is legitimately lossy).
    mv_available = diagnose_math_verify.__wrapped__ if hasattr(
        diagnose_math_verify, "__wrapped__") else None
    try:
        from verl.utils.reward_score.math_verify import compute_score as _mv_probe
        _mv_probe(r"\boxed{1}", "1")
        mv_ok = True
    except Exception:
        mv_ok = False

    if mv_ok:
        # Fraction: model answers \frac{14}{3}, GT is \frac{14}{3} — must be correct.
        sol_frac_ok = "So the value is $\\boxed{\\frac{14}{3}}$."
        s_frac_ok = compute_score("hiyouga/math12k", sol_frac_ok, r"\frac{14}{3}", {})
        _print(f"  single  LaTeX fraction correct -> {s_frac_ok:.3f}")
        assert s_frac_ok > 0.5, (
            f"LaTeX GT regression: \\frac{{14}}{{3}} correct answer scored {s_frac_ok}"
        )

        # Fraction: model answers wrong value — must be 0.
        sol_frac_bad = "So the value is $\\boxed{\\frac{5}{3}}$."
        s_frac_bad = compute_score("hiyouga/math12k", sol_frac_bad, r"\frac{14}{3}", {})
        _print(f"  single  LaTeX fraction wrong   -> {s_frac_bad:.3f}")
        assert s_frac_bad < 0.5, (
            f"LaTeX GT regression: wrong fraction scored {s_frac_bad}"
        )
    else:
        _print("  single  LaTeX GT tests SKIPPED (math_verify unavailable — "
               "run: pip install math-verify>=0.5)")


def test_quiz() -> None:
    """Quiz reward should return number of correct boxed answers in [0,5]."""
    from dynamic_reasoning.rewards.quiz import compute_score

    # 5-question quiz response with 4 correct + 1 wrong.
    sol = (
        "Question 1: Natalia sold 48+24=\\boxed{72} clips.\n"
        "Question 2: 12 * 50/60 = \\boxed{10}.\n"
        "Question 3: 100/2 - 15 - 30 = \\boxed{5}.\n"
        "Question 4: 12+24=36; (120-36)/2 = \\boxed{99}.\n"   # WRONG (correct is 42)
        "Question 5: 3*2*2*52 = \\boxed{624}.\n"
    )
    # Ground truths in GSM8K-style "#### N" format (the parquet payload).
    extra_info = {
        "ground_truths": [
            "72", "10", "5", "42", "624",
        ],
        "num_questions": 5,
    }
    s = compute_score("openai/gsm8k_quiz_matched", sol, "", extra_info)

    _print(f"  quiz    4-correct-1-wrong -> {s:.3f}")
    assert 3.5 <= s <= 4.5, f"quiz reward returned {s}, expected ~4.0"

    # Edge case: no boxed answers at all → 0.0
    s0 = compute_score("openai/gsm8k_quiz_matched",
                       "I cannot solve any of these.", "", extra_info)
    _print(f"  quiz    no-boxed-answers -> {s0:.3f}")
    assert s0 == 0.0, f"quiz reward returned {s0} for empty answers, expected 0"

    # Edge case: missing extra_info → 0.0
    s1 = compute_score("openai/gsm8k_quiz_matched", sol, "", None)
    _print(f"  quiz    no-extra_info -> {s1:.3f}")
    assert s1 == 0.0, f"quiz reward returned {s1} for None extra_info, expected 0"

    # LaTeX GT quiz test — verify gt_num mangling bug is fixed.
    try:
        from verl.utils.reward_score.math_verify import compute_score as _mv_probe
        _mv_probe(r"\boxed{1}", "1")
        mv_ok = True
    except Exception:
        mv_ok = False

    if mv_ok:
        sol_latex = (
            "Q1: $\\boxed{72}$\n"
            "Q2: $\\boxed{\\frac{14}{3}}$\n"
            "Q3: $\\boxed{p + q}$\n"          # WRONG (GT is p - q) — tests symbolic mismatch
            "Q4: $\\boxed{99}$\n"
            "Q5: $\\boxed{624}$\n"
        )
        extra_latex = {
            "ground_truths": ["72", r"\frac{14}{3}", "p - q", "42", "624"],
            "num_questions": 5,
        }
        s_latex = compute_score("hiyouga/math12k", sol_latex, "", extra_latex)
        _print(f"  quiz    LaTeX GTs (3 correct: Q1, Q2, Q5) -> {s_latex:.3f}")
        assert 2.5 <= s_latex <= 3.5, (
            f"LaTeX GT quiz regression: expected ~3.0, got {s_latex}. "
            "Check that gt_raw (not gt_num) is passed to math_verify in quiz.py."
        )
    else:
        _print("  quiz    LaTeX GT tests SKIPPED (math_verify unavailable — "
               "run: pip install math-verify>=0.5)")


def diagnose_math_verify() -> None:
    """Print explicitly which math_verify (if any) is importable.

    On the CHTC execute node inside the verl docker, the ideal output is:
        math_verify pypi: <version>
        verl.utils.reward_score.math_verify.compute_score("...", "42") = 1.0
    If either line is missing, the reward fns transparently fall back to
    a simple boxed+numeric scorer that handles GSM8K integer answers
    correctly.
    """
    _print("==> diagnose: math_verify availability")
    try:
        import math_verify  # type: ignore[import-not-found]
        _print(f"  math_verify pypi: {getattr(math_verify, '__version__', 'unknown')}")
    except Exception as e:
        _print(f"  math_verify pypi: NOT AVAILABLE ({e})")
    try:
        from verl.utils.reward_score.math_verify import compute_score as mv  # type: ignore[import-not-found]
        result = mv("The answer is \\boxed{42}.", "42")
        _print(f"  verl.utils.reward_score.math_verify.compute_score(...) = {result}")
    except Exception as e:
        _print(f"  verl.utils.reward_score.math_verify: NOT AVAILABLE ({e})")


def test_lp_tokenizer_selection() -> None:
    """Both LP rewards must count with the tokenizer selected by the launcher."""
    from dynamic_reasoning.rewards import quiz_lp, single_lp

    expected = os.environ.get(
        "LP_TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct"
    )
    _print(
        "  lp-tokenizer "
        f"single={single_lp._TOKENIZER_ID!r} quiz={quiz_lp._TOKENIZER_ID!r}"
    )
    assert single_lp._TOKENIZER_ID == expected, (
        "single_lp ignored LP_TOKENIZER: "
        f"expected {expected!r}, got {single_lp._TOKENIZER_ID!r}"
    )
    assert quiz_lp._TOKENIZER_ID == expected, (
        "quiz_lp ignored LP_TOKENIZER: "
        f"expected {expected!r}, got {quiz_lp._TOKENIZER_ID!r}"
    )


def test_thread_safety() -> None:
    """Score a LaTeX answer from a WORKER THREAD, as verl's RewardLoopWorker does.

    This is the one condition the rest of this script cannot exercise: every
    other test runs on the main thread, where math_verify's signal.alarm()-based
    timeout works fine. verl calls the reward off the main thread, and older
    math_verify builds ignore parsing_timeout=None there, raising
    "signal only works in main thread" — which single.py swallows and silently
    falls back to the numeric scorer, scoring EVERY fraction/expression 0.0.
    GSM8K integers hide the bug (numeric fallback handles them); math12k does not.
    Pin math-verify==0.9.0 if this fails. See docs/diagnosis_rewards.md.
    """
    import threading
    from dynamic_reasoning.rewards.single import compute_score

    try:
        from verl.utils.reward_score.math_verify import compute_score as _mv_probe
        _mv_probe(r"\boxed{1}", "1")
        mv_ok = True
    except Exception:
        mv_ok = False
    if not mv_ok:
        _print("  thread   LaTeX thread-safety test SKIPPED (math_verify unavailable)")
        return

    sol, gt = "So the value is $\\boxed{\\frac{14}{3}}$.", r"\frac{14}{3}"
    result: dict[str, float] = {}

    def _worker() -> None:
        result["score"] = compute_score("hiyouga/math12k", sol, gt, {})

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    s_thread = result.get("score", -1.0)
    _print(f"  thread   LaTeX fraction on worker thread -> {s_thread:.3f}")
    assert s_thread > 0.5, (
        f"THREAD-SAFETY REGRESSION: fraction scored {s_thread} on a worker thread "
        "but ~1.0 on the main thread. math_verify's signal timeout is not "
        "thread-safe in this build; verl will silently score every LaTeX/"
        "expression answer 0 during training. Fix: pip install 'math-verify==0.9.0'."
    )


def test_pathological_guard() -> None:
    """Bomb inputs — the expression class behind the July 2026 OOM/24h holds
    (huge exponents, power towers, factorials that sympy evaluates without
    bound) — must come back as 0.0 within the _mv_safe timeout budget instead
    of freezing the reward loop or eating host RAM, and the scorer must keep
    working afterwards. Each guarded kill prints an '[mv-safe] ...' line with
    the offending input: during training those lines in job.out are the proof
    of which model output would previously have killed the job.
    """
    import os
    import time as _time

    from dynamic_reasoning.rewards import _mv_safe
    from dynamic_reasoning.rewards.single import compute_score

    if _mv_safe.score(r"\boxed{4}", "4") is None:
        _print("  bombs   SKIPPED (math_verify unavailable)")
        return

    bombs = [
        ("cpu-bomb huge exponent", r"the answer is \boxed{123456789^{987654321}}"),
        ("mem-bomb power tower  ", r"the answer is \boxed{2^{2^{2^{2^{2^{2^{2}}}}}}}"),
        ("cpu-bomb factorial    ", r"the answer is \boxed{100000000!}"),
    ]
    # compute_score runs math-verify twice per response (raw + last boxed),
    # so allow 2x the per-call kill-switch plus slack.
    budget = 2 * float(os.environ.get("MV_SAFE_TIMEOUT_S", "30")) + 15
    for name, sol in bombs:
        t0 = _time.monotonic()
        s = compute_score("hiyouga/math12k", sol, "4", {})
        dt = _time.monotonic() - t0
        _print(f"  bombs   {name} -> {s:.3f} in {dt:.1f}s")
        assert s < 0.5, f"{name} scored {s}, expected 0 (guard must not mark bombs correct)"
        assert dt < budget, (
            f"{name} took {dt:.0f}s (budget {budget:.0f}s) — _mv_safe guard not working; "
            "in training this input would freeze/OOM the job"
        )

    # Pool must still be healthy after absorbing the bombs (#3 in _mv_safe.py).
    s_ok = compute_score("hiyouga/math12k",
                         r"final: $\boxed{\frac{14}{3}}$", r"\frac{14}{3}", {})
    _print(f"  bombs   post-bomb sanity fraction -> {s_ok:.3f}")
    assert s_ok > 0.5, (
        f"post-bomb fraction scored {s_ok} — scorer pool did not recover after bombs"
    )


def test_quiz_partial_anchor() -> None:
    """Partial anchoring: a response that answers Q1..Qk properly then drifts
    (the dominant cross-model failure mode in the rollout analysis) must get
    credit for the k answered questions instead of falling into positional
    matching."""
    from dynamic_reasoning.rewards.quiz import compute_score

    extra_info = {
        "ground_truths": ["72", "10", "5", "42", "624"],
        "num_questions": 5,
    }

    # Answers Q1-Q2 correctly (labeled + boxed), then drifts into python and
    # never labels/boxes again. Old all-or-nothing anchoring scored this via
    # i-th-box positional matching; partial anchoring must score 2.
    sol_drift = (
        "Question 1: Natalia sold 48+24=\\boxed{72} clips.\n"
        "Question 2: 12 * 50/60 = \\boxed{10}.\n"
        "```python\n"
        "# let me compute the rest\n"
        "wendi = 100/2 - 15 - 30\n"
        "print(wendi)\n"
        "```\n"
    )
    s = compute_score("openai/gsm8k_quiz_matched", sol_drift, "", extra_info)
    _print(f"  quiz    partial-anchor (Q1,Q2 answered, then code drift) -> {s:.3f}")
    assert 1.5 <= s <= 2.5, f"partial-anchor quiz returned {s}, expected 2.0"

    # A mid-question retry: two boxes inside Q3's segment; the LAST one in the
    # segment is the final answer and must not shift Q4/Q5.
    sol_retry = (
        "Question 1: \\boxed{72}\n"
        "Question 2: \\boxed{10}\n"
        "Question 3: first try \\boxed{7}. Wait — recompute: \\boxed{5}\n"
        "Question 4: \\boxed{42}\n"
        "Question 5: \\boxed{624}\n"
    )
    s = compute_score("openai/gsm8k_quiz_matched", sol_retry, "", extra_info)
    _print(f"  quiz    mid-question retry (extra box in Q3) -> {s:.3f}")
    assert s >= 4.5, f"retry quiz returned {s}, expected 5.0 (retry must not shift Q4/Q5)"

    # Unlabeled but exactly 5 boxes -> positional rescue.
    sol_pos = "\\boxed{72} \\boxed{10} \\boxed{5} \\boxed{42} \\boxed{624}"
    s = compute_score("openai/gsm8k_quiz_matched", sol_pos, "", extra_info)
    _print(f"  quiz    positional rescue (no labels, 5 boxes) -> {s:.3f}")
    assert s >= 4.5, f"positional rescue returned {s}, expected 5.0"


def test_single_label_variants() -> None:
    """Single scoring must work both with and without a 'Question 1:' label
    (unified prompt makes labels likely; unlabeled must keep old behavior)."""
    from dynamic_reasoning.rewards.single import compute_score

    s_lab = compute_score("openai/gsm8k",
                          "Question 1: 9*2 = \\boxed{18}", "18", {"index": 0})
    s_unlab = compute_score("openai/gsm8k",
                            "The answer is \\boxed{18}.", "18", {"index": 0})
    _print(f"  single  labeled->{s_lab:.3f}  unlabeled->{s_unlab:.3f}")
    assert s_lab > 0.5 and s_unlab > 0.5


def _mv_ok() -> bool:
    """True if the guarded math_verify pool is importable AND working."""
    try:
        from dynamic_reasoning.rewards import _mv_safe
        return (_mv_safe.score(r"\boxed{4}", "4") or 0.0) > 0.5
    except Exception:
        return False


def test_numeric_gate_latex_gt() -> None:
    """Numeric-fallback gate: a LaTeX GT must never be credited by the bare
    numeric rung. GT \\frac{14}{2} (= 7): extract_gt_number returns its last
    literal ("2"), so pre-fix \\boxed{2} scored 1.0 whenever math_verify
    rejected it — a confirmed false-credit source on math12k."""
    from dynamic_reasoning.rewards.single import compute_score

    s = compute_score("hiyouga/math12k", r"the answer is \boxed{2}",
                      r"\frac{14}{2}", {})
    _print(f"  numgate \\boxed{{2}} vs GT \\frac{{14}}{{2}} -> {s:.3f}")
    assert s < 0.5, f"numeric-fallback false positive: scored {s}, expected 0"

    # Plain-number GTs must still take the numeric rung (mv-independent).
    s_ok = compute_score("openai/gsm8k", r"so \boxed{18}", "18", {})
    _print(f"  numgate \\boxed{{18}} vs plain GT 18 -> {s_ok:.3f}")
    assert s_ok > 0.5, f"plain-number GT regressed: {s_ok}"

    if _mv_ok():
        # The genuinely correct value must still be credited via math_verify.
        s_mv = compute_score("hiyouga/math12k", r"so \boxed{7}",
                             r"\frac{14}{2}", {})
        _print(f"  numgate \\boxed{{7}} vs GT \\frac{{14}}{{2}} -> {s_mv:.3f}")
        assert s_mv > 0.5, f"correct answer vs LaTeX GT scored {s_mv}"
    else:
        _print("  numgate mv-side check SKIPPED (math_verify unavailable)")


def test_missing_middle_anchor() -> None:
    """Missing-middle fix: a dropped middle label must not cause the previous
    question to be graded against the skipped question's box."""
    from dynamic_reasoning.rewards._core import score_questions

    # Q2's label dropped but its answer boxed: box count matches the span's
    # question count -> boxes are assigned positionally inside the span.
    resp = (
        "Question 1: 9*2 = \\boxed{18}\n"
        "And for the next one: 5+5 = \\boxed{10}\n"
        "Question 3: 3+4 = \\boxed{7}\n"
    )
    rs = score_questions(resp, ["18", "10", "7"], tag="test")
    scores = [r.score for r in rs]
    _print(f"  midfix  dropped-Q2-label, boxes match -> {scores}")
    assert scores == [1.0, 1.0, 1.0], f"expected [1,1,1], got {scores}"
    assert rs[0].strategy.startswith("anchored:"), rs[0].strategy
    assert rs[1].strategy.startswith("positional:"), rs[1].strategy

    # The original bug shape: pre-fix, Q1 was graded against \\boxed{10}
    # (the skipped question's answer) and scored 0. Make Q2's GT wrong so a
    # whole-span grading of Q1 would fail; Q1 must still get its point.
    rs = score_questions(resp, ["18", "999", "7"], tag="test")
    _print(f"  midfix  Q2 wrong, Q1 must keep its point -> {[r.score for r in rs]}")
    assert rs[0].score == 1.0, "Q1 was graded against the skipped question's box"
    assert rs[1].score == 0.0

    # Ambiguous middle (label dropped, box count mismatch): the anchored
    # question is scored up to its FIRST box; the skipped one stays unanswered.
    resp_ambig = (
        "Question 1: 9*2 = \\boxed{18}\n"
        "some drift text with no box here\n"
        "Question 3: \\boxed{7}\n"
    )
    rs = score_questions(resp_ambig, ["18", "10", "7"], tag="test")
    _print(f"  midfix  ambiguous middle -> {[r.score for r in rs]}")
    assert rs[0].score == 1.0 and rs[2].score == 1.0
    assert rs[1].strategy == "unanswered"

    # Trailing truncation with a retry keeps pre-fix behavior: extra boxes in
    # the tail span are the anchored question's own retries (last box wins).
    resp_tail = (
        "Question 1: \\boxed{18}\n"
        "Question 2: first try \\boxed{9}. Recompute: \\boxed{10}"
    )
    rs = score_questions(resp_tail, ["18", "10", "7"], tag="test")
    _print(f"  midfix  tail-span retry -> {[r.score for r in rs]}")
    assert rs[1].score == 1.0, "tail-span retry must still be credited"
    assert rs[2].strategy == "unanswered"


def test_rescue_restricted_to_boxless() -> None:
    """mv_raw_rescue must not fire when the model committed a (wrong) boxed
    answer, even if the correct value appears in the reasoning text. This holds
    in both modes (rescue only applies to box-less segments)."""
    from dynamic_reasoning.rewards.single import compute_score

    s = compute_score("openai/gsm8k",
                      "9*2 = 18, so the revenue is 18 dollars. \\boxed{99}",
                      "18", {})
    _print(f"  rescue  wrong box + correct raw text -> {s:.3f}")
    assert s < 0.5, f"rescue credited a committed wrong answer: {s}"

    # Box-less rescue is an EVAL-only leniency now (Phase 1): the training
    # entry point single.compute_score disables it, so it is exercised via the
    # eval path (score_questions with allow_raw_rescue=True). See
    # test_training_requires_box for the training-mode assertion.
    if _mv_ok():
        from dynamic_reasoning.rewards._core import score_questions
        rs = score_questions("The answer is 18.", ["18"], allow_raw_rescue=True)
        _print(f"  rescue  box-less correct text (eval path) -> {rs[0].score:.3f}")
        assert rs[0].score > 0.5, f"box-less eval rescue regressed: {rs[0].score}"
    else:
        _print("  rescue  box-less rescue check SKIPPED (math_verify unavailable)")


def test_builder_scorer_anchor_compat() -> None:
    """The 'Question i:' blocks the builder emits (and instructs the model to
    mirror) must be findable by the scorer's anchor regex — guards against one
    side changing its label format without the other."""
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        from build_dataset import build_prompt_content
    except Exception as e:  # e.g. `datasets` not installed in this env
        _print(f"  compat  SKIPPED (build_dataset not importable: {e})")
        return
    from dynamic_reasoning.rewards._core import find_anchors_partial

    for n in (1, 5):
        prompt = build_prompt_content([f"What is {i}+{i}?" for i in range(1, n + 1)])
        anchors = find_anchors_partial(prompt, n)
        assert all(a is not None for a in anchors), (
            f"scorer anchor regex missed builder labels for n={n}: {anchors}"
        )
    _print("  compat  builder labels <-> scorer anchors OK (n=1, n=5)")


# ---------------------------------------------------------------------------
# Regression tests for the July 2026 quiz-eval bug hunt. Each locks in one of
# the five fixes; all are hermetic (no math_verify needed) except the eval-side
# rescue check, which is gated behind _mv_ok().
# ---------------------------------------------------------------------------

def test_training_requires_box() -> None:
    """Phase 1 — the training reward requires a BOXED answer (allow_raw_rescue
    off in single.compute_score). A correct answer stated only in prose scores
    0 for training; the eval path still credits it. Boxed-correct scores 1."""
    from dynamic_reasoning.rewards.single import compute_score
    from dynamic_reasoning.rewards._core import score_questions

    # Boxed + correct -> credited (plain-number rung, math_verify-independent).
    s_boxed = compute_score("openai/gsm8k", "9*2 = \\boxed{18}", "18", {})
    _print(f"  trainbox boxed-correct (training) -> {s_boxed:.3f}")
    assert s_boxed > 0.5, f"training reward dropped a boxed-correct answer: {s_boxed}"

    # Box-less correct -> training gives 0 (format required), regardless of mv:
    # with no box the rescue rung is the only way to credit, and it is disabled.
    s_train = compute_score("openai/gsm8k", "The answer is clearly 18.", "18", {})
    _print(f"  trainbox box-less correct (training) -> {s_train:.3f}")
    assert s_train < 0.5, (
        f"training reward credited an UNBOXED answer: {s_train} "
        "(allow_raw_rescue must be False in single.compute_score)"
    )

    # Same input on the eval path keeps rescue on and credits it (needs mv).
    if _mv_ok():
        rs = score_questions("The answer is clearly 18.", ["18"],
                             allow_raw_rescue=True)
        _print(f"  trainbox box-less correct (eval) -> {rs[0].score:.3f}")
        assert rs[0].score > 0.5, f"eval path lost box-less rescue: {rs[0].score}"
    else:
        _print("  trainbox eval-side rescue check SKIPPED (math_verify unavailable)")


def test_pred_reports_raw_box() -> None:
    """Phase 2 — the reported prediction is the RAW box content, not the first
    integer inside it (which mangled fractions/tuples/vectors in the CSV)."""
    from dynamic_reasoning.rewards._core import score_segment

    for box in [r"\frac{14}{3}", r"(3, \frac{\pi}{2})",
                r"\begin{pmatrix}-2\\-14\end{pmatrix}"]:
        _, pred, _ = score_segment(f"ans \\boxed{{{box}}}", "unused-gt", tag="test")
        _print(f"  predraw box={box!r} -> pred={pred!r}")
        assert pred == box, f"pred should be the raw box {box!r}, got {pred!r}"


def test_numeric_fallback_whole_box() -> None:
    """Phase 3 — the numeric fallback fires only when the WHOLE box is a plain
    number (units normalized), never on a fraction/tuple that merely contains a
    digit. Kills the \\boxed{\\frac{14}{3}}-vs-14 false positive while keeping
    the \\boxed{10\\%}-vs-10 units-convention rescue."""
    from dynamic_reasoning.rewards._core import box_as_plain_number, score_segment

    assert box_as_plain_number(r"10\%") == "10"
    assert box_as_plain_number(r"45^\circ") == "45"
    assert box_as_plain_number("1,000") == "1000"
    assert box_as_plain_number("-125") == "-125"
    assert box_as_plain_number(r"\frac{14}{3}") is None
    assert box_as_plain_number(r"(3, \frac{\pi}{2})") is None
    _print("  numwhole box_as_plain_number cases OK")

    # False positive killed (math_verify-independent: mv rejects 14/3 != 14,
    # and the strict numeric rung refuses the fraction).
    s_fp, _, _ = score_segment(r"ans \boxed{\frac{14}{3}}", "14", tag="test")
    _print(f"  numwhole \\frac{{14}}{{3}} vs 14 -> {s_fp:.3f}")
    assert s_fp < 0.5, f"strict numeric false positive: {s_fp}"

    # Units-convention rescue kept: \boxed{10\%} for a "by what percent" GT 10.
    s_ok, _, _ = score_segment(r"decreases by \boxed{10\%}", "10", tag="test")
    _print(f"  numwhole \\boxed{{10\\%}} vs 10 -> {s_ok:.3f}")
    assert s_ok > 0.5, f"units-convention rescue lost: {s_ok}"


def test_anchor_ignores_latex_operators() -> None:
    """Phase 4 — the anchor regex must not read the 'q 1' inside \\neq 1 /
    \\leq 1 / \\geq 1 as a 'Question 1' label; real labels still anchor."""
    from dynamic_reasoning.rewards._core import find_anchors_partial, score_questions

    for op in [r"\neq", r"\leq", r"\geq"]:
        resp = f"since z {op} 1, the answer is \\boxed{{5}}"
        assert find_anchors_partial(resp, 1) == [None], f"false anchor on {op} 1"
    _print("  anchorop \\neq/\\leq/\\geq 1 no longer false-anchor")

    for lbl in ["Question 1:", "Q1:", "Q. 1", "Q 1"]:
        resp = f"{lbl} 9*2 = \\boxed{{18}}"
        anchors = find_anchors_partial(resp, 1)
        assert anchors[0] is not None, f"real label {lbl!r} not anchored: {anchors}"
    _print("  anchorop real labels (Question 1, Q1, Q. 1, Q 1) still anchor")

    # A \\neq-containing single response scores via whole_response, not
    # anchored, and still credits the boxed answer.
    rs = score_questions(r"since z \neq 1 we get \boxed{5}", ["5"], tag="test")
    _print(f"  anchorop \\neq response -> {rs[0].strategy} {rs[0].score:.3f}")
    assert rs[0].strategy.startswith("whole_response"), rs[0].strategy
    assert rs[0].score > 0.5


def test_truncate_hallucinated_questions() -> None:
    """Phase 5 — the single-eval truncator cuts at the first hallucinated
    'Question N' (N>=2) marker so scoring/length see only the asked question;
    a no-op when there is no such marker, and a leading 'Question 1' is kept."""
    import importlib
    sys.path.insert(0, str(REPO / "scripts"))
    cem = importlib.import_module("compute_eval_metrics")
    from dynamic_reasoning.rewards._core import last_boxed_inner

    # Q1 answered, then hallucinated Q2/Q3: keep only up to Q1's box.
    resp = ("The answer is \\boxed{8000}.\n"
            "Question 2: something \\boxed{42}.\n"
            "Question 3: more \\boxed{7}.\n")
    cut = cem._truncate_at_hallucinated_question(resp)
    _print(f"  trunc   cut last box -> {last_boxed_inner(cut)!r}")
    assert "Question 2" not in cut and "Question 3" not in cut
    assert last_boxed_inner(cut) == "8000", last_boxed_inner(cut)

    # No hallucinated marker -> unchanged.
    plain = "Just one answer: \\boxed{5}."
    assert cem._truncate_at_hallucinated_question(plain) == plain

    # Leading 'Question 1' label kept (only N>=2 triggers the cut).
    labeled = "Question 1: \\boxed{5}\nQuestion 2: \\boxed{9}"
    cut2 = cem._truncate_at_hallucinated_question(labeled)
    assert "Question 2" not in cut2 and last_boxed_inner(cut2) == "5"
    _print("  trunc   no-op without marker; keeps Question 1")


def main() -> int:
    _print("==> testing reward functions")
    diagnose_math_verify()
    try:
        test_single()
        test_single_label_variants()
        test_quiz()
        test_lp_tokenizer_selection()
        test_quiz_partial_anchor()
        test_numeric_gate_latex_gt()
        test_missing_middle_anchor()
        test_rescue_restricted_to_boxless()
        test_builder_scorer_anchor_compat()
        # July 2026 quiz-eval bug-hunt regressions (Phases 1-5).
        test_training_requires_box()
        test_pred_reports_raw_box()
        test_numeric_fallback_whole_box()
        test_anchor_ignores_latex_operators()
        test_truncate_hallucinated_questions()
        test_thread_safety()
        test_pathological_guard()
    except AssertionError as e:
        _print(f"==> FAIL: {e}")
        return 1
    except Exception as e:
        _print(f"==> ERROR: {e}")
        traceback.print_exc()
        return 1
    _print("==> ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

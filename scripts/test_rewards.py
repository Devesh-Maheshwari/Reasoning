# #!/usr/bin/env python3
# """Standalone smoke test for the reward functions.

# Why this exists: when verl trains and `critic/score/mean` is exactly 0
# for every step, you can't tell whether (a) verl never called the reward
# fn, or (b) it called it and our fn returned 0. This script exercises
# both reward fns on realistic inputs in pure Python — no verl trainer,
# no Hydra. If THIS passes but verl shows reward=0 in wandb, the bug is
# on the verl-integration side (path resolution, signature mismatch,
# silent fallback). If THIS fails, the bug is in our reward code itself.

# Exit code 0 = pass, 1 = fail. Run inside the verl container during
# `train_*.sh` so the test exercises the same imports verl will see.
# """

# from __future__ import annotations

# import sys
# import traceback
# from pathlib import Path

# REPO = Path(__file__).resolve().parents[1]
# sys.path.insert(0, str(REPO / "src"))


# def _print(msg: str) -> None:
#     print(msg, flush=True)


# def test_single() -> None:
#     """Single-question reward should return ~1 for correct, ~0 for wrong."""
#     from dynamic_reasoning.rewards.single import compute_score

#     # Realistic Qwen2.5-Math-Instruct-style response.
#     sol_correct = (
#         "To solve this, I need to find Janet's daily revenue.\n"
#         "She lays 16 eggs, eats 3, bakes with 4, sells 9 at $2 each.\n"
#         "9 * 2 = 18.\n"
#         "So the answer is \\boxed{18}."
#     )
#     sol_wrong = sol_correct.replace("\\boxed{18}", "\\boxed{99}")

#     s_ok = compute_score("openai/gsm8k", sol_correct, "18",
#                         {"index": 0, "split": "test"})
#     s_bad = compute_score("openai/gsm8k", sol_wrong, "18",
#                          {"index": 0, "split": "test"})

#     _print(f"  single  correct->{s_ok:.3f}  wrong->{s_bad:.3f}")
#     assert s_ok > 0.5, f"single reward returned {s_ok} for a CORRECT answer"
#     assert s_bad < 0.5, f"single reward returned {s_bad} for a WRONG answer"

#     # Critical regression: at temperature=1.0 Qwen produces MULTIPLE \boxed{}
#     # values; the LAST is the final answer, but math_verify scores against the
#     # FIRST. Make sure our reward catches the last one.
#     sol_multi = (
#         "Let me try \\boxed{20} first.\n"
#         "Wait, let me reconsider. 16 - 3 - 4 = 9, then 9 * 2 = 18.\n"
#         "So actually, the final answer is \\boxed{18}."
#     )
#     s_multi = compute_score("openai/gsm8k", sol_multi, "18", {"index": 0})
#     _print(f"  single  multi-boxed (last is correct) -> {s_multi:.3f}")
#     assert s_multi > 0.5, (
#         f"multi-boxed regression: returned {s_multi} for response whose LAST "
#         "boxed is the correct answer"
#     )

#     # And the inverse: last is wrong → must score 0 (don't reward intermediate).
#     sol_multi_bad = (
#         "Initial guess: \\boxed{18}. Hmm, actually let me redo: \\boxed{77}."
#     )
#     s_multi_bad = compute_score("openai/gsm8k", sol_multi_bad, "18", {"index": 0})
#     _print(f"  single  multi-boxed (last is wrong) -> {s_multi_bad:.3f}")
#     assert s_multi_bad < 0.5, (
#         f"multi-boxed regression: returned {s_multi_bad} but last boxed is wrong"
#     )

#     # LaTeX GT tests — math12k has ~35% non-numeric ground truths.
#     # These require math_verify; if it's unavailable they are skipped with a
#     # warning rather than failing (numeric fallback is legitimately lossy).
#     mv_available = diagnose_math_verify.__wrapped__ if hasattr(
#         diagnose_math_verify, "__wrapped__") else None
#     try:
#         from verl.utils.reward_score.math_verify import compute_score as _mv_probe
#         _mv_probe(r"\boxed{1}", "1")
#         mv_ok = True
#     except Exception:
#         mv_ok = False

#     if mv_ok:
#         # Fraction: model answers \frac{14}{3}, GT is \frac{14}{3} — must be correct.
#         sol_frac_ok = "So the value is $\\boxed{\\frac{14}{3}}$."
#         s_frac_ok = compute_score("hiyouga/math12k", sol_frac_ok, r"\frac{14}{3}", {})
#         _print(f"  single  LaTeX fraction correct -> {s_frac_ok:.3f}")
#         assert s_frac_ok > 0.5, (
#             f"LaTeX GT regression: \\frac{{14}}{{3}} correct answer scored {s_frac_ok}"
#         )

#         # Fraction: model answers wrong value — must be 0.
#         sol_frac_bad = "So the value is $\\boxed{\\frac{5}{3}}$."
#         s_frac_bad = compute_score("hiyouga/math12k", sol_frac_bad, r"\frac{14}{3}", {})
#         _print(f"  single  LaTeX fraction wrong   -> {s_frac_bad:.3f}")
#         assert s_frac_bad < 0.5, (
#             f"LaTeX GT regression: wrong fraction scored {s_frac_bad}"
#         )
#     else:
#         _print("  single  LaTeX GT tests SKIPPED (math_verify unavailable — "
#                "run: pip install math-verify>=0.5)")


# def test_quiz() -> None:
#     """Quiz reward should return number of correct boxed answers in [0,5]."""
#     from dynamic_reasoning.rewards.quiz import compute_score

#     # 5-question quiz response with 4 correct + 1 wrong.
#     sol = (
#         "Question 1: Natalia sold 48+24=\\boxed{72} clips.\n"
#         "Question 2: 12 * 50/60 = \\boxed{10}.\n"
#         "Question 3: 100/2 - 15 - 30 = \\boxed{5}.\n"
#         "Question 4: 12+24=36; (120-36)/2 = \\boxed{99}.\n"   # WRONG (correct is 42)
#         "Question 5: 3*2*2*52 = \\boxed{624}.\n"
#     )
#     # Ground truths in GSM8K-style "#### N" format (the parquet payload).
#     extra_info = {
#         "ground_truths": [
#             "72", "10", "5", "42", "624",
#         ],
#         "num_questions": 5,
#     }
#     s = compute_score("openai/gsm8k_quiz_matched", sol, "", extra_info)

#     _print(f"  quiz    4-correct-1-wrong -> {s:.3f}")
#     assert 3.5 <= s <= 4.5, f"quiz reward returned {s}, expected ~4.0"

#     # Edge case: no boxed answers at all → 0.0
#     s0 = compute_score("openai/gsm8k_quiz_matched",
#                        "I cannot solve any of these.", "", extra_info)
#     _print(f"  quiz    no-boxed-answers -> {s0:.3f}")
#     assert s0 == 0.0, f"quiz reward returned {s0} for empty answers, expected 0"

#     # Edge case: missing extra_info → 0.0
#     s1 = compute_score("openai/gsm8k_quiz_matched", sol, "", None)
#     _print(f"  quiz    no-extra_info -> {s1:.3f}")
#     assert s1 == 0.0, f"quiz reward returned {s1} for None extra_info, expected 0"

#     # LaTeX GT quiz test — verify gt_num mangling bug is fixed.
#     try:
#         from verl.utils.reward_score.math_verify import compute_score as _mv_probe
#         _mv_probe(r"\boxed{1}", "1")
#         mv_ok = True
#     except Exception:
#         mv_ok = False

#     if mv_ok:
#         sol_latex = (
#             "Q1: $\\boxed{72}$\n"
#             "Q2: $\\boxed{\\frac{14}{3}}$\n"
#             "Q3: $\\boxed{p + q}$\n"          # WRONG (GT is p - q) — tests symbolic mismatch
#             "Q4: $\\boxed{99}$\n"
#             "Q5: $\\boxed{624}$\n"
#         )
#         extra_latex = {
#             "ground_truths": ["72", r"\frac{14}{3}", "p - q", "42", "624"],
#             "num_questions": 5,
#         }
#         s_latex = compute_score("hiyouga/math12k", sol_latex, "", extra_latex)
#         _print(f"  quiz    LaTeX GTs (3 correct: Q1, Q2, Q5) -> {s_latex:.3f}")
#         assert 2.5 <= s_latex <= 3.5, (
#             f"LaTeX GT quiz regression: expected ~3.0, got {s_latex}. "
#             "Check that gt_raw (not gt_num) is passed to math_verify in quiz.py."
#         )
#     else:
#         _print("  quiz    LaTeX GT tests SKIPPED (math_verify unavailable — "
#                "run: pip install math-verify>=0.5)")


# def diagnose_math_verify() -> None:
#     """Print explicitly which math_verify (if any) is importable.

#     On the CHTC execute node inside the verl docker, the ideal output is:
#         math_verify pypi: <version>
#         verl.utils.reward_score.math_verify.compute_score("...", "42") = 1.0
#     If either line is missing, the reward fns transparently fall back to
#     a simple boxed+numeric scorer that handles GSM8K integer answers
#     correctly.
#     """
#     _print("==> diagnose: math_verify availability")
#     try:
#         import math_verify  # type: ignore[import-not-found]
#         _print(f"  math_verify pypi: {getattr(math_verify, '__version__', 'unknown')}")
#     except Exception as e:
#         _print(f"  math_verify pypi: NOT AVAILABLE ({e})")
#     try:
#         from verl.utils.reward_score.math_verify import compute_score as mv  # type: ignore[import-not-found]
#         result = mv("The answer is \\boxed{42}.", "42")
#         _print(f"  verl.utils.reward_score.math_verify.compute_score(...) = {result}")
#     except Exception as e:
#         _print(f"  verl.utils.reward_score.math_verify: NOT AVAILABLE ({e})")


# def test_thread_safety() -> None:
#     """Score a LaTeX answer from a WORKER THREAD, as verl's RewardLoopWorker does.

#     This is the one condition the rest of this script cannot exercise: every
#     other test runs on the main thread, where math_verify's signal.alarm()-based
#     timeout works fine. verl calls the reward off the main thread, and older
#     math_verify builds ignore parsing_timeout=None there, raising
#     "signal only works in main thread" — which single.py swallows and silently
#     falls back to the numeric scorer, scoring EVERY fraction/expression 0.0.
#     GSM8K integers hide the bug (numeric fallback handles them); math12k does not.
#     Pin math-verify==0.9.0 if this fails. See docs/diagnosis_rewards.md.
#     """
#     import threading
#     from dynamic_reasoning.rewards.single import compute_score

#     try:
#         from verl.utils.reward_score.math_verify import compute_score as _mv_probe
#         _mv_probe(r"\boxed{1}", "1")
#         mv_ok = True
#     except Exception:
#         mv_ok = False
#     if not mv_ok:
#         _print("  thread   LaTeX thread-safety test SKIPPED (math_verify unavailable)")
#         return

#     sol, gt = "So the value is $\\boxed{\\frac{14}{3}}$.", r"\frac{14}{3}"
#     result: dict[str, float] = {}

#     def _worker() -> None:
#         result["score"] = compute_score("hiyouga/math12k", sol, gt, {})

#     t = threading.Thread(target=_worker)
#     t.start()
#     t.join()
#     s_thread = result.get("score", -1.0)
#     _print(f"  thread   LaTeX fraction on worker thread -> {s_thread:.3f}")
#     assert s_thread > 0.5, (
#         f"THREAD-SAFETY REGRESSION: fraction scored {s_thread} on a worker thread "
#         "but ~1.0 on the main thread. math_verify's signal timeout is not "
#         "thread-safe in this build; verl will silently score every LaTeX/"
#         "expression answer 0 during training. Fix: pip install 'math-verify==0.9.0'."
#     )


# def main() -> int:
#     _print("==> testing reward functions")
#     diagnose_math_verify()
#     try:
#         test_single()
#         test_quiz()
#         test_thread_safety()
#     except AssertionError as e:
#         _print(f"==> FAIL: {e}")
#         return 1
#     except Exception as e:
#         _print(f"==> ERROR: {e}")
#         traceback.print_exc()
#         return 1
#     _print("==> ALL PASS")
#     return 0


# if __name__ == "__main__":
#     sys.exit(main())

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


def main() -> int:
    _print("==> testing reward functions")
    diagnose_math_verify()
    try:
        test_single()
        test_quiz()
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

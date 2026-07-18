#!/usr/bin/env python3
"""Paired per-prompt comparison of two rollouts on the SAME test set.

Answers question 1: "for a given prompt x, does π_quiz output fewer
tokens than π_single?"

Inputs: two `<basename>_per_prompt.csv` files produced by
        scripts/compute_eval_metrics.py.

Outputs (stdout + optional JSON):
    - per-prompt token-length difference (model_a - model_b), aggregated
    - confusion matrix on correctness (both right / only A / only B / both wrong)
    - paired sign test on length: how often does A produce shorter output than B?
    - bootstrap 95% CI on mean length difference

Usage:
    python scripts/compare_two_rollouts.py \\
        --a wandb_dump/.../rollout_single_per_prompt.csv  --label-a pi_single \\
        --b wandb_dump/.../rollout_single_per_prompt.csv  --label-b pi_quiz \\
        --variant single
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median, stdev


def _quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True, help="rollout A per_prompt.csv")
    p.add_argument("--b", required=True, help="rollout B per_prompt.csv")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--variant", choices=["single", "quiz"], required=True)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    import pandas as pd
    a = pd.read_csv(args.a).set_index("idx").sort_index()
    b = pd.read_csv(args.b).set_index("idx").sort_index()

    # Align by prompt index
    common = a.index.intersection(b.index)
    if len(common) == 0:
        sys.exit("ERROR: no overlapping prompt indices between A and B")
    a = a.loc[common]; b = b.loc[common]

    print(f"\n=== paired comparison ({args.variant}, n={len(common)} prompts) ===")
    print(f"  A = {args.label_a}   ({Path(args.a).name})")
    print(f"  B = {args.label_b}   ({Path(args.b).name})")

    # ---- Length comparison (token-level if available, else char) ----
    use_tok = a["token_len"].notna().all() and b["token_len"].notna().all()
    col = "token_len" if use_tok else "char_len"
    unit = "tokens" if use_tok else "chars"
    al = a[col].astype(float); bl = b[col].astype(float)
    diff = (al - bl).tolist()
    n_a_shorter = sum(1 for d in diff if d < 0)
    n_b_shorter = sum(1 for d in diff if d > 0)
    n_tie = sum(1 for d in diff if d == 0)
    sign_pct_a_shorter = round(100 * n_a_shorter / len(diff), 1)

    print(f"\n  -- length ({unit}) --")
    print(f"    A mean: {mean(al.tolist()):.1f}    median: {median(al.tolist()):.1f}    "
          f"p90: {_quantile(al.tolist(), 0.9):.1f}")
    print(f"    B mean: {mean(bl.tolist()):.1f}    median: {median(bl.tolist()):.1f}    "
          f"p90: {_quantile(bl.tolist(), 0.9):.1f}")
    print(f"    Δ = A - B   mean: {mean(diff):+.1f}    median: {median(diff):+.1f}    "
          f"std: {stdev(diff) if len(diff)>1 else 0:.1f}")
    print(f"    A shorter than B on {n_a_shorter}/{len(diff)} prompts ({sign_pct_a_shorter}%)")
    print(f"    A longer  than B on {n_b_shorter}/{len(diff)} prompts ({100*n_b_shorter/len(diff):.1f}%)")
    print(f"    tied on                   {n_tie}/{len(diff)} prompts")

    # ---- Bootstrap 95% CI on mean(diff) ----
    import random
    random.seed(0)
    boot_means = []
    diff_arr = list(diff)
    for _ in range(1000):
        sample = [random.choice(diff_arr) for _ in range(len(diff_arr))]
        boot_means.append(mean(sample))
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * len(boot_means))]
    ci_hi = boot_means[int(0.975 * len(boot_means))]
    print(f"    bootstrap 95% CI on mean(Δ): [{ci_lo:+.1f}, {ci_hi:+.1f}]  "
          f"({'A genuinely shorter' if ci_hi < 0 else 'B genuinely shorter' if ci_lo > 0 else 'inconclusive'})")

    # ---- Accuracy comparison ----
    out_summary = {
        "variant": args.variant,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "n_prompts_compared": len(common),
        "length_unit": unit,
        "length_a_mean": round(mean(al.tolist()), 2),
        "length_b_mean": round(mean(bl.tolist()), 2),
        "length_diff_mean": round(mean(diff), 2),
        "length_diff_median": round(median(diff), 2),
        "length_diff_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "n_a_shorter": n_a_shorter,
        "n_b_shorter": n_b_shorter,
        "n_tie": n_tie,
    }

    if args.variant == "single":
        ca = a["correct"].astype(int); cb = b["correct"].astype(int)
        both_right = int(((ca == 1) & (cb == 1)).sum())
        only_a = int(((ca == 1) & (cb == 0)).sum())
        only_b = int(((ca == 0) & (cb == 1)).sum())
        both_wrong = int(((ca == 0) & (cb == 0)).sum())
        acc_a = ca.mean(); acc_b = cb.mean()
        print(f"\n  -- accuracy --")
        print(f"    A acc: {acc_a:.4f}   B acc: {acc_b:.4f}   Δ = {acc_a - acc_b:+.4f}")
        print(f"    both right          : {both_right:>5}  ({100*both_right/len(common):.1f}%)")
        print(f"    only A correct      : {only_a:>5}  ({100*only_a/len(common):.1f}%)")
        print(f"    only B correct      : {only_b:>5}  ({100*only_b/len(common):.1f}%)")
        print(f"    both wrong          : {both_wrong:>5}  ({100*both_wrong/len(common):.1f}%)")
        out_summary.update({
            "accuracy_a": round(float(acc_a), 4),
            "accuracy_b": round(float(acc_b), 4),
            "both_right": both_right, "only_a_right": only_a,
            "only_b_right": only_b, "both_wrong": both_wrong,
        })
    else:  # quiz
        ca = a["n_correct"].astype(int); cb = b["n_correct"].astype(int)
        nq_a = a["n_questions"].astype(int); nq_b = b["n_questions"].astype(int)
        acc_a = ca.sum() / max(nq_a.sum(), 1)
        acc_b = cb.sum() / max(nq_b.sum(), 1)
        avg_a = ca.mean(); avg_b = cb.mean()
        print(f"\n  -- accuracy --")
        print(f"    A acc: {acc_a:.4f}   B acc: {acc_b:.4f}   "
              f"avg correct/quiz: A={avg_a:.2f} B={avg_b:.2f}")
        out_summary.update({
            "accuracy_a": round(float(acc_a), 4),
            "accuracy_b": round(float(acc_b), 4),
            "avg_correct_per_quiz_a": round(float(avg_a), 3),
            "avg_correct_per_quiz_b": round(float(avg_b), 3),
        })

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out_summary, indent=2))
        print(f"\n  wrote {args.out_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

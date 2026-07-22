#!/usr/bin/env python3
"""Generic dataset builder. Supports GSM8K, math12k, MATH-500, SVAMP.

Builds both single-format and matched-quiz parquets with a UNIFIED prompt:
the instruction block is identical for single and quiz; quiz simply lists
N "Question i:" blocks instead of one. This keeps the train (single) and
eval (quiz) prompt distributions aligned so single-trained models don't
see novel phrasing at quiz eval time.

Output schema (consumed by train scripts, reward fns, eval scripts):

    {data_source, prompt, ability, reward_model, extra_info}

Each adapter intentionally discards subject / level / type / category
metadata so the prompt distribution matches GSM8K's minimal-info
shape. The metadata exists in HF dataset rows, but only
`question_text` and `ground_truth` are read.

Usage:
    # GSM8K (both splits, both formats):
    python scripts/build_dataset.py --dataset gsm8k --out-dir results/datasets/gsm8k

    # MATH-500 (test only):
    python scripts/build_dataset.py --dataset math500 --out-dir results/datasets/math500

    # math12k (both splits):
    python scripts/build_dataset.py --dataset math12k --out-dir results/datasets/math12k

    # SVAMP (test only by default; pass --splits train test for both):
    python scripts/build_dataset.py --dataset svamp --out-dir results/datasets/svamp
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import datasets

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# GT/boxed extraction is imported from the scorer core so the builder and the
# reward functions can never disagree on how an answer string is parsed.
from dynamic_reasoning.rewards._core import (  # noqa: E402
    extract_gt_number,
    last_boxed_inner,
)

# Unified instruction block — IDENTICAL for single and quiz variants (quiz
# just lists more "Question i:" blocks). One user message, no system role.
# The explicit no-code clause targets the observed failure mode where
# math-tuned base models drift into Python/SymPy mid-quiz; the label+box
# clause matches the anchored per-question scoring in
# src/dynamic_reasoning/rewards/_core.py (find_anchors_partial).
INSTRUCTION = (
    "Please solve each question step by step using mathematical reasoning "
    "and equations; LaTeX notation is allowed.\n"
    "Do not write or rely on Python, SymPy, code, or pseudocode.\n"
    "Answer every question without exception, in order, label each response "
    "with its question number, and put each final answer within \\boxed{}."
)
QUIZ_SIZE = 5


def build_prompt_content(questions: list[str], *, extra_instruction: str = "") -> str:
    """Assemble the unified prompt: instruction block, blank line, then one
    "Question i:" block per question. Same layout for single (N=1) and quiz.

    extra_instruction (e.g. the L1 "Think for N tokens." line) is appended
    as an additional line inside the instruction block.
    """
    header = INSTRUCTION + (f"\n{extra_instruction}" if extra_instruction else "")
    blocks = [f"Question {i}:\n{q.strip()}" for i, q in enumerate(questions, 1)]
    return header + "\n\n" + "\n\n".join(blocks)

# L1 prompt augmentation line. Matches the L1 paper's "Think for N tokens."
# convention; n_gold is interpolated per-row at build time and also stored in
# extra_info["n_gold"] for the L1 reward fns to consume at training time.
# NOTE: since the unified prompt (commit 97340a2) this line is appended as the
# LAST line of the instruction block, BEFORE the "Question i:" blocks — it is
# not a suffix at the end of the prompt. L1 checkpoints trained on parquets
# built before that change saw a different prompt layout and are NOT
# comparable to post-change runs.
L1_PROMPT_TEMPLATE = "Think for {n_gold} tokens."

# Per-dataset default n_max for L1 train/eval, matching the RESP_LEN table in
# chtc/train_ppo.sh / chtc/train_grpo.sh (gsm8k & svamp train with a 512-token
# response budget; math12k & math500 problems run longer and train with
# 1024). L1_N_MAX should equal the trained response budget -- see the
# "Assumes L1_N_MAX==RESP_LEN at dataset-build time" comment in train_ppo.sh.
# Used to auto-resolve --l1-n-max when the caller doesn't pass it explicitly.
DATASET_L1_DEFAULT_N_MAX = {
    "gsm8k": 512,
    "svamp": 512,
    "math12k": 1024,
    "math500": 1024,
}


# ---------- answer-extraction helpers (delegating to the scorer core) ----------

def _gsm8k_extract(answer_text: str) -> str:
    """GSM8K answers terminate with '#### N'. Delegates to the scorer core's
    extractor so builder and reward fns parse GTs identically."""
    return extract_gt_number(str(answer_text))


def _math_extract(solution_or_answer) -> str:
    """For MATH-style entries: prefer last \\boxed{}, fall back to raw answer field."""
    s = str(solution_or_answer)
    box = last_boxed_inner(s)
    if box:
        # MATH answers are sometimes pure numbers, sometimes LaTeX expressions.
        # For our reward fn (which uses math_verify with last-boxed fallback)
        # we just need the boxed *content*.
        return box.strip()
    return s.strip()


# ---------- adapter registry ----------

ADAPTERS = {
    "gsm8k": {
        "data_source": "openai/gsm8k",
        "hf_id": ("openai/gsm8k", "main"),
        "splits": ["train", "test"],
        "question_fn":   lambda ex: ex["question"],
        "answer_fn":     lambda ex: _gsm8k_extract(ex["answer"]),
        "raw_answer_fn": lambda ex: ex["answer"],
    },
    "math12k": {
        "data_source": "hiyouga/math12k",
        "hf_id": ("hiyouga/math12k", None),
        "splits": ["train", "test"],
        # math12k columns vary across mirrors; defensive lookups.
        "question_fn":   lambda ex: ex.get("problem") or ex.get("question") or "",
        "answer_fn":     lambda ex: _math_extract(ex.get("solution") or ex.get("answer", "")),
        "raw_answer_fn": lambda ex: ex.get("solution") or ex.get("answer", ""),
    },
    "math500": {
        "data_source": "HuggingFaceH4/MATH-500",
        "hf_id": ("HuggingFaceH4/MATH-500", None),
        "splits": ["test"],
        "question_fn":   lambda ex: ex["problem"],
        "answer_fn":     lambda ex: ex.get("answer") or _math_extract(ex.get("solution", "")),
        "raw_answer_fn": lambda ex: ex.get("solution") or ex.get("answer", ""),
    },
    "svamp": {
        "data_source": "ChilleD/SVAMP",
        "hf_id": ("ChilleD/SVAMP", None),
        "splits": ["train", "test"],
        # SVAMP has separate Body (context) and Question (the actual question);
        # combine them so the prompt has the full word problem.
        "question_fn":   lambda ex: (
            f"{ex.get('Body', '') or ex.get('body', '')} "
            f"{ex.get('Question', '') or ex.get('question', '')}"
        ).strip(),
        "answer_fn":     lambda ex: str(ex.get("Answer", ex.get("answer", ""))),
        "raw_answer_fn": lambda ex: str(ex.get("Answer", ex.get("answer", ""))),
    },
}


# ---------- builders ----------

def build_single(
    dataset_name: str,
    split: str,
    out_path: Path,
    *,
    l1_augment: bool = False,
    l1_n_min: int = 64,
    l1_n_max: int = 512,
    l1_seed: int = 0,
) -> int:
    """Build single-format parquet for a dataset/split.

    If l1_augment=True, each row's instruction block gains the final line
    "Think for N tokens." where N ~ U[l1_n_min, l1_n_max], and N is stored in
    extra_info["n_gold"] for the L1 reward fns to read at training time.
    The L1 RNG is seeded with (l1_seed, split) so prep is deterministic and
    cross-seed runs see different N samples when l1_seed varies.
    """
    adapter = ADAPTERS[dataset_name]
    hf_id, hf_cfg = adapter["hf_id"]

    print(f"==> loading {hf_id} (config={hf_cfg!r}) split={split}", flush=True)
    ds = datasets.load_dataset(hf_id, hf_cfg, split=split) if hf_cfg \
         else datasets.load_dataset(hf_id, split=split)
    print(f"    rows: {len(ds)}  columns: {list(ds.column_names)}", flush=True)
    if len(ds) > 0:
        print(f"    sample-row keys: {list(ds[0].keys())}", flush=True)

    # random.Random in py3.12 only accepts {None, int, float, str, bytes, bytearray}.
    # Stringify the (seed, split, dataset) compound key so different splits /
    # datasets get distinct n_gold sequences while staying deterministic.
    rng = random.Random(f"l1::{l1_seed}::{split}::{dataset_name}") if l1_augment else None
    if l1_augment:
        print(f"    L1-augment ON: n_gold ~ U[{l1_n_min}, {l1_n_max}], "
              f"instruction line={L1_PROMPT_TEMPLATE!r}", flush=True)

    rows: list[dict] = []
    skipped = 0
    for idx, ex in enumerate(ds):
        try:
            question = _sanitize_text(str(adapter["question_fn"](ex)).strip())
            ground_truth = str(adapter["answer_fn"](ex)).strip()
            raw_answer = str(adapter["raw_answer_fn"](ex))
        except Exception:
            skipped += 1
            continue
        if not question or not ground_truth:
            skipped += 1
            continue

        extra_info = {
            "split": split,
            "index": idx,
            "answer": raw_answer,
            "question": question,
        }
        extra_instruction = ""
        if l1_augment:
            n_gold = rng.randint(l1_n_min, l1_n_max)
            extra_instruction = L1_PROMPT_TEMPLATE.format(n_gold=n_gold)
            extra_info["n_gold"] = n_gold
        prompt_content = build_prompt_content([question], extra_instruction=extra_instruction)

        rows.append({
            "data_source": adapter["data_source"],
            "prompt": [{"role": "user", "content": prompt_content}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": ground_truth},
            "extra_info": extra_info,
        })

    if skipped:
        print(f"    skipped {skipped} rows (missing question/answer)", flush=True)

    if l1_augment and rows:
        ngs = [r["extra_info"]["n_gold"] for r in rows]
        print(
            f"    L1 n_gold materialized: min={min(ngs)} max={max(ngs)} "
            f"mean={sum(ngs) / len(ngs):.1f}  (requested range [{l1_n_min}, {l1_n_max}], "
            f"seed={l1_seed})",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_ds = datasets.Dataset.from_list(rows)
    out_ds.to_parquet(str(out_path))
    print(f"    wrote {len(rows)} rows -> {out_path}", flush=True)
    return len(rows)


def default_budget_sweep(n_min: int, n_max: int) -> list[int]:
    """Doubling sweep from n_min to n_max inclusive (e.g. 64,128,256,512).

    Mirrors the L1 paper's {512,1024,2048,3600}-style accuracy-vs-budget
    sweep (arxiv 2503.04697, §4 "Evaluation Protocol"), but scaled to THIS
    dataset's trained range instead of the paper's own -- the paper trained
    with n_max=4000, our datasets train with much smaller ceilings (see
    DATASET_L1_DEFAULT_N_MAX). Sweeping past a checkpoint's trained n_max
    would test it fully out-of-distribution, so the sweep stops at n_max.
    """
    budgets = []
    b = n_min
    while b < n_max:
        budgets.append(b)
        b *= 2
    if not budgets or budgets[-1] != n_max:
        budgets.append(n_max)
    return budgets


def build_single_fixed_budgets(
    dataset_name: str,
    split: str,
    out_dir: Path,
    budgets: list[int],
) -> dict[int, int]:
    """Build one fixed-target-length parquet per entry in `budgets`.

    Every row in a given output file gets the SAME n_gold (no per-row
    sampling) -- this is what the L1 paper's eval protocol actually does: a
    full eval pass over one such file yields one (target_length, accuracy)
    point; the collection of points across `budgets` is the accuracy-vs-
    budget curve (paper's Figure 2). This is distinct from build_single's
    l1_augment mode, which samples n_gold ~ U[n_min, n_max] per row -- that
    shape is right for TRAINING (so the policy learns to hit any length in
    the range) but wrong for reproducing the paper's per-budget accuracy
    numbers, since a mixed-budget test set can't be attributed to one point
    on the x-axis.

    Output: out_dir / f"test_T{budget}.parquet" for each budget.
    Returns {budget: n_rows_written}.
    """
    adapter = ADAPTERS[dataset_name]
    hf_id, hf_cfg = adapter["hf_id"]

    print(f"==> loading {hf_id} (config={hf_cfg!r}) split={split} "
          f"for fixed-budget eval sweep {budgets}", flush=True)
    ds = datasets.load_dataset(hf_id, hf_cfg, split=split) if hf_cfg \
         else datasets.load_dataset(hf_id, split=split)

    examples: list[tuple[int, str, str, str]] = []
    skipped = 0
    for idx, ex in enumerate(ds):
        try:
            question = _sanitize_text(str(adapter["question_fn"](ex)).strip())
            ground_truth = str(adapter["answer_fn"](ex)).strip()
            raw_answer = str(adapter["raw_answer_fn"](ex))
        except Exception:
            skipped += 1
            continue
        if not question or not ground_truth:
            skipped += 1
            continue
        examples.append((idx, question, ground_truth, raw_answer))
    if skipped:
        print(f"    skipped {skipped} rows (missing question/answer)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[int, int] = {}
    for budget in budgets:
        rows = []
        for idx, question, ground_truth, raw_answer in examples:
            prompt_content = build_prompt_content(
                [question],
                extra_instruction=L1_PROMPT_TEMPLATE.format(n_gold=budget),
            )
            rows.append({
                "data_source": adapter["data_source"],
                "prompt": [{"role": "user", "content": prompt_content}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": raw_answer,
                    "question": question,
                    "n_gold": budget,
                },
            })
        out_path = out_dir / f"test_T{budget}.parquet"
        datasets.Dataset.from_list(rows).to_parquet(str(out_path))
        print(f"    budget={budget:>5}  wrote {len(rows)} rows -> {out_path}", flush=True)
        counts[budget] = len(rows)

    return counts


def _sanitize_text(text) -> str:
    """Normalize curly quotes to ASCII. Applied to question text in BOTH
    builders so single and quiz parquets carry byte-identical questions —
    a curly-vs-straight apostrophe tokenizes differently and would ride
    along as a hidden variable in single-vs-quiz format comparisons.
    (build_quiz re-applies it defensively for parquets built pre-fix.)"""
    if text is None:
        return ""
    text = str(text)
    for smart, plain in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"')):
        text = text.replace(smart, plain)
    return text.strip()


def build_quiz(input_parquet: Path, output_parquet: Path) -> int:
    """Build matched-quiz parquet from a single-format parquet.

    Groups consecutive single rows into quizzes of QUIZ_SIZE and emits the
    same unified prompt as build_single, just with N question blocks. Clean
    question text is read from extra_info["question"] (written by
    build_single), so this never parses/strips the prompt string itself.
    Incomplete trailing groups are dropped.
    """
    import pandas as pd

    df = pd.read_parquet(input_parquet)
    num_quizzes = len(df) // QUIZ_SIZE

    quizzes = []
    for quiz_idx in range(num_quizzes):
        rows = [df.iloc[quiz_idx * QUIZ_SIZE + j] for j in range(QUIZ_SIZE)]
        original_indices = list(range(quiz_idx * QUIZ_SIZE, (quiz_idx + 1) * QUIZ_SIZE))

        questions = [_sanitize_text(dict(r["extra_info"])["question"]) for r in rows]
        answers = [dict(r["extra_info"]).get("answer", "") for r in rows]
        ground_truths = [dict(r["reward_model"]).get("ground_truth", "") for r in rows]

        # Derive data_source from the source rows; suffixing with
        # "_quiz_matched" keeps quiz metrics separate from single-run metrics
        # in verl's val-core/<data_source>/... naming.
        sources = {str(r["data_source"]) for r in rows if r.get("data_source")}
        data_source = (
            f"{sources.pop()}_quiz_matched" if len(sources) == 1
            else "openai/gsm8k_quiz_matched"
        )

        quizzes.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": build_prompt_content(questions)}],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truths": ground_truths,
                # JSON-encoded list for verl main_ppo compatibility.
                "ground_truth": json.dumps(ground_truths),
            },
            "extra_info": {
                "answers": answers,
                "ground_truths": ground_truths,
                "num_questions": QUIZ_SIZE,
                "original_indices": original_indices,
                "quiz_index": quiz_idx,
                "questions": questions,
            },
        })

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    quiz_df = pd.DataFrame(quizzes)
    quiz_df.to_parquet(str(output_parquet), index=False)

    mapping = {
        "total_original_questions": len(df),
        "total_quizzes": len(quiz_df),
        "questions_per_quiz": QUIZ_SIZE,
        "questions_not_included": len(df) % QUIZ_SIZE,
        "quiz_to_original_indices": {
            f"quiz_{i}": quizzes[i]["extra_info"]["original_indices"]
            for i in range(len(quizzes))
        },
    }
    with open(output_parquet.parent / "question_mapping.json", "w") as f:
        json.dump(mapping, f, indent=2)

    print(f"    wrote {len(quiz_df)} quizzes -> {output_parquet}", flush=True)
    return len(quiz_df)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__ or "")
    p.add_argument("--dataset", required=True, choices=list(ADAPTERS.keys()))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=None,
                   help="Override splits (default: dataset-specific, e.g. test only for MATH-500)")
    p.add_argument("--no-quiz", action="store_true",
                   help="Build only single-format parquets; skip quiz construction")
    p.add_argument("--l1-augment", action="store_true",
                   help="Augment each single-format prompt with 'Think for N tokens.' "
                        "and add extra_info.n_gold for the L1 reward fns. "
                        "Implies --no-quiz (L1 is single-only by design).")
    p.add_argument("--l1-n-min", type=int, default=64,
                   help="Lower bound (inclusive) for n_gold sampling (default: 64)")
    p.add_argument("--l1-n-max", type=int, default=None,
                   help="Upper bound (inclusive) for n_gold sampling. Default: "
                        "dataset-specific, matching the trained RESP_LEN in "
                        "train_ppo.sh/train_grpo.sh (512 for gsm8k/svamp, 1024 for "
                        "math12k/math500 -- see DATASET_L1_DEFAULT_N_MAX).")
    p.add_argument("--l1-seed", type=int, default=0,
                   help="Seed for the n_gold sampler (default: 0; vary per training seed "
                        "if you want N samples to differ across seeds)")
    p.add_argument("--l1-eval-budgets", type=int, nargs="+", default=None,
                   help="TEST split only: also build one fixed-n_gold parquet per "
                        "budget (test_T<budget>.parquet), for the paper-style "
                        "accuracy-vs-budget eval sweep (arxiv 2503.04697 Fig. 2). "
                        "Default: doubling sweep from --l1-n-min to --l1-n-max "
                        "(e.g. 64,128,256,512). Ignored unless --l1-augment is set.")
    args = p.parse_args()

    if args.l1_augment and args.l1_n_max is None:
        args.l1_n_max = DATASET_L1_DEFAULT_N_MAX.get(args.dataset, 512)
        print(f"==> --l1-n-max not set; defaulting to {args.l1_n_max} "
              f"for dataset={args.dataset!r}", flush=True)

    if args.l1_augment and args.l1_n_min > args.l1_n_max:
        sys.exit(f"ERROR: --l1-n-min ({args.l1_n_min}) > --l1-n-max ({args.l1_n_max})")

    adapter = ADAPTERS[args.dataset]
    splits = args.splits or adapter["splits"]

    out_dir = Path(args.out_dir).resolve()
    single_dir = out_dir / "single"
    quiz_dir = out_dir / "quiz"
    single_dir.mkdir(parents=True, exist_ok=True)
    build_quiz_flag = not args.no_quiz and not args.l1_augment
    if build_quiz_flag:
        quiz_dir.mkdir(parents=True, exist_ok=True)
    if args.l1_augment and not args.no_quiz:
        print("==> --l1-augment is set: skipping quiz build (L1 is single-only)", flush=True)

    summary: dict = {
        "dataset": args.dataset,
        "l1_augment": args.l1_augment,
        "l1_n_min": args.l1_n_min if args.l1_augment else None,
        "l1_n_max": args.l1_n_max if args.l1_augment else None,
        "l1_seed":  args.l1_seed if args.l1_augment else None,
        "splits": {},
    }
    for split in splits:
        print(f"\n=== {args.dataset}/{split} ===")
        single_pq = single_dir / f"{split}.parquet"
        n_single = build_single(
            args.dataset, split, single_pq,
            l1_augment=args.l1_augment,
            l1_n_min=args.l1_n_min,
            l1_n_max=args.l1_n_max,
            l1_seed=args.l1_seed,
        )
        summary["splits"][split] = {"single": n_single}
        if build_quiz_flag:
            quiz_pq = quiz_dir / f"{split}.parquet"
            print(f"==> building quiz: {quiz_pq}", flush=True)
            n_quiz = build_quiz(single_pq, quiz_pq)
            summary["splits"][split]["quiz"] = n_quiz

        if args.l1_augment and split == "test":
            budgets = args.l1_eval_budgets or default_budget_sweep(args.l1_n_min, args.l1_n_max)
            print(f"==> building fixed-budget eval sweep for split={split}: budgets={budgets}",
                  flush=True)
            budget_counts = build_single_fixed_budgets(args.dataset, split, single_dir, budgets)
            summary["splits"][split]["l1_eval_budgets"] = budget_counts

    print("\n==> summary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

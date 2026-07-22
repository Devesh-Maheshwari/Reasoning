#!/usr/bin/env python3
"""Compute per-prompt eval metrics from a rollout parquet.

Used by chtc/eval.sh after rollout to capture both accuracy AND
response-length distribution, so we can do paired per-prompt
comparisons across models (e.g. "does π_quiz output fewer tokens than
π_single on the same single-Q prompt?").

Inputs:
    rollout.parquet   the file `verl.trainer.main_generation_server` wrote.
                      Must contain columns: prompt, responses, reward_model,
                      extra_info.

Outputs (next to the parquet):
    <basename>_metrics.json   summary: accuracy + length distribution
    <basename>_per_prompt.csv per-prompt rows for downstream paired analysis

Variants:
    --variant single   single-question test set (1 ground truth per row).
    --variant quiz     matched quiz test set (N ground truths per row).

Scoring imports the SAME core the training rewards use
(src/dynamic_reasoning/rewards/_core.py), so training and eval numbers come
from one implementation. Per-row strategy tags land in the CSV; aggregate
fallback counts land in the metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev

# A model trained on the QUIZ format, evaluated on a SINGLE question, tends to
# answer the asked question and then HALLUCINATE "Question 2:", "Question 3:" …
# inventing and solving new problems until the token cap. Left whole, that
# inflates the length metric AND buries the real answer under a later box that
# whole-response (last-box) scoring then grades — so a correct answer reads as
# wrong. For the single variant we cut the response at the first such
# hallucinated "Question N" (N>=2) marker before measuring length and scoring,
# so both reflect only the answer to the question that was actually asked.
# This is a no-op for the base model and single-trained models (they never emit
# a "Question 2+" marker — verified 0/500 on both), so their metrics are
# unchanged; only the quiz-trained model on single is affected.
_HALLUC_Q_RE = re.compile(r"\bQuestion\s*(\d+)\b")


def _truncate_at_hallucinated_question(response: str) -> str:
    """Return the response up to (not including) the first "Question N" marker
    with N>=2; the full response if there is none."""
    for m in _HALLUC_Q_RE.finditer(response):
        try:
            if int(m.group(1)) >= 2:
                return response[:m.start()]
        except ValueError:
            continue
    return response


def _to_text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, list):
        return str(x[0]) if x else ""
    return str(x)


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _load_tokenizer(name: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"):
    """Best-effort tokenizer for token-count metric. Returns None on failure."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:
        print(f"[warn] tokenizer load failed ({e}); falling back to char count only",
              flush=True)
        return None


# Scoring: the SAME core used by the training rewards
# (src/dynamic_reasoning/rewards/_core.py) — no separate eval implementation,
# so training and eval cannot drift. _core depends only on math-verify (via
# the guarded _mv_safe pool), not on verl.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dynamic_reasoning.rewards import _core  # noqa: E402


def _score_single(response: str, ground_truth: str) -> tuple[bool, str, str]:
    """Return (correct, predicted_str, strategy)."""
    q = _core.score_questions(response, [str(ground_truth)], tag="eval-single")[0]
    return q.score > 0.5, q.pred or "", q.strategy


def _score_quiz(response: str, ground_truths: list) -> tuple[int, list[tuple[str, str, bool, str]]]:
    """Return (n_correct, per_q list of (pred, gt_raw, correct, strategy))."""
    qscores = _core.score_questions(
        response, [str(g) for g in ground_truths], tag="eval-quiz")
    per_q = [(q.pred or "", str(gt), q.score > 0.5, q.strategy)
             for q, gt in zip(qscores, ground_truths)]
    return sum(1 for q in qscores if q.score > 0.5), per_q


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__ or "")
    p.add_argument("rollout_parquet", help="Path to verl rollout parquet")
    p.add_argument("--variant", choices=["single", "quiz"], required=True)
    p.add_argument("--out-dir", default=None,
                   help="Where to write _metrics.json + _per_prompt.csv (default: alongside parquet)")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-Math-1.5B-Instruct",
                   help="HF tokenizer name for token-count metric (best-effort)")
    args = p.parse_args()

    import pandas as pd  # imported here so script imports work without pandas

    rollout = Path(args.rollout_parquet).resolve()
    if not rollout.is_file():
        print(f"ERROR: {rollout} not found", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else rollout.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = rollout.stem
    json_out = out_dir / f"{base}_metrics.json"
    csv_out = out_dir / f"{base}_per_prompt.csv"

    print(f"==> loading {rollout}", flush=True)
    df = pd.read_parquet(rollout)
    print(f"    rows: {len(df)}", flush=True)

    tok = _load_tokenizer(args.tokenizer)

    rows: list[dict] = []
    char_lens: list[int] = []
    tok_lens: list[int] = []
    n_correct_total = 0
    n_questions_total = 0

    for idx, row in df.iterrows():
        response = _to_text(row["responses"])
        # Single variant: strip any hallucinated "Question 2+" tail so length
        # and scoring reflect only the answer to the asked question (no-op for
        # models that don't hallucinate extra questions). Quiz variant keeps
        # the whole response — its N questions are expected.
        if args.variant == "single":
            response = _truncate_at_hallucinated_question(response)
        char_len = len(response)
        tok_len = len(tok.encode(response, add_special_tokens=False)) if tok else None
        char_lens.append(char_len)
        if tok_len is not None:
            tok_lens.append(tok_len)

        if args.variant == "single":
            gt = _to_text(row["reward_model"]["ground_truth"]) \
                 if isinstance(row["reward_model"], dict) else _to_text(row["reward_model"])
            ok, pred, strategy = _score_single(response, gt)
            rows.append({
                "idx": idx,
                "char_len": char_len,
                "token_len": tok_len,
                "predicted": pred,
                "ground_truth": gt,
                "correct": int(ok),
                "strategy": strategy,
            })
            n_correct_total += int(ok)
            n_questions_total += 1
        else:  # quiz
            ei = row["extra_info"]
            if hasattr(ei, "tolist"):
                ei = ei.tolist()
            gts: list = []
            if isinstance(ei, dict):
                gts_raw = ei.get("ground_truths")
                if gts_raw is not None:
                    # numpy array, list, or pd.Series — `list(...)` works on all
                    gts = list(gts_raw)
            # also try reward_model.ground_truths (legacy)
            if not gts:
                rm = row.get("reward_model", {})
                if hasattr(rm, "tolist"):
                    rm = rm.tolist()
                if isinstance(rm, dict):
                    rm_gts = rm.get("ground_truths")
                    if rm_gts is not None:
                        gts = list(rm_gts)
            n_correct, per_q = _score_quiz(response, gts)
            rows.append({
                "idx": idx,
                "char_len": char_len,
                "token_len": tok_len,
                "n_correct": n_correct,
                "n_questions": len(gts),
                "per_q": json.dumps(per_q),   # (pred, gt, correct, strategy) per question
                "strategies": ";".join(p[3] for p in per_q),
            })
            n_correct_total += n_correct
            n_questions_total += len(gts)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(csv_out, index=False)
    print(f"==> wrote {csv_out}  ({len(out_df)} rows)", flush=True)

    def length_stats(xs: list) -> dict:
        if not xs:
            return {"n": 0}
        return {
            "n": len(xs),
            "mean": round(mean(xs), 2),
            "std": round(stdev(xs), 2) if len(xs) > 1 else 0.0,
            "min": min(xs),
            "max": max(xs),
            "p50": round(_quantile(xs, 0.50), 2),
            "p90": round(_quantile(xs, 0.90), 2),
            "p99": round(_quantile(xs, 0.99), 2),
        }

    metrics = {
        "rollout_parquet": str(rollout),
        "variant": args.variant,
        "n_rows": int(len(df)),
        "n_questions_total": int(n_questions_total),
        "n_correct_total": int(n_correct_total),
        "accuracy": round(n_correct_total / n_questions_total, 4) if n_questions_total else None,
        "char_length": length_stats(char_lens),
        "token_length": length_stats(tok_lens) if tok_lens else None,
        # How often each scoring strategy / fallback fired — the evidence for
        # pruning unused fallbacks (see rewards/_core.py docstring).
        "scoring_strategy_counts": _core.strategy_counters(),
    }
    json_out.write_text(json.dumps(metrics, indent=2))
    print(f"==> wrote {json_out}", flush=True)
    print(f"\n{json.dumps(metrics, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

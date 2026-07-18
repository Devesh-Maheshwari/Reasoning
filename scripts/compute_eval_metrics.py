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
    --variant single   GSM8K single-question test set (1319 prompts).
                       Scoring matches codebase/.../evaluate_gsm8k_rollout.sh
                       (verl.utils.reward_score.math_verify with our
                       multi-strategy fallback for last-\\boxed extraction).
    --variant quiz     GSM8K matched quiz test set (263 quizzes × 5 questions).
                       Scoring matches the multi-strategy quiz reward.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median, stdev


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


# Lazy-load math_verify. None => unavailable, fall back to numeric scoring
# (gives correct results on numeric GT like GSM8K but underscores LaTeX GT).
_MV_LOADED = False
_MV_FN = None


def _math_verify():
    global _MV_LOADED, _MV_FN
    if _MV_LOADED:
        return _MV_FN
    _MV_LOADED = True
    try:
        from verl.utils.reward_score.math_verify import compute_score as fn
        fn(r"\boxed{1}", "1")  # probe — fails fast if math-verify pkg missing
        _MV_FN = fn
        print("[compute_eval_metrics] using verl math_verify (LaTeX-aware)", flush=True)
    except Exception as e:
        _MV_FN = None
        print(f"[compute_eval_metrics] math_verify unavailable ({e}); "
              "falling back to numeric-only scoring — LaTeX GT will be undercounted",
              flush=True)
    return _MV_FN


# Reward computation — mirrors src/dynamic_reasoning/rewards/{single,quiz}.py
# but scoped to this script (no verl dependency required at analysis time).
import re

_BOXED_PREFIX = "\\boxed{"
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_GSM8K_FINAL_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")


def _last_boxed_inner(text: str) -> str | None:
    idx = text.rfind(_BOXED_PREFIX)
    if idx < 0:
        return None
    i = idx + len(_BOXED_PREFIX)
    depth = 1
    n = len(text)
    start = i
    while i < n and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def _all_boxed_inner(text: str) -> list[str]:
    out, n, i = [], len(text), 0
    while True:
        idx = text.find(_BOXED_PREFIX, i)
        if idx < 0:
            break
        j = idx + len(_BOXED_PREFIX)
        depth, start = 1, j
        while j < n and depth > 0:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[start:j])
                    j += 1
                    break
            j += 1
        else:
            j = idx + len(_BOXED_PREFIX)
        i = j if j > idx + len(_BOXED_PREFIX) else idx + len(_BOXED_PREFIX)
    return out


def _extract_pred(text: str) -> str:
    inner = _last_boxed_inner(text)
    if inner is None:
        return ""
    nums = _NUM_RE.findall(inner)
    return nums[0].replace(",", "") if nums else inner.strip()


def _extract_gt_number(answer_text: str) -> str:
    m = _GSM8K_FINAL_RE.search(answer_text)
    if m:
        return m.group(1).replace(",", "")
    nums = _NUM_RE.findall(answer_text)
    return nums[-1].replace(",", "") if nums else ""


def _is_match(pred: str, gt: str) -> bool:
    if not pred or not gt:
        return False
    try:
        return abs(float(pred) - float(gt)) < 1e-6
    except (ValueError, TypeError):
        return pred.strip() == gt.strip()


def _score_single(response: str, ground_truth: str) -> tuple[bool, str]:
    """Return (correct, predicted_str)."""
    pred = _extract_pred(response)
    mv = _math_verify()
    if mv is not None:
        try:
            # Mirror single.py: try full response first, then last-boxed slice.
            s = float(mv(response, ground_truth))
            if s < 0.5:
                last_idx = response.rfind("\\boxed{")
                if last_idx >= 0:
                    s = float(mv(response[last_idx:], ground_truth))
            return s > 0.5, pred
        except Exception:
            pass
    return _is_match(pred, str(ground_truth)), pred


def _score_quiz(response: str, ground_truths: list) -> tuple[int, list[tuple[str, str, bool]]]:
    """Return (n_correct, per_q list of (pred, gt_raw, correct))."""
    inners = _all_boxed_inner(response)
    per_q: list[tuple[str, str, bool]] = []
    n_correct = 0
    mv = _math_verify()
    for q_idx, gt_text in enumerate(ground_truths):
        gt_raw = str(gt_text)
        gt_num = _extract_gt_number(gt_raw)
        if q_idx < len(inners):
            inner = inners[q_idx]
            nums = _NUM_RE.findall(inner)
            pred = nums[0].replace(",", "") if nums else inner.strip()
        else:
            inner = None
            pred = ""
        ok = False
        if mv is not None and inner is not None:
            try:
                ok = float(mv(f"\\boxed{{{inner}}}", gt_raw)) > 0.5
            except Exception:
                pass
        if not ok:
            ok = _is_match(pred, gt_num)
        per_q.append((pred, gt_raw, ok))
        if ok:
            n_correct += 1
    return n_correct, per_q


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
        char_len = len(response)
        tok_len = len(tok.encode(response, add_special_tokens=False)) if tok else None
        char_lens.append(char_len)
        if tok_len is not None:
            tok_lens.append(tok_len)

        if args.variant == "single":
            gt = _to_text(row["reward_model"]["ground_truth"]) \
                 if isinstance(row["reward_model"], dict) else _to_text(row["reward_model"])
            ok, pred = _score_single(response, gt)
            rows.append({
                "idx": idx,
                "char_len": char_len,
                "token_len": tok_len,
                "predicted": pred,
                "ground_truth": gt,
                "correct": int(ok),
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
                "per_q": json.dumps(per_q),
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
    }
    json_out.write_text(json.dumps(metrics, indent=2))
    print(f"==> wrote {json_out}", flush=True)
    print(f"\n{json.dumps(metrics, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

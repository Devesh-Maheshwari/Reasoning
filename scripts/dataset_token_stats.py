#!/usr/bin/env python3
"""Token-length statistics for built datasets, per dataset x format x split.

Walks a datasets root (the same layout scripts/build_dataset.py +
chtc/prepare_data.sh produce) and, for every parquet it finds, reports
min / max / median / mean prompt-token counts.

Directory layout it understands (parent dir of the parquet's variant folder
is the dataset name; a "_l1" suffix on that name marks the L1-augmented build,
which is single-only):

    <root>/<dataset>/single/{train,test}.parquet        -> format "single"
    <root>/<dataset>/quiz/{train,test}.parquet          -> format "quiz"
    <root>/<dataset>_l1/single/{train,test}.parquet     -> format "single_l1"

Tokens are counted with the SAME tokenizer the reward fns use
(Qwen/Qwen2.5-Math-1.5B-Instruct) so the numbers line up with training-time
length penalties. If the tokenizer can't be loaded, it falls back to a
len(text)/3.5 char heuristic (same fallback as the reward code).

Each row's text is the concatenation of its prompt message contents. For quiz
datasets that means the whole 5-question prompt, which is what the model sees.

Usage:
    python scripts/dataset_token_stats.py --datasets-dir results/datasets
    python scripts/dataset_token_stats.py --datasets-dir /staging/$USER/datasets \
        --tokenizer Qwen/Qwen2.5-Math-1.5B-Instruct --json out.json
    # count response-budget target field instead (n_gold) for L1 sets:
    python scripts/dataset_token_stats.py --datasets-dir results/datasets --csv stats.csv
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_TOKENIZER = "Qwen/Qwen2.5-Math-1.5B-Instruct"


@lru_cache(maxsize=1)
def _tokenizer(name: str):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        print(f"[token_stats] loaded tokenizer {name} (vocab={len(tok)})", flush=True)
        return tok
    except Exception as e:  # noqa: BLE001
        print(f"[token_stats] tokenizer load failed ({e}); "
              f"falling back to len(text)/3.5", flush=True)
        return None


def _prompt_text(prompt: Any) -> str:
    """Concatenate the content of a prompt's chat messages into one string.

    `prompt` is stored as a list of {role, content} dicts (numpy array after a
    parquet round-trip). Be defensive about shapes.
    """
    if prompt is None:
        return ""
    # numpy array / list of message dicts
    try:
        msgs = list(prompt)
    except TypeError:
        return str(prompt)
    parts: list[str] = []
    for m in msgs:
        if isinstance(m, dict):
            parts.append(str(m.get("content", "")))
        else:
            content = getattr(m, "get", None)
            parts.append(str(m.get("content", "")) if content else str(m))
    return "\n".join(p for p in parts if p)


def _count_tokens(texts: list[str], tokenizer_name: str) -> list[int]:
    tok = _tokenizer(tokenizer_name)
    if tok is None:
        return [int(len(t) / 3.5) for t in texts]
    counts: list[int] = []
    # batch-encode in chunks to keep memory bounded on large splits
    CHUNK = 1000
    for i in range(0, len(texts), CHUNK):
        chunk = texts[i:i + CHUNK]
        try:
            enc = tok(chunk, add_special_tokens=False)["input_ids"]
            counts.extend(len(ids) for ids in enc)
        except Exception:  # noqa: BLE001
            counts.extend(int(len(t) / 3.5) for t in chunk)
    return counts


def _discover(root: Path) -> list[dict]:
    """Find every (dataset, format, split, path) under root.

    Returns a list of dicts sorted by (dataset, format, split).
    """
    found: list[dict] = []
    for variant_dir in sorted(root.glob("*/*/")):
        variant = variant_dir.name  # "single" or "quiz"
        if variant not in ("single", "quiz"):
            continue
        ds_dir_name = variant_dir.parent.name
        for pq in sorted(variant_dir.glob("*.parquet")):
            split = pq.stem  # "train" / "test"
            if variant == "single" and ds_dir_name.endswith("_l1"):
                dataset = ds_dir_name[:-len("_l1")]
                fmt = "single_l1"
            else:
                dataset = ds_dir_name
                fmt = variant
            found.append({
                "dataset": dataset,
                "format": fmt,
                "split": split,
                "path": pq,
            })
    found.sort(key=lambda r: (r["dataset"], r["format"], r["split"]))
    return found


def _stats(counts: list[int]) -> dict:
    if not counts:
        return {"n": 0, "min": None, "max": None, "median": None, "mean": None}
    return {
        "n": len(counts),
        "min": min(counts),
        "max": max(counts),
        "median": statistics.median(counts),
        "mean": round(statistics.fmean(counts), 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__ or "",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets-dir", required=True,
                   help="Root containing <dataset>/<format>/<split>.parquet")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                   help=f"HF tokenizer id (default: {DEFAULT_TOKENIZER})")
    p.add_argument("--field", choices=["prompt", "n_gold"], default="prompt",
                   help="prompt = tokenize prompt text (default); "
                        "n_gold = report the L1 target-budget field (no tokenizer)")
    p.add_argument("--json", help="Optional path to write full stats as JSON")
    p.add_argument("--csv", help="Optional path to write a flat CSV of the table")
    args = p.parse_args()

    root = Path(args.datasets_dir).resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: datasets dir not found: {root}")

    entries = _discover(root)
    if not entries:
        sys.exit(f"ERROR: no <dataset>/(single|quiz)/*.parquet found under {root}")

    print(f"==> scanning {root}  ({len(entries)} parquet file(s))\n", flush=True)

    rows: list[dict] = []
    for e in entries:
        df = pd.read_parquet(e["path"])
        if args.field == "n_gold":
            if "extra_info" not in df.columns:
                print(f"    [skip] {e['path'].name}: no extra_info column", flush=True)
                continue
            counts = [
                int(ei["n_gold"])
                for ei in df["extra_info"]
                if isinstance(ei, dict) and ei.get("n_gold") is not None
            ]
            if not counts:
                print(f"    [skip] {e['dataset']}/{e['format']}/{e['split']}: "
                      f"no n_gold values", flush=True)
                continue
        else:
            if "prompt" not in df.columns:
                print(f"    [skip] {e['path'].name}: no prompt column", flush=True)
                continue
            texts = [_prompt_text(pr) for pr in df["prompt"]]
            counts = _count_tokens(texts, args.tokenizer)

        st = _stats(counts)
        rows.append({
            "dataset": e["dataset"],
            "format": e["format"],
            "split": e["split"],
            **st,
        })

    # ---- pretty table ----
    headers = ["dataset", "format", "split", "n", "min", "max", "median", "mean"]
    widths = {h: len(h) for h in headers}
    for r in rows:
        for h in headers:
            widths[h] = max(widths[h], len(str(r[h])))
    fmt_row = "  ".join("{:<" + str(widths[h]) + "}" for h in headers)
    label = "n_gold" if args.field == "n_gold" else f"prompt tokens ({args.tokenizer})"
    print(f"Token stats — {label}\n")
    print(fmt_row.format(*headers))
    print(fmt_row.format(*["-" * widths[h] for h in headers]))
    for r in rows:
        print(fmt_row.format(*[str(r[h]) for h in headers]))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"datasets_dir": str(root), "field": args.field,
             "tokenizer": args.tokenizer, "rows": rows}, indent=2))
        print(f"\n==> wrote JSON -> {args.json}", flush=True)

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=headers).to_csv(args.csv, index=False)
        print(f"==> wrote CSV -> {args.csv}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

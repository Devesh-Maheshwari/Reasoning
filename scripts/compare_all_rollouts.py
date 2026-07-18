#!/usr/bin/env python3
"""Summarize accuracy + response-length across a whole eval batch.

Walks one or more root directories (e.g. evalutation_rollouts/ppo_qwin_gsm8k
and, once it exists, evalutation_rollouts/ppo_qwin_gsm8k_quiz), finds every
`eval-*` run dir containing a `rollout_<fmt>_metrics.json`
(written by scripts/compute_eval_metrics.py), and prints two separate
tables:

    1. accuracy        — one row per reward-variant tag, one column per seed
    2. avg response tokens (token_length.mean) — same shape

Run dir names are expected to follow the chtc/submit_eval_matrix.sh
convention:
    eval-<family>-base-<dataset>-<fmt>[-T<budget>]
    eval-<family>-<algo>-<tag>-s<seed>-<dataset>-<fmt>[-r<budget>|-T<budget>]

(-r<N> = response-length-cap override; -T<N> = L1 fixed n_gold budget on
test_T<N>.parquet. <dataset> may carry an _l1 suffix for the L1-augmented
"Think for N tokens." test sets.)

Usage:
    python scripts/compare_all_rollouts.py evalutation_rollouts/ppo_qwin_gsm8k
    python scripts/compare_all_rollouts.py \\
        evalutation_rollouts/ppo_qwin_gsm8k evalutation_rollouts/ppo_qwin_gsm8k_quiz \\
        --out-dir tables
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

_RUN_RE = re.compile(
    r"^eval-(?P<family>[a-z0-9]+)-"
    r"(?:base|(?P<algo>ppo|grpo)-(?P<tag>.+?)-s(?P<seed>\d+))-"
    r"(?P<dataset>[a-z0-9_]+)-(?P<fmt>single|quiz)"
    # budget suffix: -r<N> = response-length-cap override runs,
    #                -T<N> = L1 fixed n_gold budget runs (test_T<N>.parquet).
    # The letter is kept in the budget column so the two kinds stay distinct.
    r"(?:-(?P<budget>[rT]\d+))?$"
)


def _parse_run_dir(name: str) -> dict | None:
    m = _RUN_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["tag"] = d["tag"] or "base"
    d["seed"] = d["seed"] or "base"
    d["budget"] = d["budget"] or "default"
    return d


def _find_metrics(run_dir: Path, fmt: str) -> Path | None:
    p = run_dir / f"rollout_{fmt}_metrics.json"
    if p.is_file():
        return p
    # tolerate a differently-named single parquet's metrics file
    cands = list(run_dir.glob("rollout_*_metrics.json"))
    return cands[0] if cands else None


def collect(roots: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for root in roots:
        if not root.is_dir():
            print(f"[warn] root not found, skipping: {root}", file=sys.stderr)
            continue
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("eval-"):
                continue
            parsed = _parse_run_dir(run_dir.name)
            if parsed is None:
                print(f"[warn] unrecognized dir name, skipping: {run_dir.name}", file=sys.stderr)
                continue
            metrics_path = _find_metrics(run_dir, parsed["fmt"])
            if metrics_path is None:
                print(f"[warn] no metrics json in {run_dir}, skipping", file=sys.stderr)
                continue
            m = json.loads(metrics_path.read_text())
            tok = m.get("token_length") or {}
            rows.append({
                "root": root.name,
                "run_dir": run_dir.name,
                **parsed,
                "n_correct": m.get("n_correct_total"),
                "n_questions": m.get("n_questions_total"),
                "accuracy": m.get("accuracy"),
                "avg_response_tokens": tok.get("mean"),
                "p90_response_tokens": tok.get("p90"),
                "max_response_tokens": tok.get("max"),
            })
    return rows


def _fmt_cell(v, digits=4):
    return "" if v is None else f"{v:.{digits}f}"


def _print_table(rows: list[dict], value_key: str, title: str, digits: int, out_csv: Path | None):
    seeds = sorted({r["seed"] for r in rows if r["seed"] != "base"}, key=lambda s: int(s))
    columns = (["base"] if any(r["seed"] == "base" for r in rows) else []) + seeds

    # group by (dataset, fmt, budget, tag) -> {seed: value}
    groups: dict[tuple, dict[str, float]] = {}
    for r in rows:
        key = (r["dataset"], r["fmt"], r["budget"], r["tag"])
        groups.setdefault(key, {})[r["seed"]] = r[value_key]

    print(f"\n=== {title} ===")
    header = ["dataset", "fmt", "budget", "tag"] + columns + ["mean", "std"]
    widths = [max(len(h), 8) for h in header]
    print("  " + " | ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  " + "-+-".join("-" * w for w in widths))

    def _budget_sort_key(key):
        dataset, fmt, budget, tag = key
        # natural-sort budgets: "default" first, then r/T budgets by kind+value
        # (so T64 < T128 < T512 instead of lexical T128 < T512 < T64)
        m = re.match(r"([rT])(\d+)$", budget)
        budget_key = (0, "", 0) if budget == "default" else \
                     (1, m.group(1), int(m.group(2))) if m else (2, budget, 0)
        return (dataset, fmt, budget_key, tag)

    csv_lines = [",".join(header)]
    for key in sorted(groups, key=_budget_sort_key):
        dataset, fmt, budget, tag = key
        vals_by_seed = groups[key]
        seed_vals = [vals_by_seed[s] for s in seeds if s in vals_by_seed and vals_by_seed[s] is not None]
        row_cells = [dataset, fmt, budget, tag]
        for c in columns:
            v = vals_by_seed.get(c)
            row_cells.append(_fmt_cell(v, digits))
        row_cells.append(_fmt_cell(mean(seed_vals), digits) if seed_vals else "")
        row_cells.append(_fmt_cell(stdev(seed_vals), digits) if len(seed_vals) > 1 else "")
        print("  " + " | ".join(str(c).ljust(w) for c, w in zip(row_cells, widths)))
        csv_lines.append(",".join(str(c) for c in row_cells))

    if out_csv is not None:
        out_csv.write_text("\n".join(csv_lines) + "\n")
        print(f"  wrote {out_csv}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", help="one or more eval-batch root directories")
    p.add_argument("--out-dir", default=None,
                   help="if set, write accuracy.csv and avg_response_tokens.csv here")
    args = p.parse_args()

    roots = [Path(r) for r in args.roots]
    rows = collect(roots)
    if not rows:
        sys.exit("ERROR: no eval-* run dirs with metrics json found under the given root(s)")

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    _print_table(
        rows, "accuracy", "Accuracy (fraction correct)", digits=4,
        out_csv=(out_dir / "accuracy.csv") if out_dir else None,
    )
    _print_table(
        rows, "avg_response_tokens", "Avg response length (tokens)", digits=1,
        out_csv=(out_dir / "avg_response_tokens.csv") if out_dir else None,
    )

    print(f"\n({len(rows)} run dirs summarized across {len(roots)} root(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())

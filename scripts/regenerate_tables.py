#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regenerate_tables.py -- rebuild the statistical tables from the raw seed-level CSVs.

No simulation is run. The statistics code is executed VERBATIM from the
notebook code/TIE_benchmark_30seeds_v4_7D.ipynb (cells "CELL 2", "CELL 3",
"CELL 8", "CELL 9"), so this script cannot drift from what produced the paper.

Inputs
  results/main/benchmark_v4_7d_results.csv   (120 runs: 4 strategies x 30 seeds)
  data/raw/trace_dataset_7D_steady_v5.csv    (prior dataset, for the surrogate table)

Outputs (written to results/regenerated/, then compared with results/tables/)
  table_success_strict.csv      strict-valid success rate + Clopper-Pearson 95% CI
  table_mcnemar.csv             pairwise exact McNemar tests (+ Cochran Q printed)
  table_pairwise.csv            Wilcoxon signed-rank, Holm-adjusted, rank-biserial r
  table_bootstrap.csv           bootstrap 95% CI of the median (10 000 resamples, seed 42)
  table_paired_bootstrap.csv    paired bootstrap CI of median difference vs Proxy BO
  table_surrogate_validation.csv  leakage-proof repeated 5-fold CV (skip with --no-surrogate)

Usage (from the repository root)
  python scripts/regenerate_tables.py
  python scripts/regenerate_tables.py --no-surrogate     # statistics only, ~10 s
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "code", "TIE_benchmark_30seeds_v4_7D.ipynb")
RESULTS = os.path.join(ROOT, "results", "main", "benchmark_v4_7d_results.csv")
DATASET = os.path.join(ROOT, "data", "raw", "trace_dataset_7D_steady_v5.csv")
SHIPPED = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(ROOT, "results", "regenerated")


def cell_source(nb, title):
    """Return the code cell that follows the markdown header `title`."""
    cells = nb["cells"]
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).strip().startswith("## " + title):
            return "".join(cells[i + 1]["source"])
    raise KeyError(f"notebook cell '{title}' not found")


def compare(name):
    a = pd.read_csv(os.path.join(OUT, name))
    b = pd.read_csv(os.path.join(SHIPPED, name))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "SHAPE DIFFERS"
    worst = 0.0
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            d = np.nanmax(np.abs(a[col].values - b[col].values)) if len(a) else 0.0
            worst = max(worst, float(d))
        elif not (a[col].astype(str) == b[col].astype(str)).all():
            return f"text differs in column '{col}'"
    return "identical" if worst == 0 else f"max abs diff {worst:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-surrogate", action="store_true",
                    help="skip table_surrogate_validation.csv (needs scikit-learn, ~1-3 min)")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    shutil.copy(RESULTS, os.path.join(OUT, "benchmark_v4_7d_results.csv"))
    with open(NB, encoding="utf-8") as f:
        nb = json.load(f)

    ns = {"np": np, "pd": pd, "os": os,
          "PATHS": {"output_dir": OUT, "dataset": DATASET}}
    exec(cell_source(nb, "CELL 2"), ns)   # frozen protocol constants (seeds, bounds)
    exec(cell_source(nb, "CELL 3"), ns)   # core functions (safe_float, load_dataset, ...)
    exec(cell_source(nb, "CELL 8"), ns)   # Phase C: statistics -> 5 tables
    made = ["table_success_strict.csv", "table_mcnemar.csv", "table_pairwise.csv",
            "table_bootstrap.csv", "table_paired_bootstrap.csv"]

    if not args.no_surrogate:
        dt, pcols, tcols, lcols, ms = ns["load_dataset"]()
        ns["dt"] = dt
        exec(cell_source(nb, "CELL 9"), ns)  # Phase C2: surrogate validation
        made.append("table_surrogate_validation.csv")

    os.remove(os.path.join(OUT, "benchmark_v4_7d_results.csv"))
    print("\n" + "=" * 70 + "\n  Regenerated vs. shipped (results/tables/)\n" + "=" * 70)
    for name in made:
        print(f"  {name:34s} {compare(name)}")
    print(f"\n  Regenerated files: {OUT}")


if __name__ == "__main__":
    sys.exit(main())

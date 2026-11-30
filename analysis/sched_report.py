"""Summarize scheduler runs (one or more seeds).

Usage: python analysis/sched_report.py data/tsched_seed1 data/tsched_seed2 ...
Averages summary.csv across the given directories and shows each strategy relative to
sequential. Lower is better for every timing column; utilization (thread-budget runs only)
is higher-is-better and is printed separately.
"""
import sys
from pathlib import Path

import pandas as pd

dirs = sys.argv[1:] or ["data/sched"]
frames = []
for d in dirs:
    s = pd.read_csv(Path(d) / "summary.csv")
    s["run"] = d
    frames.append(s)
all_runs = pd.concat(frames)

cols = ["makespan_s", "mean_wait_s", "mean_turnaround_s", "max_turnaround_s", "mean_slowdown", "max_slowdown"]
order = list(dict.fromkeys(all_runs["strategy"]))
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

for block, g in all_runs.groupby("block"):
    mean = g.groupby("strategy")[cols].mean().loc[order]
    std = g.groupby("strategy")[cols].std().loc[order] if len(dirs) > 1 else None
    print(f"\n=== block {block}: mean over {len(dirs)} run(s) ===")
    print(mean)
    if std is not None:
        print("\nstd across runs:")
        print(std)
    rel = mean / mean.loc["sequential"] if "sequential" in mean.index else None
    if rel is not None:
        print("\nrelative to sequential (1.0 = same, <1 better):")
        print(rel)
    if "utilization" in g.columns:
        util = g.groupby("strategy")[["utilization", "peak_threads"]].mean().loc[order]
        cap = int(g["capacity"].iloc[0]) if "capacity" in g.columns else None
        print(f"\nthread utilization (time-averaged share of capacity {cap}) and peak admitted threads:")
        print(util)
    print("\nbest strategy per metric:")
    for c in cols:
        print(f"  {c:20s} {mean[c].idxmin()}")

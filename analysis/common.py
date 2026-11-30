"""Shared loading and regret helpers for the block-size analysis."""
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES = [64, 128, 256, 512]
DEFAULT_BLOCK = 256
GROUP = ["kernel_a", "kernel_b", "size"]


def load(data_dir="data"):
    d = Path(data_dir)
    pairs = pd.read_csv(d / "pairs.csv")
    feats = pd.read_csv(d / "features.csv")
    solo = pd.read_csv(d / "solo.csv")
    return pairs, feats, solo


def snap(block, candidates=CANDIDATES):
    """Nearest candidate block size (ties go to the smaller one)."""
    return min(candidates, key=lambda c: (abs(c - block), c))


def add_regret(pairs):
    """regret = concurrent_ms / best concurrent_ms within the (pair, size) group."""
    p = pairs.copy()
    p["oracle_ms"] = p.groupby(GROUP)["concurrent_ms"].transform("min")
    p["regret"] = p["concurrent_ms"] / p["oracle_ms"]
    return p


def summarize(regrets):
    r = np.asarray(regrets, dtype=float)
    return {
        "groups": len(r),
        "mean_regret": r.mean(),
        "geomean_regret": float(np.exp(np.log(r).mean())),
        "worst_regret": r.max(),
        "within_5pct": float((r <= 1.05).mean()),
    }


def regret_of_choice(pairs, choose):
    """Regret per (pair,size) group for a policy `choose(group_key) -> (block_a, block_b)`."""
    out = {}
    for key, grp in pairs.groupby(GROUP):
        ba, bb = choose(key)
        row = grp[(grp.block_a == ba) & (grp.block_b == bb)]
        if row.empty:
            raise KeyError(f"no measurement for {key} at blocks ({ba},{bb})")
        out[key] = float(row["regret"].iloc[0])
    return out

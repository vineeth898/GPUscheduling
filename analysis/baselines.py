"""Baselines: default 256/256, per-kernel occupancy API, exhaustive optimum.

Usage: python analysis/baselines.py [--data data]
"""
import argparse

import pandas as pd

from common import DEFAULT_BLOCK, add_regret, load, regret_of_choice, snap, summarize


def run_baselines(pairs, feats):
    occ = feats.set_index(["kernel", "size"])["occ_block"]

    policies = {
        "default_256_256": lambda k: (snap(DEFAULT_BLOCK), snap(DEFAULT_BLOCK)),
        # cudaOccupancyMaxPotentialBlockSize per kernel, snapped to the sweep grid
        "occupancy_api": lambda k: (snap(occ[(k[0], k[2])]), snap(occ[(k[1], k[2])])),
    }
    rows = {}
    for name, policy in policies.items():
        rows[name] = summarize(list(regret_of_choice(pairs, policy).values()))
    rows["exhaustive_oracle"] = summarize([1.0] * pairs.groupby(["kernel_a", "kernel_b", "size"]).ngroups)
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    pairs, feats, _ = load(args.data)
    pairs = add_regret(pairs)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(run_baselines(pairs, feats))
    print("\nregret = concurrent makespan / best makespan over the 4x4 sweep (1.0 = optimal)")
    print("exhaustive search costs 16 timed configurations per (pair,size); the other rows cost 0.")

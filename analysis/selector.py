"""Learned selector: predict relative makespan of each (block_a, block_b) config from
kernel characteristics, pick the argmin, evaluate with leave-one-out cross-validation.

Usage: python analysis/selector.py [--data data] [--holdout pair|kernel]
  pair   : hold out one kernel pair at a time (its kernels still appear in other pairs)
  kernel : hold out every pair containing a kernel (stricter; tests unseen kernels)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from baselines import run_baselines
from common import GROUP, add_regret, load, summarize

PER_KERNEL = ["regs", "static_smem", "dyn_smem_per_thread", "arith_intensity",
              "log_flops", "log_bytes", "occ_block", "block", "occ", "log_solo_ms"]


def build_table(pairs, feats, solo):
    X = add_regret(pairs)
    for side in ("a", "b"):
        ff = feats.drop(columns=["size_desc"]).rename(
            columns={c: f"{side}_{c}" for c in feats.columns if c not in ("kernel", "size", "size_desc")})
        ff = ff.rename(columns={"kernel": f"kernel_{side}"})
        X = X.merge(ff, on=[f"kernel_{side}", "size"])
        ss = solo.rename(columns={"kernel": f"kernel_{side}", "block": f"block_{side}",
                                  "time_ms": f"{side}_solo_ms", "occ_frac": f"{side}_occ",
                                  "max_blocks_per_sm": f"{side}_mbps"})
        X = X.merge(ss, on=[f"kernel_{side}", "size", f"block_{side}"])
        X[f"{side}_log_flops"] = np.log1p(X[f"{side}_flops"])
        X[f"{side}_log_bytes"] = np.log1p(X[f"{side}_bytes"])
        X[f"{side}_log_solo_ms"] = np.log(X[f"{side}_solo_ms"])
        X[f"{side}_block"] = X[f"block_{side}"]
    X["block_sum"] = X["block_a"] + X["block_b"]
    X["occ_sum"] = X["a_occ"] + X["b_occ"]
    X["solo_ratio"] = X["a_log_solo_ms"] - X["b_log_solo_ms"]
    X["size_level"] = X["size"]
    cols = [f"{s}_{c}" for s in ("a", "b") for c in PER_KERNEL] + ["block_sum", "occ_sum", "solo_ratio", "size_level"]
    return X, cols


def evaluate(X, cols, make_model, mode):
    target = np.log(X["regret"])
    chosen = {}
    if mode == "pair":
        folds = [(g, (X["kernel_a"] + "|" + X["kernel_b"]) == g)
                 for g in (X["kernel_a"] + "|" + X["kernel_b"]).unique()]
    else:
        kernels = sorted(set(X["kernel_a"]) | set(X["kernel_b"]))
        folds = [(k, (X["kernel_a"] == k) | (X["kernel_b"] == k)) for k in kernels]
    for _, test_mask in folds:
        model = make_model().fit(X.loc[~test_mask, cols], target[~test_mask])
        T = X[test_mask].copy()
        T["pred"] = model.predict(T[cols])
        for key, grp in T.groupby(GROUP):
            # in kernel mode a pair is evaluated in each fold containing it; keep the first
            chosen.setdefault(key, float(grp.loc[grp["pred"].idxmin(), "regret"]))
    return list(chosen.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", choices=["pair", "kernel"], default="pair")
    args = ap.parse_args()

    pairs, feats, solo = load(args.data)
    X, cols = build_table(pairs, feats, solo)
    base = run_baselines(add_regret(pairs), feats)

    models = {
        "decision_tree": lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=0),
        "random_forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=0),
    }
    rows = {name: summarize(evaluate(X, cols, mk, args.holdout)) for name, mk in models.items()}
    out = pd.concat([base, pd.DataFrame(rows).T])
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"holdout = {args.holdout}\n")
    print(out)
    print("\nselector rows are out-of-fold: the held-out pair/kernel never appears in training.")
    print("selector search cost: 0 timed pair configurations (vs 16 for exhaustive).")

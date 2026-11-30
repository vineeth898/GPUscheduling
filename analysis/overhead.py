#!/usr/bin/env python
"""Slicing overhead of grid-stride jobs (solo runs; data from `sched --overhead`).

Reads data/overhead/overhead_*.csv and writes data/overhead/summary.json and data/overhead/T_overhead.tex
(the latter is also copied to paper/tables/ if that folder exists). Aborts if a repetition is incomplete or a
verification condition is missing or failed. Outputs are checked only in the untimed repetition -1.

Not covered: concurrent execution (every job runs alone), block sizes or data sizes other than those in the CSV,
and locked clocks. A multiplier below 1 for matmul (one item per thread per default slice) leaves threads idle,
so those entries are not launch cost. Configurations whose default slice already is a whole pass share one
measurement with "max" and therefore have an overhead of exactly 0.

Overhead of a slice multiplier m = T(m) / T(largest) - 1, paired within (data size, kernel, threads,
repetition). The largest slice is one full pass over the data per launch, shortened where a pass would
take more than about 500 ms. Aggregates are geometric means over configurations within each repetition;
the 95% intervals are Student t intervals over repetitions (so they describe timing repeatability for this
fixed set of configurations, not variation between configurations).

Grid change: launches alternate between the requested grid A and a half-size grid B. Without a switching
cost the time is f*T(A) + (1-f)*T(B), f = fraction of items processed on grid A; the excess over that is reported.

Usage:  python analysis/overhead.py [--dir data/overhead]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MULTS = ["0.25", "0.5", "1", "2", "4", "8", "16", "max"]
KERNELS = ["vecadd", "reduce", "matmul", "conv"]
CFG = ["data_mb", "kernel", "threads"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return float(x.mean()), float(h)


def pct_over_reps(df, col):
    """Geometric mean of the ratio `col` over configurations per repetition -> percent overhead, t CI."""
    per_rep = df.groupby("rep")[col].apply(lambda r: 100 * (np.exp(np.log(r).mean()) - 1))
    m, h = ci(per_rep)
    return {"mean_pct": m, "ci95_half_pct": h, "reps": int(len(per_rep))}


def load(d):
    files = sorted(d.glob("overhead_*.csv"))
    if not files:
        raise SystemExit(f"no overhead_*.csv in {d}")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return files, raw


def validate(raw):
    """Every repetition has every condition of the verification pass; all verification conditions passed."""
    key = CFG + ["mode", "mults"]
    ver = raw[raw.rep == -1]
    if ver.empty or (ver.check_bad != 0).any():
        raise SystemExit("verification pass missing or failed")
    want = set(map(tuple, ver[key].values))
    for r, g in raw.groupby("rep"):
        have = list(map(tuple, g[key].values))
        if len(have) != len(want) or set(have) != want:
            raise SystemExit(f"repetition {r} is incomplete or has duplicates")
    if raw.duplicated(["data_mb", "kernel", "threads", "rep", "mode", "mults"]).any():
        raise SystemExit("duplicate conditions")


def build(raw):
    """Long table with one row per (config, rep, multiplier), plus the grid-change table."""
    t = raw[raw.rep >= 0]
    const = t[t["mode"] == "const"]
    long = const.assign(mult=const.mults.astype(str).str.split("|")).explode("mult")
    ref = long[long.mult == "max"][CFG + ["rep", "seconds", "launches", "chunk_a"]]
    ref = ref.rename(columns={"seconds": "t_max", "launches": "launches_max", "chunk_a": "chunk_max"})
    long = long.merge(ref, on=CFG + ["rep"], validate="many_to_one")
    long["ratio"] = long.seconds / long.t_max

    base = long[long.mult == "1"][CFG + ["rep", "seconds"]].rename(columns={"seconds": "t_a"})
    half = t[t["mode"] == "half"][CFG + ["rep", "seconds"]].rename(columns={"seconds": "t_b"})
    alt = t[t["mode"] == "alt"].merge(base, on=CFG + ["rep"]).merge(half, on=CFG + ["rep"])
    alt["predicted"] = alt.items_a_frac * alt.t_a + (1 - alt.items_a_frac) * alt.t_b
    alt["ratio"] = alt.seconds / alt.predicted
    alt["extra_us_per_launch"] = 1e6 * (alt.seconds - alt.predicted) / alt.launches
    return long, alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent.parent / "data" / "overhead"))
    d = Path(ap.parse_args().dir)
    files, raw = load(d)
    validate(raw)
    long, alt = build(raw)
    n_alt = len(raw[(raw["mode"] == "alt") & (raw.rep >= 0)])
    assert len(alt) == n_alt, "grid-change rows lost in the pairing"
    ver = raw[raw.rep < 0]
    sizes = sorted(long.data_mb.unique())

    out = {"files": [f.name for f in files],
           "reps_per_data_mb": {str(s): int(long[long.data_mb == s].rep.nunique()) for s in sizes},
           "configs_per_data_mb": {str(s): int(len(long[long.data_mb == s][CFG].drop_duplicates())) for s in sizes},
           "verification": {"conditions_checked": int((ver.check_bad >= 0).sum()),
                            "conditions_failed": int((ver.check_bad > 0).sum())},
           "overhead_vs_largest": {}, "grid_change": {}}

    groups = [(str(s), long[long.data_mb == s], alt[alt.data_mb == s]) for s in sizes]
    # pooled over data sizes: only the repetitions that every data size has
    common = min(out["reps_per_data_mb"].values())
    groups.append(("pooled", long[long.rep < common], alt[alt.rep < common]))
    for name, g, a in groups:
        o = {"all": {}, "by_kernel": {}}
        for m in MULTS:
            x = g[g.mult == m]
            o["all"][m] = pct_over_reps(x, "ratio")
            tw = x.groupby("rep")[["seconds", "t_max"]].sum()
            o["all"][m]["time_weighted_pct"] = ci(100 * (tw.seconds / tw.t_max - 1))[0]
            for k in KERNELS:
                o["by_kernel"].setdefault(k, {})[m] = pct_over_reps(x[x.kernel == k], "ratio")
        out["overhead_vs_largest"][name] = o
        gc = {"all": pct_over_reps(a, "ratio"),
              "by_kernel": {k: pct_over_reps(a[a.kernel == k], "ratio") for k in KERNELS}}
        gc["median_extra_us_per_launch"] = float(a.groupby(CFG).extra_us_per_launch.mean().median())
        out["grid_change"][name] = gc

    # per configuration (default slice)
    rows = []
    for key, x in long[long.mult == "1"].groupby(CFG):
        m, h = ci(100 * (x.ratio - 1))
        extra = x.launches - x.launches_max
        rows.append({**dict(zip(CFG, [int(key[0]), key[1], int(key[2])])), "overhead_pct": m, "ci95_half_pct": h,
                     "default_s": float(x.seconds.mean()), "largest_s": float(x.t_max.mean()),
                     "default_chunk_items": int(x.chunk_a.iloc[0]), "largest_chunk_items": int(x.chunk_max.iloc[0]),
                     "default_launches": int(x.launches.iloc[0]), "largest_launches": int(x.launches_max.iloc[0]),
                     "default_us_per_launch": float(1e6 * x.seconds.mean() / x.launches.iloc[0]),
                     "extra_us_per_extra_launch": float(1e6 * (x.seconds - x.t_max).mean() / extra.iloc[0])
                     if extra.iloc[0] > 0 else None})
    pc = pd.DataFrame(rows)
    out["default_by_config"] = rows
    q = pc.overhead_pct.quantile([0.5, 0.9]).tolist()
    differ = pc[pc.default_chunk_items < pc.largest_chunk_items]
    out["default_config_distribution"] = {
        "n": len(pc), "median_pct": q[0], "p90_pct": q[1], "min_pct": float(pc.overhead_pct.min()),
        "max_pct": float(pc.overhead_pct.max()),
        "n_default_equals_largest": int(len(pc) - len(differ)),
        "median_pct_where_slices_differ": float(differ.overhead_pct.median()),
        "median_extra_us_per_extra_launch_by_kernel": {
            k: float(differ[differ.kernel == k].extra_us_per_extra_launch.median()) for k in KERNELS},
        "worst": pc.nlargest(8, "overhead_pct").to_dict("records")}

    # largest single launch (mean launch duration of the largest slice), and run-to-run noise
    mx = long[long.mult == "max"]
    out["largest_launch_ms_max"] = float((1000 * mx.seconds / mx.launches).max())
    cv = long[long.mult.isin(["1", "max"])].groupby(CFG + ["mult"]).seconds.agg(lambda s: s.std() / s.mean())
    out["median_cv_pct_per_config"] = float(100 * cv.median())
    # additional facts quoted in the paper
    one = long[long.mult == "1"]
    one_differ = one[one.chunk_a < one.chunk_max]
    out["default_pooled_excluding_identical_slices"] = pct_over_reps(one_differ[one_differ.rep < common], "ratio")
    # default-slice overhead by thread count (the slice a job gets when it holds that many threads)
    out["default_by_threads"] = {str(t): pct_over_reps(g[g.rep < common], "ratio")
                                 for t, g in one.groupby("threads")}
    gcfg = alt.groupby(CFG).ratio.mean().sub(1).mul(100)
    out["grid_change_by_config_pct"] = {"min": float(gcfg.min()), "median": float(gcfg.median()),
                                        "max": float(gcfg.max())}
    items = raw.drop_duplicates(CFG).set_index(CFG)["items"]
    big = long[long.mult == "max"].drop_duplicates(CFG).set_index(CFG).chunk_a
    out["configs_largest_shorter_than_pass"] = [[int(k[0]), k[1], int(k[2])] for k in big.index if big[k] < items[k]]
    timed = raw[raw.rep >= 0]
    out["timed_run_seconds"] = {"min": float(timed.seconds.min()), "median": float(timed.seconds.median()),
                                "max": float(timed.seconds.max())}
    (d / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False, default=float), encoding="utf-8")

    cols = ["0.25", "0.5", "1", "2", "4", "8", "16"]
    lines = [r"% generated by analysis/overhead.py: overhead (%) vs largest slice; geometric mean over thread counts;",
             r"% +- 95% t CI half-width over repetitions; 'worst' = largest per-configuration mean at the default slice",
             r"\begin{tabular}{rl" + "r" * (len(cols) + 2) + "}", r"\toprule",
             r"Data & & \multicolumn{%d}{c}{Slice multiplier (1 = default)} & Worst & Grid \\" % len(cols),
             r"\cmidrule(lr){3-%d}" % (2 + len(cols)),
             "(MiB) & Kernel & " + " & ".join(cols) + r" & at 1 & change \\", r"\midrule"]

    def cell(v, with_ci):
        def num(x, digits=1):
            t = f"{x:.{digits}f}"
            return t[1:] if t.startswith("-") and float(t) == 0 else t
        if not with_ci:
            return f"${num(v['mean_pct'])}$"
        h = v["ci95_half_pct"]
        hs = "{<}0.1" if h < 0.05 else num(h)
        return f"${num(v['mean_pct'])} \\pm {hs}$"

    for i, s in enumerate(sizes):
        o, gc = out["overhead_vs_largest"][str(s)], out["grid_change"][str(s)]
        if i:
            lines.append(r"\midrule")
        for j, k in enumerate(KERNELS + ["all"]):
            v = o["all"] if k == "all" else o["by_kernel"][k]
            g = gc["all"] if k == "all" else gc["by_kernel"][k]
            sel = pc[(pc.data_mb == s) & ((pc.kernel == k) | (k == "all"))]
            lines.append(" & ".join([str(s) if j == 0 else "", k] +
                                    [cell(v[m], m == "1") for m in cols] +
                                    [f"${sel.overhead_pct.max():.1f}$", cell(g, True)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex = "\n".join(lines) + "\n"
    (d / "T_overhead.tex").write_text(tex, encoding="utf-8")
    tables = Path(__file__).resolve().parent.parent / "paper" / "tables"
    if tables.is_dir():
        (tables / "T_overhead.tex").write_text(tex, encoding="utf-8")

    print("verification:", out["verification"], "| reps:", out["reps_per_data_mb"])
    print("largest launch ms:", round(out["largest_launch_ms_max"], 1),
          "| median CV %:", round(out["median_cv_pct_per_config"], 2))
    for name, o in out["overhead_vs_largest"].items():
        print(f"[{name}] " + "  ".join(f"{m}: {v['mean_pct']:.2f}±{v['ci95_half_pct']:.2f} "
                                      f"(tw {v['time_weighted_pct']:.2f})" for m, v in o["all"].items()))
        for k in KERNELS:
            print(f"    {k:7s} " + "  ".join(f"{m}: {v['mean_pct']:.1f}±{v['ci95_half_pct']:.1f}"
                                           for m, v in o["by_kernel"][k].items()))
        g = out["grid_change"][name]
        print("    grid change:", {k: (round(v["mean_pct"], 2), round(v["ci95_half_pct"], 2))
                                   for k, v in {"all": g["all"], **g["by_kernel"]}.items()},
              "us/launch", round(g["median_extra_us_per_launch"], 2))
    dist = out["default_config_distribution"]
    print({k: v for k, v in dist.items() if k != "worst"})
    print(pc.nlargest(12, "overhead_pct")[CFG + ["overhead_pct", "ci95_half_pct", "default_launches",
                                                "largest_launches", "default_us_per_launch"]].to_string(index=False))


if __name__ == "__main__":
    main()

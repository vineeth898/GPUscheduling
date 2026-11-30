"""Extra numbers for the paper (E2, E3, moldable, unlimited, vs-sequential, paired elastic-vs-best-fixed, robustness).
Usage: python analysis/extra_numbers.py [--root DATA_ROOT (default data/exp3)] [--out OUT_DIR (default paper/)]
Compact tables use <out>/tables/key_numbers.json and T3_e2_block.csv (written by paper_analysis.py with the same --out).
Writes <out>/tables/extra_numbers.json."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_analysis as pa
from scipy import stats

proj = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(proj / "data" / "exp3"))
ap.add_argument("--out", default=str(proj / "paper"))
args = ap.parse_args()
root, tdir = Path(args.root), Path(args.out) / "tables"
tdir.mkdir(parents=True, exist_ok=True)
runs, jobs = pa.load_all(root)
if runs.empty:
    sys.exit("No data found under %s: %s" % (root, pa.SKIPPED))
PRESENT = [s for s in pa.STRATS if s in set(runs.strategy.astype(str))]
ELASTIC = [s for s in pa.GROUPS["elastic"] if s in PRESENT]
out = {"strategies_present": PRESENT}
PM = ["makespan_s", "mean_turnaround_s", "mean_slowdown", "max_slowdown", "p95_slowdown", "utilization", "jain"]


def imp(df, s, base, m, keys=("frac", "seed")):
    """Paired % improvement of s over base (positive = s better; direction-aware)."""
    if base is None or s not in PRESENT or base not in PRESENT:
        return None
    a = df[df.strategy == s].set_index(list(keys))[m]
    b = df[df.strategy == base].set_index(list(keys))[m]
    j = a.rename("a").to_frame().join(b.rename("b")).dropna()
    if len(j) < 2:
        return None
    pct = 100 * ((j.a - j.b) if pa.METRICS[m][2] else (j.b - j.a)) / j.b
    mu, h, n = pa.mean_ci(pct)
    try:
        pw = float(stats.wilcoxon(j.a, j.b).pvalue)
    except ValueError:
        pw = None
    return dict(n=n, mean_pct=mu, ci_pct=h, median_pct=float(np.median(pct)), wilcoxon_p=pw,
                mean_a=float(j.a.mean()), mean_b=float(j.b.mean()))


def vs_best_fixed(df, keys):
    """Per metric: best fixed-request strategy (by mean) and each elastic strategy paired against it."""
    d = {}
    for m in PM:
        b = pa.best_fixed(df, m)
        if b is not None:
            d[m] = {"best_fixed": b, **{s: imp(df, s, b, m, keys) for s in ELASTIC}}
    return d


e1 = runs[(runs.experiment == "E1") & (runs.block == 256)]
e2 = runs[runs.experiment == "E2"]
e3 = runs[(runs.experiment == "E3") & (runs.block == 256)]
out["seeds"] = {"E1_per_frac": {str(f): int(g.seed.nunique()) for f, g in e1.groupby("frac")},
                "E2_per_block": {str(int(b)): int(g.seed.nunique()) for b, g in e2.groupby("block")},
                "E3": int(e3.seed.nunique())}

out["E1_means_pooled"] = {s: {m: float(g[m].mean()) for m in ["makespan_s", "mean_turnaround_s", "p95_slowdown", "jain", "utilization"]}
                          for s, g in e1.groupby("strategy", observed=True)}
out["E1_best_fixed_makespan"] = pa.best_fixed(e1, "makespan_s")
out["E1_best_fixed_turnaround"] = pa.best_fixed(e1, "mean_turnaround_s")
for s in ELASTIC:
    out[f"E1_{s}_makespan_vs_sequential"] = imp(e1, s, "sequential", "makespan_s")
out["E1_unlimited_vs_ljf_makespan"] = imp(e1, "unlimited", "ljf", "makespan_s")   # positive = unlimited better
out["E1_unlimited_vs_fcfs_makespan"] = imp(e1, "unlimited", "fcfs", "makespan_s")
out["E1_round_robin_vs_ljf_makespan"] = imp(e1, "round_robin", "ljf", "makespan_s")
out["E1_moldable_vs_fcfs_makespan"] = imp(e1, "moldable_fcfs", "fcfs", "makespan_s")
out["E1_moldable_vs_fcfs_turnaround"] = imp(e1, "moldable_fcfs", "fcfs", "mean_turnaround_s")
out["E1_perfrac"] = {}
for fr, g in e1.groupby("frac"):
    d = {}
    for s in ELASTIC:
        b = pa.best_fixed(g, "mean_turnaround_s")
        d[f"{s}_turnaround_vs_best"] = dict(best=b, **(imp(g, s, b, "mean_turnaround_s") or {}))
    d["moldable_vs_fcfs_makespan"] = imp(g, "moldable_fcfs", "fcfs", "makespan_s")
    d["mean_makespan"] = {s: float(x.makespan_s.mean()) for s, x in g.groupby("strategy", observed=True)}
    d["mean_util"] = {s: float(x.utilization.mean()) for s, x in g.groupby("strategy", observed=True)}
    out["E1_perfrac"][str(fr)] = d
out["E1_jain_pooled"] = {s: float(g.jain.mean()) for s, g in e1.groupby("strategy", observed=True)}
# E2 (per block)
out["E2"] = {}
for b, g in e2.groupby("block"):
    d = {}
    bfm = pa.best_fixed(g, "makespan_s"); bft = pa.best_fixed(g, "mean_turnaround_s")
    d["best_fixed_makespan"] = bfm; d["best_fixed_turnaround"] = bft
    for s in ELASTIC:
        d[f"{s}_makespan"] = imp(g, s, bfm, "makespan_s", ("seed",))
        d[f"{s}_turnaround"] = imp(g, s, bft, "mean_turnaround_s", ("seed",))
    d["fixed_makespan_means"] = {s: float(x.makespan_s.mean()) for s, x in g.groupby("strategy", observed=True)}
    d["unlimited_vs_ljf_makespan"] = imp(g, "unlimited", "ljf", "makespan_s", ("seed",))
    d["n_seeds"] = int(g.seed.nunique())
    d["elastic_vs_best_fixed_all_metrics"] = vs_best_fixed(g, ("seed",))
    out["E2"][str(int(b))] = d
# E3 (proportional mix)
out["E3"] = {}
if not e3.empty:
    bfm = pa.best_fixed(e3, "makespan_s"); bft = pa.best_fixed(e3, "mean_turnaround_s")
    out["E3"]["best_fixed_makespan"] = bfm; out["E3"]["best_fixed_turnaround"] = bft
    for s in ["moldable_fcfs"] + ELASTIC:
        out["E3"][f"{s}_makespan"] = imp(e3, s, bfm, "makespan_s", ("seed",))
        out["E3"][f"{s}_turnaround"] = imp(e3, s, bft, "mean_turnaround_s", ("seed",))
        out["E3"][f"{s}_makespan_vs_seq"] = imp(e3, s, "sequential", "makespan_s", ("seed",))
    out["E3"]["unlimited_vs_ljf_makespan"] = imp(e3, "unlimited", "ljf", "makespan_s", ("seed",))
    out["E3"]["n_seeds"] = int(e3.seed.nunique())
    out["E3"]["elastic_vs_best_fixed_all_metrics"] = vs_best_fixed(e3, ("seed",))

# ---- robustness: ranks and worst-case regret (E1 block 256 per frac, E2 per block, E3)
conds = {}
for fr, g in e1.groupby("frac"):
    conds[f"E1_frac{fr:g}"] = g
for b, g in e2.groupby("block"):
    conds[f"E2_block{int(b)}"] = g
if not e3.empty:
    conds["E3"] = e3
cm = {c: {m: g.groupby("strategy", observed=True)[m].mean().dropna() for m in ["makespan_s", "mean_turnaround_s"]}
      for c, g in conds.items()}
rob = {}
for s in PRESENT:
    r = {"rank": {}, "worst_regret": {}, "regret_by_condition": {}}
    for m, tag in [("makespan_s", "makespan"), ("mean_turnaround_s", "turnaround")]:
        for c in ["E1_frac0.25", "E3"]:
            if c in cm and s in cm[c][m].index:
                r["rank"][f"{tag}@{c}"] = int(cm[c][m].rank(method="min")[s])
        reg = {c: float(cm[c][m][s] / cm[c][m].min()) for c in cm if s in cm[c][m].index}
        r["regret_by_condition"][tag] = reg
        if reg:
            w = max(reg, key=reg.get)
            r["worst_regret"][tag] = {"value": reg[w], "condition": w, "n_conditions": len(reg)}
    rob[s] = r
out["robustness"] = {"conditions": {c: int(g.seed.nunique()) for c, g in conds.items()},
                     "note": "regret = mean metric / min mean metric over all strategies present in that condition",
                     "by_strategy": rob}

js = json.dumps(out, indent=1, default=lambda o: None if o != o else float(o))
(tdir / "extra_numbers.json").write_text(js, encoding="utf-8")
print(js)

# ---- compact tables used by the paper (formatting only; need paper_analysis outputs in same --out)
try:
    t3 = pd.read_csv(tdir / "T3_e2_block.csv")
    blocks = sorted(t3.block.unique())
    rows = []
    for s in PRESENT:
        r = [pa.tex_escape(s)]
        for col in ("Makespan (s)", "Mean turnaround (s)"):
            for b in blocks:
                x = t3[(t3.block == b) & (t3.strategy == s)]
                r.append(x.iloc[0][col].replace("±", r"$\pm$") if len(x) else "--")
        rows.append(" & ".join(r) + r" \\")
    nb = len(blocks)
    (tdir / "T3_compact.tex").write_text("\n".join([
        r"\begin{tabular}{l" + "c" * (2 * nb) + "}", r"\toprule",
        r" & \multicolumn{%d}{c}{Makespan (s)} & \multicolumn{%d}{c}{Mean turnaround (s)} \\" % (nb, nb),
        r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (nb + 1, nb + 2, 2 * nb + 1),
        "Strategy & " + " & ".join(f"$B{{=}}{int(b)}$" for b in blocks * 2) + r" \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    kn = json.load(open(tdir / "key_numbers.json"))
    pf = kn["per_frac_makespan_reduction_pct"]
    cols = [s for s in ["elastic_equal", "elastic_srpt", "elastic_surplus"] if s in pf]
    short = {"elastic_equal": "Eq.", "elastic_srpt": "SRPT", "elastic_surplus": "Surp."}
    fracs = sorted(pf[cols[0]], key=float)
    def g(s, fr):
        d = pf[s].get(fr)
        return "--" if d is None else f"{d['mean_pct']:.1f} " + r"$\pm$" + f" {d['ci_pct']:.1f}"
    rows = []
    for fr in fracs:
        bf_ = pf[cols[0]][fr]["best_fixed"]
        ms = out["E1_perfrac"][fr]["mean_makespan"]
        rows.append(" & ".join([fr, pa.tex_escape(bf_), f"{ms[bf_]:.2f}"] + [f"{ms[s]:.2f}" for s in cols]
                               + [g(s, fr) for s in cols + ["moldable_fcfs"]]) + r" \\")
    (tdir / "T5_load.tex").write_text("\n".join([
        r"\begin{tabular}{ll" + "r" * (1 + 2 * len(cols) + 1) + "}", r"\toprule",
        r"$\phi$ & Best fixed & Fixed (s) & " + " & ".join(f"{short[s]} (s)" for s in cols) + " & "
        + " & ".join(f"{short[s]} gain (\\%)" for s in cols) + r" & Mold. gain (\%) \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
except (FileNotFoundError, KeyError, IndexError) as e:
    print("compact tables skipped:", repr(e), file=sys.stderr)

#!/usr/bin/env python
"""Statistical analysis + figure pipeline for the GPU scheduling paper.

Reads <root>/{E1_load,E2_block,E3_prop}/<run>/{summary,jobs}.csv (read-only; root default data/exp3; 12-strategy runs, 11- and 10-strategy legacy runs accepted),
writes tables to <out>/tables/ and figures to <out>/figures/ (out default paper/).
Usage:  python analysis/paper_analysis.py [--root DATA_ROOT] [--out OUT_DIR]
Skips whatever is missing and reports what was skipped.
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=RuntimeWarning)

STRATS = ["sequential", "fcfs", "sjf", "ljf", "round_robin", "unlimited",
          "moldable_fcfs", "elastic_equal", "elastic_work", "elastic_srpt", "elastic_surplus",
          "sjf_time"]
LEGACY11_STRATS = [x for x in STRATS if x != "sjf_time"]  # older runs (11 strategies)
LEGACY_STRATS = [x for x in LEGACY11_STRATS if x != "elastic_surplus"]  # oldest runs (10 strategies)
GROUPS = {"baseline": ["sequential"],
          "fixed": ["fcfs", "sjf", "ljf", "round_robin", "unlimited", "sjf_time"],
          "moldable": ["moldable_fcfs"],
          "elastic": ["elastic_equal", "elastic_work", "elastic_srpt", "elastic_surplus"]}
FIXED = GROUPS["fixed"]
CAND = GROUPS["moldable"] + GROUPS["elastic"]
# Okabe-Ito based, 12 distinct (elastic_surplus: dark wine, pentagon, large-circle hatch;
# sjf_time: indigo, left triangle, triple-slash hatch)
COLORS = {"sequential": "#000000", "fcfs": "#E69F00", "sjf": "#56B4E9",
          "ljf": "#009E73", "round_robin": "#B8A800", "unlimited": "#D55E00",
          "moldable_fcfs": "#0072B2", "elastic_equal": "#CC79A7",
          "elastic_work": "#7F7F7F", "elastic_srpt": "#8C564B",
          "elastic_surplus": "#882255", "sjf_time": "#332288"}
MARKERS = {"sequential": "x", "fcfs": "o", "sjf": "s", "ljf": "^", "round_robin": "v",
           "unlimited": "D", "moldable_fcfs": "P", "elastic_equal": "*",
           "elastic_work": "h", "elastic_srpt": "X", "elastic_surplus": "p", "sjf_time": "<"}
HATCHES = {"sequential": "", "fcfs": "//", "sjf": "\\\\", "ljf": "xx", "round_robin": "..",
           "unlimited": "++", "moldable_fcfs": "--", "elastic_equal": "oo",
           "elastic_work": "**", "elastic_srpt": "||", "elastic_surplus": "OO", "sjf_time": "///"}
LABELS = {s: s.replace("_", r"\_") for s in STRATS}
PLAIN = {s: s.replace("_", " ") for s in STRATS}
KCOL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#999999"]

METRICS = {  # key: (label, decimals, higher_is_better)
    "makespan_s": ("Makespan (s)", 2, False),
    "mean_turnaround_s": ("Mean turnaround (s)", 3, False),
    "mean_slowdown": ("Mean slowdown", 2, False),
    "max_slowdown": ("Max slowdown", 1, False),
    "p95_slowdown": ("P95 slowdown", 2, False),
    "utilization": ("Utilization", 3, True),
    "jain": ("Jain index", 3, True),
}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4,
    "figure.dpi": 150, "hatch.linewidth": 0.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "serif",
})
W1, W2 = 3.5, 7.16


def legend_below(ax, ncol=3, dy=-0.2):
    """Legend under the axes (never overlaps data)."""
    ax.legend(ncol=ncol, frameon=False, loc="upper center", bbox_to_anchor=(0.5, dy),
              handlelength=1.8, columnspacing=0.8, labelspacing=0.2)


def plain_log_ticks(ax, axis="y"):
    from matplotlib.ticker import FixedFormatter, FixedLocator, ScalarFormatter
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_formatter(fmt)
SKIPPED = []


# ------------------------------------------------------------------ loading
def load_all(root: Path):
    runs, jobs = [], []
    for exp, pat in [("E1", r"f([\d.]+)_s(\d+)"), ("E2", r"s(\d+)"), ("E3", r"s(\d+)")]:
        d = root / {"E1": "E1_load", "E2": "E2_block", "E3": "E3_prop"}[exp]
        if not d.is_dir():
            SKIPPED.append(f"{exp}: directory missing")
            continue
        n = 0
        for rd in sorted(d.iterdir()):
            m = re.fullmatch(pat, rd.name)
            if not (rd.is_dir() and m):
                continue
            sp, jp = rd / "summary.csv", rd / "jobs.csv"
            if not (sp.exists() and jp.exists()):
                SKIPPED.append(f"{exp}/{rd.name}: summary.csv/jobs.csv missing (in progress?)")
                continue
            try:
                s, j = pd.read_csv(sp), pd.read_csv(jp)
            except Exception as e:  # partially written file
                SKIPPED.append(f"{exp}/{rd.name}: unreadable ({e})")
                continue
            if s.empty or j.empty:
                SKIPPED.append(f"{exp}/{rd.name}: empty")
                continue
            if exp == "E1":
                frac, seed = float(m.group(1)), int(m.group(2))
            else:
                frac, seed = 0.25, int(m.group(1))
            for df in (s, j):
                df["experiment"], df["frac"], df["seed"] = exp, frac, seed
            # incomplete run guard: all strategies should appear in both files
            if set(s.strategy) != set(j.strategy) or set(s.strategy) not in (set(STRATS), set(LEGACY11_STRATS), set(LEGACY_STRATS)):
                SKIPPED.append(f"{exp}/{rd.name}: summary/jobs strategy mismatch or incomplete (in progress?)")
                continue
            runs.append(s)
            jobs.append(j)
            n += 1
        if n == 0:
            SKIPPED.append(f"{exp}: no complete runs")
    if not runs:
        return pd.DataFrame(), pd.DataFrame()
    runs, jobs = pd.concat(runs, ignore_index=True), pd.concat(jobs, ignore_index=True)
    jobs["progress"] = 1.0 / jobs["slowdown"]
    g = jobs.groupby(["experiment", "frac", "seed", "block", "strategy"])
    ex = g.apply(lambda x: pd.Series({
        "p95_slowdown": np.percentile(x["slowdown"], 95),
        "jain": x["progress"].sum() ** 2 / (len(x) * (x["progress"] ** 2).sum())}),
        include_groups=False).reset_index()
    runs = runs.merge(ex, on=["experiment", "frac", "seed", "block", "strategy"], how="left")
    runs["strategy"] = pd.Categorical(runs["strategy"], STRATS, ordered=True)
    return runs, jobs


# ------------------------------------------------------------------ stats
def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    if n < 2:
        return x.mean(), np.nan, n
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), h, n


def fmt(m, h, dec):
    if np.isnan(m):
        return "--"
    return f"{m:.{dec}f}" if np.isnan(h) else f"{m:.{dec}f} ± {h:.{dec}f}"


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_table(df, name, outdir, caption=None, label=None):
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / f"{name}.csv", index=False)
    d = df.astype(str)
    cols = list(d.columns)
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in d.iterrows():
        cells = [tex_escape(v).replace("±", r"$\pm$").replace("--", "--") for v in r]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (outdir / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summary_table(runs, mets, by_cols):
    """Aggregate mean±CI across seeds for each strategy (and extra groupers)."""
    rows = []
    for key, g in runs.groupby(by_cols, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by_cols, key))
        row["n"] = g["seed"].nunique()
        for m in mets:
            mu, h, _ = mean_ci(g[m])
            row[METRICS[m][0]] = fmt(mu, h, METRICS[m][1])
        rows.append(row)
    return pd.DataFrame(rows)


def best_fixed(runs, metric):
    sub = runs[runs.strategy.isin(FIXED)].groupby("strategy", observed=True)[metric].mean().dropna()
    if sub.empty:
        return None
    return sub.idxmax() if METRICS[metric][2] else sub.idxmin()


def paired(runs, strat, base, metric):
    """Per-run paired values (strat, base) over E1 runs."""
    keys = ["frac", "seed"]
    a = runs[runs.strategy == strat].set_index(keys)[metric]
    b = runs[runs.strategy == base].set_index(keys)[metric]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return j


def improvement(runs, strat, base, metric):
    j = paired(runs, strat, base, metric)
    if len(j) < 2:
        return None
    hib = METRICS[metric][2]
    pct = 100 * ((j.a - j.b) / j.b if hib else (j.b - j.a) / j.b)
    try:
        pw = stats.wilcoxon(j.a, j.b).pvalue
    except ValueError:
        pw = np.nan
    pt = stats.ttest_rel(j.a, j.b).pvalue
    mu, h, n = mean_ci(pct)
    return dict(n=n, median_pct=float(np.median(pct)), mean_pct=mu, ci_pct=h,
                wilcoxon_p=float(pw), ttest_p=float(pt))


def fmt_p(p):
    return "--" if p is None or np.isnan(p) else ("<0.001" if p < 1e-3 else f"{p:.3f}")


# ------------------------------------------------------------------ tables
def make_tables(runs, tdir, key):
    e1 = runs[(runs.experiment == "E1") & (runs.block == 256)]
    mets1 = ["makespan_s", "mean_turnaround_s", "mean_slowdown", "max_slowdown",
             "p95_slowdown", "utilization", "jain"]
    if e1.empty:
        SKIPPED.append("T1/T2: no E1 data")
    else:
        t1 = e1[np.isclose(e1.frac, 0.25)]
        if t1.empty:
            SKIPPED.append("T1: no E1 runs at frac 0.25 yet")
        else:
            t = summary_table(t1, mets1, ["strategy"])
            write_table(t, "T1_e1_frac025", tdir)
            key["T1_n_runs"] = int(t1.seed.nunique())
            key["T1_means"] = {s: {m: float(g[m].mean()) for m in mets1}
                               for s, g in t1.groupby("strategy", observed=True)}
        # T2
        rows = []
        key["improvement_vs_best_fixed"] = {}
        for m in ["makespan_s", "mean_turnaround_s", "mean_slowdown", "max_slowdown",
                  "p95_slowdown", "utilization"]:
            base = best_fixed(e1, m)
            if base is None:
                continue
            for s in CAND:
                r = improvement(e1, s, base, m)
                if r is None:
                    continue
                rows.append({"Metric": METRICS[m][0], "Strategy": s, "Best fixed": base,
                             "n runs": r["n"], "Median impr. (%)": f"{r['median_pct']:.1f}",
                             "Mean impr. (%)": fmt(r["mean_pct"], r["ci_pct"], 1),
                             "Wilcoxon p": fmt_p(r["wilcoxon_p"]), "t-test p": fmt_p(r["ttest_p"])})
                key["improvement_vs_best_fixed"].setdefault(m, {})[s] = dict(best_fixed=base, **r)
        if rows:
            write_table(pd.DataFrame(rows), "T2_improvement", tdir)
        else:
            SKIPPED.append("T2: not enough paired runs")
        # per-frac headline for elastic_equal
        key["per_frac_makespan_reduction_pct"] = {}
        for fr, g in e1.groupby("frac"):
            base = best_fixed(g, "makespan_s")
            for s in CAND:
                r = improvement(g, s, base, "makespan_s") if base else None
                if r:
                    key["per_frac_makespan_reduction_pct"].setdefault(s, {})[str(fr)] = dict(
                        best_fixed=base, **r)
    # T3
    e2 = runs[runs.experiment == "E2"]
    if e2.empty:
        SKIPPED.append("T3: no E2 data")
    else:
        t = summary_table(e2, ["makespan_s", "mean_turnaround_s"], ["block", "strategy"])
        write_table(t, "T3_e2_block", tdir)
    # T4
    e3 = runs[runs.experiment == "E3"]
    if e3.empty:
        SKIPPED.append("T4: no E3 data")
    else:
        write_table(summary_table(e3, mets1, ["strategy"]), "T4_e3_prop", tdir)
        key["T4_n_runs"] = int(e3.seed.nunique())


# ------------------------------------------------------------------ figures
def agg(runs, metric, by):
    rows = []
    for k, g in runs.groupby(by, observed=True):
        mu, h, n = mean_ci(g[metric])
        rows.append((*(k if isinstance(k, tuple) else (k,)), mu, h, n))
    return pd.DataFrame(rows, columns=by + ["mean", "ci", "n"])


def save(fig, path):
    fig.savefig(path, format="pdf")
    plt.close(fig)
    print("  wrote", path.name)


def fig_load(runs, fdir, metric, name, ylabel):
    e1 = runs[(runs.experiment == "E1") & (runs.block == 256)]
    if e1.empty:
        SKIPPED.append(f"{name}: no E1 data")
        return
    a = agg(e1, metric, ["strategy", "frac"])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for s in STRATS:
        d = a[a.strategy == s].sort_values("frac")
        if d.empty:
            continue
        ax.errorbar(1 / d.frac, d["mean"], yerr=d.ci.fillna(0), color=COLORS[s],
                    marker=MARKERS[s], ls="-" if s in CAND or s == "sequential" else "--",
                    capsize=1.5, elinewidth=0.6, label=PLAIN[s], markersize=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = sorted(1 / e1.frac.unique())
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(r"Load intensity $1/\phi$ (arrival fraction $\phi$)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, lw=0.4)
    plain_log_ticks(ax)
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10] if lo <= t <= hi])
    legend_below(ax, 3, -0.22)
    save(fig, fdir / name)


def fig_cdf(jobs, fdir):
    j = jobs[(jobs.experiment == "E1") & np.isclose(jobs.frac, 0.25) & (jobs.block == 256)]
    if j.empty:
        SKIPPED.append("fig_slowdown_cdf: no E1 frac 0.25 data")
        return
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    for s in STRATS:
        x = np.sort(j[j.strategy == s].slowdown.values)
        if len(x) == 0:
            continue
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=COLORS[s], ls="-" if s in CAND else "--",
                label=PLAIN[s], lw=1.0)
        k = np.linspace(0, len(x) - 1, 6).astype(int)[1:-1]
        ax.plot(x[k], y[k], ls="none", marker=MARKERS[s], color=COLORS[s], ms=3)
    ax.set_xscale("log")
    ax.set_xlabel("Per-job slowdown (turnaround / solo time)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3, lw=0.4)
    legend_below(ax, 3, -0.2)
    save(fig, fdir / "fig_slowdown_cdf.pdf")


def bar_strat(ax, a, strats=None):
    strats = [s for s in STRATS if s in set(a.strategy)] if strats is None else strats
    xs = np.arange(len(strats))
    for i, s in enumerate(strats):
        d = a[a.strategy == s]
        if d.empty:
            continue
        ax.bar(i, d["mean"].iloc[0], yerr=0 if np.isnan(d.ci.iloc[0]) else d.ci.iloc[0],
               color=COLORS[s], edgecolor="black", hatch=HATCHES[s], lw=0.5,
               error_kw=dict(elinewidth=0.6, capsize=1.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([PLAIN[s] for s in strats], rotation=45, ha="right")


def fig_util(runs, fdir):
    e = runs[(runs.experiment == "E1") & np.isclose(runs.frac, 0.25) & (runs.block == 256)]
    if e.empty:
        SKIPPED.append("fig_utilization: no E1 frac 0.25 data")
        return
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    bar_strat(ax, agg(e, "utilization", ["strategy"]))
    ax.set_ylabel("Thread utilization")
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    ax.set_axisbelow(True)
    save(fig, fdir / "fig_utilization.pdf")


def fig_timeline(jobs, fdir):
    j = jobs[(jobs.experiment == "E1") & np.isclose(jobs.frac, 0.25) & (jobs.seed == 1)
             & (jobs.block == 256)]
    if j.empty:
        SKIPPED.append("fig_timeline: E1 f0.25 s1 missing")
        return
    strats = [s for s in ["fcfs", "unlimited", "elastic_equal"] if s in set(j.strategy)]
    kernels = sorted(j.kernel.unique())
    kc = {k: KCOL[i % len(KCOL)] for i, k in enumerate(kernels)}
    kh = {k: ["", "//", "\\\\", "xx", "..", "--", "++", "oo"][i % 8] for i, k in enumerate(kernels)}
    xmax = j.end_s.max()
    fig, axes = plt.subplots(len(strats), 1, figsize=(W2, 1.25 * len(strats) + 0.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, strats):
        d = j[j.strategy == s]
        for _, r in d.iterrows():
            ax.barh(r.job_id, r.end_s - r.start_s, left=r.start_s, height=0.8,
                    color=kc[r.kernel], edgecolor="black", lw=0.3, hatch=kh[r.kernel])
        ax.plot(d.arrival_s, d.job_id, ls="none", marker="v", color="black", ms=2.5)
        ax.set_ylabel("Job id")
        ax.set_title(PLAIN[s], loc="left", fontsize=8, pad=2)
        ax.set_xlim(0, xmax * 1.01)
        ax.invert_yaxis()
    axes[-1].set_xlabel("Time (s)")
    h = [Patch(facecolor=kc[k], edgecolor="black", hatch=kh[k], label=k) for k in kernels]
    h.append(Line2D([], [], ls="none", marker="v", color="black", ms=3, label="arrival"))
    axes[0].legend(handles=h, ncol=len(h), frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, 1.25), fontsize=7)
    fig.tight_layout(h_pad=0.5)
    save(fig, fdir / "fig_timeline.pdf")


def fig_alloc(jobs, fdir):
    j = jobs[(jobs.experiment == "E1") & np.isclose(jobs.frac, 0.25) & (jobs.block == 256)]
    strats = [s for s in ["elastic_equal", "elastic_srpt", "elastic_surplus"] if s in set(j.strategy)]
    if not strats:
        SKIPPED.append("fig_alloc_vs_request: no elastic data at frac 0.25")
        return
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    lo, hi = j.threads.min() * 0.7, j.threads.max() * 1.4
    ax.plot([lo, hi], [lo, hi], color="gray", ls=":", lw=0.8, label="alloc = request")
    # legibility only: per-strategy colour, marker and a small multiplicative x offset
    style = {"elastic_equal": ("#0072B2", "o", 0.94), "elastic_srpt": ("#E69F00", "x", 1.0),
             "elastic_surplus": ("#009E73", "^", 1.065)}
    for s in strats:
        d = j[j.strategy == s]
        c, mk, dx = style[s]
        ax.scatter(d.threads * dx, d.alloc_avg, s=9, marker=mk, label=PLAIN[s], linewidths=0.8,
                   **({"color": c} if mk == "x" else {"facecolors": "none", "edgecolors": c}))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Requested threads")
    ax.set_ylabel("Time-avg allocated threads")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    save(fig, fdir / "fig_alloc_vs_request.pdf")


def fig_block(runs, fdir):
    e = runs[runs.experiment == "E2"]
    if e.empty:
        SKIPPED.append("fig_block: no E2 data")
        return
    a = agg(e, "makespan_s", ["strategy", "block"])
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for s in STRATS:
        d = a[a.strategy == s].sort_values("block")
        if d.empty:
            continue
        ax.errorbar(d.block, d["mean"], yerr=d.ci.fillna(0), color=COLORS[s], marker=MARKERS[s],
                    ls="-" if s in CAND or s == "sequential" else "--", capsize=1.5,
                    elinewidth=0.6, label=PLAIN[s])
    ax.set_xscale("log", base=2)
    ax.set_xlim(100, 640)
    blocks = sorted(e.block.unique())
    ax.set_xticks(blocks)
    ax.set_xticklabels([str(b) for b in blocks])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_xlabel("Block size (threads)")
    ax.set_ylabel("Makespan (s)")
    ax.grid(alpha=0.3, lw=0.4)
    plain_log_ticks(ax)
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in [2, 3, 4, 6, 8] if lo <= t <= hi])
    legend_below(ax, 3, -0.2)
    save(fig, fdir / "fig_block.pdf")


def fig_prop(runs, fdir):
    e1 = runs[(runs.experiment == "E1") & np.isclose(runs.frac, 0.25) & (runs.block == 256)]
    e3 = runs[(runs.experiment == "E3") & (runs.block == 256)]
    if e1.empty or e3.empty:
        SKIPPED.append("fig_prop_mix: need both E1 f0.25 and E3")
        return
    present3 = set(e3.strategy.astype(str)) & set(e1.strategy.astype(str))
    key = [s for s in STRATS if s in present3]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5))
    for ax, (m, lab) in zip(axes, [("makespan_s", "Makespan (s)"),
                                   ("mean_turnaround_s", "Mean turnaround (s)")]):
        for off, (df, nm, alpha) in zip([-0.2, 0.2], [(e1, "E1 (mixed)", 1.0), (e3, "E3 (prop.)", 0.55)]):
            a = agg(df, m, ["strategy"])
            for i, s in enumerate(key):
                d = a[a.strategy == s]
                if d.empty:
                    continue
                ax.bar(i + off, d["mean"].iloc[0], 0.38,
                       yerr=0 if np.isnan(d.ci.iloc[0]) else d.ci.iloc[0], color=COLORS[s],
                       alpha=alpha, edgecolor="black", lw=0.5, hatch=HATCHES[s] if alpha == 1 else "",
                       error_kw=dict(elinewidth=0.6, capsize=1.2))
        ax.set_xticks(range(len(key)))
        ax.set_xticklabels([PLAIN[s] for s in key], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(fc="gray", ec="black", label=r"E1 (shuffled mix, $\phi$=0.25), solid"),
                        Patch(fc="gray", alpha=0.55, ec="black", label="E3 (proportional mix), light")],
               frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=0.8)
    save(fig, fdir / "fig_prop_mix.pdf")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    proj = Path(__file__).resolve().parent.parent
    ap.add_argument("--root", default=str(proj / "data" / "exp3"), help="data root holding E1_load/E2_block/E3_prop")
    ap.add_argument("--out", default=str(proj / "paper"), help="output dir (tables/ and figures/ inside)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    runs, jobs = load_all(root)
    if runs.empty:
        print("No data found.")
        print("Skipped:", *SKIPPED, sep="\n  ")
        return
    key = {"strategies_present": [x for x in STRATS if x in set(runs.strategy.astype(str))],
           "runs_loaded": {e: int(g.groupby(["frac", "seed"]).ngroups)
                           for e, g in runs.groupby("experiment")}}
    e1 = runs[runs.experiment == "E1"]
    key["E1_runs_per_frac"] = {str(f): int(g.seed.nunique()) for f, g in e1.groupby("frac")}
    key["E2_seeds_per_block"] = {str(int(b)): int(g.seed.nunique()) for b, g in runs[runs.experiment == "E2"].groupby("block")}
    key["E3_seeds"] = int(runs[runs.experiment == "E3"].seed.nunique())
    print("Runs loaded:", key["runs_loaded"], "E1 per frac:", key["E1_runs_per_frac"])
    make_tables(runs, tdir, key)
    print("Figures:")
    fig_load(runs, fdir, "makespan_s", "fig_load_makespan.pdf", "Makespan (s)")
    fig_load(runs, fdir, "mean_turnaround_s", "fig_load_turnaround.pdf", "Mean turnaround (s)")
    fig_cdf(jobs, fdir)
    fig_util(runs, fdir)
    fig_timeline(jobs, fdir)
    fig_alloc(jobs, fdir)
    fig_block(runs, fdir)
    fig_prop(runs, fdir)
    # headline numbers
    imp = key.get("improvement_vs_best_fixed", {})
    key["headline"] = {}
    for s in CAND:
        r = imp.get("makespan_s", {}).get(s)
        if r:
            key["headline"][f"{s}_makespan_reduction_vs_best_fixed"] = r
        r = imp.get("mean_turnaround_s", {}).get(s)
        if r:
            key["headline"][f"{s}_turnaround_reduction_vs_best_fixed"] = r
    t1 = key.get("T1_means", {})
    key["headline"]["utilization_frac025"] = {s: v["utilization"] for s, v in t1.items()}
    key["skipped"] = SKIPPED
    (tdir / "key_numbers.json").write_text(
        json.dumps(key, indent=2, default=lambda o: None if o != o else float(o)), encoding="utf-8")
    print("\nHeadline (E1 pooled, vs best fixed-request strategy by mean):")
    for m in ["makespan_s", "mean_turnaround_s"]:
        for s, r in imp.get(m, {}).items():
            print(f"  {m:18s} {s:14s} vs {r['best_fixed']:11s}: median {r['median_pct']:6.1f}%  "
                  f"mean {r['mean_pct']:6.1f}±{r['ci_pct']:.1f}%  wilcoxon p={fmt_p(r['wilcoxon_p'])}  "
                  f"t p={fmt_p(r['ttest_p'])}  n={r['n']}")
    if t1:
        print("  utilization @0.25:", {s: round(v["utilization"], 3) for s, v in t1.items()})
    if SKIPPED:
        print("\nSkipped:")
        for s in SKIPPED:
            print("  -", s)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Seed-clustered re-analysis of the pooled E1 statistics (8 job sets x 4 arrival loads).

Runs with the same seed share the job-size shuffle (and the uniform arrival draws, rescaled per load),
so the 32 runs are not independent. Improvements are defined as in paper_analysis.py (per-run percentage
against the best fixed-request strategy by pooled E1 mean); here the unit of inference is the seed:
  (i)   average over the loads within each seed (n = 8): t 95% CI, exact Wilcoxon signed-rank p;
  (ii)  cluster bootstrap over seeds (percentile and BCa 95% CI), also re-selecting the best fixed
        strategy inside every resample;
  (iii) Holm adjustment over the family of headline comparisons (4 elastic strategies x 2 metrics),
        and, as a sensitivity check, over those 8 plus the 2 moldable comparisons.
The other pooled E1 comparisons quoted in the paper are re-analysed too ("secondary", unadjusted).

Usage:  python analysis/clustered_stats.py [--root data/exp3] [--out data/exp3/clustered_stats.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from paper_analysis import FIXED, GROUPS, METRICS, best_fixed, load_all, mean_ci, paired

METS = ["makespan_s", "mean_turnaround_s"]
ELASTIC = GROUPS["elastic"]
N_BOOT = 100_000
SEED = 20260101


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def exact_wilcoxon(x):
    x = np.asarray(x, float)
    return float(stats.wilcoxon(x, method="exact").pvalue)


def boot_ci(x, rng):
    """Percentile and BCa 95% intervals for the mean of per-cluster values."""
    kw = dict(n_resamples=N_BOOT, confidence_level=0.95, vectorized=True, batch=10_000)
    out = {}
    for method in ("percentile", "BCa"):
        r = stats.bootstrap((x,), np.mean, method=method, rng=rng, **kw)
        out[method.lower()] = [float(r.confidence_interval.low), float(r.confidence_interval.high)]
    return out


def reselect_ci(e1, strat, metric, rng):
    """Cluster bootstrap that also repeats the choice of the best fixed strategy in each resample."""
    names = FIXED + [strat]
    # (seed, strategy, load) cube of the metric
    cube = np.stack([e1[e1.strategy == s].pivot(index="seed", columns="frac", values=metric).values
                     for s in names], axis=1)
    k = cube.shape[0]
    idx = rng.integers(0, k, size=(N_BOOT, k))
    seed_means = cube.mean(axis=2)  # seed x strategy
    sign = -1.0 if METRICS[metric][2] else 1.0  # -1: higher is better
    base = (sign * seed_means[idx][:, :, :-1].mean(axis=1)).argmin(axis=1)
    # per-seed mean over loads of the percentage improvement against every candidate base
    pct = 100 * sign * ((cube[:, :-1, :] - cube[:, -1:, :]) / cube[:, :-1, :]).mean(axis=2)  # seed x base
    vals = pct[idx, base[:, None]].mean(axis=1)
    share = {FIXED[i]: float((base == i).mean()) for i in range(len(FIXED)) if (base == i).any()}
    return [float(q) for q in np.percentile(vals, [2.5, 97.5])], share


def compare(e1, strat, base, metric, rng, reselect=True):
    """reselect: the baseline is the best fixed policy, so also bootstrap its selection."""
    j = paired(e1, strat, base, metric)
    sign = -1.0 if METRICS[metric][2] else 1.0  # -1: higher is better
    j["diff"] = sign * (j.b - j.a)  # positive = strat better
    j["pct"] = 100 * j["diff"] / j.b
    by = j.groupby(level="seed")[["pct", "diff"]].mean()
    x = by["pct"].to_numpy()
    mu, h, n = mean_ci(x)
    boot = boot_ci(x, rng)
    if reselect:
        ci_reselect, share = reselect_ci(e1, strat, metric, rng)
        boot.update(percentile_reselecting_baseline=ci_reselect, baseline_selection_share=share)
    return {
        "strategy": strat, "baseline": base, "metric": metric,
        "run_level": {"n": len(j), "mean_pct": float(j.pct.mean()), "ci_half_pct": float(mean_ci(j.pct)[1]),
                      "wilcoxon_p_raw_diff": float(stats.wilcoxon(j.a, j.b).pvalue)},
        "seed_level": {
            "n": n, "mean_pct": float(mu), "median_pct": float(np.median(x)),
            "ci_half_pct": float(h), "ci_pct": [float(mu - h), float(mu + h)],
            "values_pct": {str(int(s)): float(v) for s, v in by["pct"].items()},
            "seeds_improved": int((x > 0).sum()),
            "wilcoxon_exact_p": exact_wilcoxon(x),
            "wilcoxon_exact_p_raw_diff": exact_wilcoxon(by["diff"]),
            "ttest_p": float(stats.ttest_1samp(x, 0.0).pvalue),
        },
        "cluster_bootstrap": boot,
    }


def add_holm(rows, label):
    for key in ("wilcoxon_exact_p", "wilcoxon_exact_p_raw_diff", "ttest_p"):
        adj = holm([r["seed_level"][key] for r in rows])
        for r, a in zip(rows, adj):
            r["seed_level"].setdefault(f"holm_{label}", {})[key] = float(a)


def main():
    proj = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(proj / "data" / "exp3"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.root) / "clustered_stats.json"
    runs, _ = load_all(Path(a.root))
    e1 = runs[(runs.experiment == "E1") & (runs.block == 256)].copy()
    e1["strategy"] = e1["strategy"].astype(str)
    seeds, fracs = sorted(e1.seed.unique()), sorted(e1.frac.unique())
    assert len(e1[e1.strategy == "sjf"]) == len(seeds) * len(fracs), "E1 design is not balanced"
    rng = np.random.default_rng(SEED)
    base = {m: best_fixed(e1, m) for m in METS}

    primary = [compare(e1, s, base[m], m, rng) for m in METS for s in ELASTIC]
    add_holm(primary, "primary_8")
    moldable = [compare(e1, "moldable_fcfs", base[m], m, rng) for m in METS]
    add_holm(primary + moldable, "with_moldable_10")
    # other pooled E1 claims quoted in the paper (not part of either Holm family)
    secondary = [compare(e1, s, b, m, rng, reselect=False) for s, b, m in
                 [("sjf_time", "sjf", "mean_turnaround_s"), ("sjf_time", "ljf", "mean_turnaround_s"),
                  ("sjf_time", "sjf", "makespan_s"), ("ljf", "sjf", "makespan_s"),
                  ("fcfs", "sjf", "makespan_s"), ("round_robin", "sjf", "makespan_s"),
                  ("unlimited", "sjf", "makespan_s"), ("unlimited", "fcfs", "makespan_s"),
                  ("moldable_fcfs", "fcfs", "makespan_s"), ("moldable_fcfs", "fcfs", "mean_turnaround_s")]]
    secondary += [compare(e1, s, "sequential", "makespan_s", rng, reselect=False) for s in ELASTIC]
    secondary += [compare(e1, s, best_fixed(e1, m), m, rng)
                  for m in ["mean_slowdown", "max_slowdown", "p95_slowdown", "utilization"] for s in ELASTIC]

    res = {
        "design": {"seeds": [int(s) for s in seeds], "arrival_fracs": [float(f) for f in fracs],
                   "n_runs": len(seeds) * len(fracs), "bootstrap_resamples": N_BOOT, "rng_seed": SEED,
                   "best_fixed": base,
                   "min_exact_wilcoxon_p_n8": 2 / 2 ** len(seeds)},
        "primary": primary, "moldable": moldable, "secondary": secondary,
    }
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("best fixed:", base)
    for r in primary + moldable + secondary:
        s, c = r["seed_level"], r["cluster_bootstrap"]
        h = s.get("holm_primary_8") or s.get("holm_with_moldable_10") or {}
        print(f"{r['metric']:18s}{r['strategy']:16s}vs {r['baseline']:9s}"
              f"run {r['run_level']['mean_pct']:6.1f}±{r['run_level']['ci_half_pct']:4.1f} | "
              f"seed {s['mean_pct']:6.1f} t[{s['ci_pct'][0]:6.1f},{s['ci_pct'][1]:6.1f}] "
              f"pct[{c['percentile'][0]:6.1f},{c['percentile'][1]:6.1f}] "
              f"bca[{c['bca'][0]:6.1f},{c['bca'][1]:6.1f}] "
              f"resel{[round(v, 1) for v in c.get('percentile_reselecting_baseline', [])]} "
              f"{s['seeds_improved']}/8 W {s['wilcoxon_exact_p']:.4f} (diff {s['wilcoxon_exact_p_raw_diff']:.4f}) "
              f"t {s['ttest_p']:.2g} | Holm W {h.get('wilcoxon_exact_p', float('nan')):.4f} "
              f"Wd {h.get('wilcoxon_exact_p_raw_diff', float('nan')):.4f} t {h.get('ttest_p', float('nan')):.2g}")
    print("wrote", out)


if __name__ == "__main__":
    main()

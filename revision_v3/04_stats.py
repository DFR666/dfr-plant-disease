# -*- coding: utf-8 -*-
"""
Statistical tests for the revision.

Reads results/eval_summary.json and results/parts/*.npy and reports:
  1. mean +- SD accuracy per group and condition
  2. paired Wilcoxon across seeds (each method vs baseline), effect size dz
  3. exact McNemar per seed on paired predictions, key conditions
  4. share of same-crop errors (diagnosis section)

Outputs:
  results/stats_report.txt
  results/stats.json
"""
import os
import io
import sys
import json
import glob
import numpy as np
from scipy.stats import wilcoxon, binomtest

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "results")
PARTS = os.path.join(RES, "parts")

GROUPS = ["baseline", "centerloss", "cl_w0.01", "cl_w0.001", "se", "resaug", "augmix"]
CONDS = ["clean", "res112", "res56", "res28", "res14",
         "blur2", "blur4", "blur6", "blur8",
         "bright0.7", "bright0.5", "bright0.3", "bright1.5", "bright1.8",
         "occ0.2", "occ0.3", "occ0.4", "occ0.5"]
KEY = ["clean", "res112", "res56", "blur4", "bright0.3", "occ0.5"]


def group_of(tag):
    if tag.startswith("cl_w0.01"):
        return "cl_w0.01"
    if tag.startswith("cl_w0.001"):
        return "cl_w0.001"
    return tag.split("_seed")[0]


def main():
    summary = json.load(open(os.path.join(RES, "eval_summary.json"), encoding="utf-8"))
    data = {}  # group -> seed -> tag
    for tag in summary:
        data.setdefault(group_of(tag), {})[int(tag.rsplit("_seed", 1)[1])] = tag

    classes = json.load(open(os.path.join(OUT, "split_v3.json"), encoding="utf-8"))["classes"]
    labels = np.load(os.path.join(RES, "labels.npy"))
    crop = np.array([c.split("___")[0] for c in classes])

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 90)
    out("1. Accuracy per group and condition (mean +- SD over seeds, %)")
    out("=" * 90)
    header = f"{'condition':11s}" + "".join(f"{g:>17s}" for g in GROUPS)
    out(header)
    for c in CONDS:
        row = f"{c:11s}"
        for g in GROUPS:
            if g not in data:
                row += f"{'-':>17s}"
                continue
            v = [summary[data[g][s]][c] for s in data[g] if c in summary[data[g][s]]]
            row += f"{np.mean(v)*100:>10.2f}±{np.std(v)*100:<5.2f}"
        out(row)

    out()
    out("=" * 90)
    out("2. Paired Wilcoxon across seeds vs baseline (pp), effect size dz")
    out("=" * 90)
    results = {}
    for g in GROUPS[1:]:
        if g not in data:
            continue
        common = sorted(set(data["baseline"]) & set(data[g]))
        out(f"\n--- {g} - baseline  (n={len(common)} paired seeds) ---")
        for c in KEY:
            d = np.array([summary[data[g][s]][c] - summary[data["baseline"][s]][c]
                          for s in common]) * 100
            try:
                p = wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue
            except ValueError:
                p = float("nan")
            dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
            pos = int((d > 0).sum())
            out(f"  {c:10s} mean {d.mean():+7.2f}  SD {d.std(ddof=1):5.2f}  "
                f"dz {dz:+5.2f}  p={p:.4f}  positive {pos}/{len(common)}")
            results[f"{g}|{c}"] = {"mean_pp": float(d.mean()), "sd_pp": float(d.std(ddof=1)),
                                   "dz": float(dz), "wilcoxon_p": float(p), "n": len(common)}

    out()
    out("=" * 90)
    out("3. Exact McNemar on paired predictions (per seed)")
    out("=" * 90)
    for g in GROUPS[1:]:
        if g not in data:
            continue
        common = sorted(set(data["baseline"]) & set(data[g]))
        out(f"\n--- {g} vs baseline ---")
        for c in KEY:
            ps, wins = [], 0
            for s in common:
                pb = np.load(os.path.join(PARTS, f"{data['baseline'][s]}__{c}.npy"))
                pg = np.load(os.path.join(PARTS, f"{data[g][s]}__{c}.npy"))
                b = int(((pb != labels) & (pg == labels)).sum())
                cc = int(((pb == labels) & (pg != labels)).sum())
                p = binomtest(b, b + cc, 0.5).pvalue if b + cc > 0 else 1.0
                ps.append(p)
                wins += int(b > cc)
            sig = int(sum(p < 0.05 for p in ps))
            out(f"  {c:10s} median p={np.median(ps):.2e}  p<0.05 in {sig}/{len(ps)} seeds  "
                f"{g} better in {wins}/{len(ps)}")
            results[f"mcnemar|{g}|{c}"] = {"median_p": float(np.median(ps)),
                                           "sig_seeds": sig, "n": len(ps), "better": wins}

    out()
    out("=" * 90)
    out("4. Share of same-crop errors (%) by condition")
    out("=" * 90)
    for c in ["clean", "res112", "res56", "blur4", "occ0.5"]:
        row = f"{c:10s}"
        vals = {}
        for g in GROUPS:
            if g not in data:
                continue
            shares = []
            for s in data[g]:
                p = np.load(os.path.join(PARTS, f"{data[g][s]}__{c}.npy"))
                err = p != labels
                shares.append(float((crop[p] == crop[labels])[err].mean()) if err.any() else 0.0)
            vals[g] = float(np.mean(shares))
            row += f"  {g}={np.mean(shares)*100:5.1f}"
        out(row)
        results[f"same_crop|{c}"] = vals

    with open(os.path.join(RES, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(RES, "stats_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    out("\nsaved: results/stats_report.txt , results/stats.json")


if __name__ == "__main__":
    main()

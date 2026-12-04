# -*- coding: utf-8 -*-
"""
Figures and tables for the revision, from results/eval_summary.json and
results/parts/*.npy.

Outputs (results/figures/):
    fig_resolution.png   accuracy vs input resolution, mean +- SD over seeds
    fig_blur.png         accuracy vs Gaussian blur radius
    fig_brightness.png   accuracy vs brightness factor
    fig_occlusion.png    accuracy vs occlusion ratio
    fig_composition.png  share of same-crop errors vs resolution
    fig_confusion.png    row-normalised confusion matrix, baseline @112
    fig_perclass.png     bottom-15 per-class recall @112, three methods

Outputs (results/):
    tables.md            main tables in markdown
    t1_conditions.csv    accuracy mean/sd by group and condition
    t2_paired.csv        paired differences vs baseline
    t3_perclass.csv      per-class recall at 112
"""
import os
import io
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "results")
PARTS = os.path.join(RES, "parts")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

GROUPS = ["baseline", "centerloss", "se", "resaug", "augmix"]
LABEL = {"baseline": "Baseline", "centerloss": "Center loss",
         "se": "SE attention", "resaug": "Resolution aug.", "augmix": "AugMix"}
COLOR = {"baseline": "#4D4D4D", "centerloss": "#D55E00",
         "se": "#9467BD", "resaug": "#009E73", "augmix": "#0072B2"}
MARK = {"baseline": "o", "centerloss": "s", "se": "^", "resaug": "D", "augmix": "v"}


def group_of(tag):
    if tag.startswith("cl_w"):
        return tag.rsplit("_seed", 1)[0]
    return tag.split("_seed")[0]


def load():
    s = json.load(open(os.path.join(RES, "eval_summary.json"), encoding="utf-8"))
    by = {}
    for tag, d in s.items():
        by.setdefault(group_of(tag), {})[int(tag.rsplit("_seed", 1)[1])] = (tag, d)
    return by


def curve(by, groups, xs, conds, xlabel, fname, logy=False, loc="lower left"):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for g in groups:
        if g not in by:
            continue
        ys, yerr = [], []
        for c in conds:
            v = np.array([by[g][s][1][c] for s in by[g]]) * 100
            ys.append(v.mean())
            yerr.append(v.std(ddof=1))
        ax.errorbar(xs, ys, yerr=yerr, color=COLOR[g], marker=MARK[g], ms=3.5,
                    lw=1.3, capsize=2, elinewidth=0.7, label=LABEL[g])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test accuracy (%)")
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(1, 101)
    else:
        ax.set_ylim(0, 101)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=6.5, loc=loc)
    fig.tight_layout()
    path = os.path.join(FIG, fname)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    by = load()
    classes = json.load(open(os.path.join(OUT, "split_v3.json"), encoding="utf-8"))["classes"]
    labels = np.load(os.path.join(RES, "labels.npy"))
    crop = np.array([c.split("___")[0] for c in classes])

    curve(by, GROUPS, [224, 112, 56, 28, 14],
          ["clean", "res112", "res56", "res28", "res14"],
          "Input resolution (px)", "fig_resolution.png", loc="lower right")
    curve(by, GROUPS, [0, 2, 4, 6, 8],
          ["clean", "blur2", "blur4", "blur6", "blur8"],
          "Gaussian blur radius", "fig_blur.png", logy=True)
    curve(by, GROUPS, [0.3, 0.5, 0.7, 1.0, 1.5, 1.8],
          ["bright0.3", "bright0.5", "bright0.7", "clean", "bright1.5", "bright1.8"],
          "Brightness factor", "fig_brightness.png")
    curve(by, GROUPS, [0.0, 0.2, 0.3, 0.4, 0.5],
          ["clean", "occ0.2", "occ0.3", "occ0.4", "occ0.5"],
          "Occlusion ratio", "fig_occlusion.png")

    # ---- error composition ----
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    xs = [224, 112, 56]
    for g in ["baseline", "resaug", "augmix"]:
        ys = []
        for c in ["clean", "res112", "res56"]:
            shares = []
            for s in by[g]:
                p = np.load(os.path.join(PARTS, f"{by[g][s][0]}__{c}.npy"))
                err = p != labels
                shares.append(float((crop[p] == crop[labels])[err].mean()) if err.any() else 0.0)
            ys.append(np.mean(shares) * 100)
        ax.plot(xs, ys, marker=MARK[g], color=COLOR[g], lw=1.3, ms=3.5, label=LABEL[g])
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["224", "112", "56"])
    ax.set_xlabel("Input resolution (px)")
    ax.set_ylabel("Same-crop share of errors (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_composition.png"))
    plt.close(fig)

    # ---- confusion matrix, baseline seed 42 @112 ----
    tag = by["baseline"][42][0]
    p = np.load(os.path.join(PARTS, f"{tag}__res112.npy"))
    n = len(classes)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (labels, p), 1)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=0.5, interpolation="nearest")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Row-normalised frequency", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_confusion.png"))
    plt.close(fig)
    print("wrote fig_confusion.png (labels hidden; class order in split_v3.json)")

    # ---- per-class recall @112, bottom 15 ----
    recalls = {}
    for g in ["baseline", "centerloss", "resaug", "augmix"]:
        vals = []
        for s in by[g]:
            p = np.load(os.path.join(PARTS, f"{by[g][s][0]}__res112.npy"))
            r = np.array([(p[labels == i] == i).mean() if (labels == i).any() else 0
                          for i in range(n)])
            vals.append(r)
        recalls[g] = np.mean(vals, axis=0)
    order = np.argsort(recalls["baseline"])[:15]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    w = 0.2
    for j, g in enumerate(["baseline", "centerloss", "resaug", "augmix"]):
        ax.bar(np.arange(len(order)) + (j - 1.5) * w, recalls[g][order] * 100,
               width=w, color=COLOR[g], label=LABEL[g])
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([classes[i].replace("___", " / ") for i in order],
                       rotation=45, ha="right", fontsize=5.5)
    ax.set_ylabel("Recall (%) at 112 px")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6, ncol=4)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_perclass.png"))
    plt.close(fig)

    # ---- tables ----
    conds = ["clean", "res112", "res56", "res28", "blur2", "blur4",
             "bright0.3", "occ0.3", "occ0.5"]
    groups_all = ["baseline", "centerloss", "cl_w0.01", "cl_w0.001", "se", "resaug", "augmix"]
    lines = ["# Accuracy (%), mean ± SD over seeds", "",
             "| Condition | " + " | ".join(g for g in groups_all) + " |",
             "|---|" + "---|" * len(groups_all)]
    rows_csv = ["condition," + ",".join(f"{g}_mean,{g}_sd" for g in groups_all)]
    for c in conds:
        cells, csv = [], [c]
        for g in groups_all:
            if g not in by:
                cells.append("—"); csv += ["", ""]
                continue
            v = np.array([by[g][s][1][c] for s in by[g]]) * 100
            cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
            csv += [f"{v.mean():.2f}", f"{v.std(ddof=1):.2f}"]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
        rows_csv.append(",".join(csv))
    open(os.path.join(RES, "t1_conditions.csv"), "w", encoding="utf-8").write("\n".join(rows_csv))

    lines += ["", "## Paired difference vs baseline (pp), Wilcoxon p", "",
              "| Method | 112 | 56 | blur4 | occ0.5 |", "|---|---|---|---|---|"]
    rows2 = ["method,condition,mean_pp,sd_pp,n"]
    for g in ["centerloss", "cl_w0.01", "cl_w0.001", "se", "resaug", "augmix"]:
        common = sorted(set(by["baseline"]) & set(by[g]))
        cells = []
        for c in ["res112", "res56", "blur4", "occ0.5"]:
            d = np.array([by[g][s][1][c] - by["baseline"][s][1][c] for s in common]) * 100
            cells.append(f"{d.mean():+.2f}")
            rows2.append(f"{g},{c},{d.mean():.2f},{d.std(ddof=1):.2f},{len(common)}")
        lines.append(f"| {g} (n={len(common)}) | " + " | ".join(cells) + " |")
    open(os.path.join(RES, "t2_paired.csv"), "w", encoding="utf-8").write("\n".join(rows2))
    open(os.path.join(RES, "tables.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # per-class csv
    with open(os.path.join(RES, "t3_perclass.csv"), "w", encoding="utf-8") as f:
        f.write("class,baseline,centerloss,resaug,augmix\n")
        for i in range(n):
            f.write(f"{classes[i]}," + ",".join(f"{recalls[g][i]:.4f}" for g in
                                                ["baseline", "centerloss", "resaug", "augmix"]) + "\n")

    print("wrote results/tables.md, t1_conditions.csv, t3_perclass.csv")


if __name__ == "__main__":
    main()

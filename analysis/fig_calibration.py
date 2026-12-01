"""Figures 4-5: calibration. 95% interval coverage and z^2 vs k; PIT histograms at small and large k.
    python analysis/fig_calibration.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import norm

import common as c

XPOS = {k: i for i, k in enumerate(c.KS)}
PIT_MODELS = ["Single (homosk.)", "ScaML desc-fixed", "HyperBO+ empirical", "Pooled + desc", "PACOH MAP"]


def coverage_z2():
    """Fig 4: median over liquids of 95% coverage (target 0.95) and z^2 (target 1, log scale) vs k."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained", sharex=True)
    for r, (metric, target) in enumerate([("cover95", 0.95), ("z2", 1.0)]):
        med = c.per_liquid(metric).groupby(["label", "outcome", "k"])["value"].median().reset_index()
        for j, o in enumerate(c.OUTCOMES):
            ax = axes[r, j]
            ax.axhline(target, color="0.4", lw=1.0, ls=(0, (4, 3)), zorder=1)
            for lbl in c.MODEL_ORDER:
                g = med[(med.label == lbl) & (med.outcome == o)].sort_values("k")
                if len(g):
                    ax.plot([XPOS[k] for k in g.k], g.value, ms=4, lw=1.3, **c.style(lbl))
            ax.set_xticks(range(len(c.KS)), [str(k) for k in c.KS])
            if metric == "z2":
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, 1.02)
            if r == 0:
                ax.set_title(c.OUTCOME_LABEL[o])
            if r == 1:
                ax.set_xlabel("Context size k")
            if j == 0:
                ax.set_ylabel("95% interval coverage\n(dashed = nominal 0.95)" if metric == "cover95"
                              else "Mean z² (log scale)\n(dashed = calibrated, 1)")
    handles = [Line2D([], [], lw=1.3, ms=4, label=l, **c.style(l)) for l in c.MODEL_ORDER]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False)
    fig.suptitle("Calibration vs context size: median over 15 liquids. Coverage < 0.95 and z² > 1 = over-confident")
    c.save(fig, "04_calibration_coverage_z2")


def pit():
    """Fig 5: PIT histograms (Φ((y - mean) / sd_obs)) pooled over liquids, k = 3 and k = 40. Flat = calibrated;
    U-shape = over-confident; hump = under-confident; slope = biased."""
    preds = c.all_predictions()
    preds = preds[preds.label.isin(PIT_MODELS) & preds.k.isin([3, 40])]
    preds["pit"] = norm.cdf((preds.y - preds["mean"]) / np.sqrt(preds.obs_var.clip(lower=1e-12)))
    cols = [(o, k) for o in c.OUTCOMES for k in (3, 40)]
    fig, axes = plt.subplots(len(PIT_MODELS), len(cols), figsize=(12.5, 9), layout="constrained", sharex=True)
    bins = np.linspace(0, 1, 11)
    for i, lbl in enumerate(PIT_MODELS):
        for j, (o, k) in enumerate(cols):
            ax = axes[i, j]
            v = preds[(preds.label == lbl) & (preds.outcome == o) & (preds.k == k)].pit
            ax.hist(v, bins=bins, density=True, color=c.STYLE[lbl][0], alpha=0.75, edgecolor="white", lw=0.5)
            ax.axhline(1.0, color="0.3", lw=0.8, ls=(0, (4, 3)))
            ax.set_ylim(0, 4)
            ax.set_yticks([0, 1, 2, 3, 4])
            if i == 0:
                ax.set_title(f"{c.OUTCOME_LABEL[o]}\nk = {k}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(lbl, fontsize=8)
            else:
                ax.tick_params(labelleft=False)
            if i == len(PIT_MODELS) - 1:
                ax.set_xlabel("PIT")
            if len(v) == 0:
                ax.text(0.5, 0.5, "no k = 3 fit\n(single-task)" if k == 3 else "n/a", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="0.4")
    fig.suptitle("PIT histograms, query trials pooled over 15 liquids (density; dashed = perfectly calibrated). "
                 "U-shape = over-confident, hump = under-confident, tilt = biased")
    c.save(fig, "05_pit_histograms")


def main():
    coverage_z2()
    pit()


if __name__ == "__main__":
    main()

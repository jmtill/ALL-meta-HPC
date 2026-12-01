"""Figures 6-7 (Phase 16): noise models compared by 5-fold CV within each liquid, and each model's predicted
trial noise against the measured replicate noise.
    python analysis/fig_noise.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as c
from allmeta.evaluation.tasks import load_liquids

NOISE = ["Single (homosk.)", "Single (fixed)", "Single (smoothed)", "Single (hetGP)"]
METRICS = [("cv.nlpd", "NLPD (lower is better)", None), ("cv.z2", "Mean z² (1 = calibrated; log)", 1.0),
           ("cv.cover95", "95% coverage (0.95 = nominal)", 0.95)]


def cv_by_liquid():
    """Fig 6: per liquid and outcome, every noise level's CV NLPD, z^2 and coverage."""
    s = c.summary("cv")
    liquids = sorted(s.target.unique())
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.5), layout="constrained", sharey=True)
    for i, o in enumerate(c.OUTCOMES):
        for j, (col, xlabel, ref) in enumerate(METRICS):
            ax = axes[i, j]
            g = s[s.outcome == o]
            for n, lbl in enumerate(NOISE):
                h = g[g.label == lbl].set_index("target").reindex(liquids)[col]
                if h.notna().any():
                    ax.plot(h.to_numpy(), np.arange(len(liquids)) + (n - 1.5) * 0.12, ls="", ms=5,
                            marker=c.STYLE[lbl][2], color=c.STYLE[lbl][0] if lbl == c.BASELINE else
                            ["#000000", "#e41a1c", "#377eb8", "#4daf4a"][n], label=lbl, alpha=0.9)
                    med = h.median()
                    ax.axvline(med, color=["#000000", "#e41a1c", "#377eb8", "#4daf4a"][n], lw=0.8, alpha=0.6,
                               ls=(0, (3, 2)))
            if ref is not None:
                ax.axvline(ref, color="0.5", lw=1.2)
            if col == "cv.z2":
                ax.set_xscale("log")
            ax.set_yticks(range(len(liquids)), liquids)
            ax.invert_yaxis()
            if i == 0:
                ax.set_title(xlabel)
            if j == 0:
                ax.set_ylabel(c.OUTCOME_LABEL[o], fontsize=10)
            ax.grid(axis="y", color="0.92", lw=0.6)
    handles = [Line2D([], [], ls="", marker=c.STYLE[l][2], color=col, label=l) for l, col in
               zip(NOISE, ["#000000", "#e41a1c", "#377eb8", "#4daf4a"])]
    handles.append(Line2D([], [], color="0.4", ls=(0, (3, 2)), lw=0.8, label="median over liquids"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Phase 16: single-task noise models, 5-fold CV within each liquid "
                 "(smoothed and hetGP apply to the signed outcome only)")
    c.save(fig, "06_noise_models_cv_by_liquid")


def observed_noise(liquids):
    """(target, row) -> measured variance of the trial mean, var / n, from the replicates (signed error)."""
    rows = []
    for name, l in liquids.items():
        s = l.first_run().signed
        rows.append(pd.DataFrame({"target": name, "row": np.arange(len(s.mean)),
                                  "obs_noise": (s.var / s.count).numpy()}))
    return pd.concat(rows)


def predicted_vs_observed():
    """Fig 7: predicted noise of a trial mean (obs_var - latent_var) vs measured var / n, signed outcome.
    Single-task: 5-fold CV predictions; transfer models: k = 40 query predictions. The measured value is itself a
    noisy (chi-square) estimate, so scatter around y = x is expected; the median ratio is the summary."""
    obs = observed_noise(load_liquids())
    cv = c.predictions("single_cv")
    cv = cv[cv.outcome == "signed"]
    tr = c.all_predictions(("scaml", "scaml_tuned", "hyperbo", "pooled", "pacoh_map", "pacoh_svgd"))
    tr = tr[(tr.outcome == "signed") & (tr.k == 40)]
    p = pd.concat([cv, tr], ignore_index=True)
    p["pred_noise"] = (p.obs_var - p.latent_var).clip(lower=1e-9)
    p = p.merge(obs, on=["target", "row"])
    labels = NOISE + [l for l in c.TRANSFER if l in set(p.label)]
    ncol = 4
    nrow = int(np.ceil(len(labels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.8 * nrow), layout="constrained", sharex=True, sharey=True)
    lo, hi = 1e-6, 1e-1
    table = []
    for ax, lbl in zip(axes.flat, labels):
        g = p[p.label == lbl]
        ratio = np.median(g.pred_noise / g.obs_noise)
        table.append({"label": lbl, "median_pred_over_measured": ratio, "n": len(g)})
        ax.scatter(g.obs_noise, g.pred_noise, s=4, alpha=0.25, color=c.STYLE[lbl][0], lw=0, rasterized=True)
        ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{lbl}\nmedian predicted/measured = {ratio:.2f}", fontsize=8.5)
    for ax in axes.flat[len(labels):]:
        ax.set_visible(False)
    for j in range(ncol):                                   # x label on the lowest visible panel of each column
        col = [axes[r, j] for r in range(nrow) if r * ncol + j < len(labels)]
        col[-1].set_xlabel("Measured var/n (relative error²)")
        col[-1].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted noise (relative error²)")
    fig.suptitle("Predicted vs measured noise of a trial mean, signed error (single-task: 5-fold CV; transfer: k = 40). "
                 "Line = y = x")
    c.save(fig, "07_predicted_vs_measured_noise")
    c.save_table(pd.DataFrame(table), "07_noise_ratio")


def main():
    cv_by_liquid()
    predicted_vs_observed()


if __name__ == "__main__":
    main()

"""Figures 1-3: few-shot curves, the rule-A verdict as a forest plot, and the per-liquid win/loss heatmap.
    python analysis/fig_headline.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

import common as c
from allmeta.evaluation.verdict import sign_test

XPOS = {k: i for i, k in enumerate(c.KS)}


def clipped(ax, x, y, top, **kw):
    """Plot y, drawing values above `top` at `top` with an up-triangle and their value, so none are hidden."""
    y = np.asarray(y, float)
    ax.plot(x, np.minimum(y, top), **kw)
    for xi, yi in zip(x, y):
        if np.isfinite(yi) and yi > top:
            ax.plot(xi, top, marker="^", color=kw.get("color"), ms=6, clip_on=False, zorder=5)
            ax.annotate(f"{yi:.0f}", (xi, top), xytext=(3, -2), textcoords="offset points", fontsize=7,
                        color=kw.get("color"), va="top")


LIMITS = {("nlpd", "signed"): (-2.4, 1.0), ("nlpd", "log_sd"): (0.9, 2.8), ("nlpd", "log_abs"): (0.8, 9.0),
          ("rmse", "signed"): (0.0, 0.18), ("rmse", "log_sd"): (0.6, 1.1), ("rmse", "log_abs"): (0.5, 2.2)}
YLABEL = {"nlpd": "NLPD (lower is better)", "rmse": "RMSE (outcome units)"}


def fewshot_all():
    """Fig 1a: median over liquids of NLPD and RMSE vs k, every model."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), layout="constrained", sharex=True)
    for r, metric in enumerate(["nlpd", "rmse"]):
        med = c.per_liquid(metric).groupby(["label", "outcome", "k"])["value"].median().reset_index()
        for j, o in enumerate(c.OUTCOMES):
            ax, (lo, hi) = axes[r, j], LIMITS[(metric, o)]
            for lbl in c.MODEL_ORDER:
                g = med[(med.label == lbl) & (med.outcome == o)].sort_values("k")
                if len(g):
                    clipped(ax, [XPOS[k] for k in g.k], g.value, hi, label=lbl, ms=4, lw=1.4, **c.style(lbl))
            ax.set_ylim(lo, hi)
            ax.set_xticks(range(len(c.KS)), [str(k) for k in c.KS])
            if r == 0:
                ax.set_title(c.OUTCOME_LABEL[o])
            if r == 1:
                ax.set_xlabel("Context size k (target trials seen)")
            if j == 0:
                ax.set_ylabel(YLABEL[metric])
    handles = [Line2D([], [], lw=1.4, ms=4, label=l, **c.style(l)) for l in c.MODEL_ORDER]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False)
    fig.suptitle("Few-shot curves: median over 15 target liquids (▲ = off-scale value)")
    c.save(fig, "01a_fewshot_curves_all_models")


def fewshot_families():
    """Fig 1b: one column per model family, median line + interquartile band, single-task baseline in black."""
    fams = {"Single-task noise levels": [l for l in c.MODEL_ORDER if l.startswith("Single")],
            "ScaML-GP": ["ScaML data", "ScaML desc-fixed", "ScaML desc-prior"],
            "HyperBO+": ["HyperBO+ gamma", "HyperBO+ empirical"], "Pooled features": ["Pooled", "Pooled + desc"],
            "PACOH": ["PACOH MAP", "PACOH SVGD"]}
    p = c.per_liquid("nlpd")
    q = p.groupby(["label", "outcome", "k"])["value"].quantile([0.25, 0.5, 0.75]).unstack().reset_index()
    fig, axes = plt.subplots(3, len(fams), figsize=(13, 7.8), layout="constrained", sharex=True, sharey="row")
    for i, o in enumerate(c.OUTCOMES):
        lo, hi = LIMITS[("nlpd", o)]
        for j, (fam, labels) in enumerate(fams.items()):
            ax = axes[i, j]
            for lbl in ([c.BASELINE] if fam != "Single-task noise levels" else []) + labels:
                g = q[(q.label == lbl) & (q.outcome == o)].sort_values("k")
                if not len(g):
                    continue
                x = [XPOS[k] for k in g.k]
                st = c.style(lbl)
                ax.fill_between(x, np.minimum(g[0.25], hi), np.minimum(g[0.75], hi), color=st["color"], alpha=0.12, lw=0)
                clipped(ax, x, g[0.5], hi, label=lbl, ms=3.5, lw=1.4, **st)
            ax.set_ylim(lo, hi)
            ax.set_xticks(range(len(c.KS)), [str(k) for k in c.KS])
            if i == 0:
                ax.set_title(fam)
            if i == 2:
                ax.set_xlabel("Context size k")
            if j == 0:
                ax.set_ylabel(f"{c.OUTCOME_LABEL[o]}\nNLPD")
            if i == 0:
                ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7)
    fig.suptitle("Few-shot NLPD by model family: median and interquartile range over 15 liquids "
                 "(black = single-task homoskedastic baseline)")
    c.save(fig, "01b_fewshot_curves_by_family")


def forest():
    """Fig 2: rule A per liquid, model - single-task NLPD averaged over k = 3, 5, 10."""
    d = c.paired_diffs()
    labels = [l for l in c.TRANSFER if l in set(d.label)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    rows = []
    for j, o in enumerate(c.OUTCOMES):
        ax = axes[j]
        for i, lbl in enumerate(labels):
            g = d[(d.label == lbl) & (d.outcome == o)]["diff"].to_numpy()
            n, wins = len(g), int((g < 0).sum())
            p = sign_test(wins, n)
            helps = np.median(g) < 0 and p < 0.05
            rows.append({"outcome": o, "label": lbl, "n": n, "wins": wins, "median_diff": np.median(g), "p": p, "helps": helps})
            y = i + rng.uniform(-0.18, 0.18, n)
            ax.scatter(g, y, s=12, c=np.where(g < 0, "#2166ac", "#b2182b"), alpha=0.7, lw=0, zorder=3)
            ax.plot(np.median(g), i, marker="D", ms=7, mfc="black" if helps else "white", mec="black", zorder=4)
            ax.annotate(f"{wins}/{n}  p={p:.3f}" if p >= 0.001 else f"{wins}/{n}  p<0.001", (1.0, i),
                        xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, fontweight="bold" if helps else "normal")
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_title(c.OUTCOME_LABEL[o])
        ax.set_xlabel("ΔNLPD vs single-task (symlog; < 0 = transfer better)")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
    handles = [Line2D([], [], marker="o", ls="", color="#2166ac", label="liquid where the model is better"),
               Line2D([], [], marker="o", ls="", color="#b2182b", label="liquid where it is worse"),
               Line2D([], [], marker="D", ls="", mfc="black", mec="black", label="median, passes rule A"),
               Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="median, does not pass")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Rule A verdict: NLPD averaged over k = 3, 5, 10, paired per liquid vs single-task homoskedastic "
                 "(passes: median < 0 and sign test p < 0.05)")
    c.save(fig, "02_verdict_forest")
    c.save_table(pd.DataFrame(rows), "02_verdict_rule_A")


def heatmap():
    """Fig 3: per-liquid ΔNLPD (rule A), models x liquids, one panel per outcome; wins of 15 at the right."""
    d = c.paired_diffs()
    labels = [l for l in c.TRANSFER if l in set(d.label)]
    liquids = sorted(d.target.unique())
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), layout="constrained", sharex=True)
    for i, o in enumerate(c.OUTCOMES):
        ax = axes[i]
        m = d[d.outcome == o].pivot(index="label", columns="target", values="diff").reindex(index=labels, columns=liquids)
        im = ax.imshow(m.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(c.OUTCOME_LABEL[o], loc="left")
        ax.spines[:].set_visible(False)
        wins = (m < 0).sum(axis=1)
        for y, lbl in enumerate(labels):
            ax.annotate(f"{int(wins[lbl])}/15", (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7)
    axes[-1].set_xticks(range(len(liquids)), liquids, rotation=45, ha="right")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, extend="both", pad=0.06)
    cb.set_label("ΔNLPD vs single-task (blue = transfer better; clipped at ±3)")
    fig.suptitle("Per-liquid transfer gain, rule A (NLPD mean over k = 3, 5, 10); right: liquids won")
    c.save(fig, "03_winloss_heatmap")


def main():
    fewshot_all()
    fewshot_families()
    forest()
    heatmap()


if __name__ == "__main__":
    main()

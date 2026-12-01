"""Figures 8-11: why the results look the way they do.
  8  context vs query shift: the Sobol start is far worse than the optimized trials that are scored
  9  transfer gain vs how unusual the target liquid's descriptors are
 10  nested tuning: inner score over the hyperparameter grid, and how often each value was chosen
 11  cost vs accuracy
    python analysis/fig_mechanism.py"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

import common as c
from allmeta.evaluation.tasks import load_descriptors, load_liquids


def phase_shift():
    """Fig 8a: trial mean |e| vs trial index per liquid (log scale) with the three phases shaded.
    Fig 8b: per liquid, median mean |e| of trials 0-9 (centre + Sobol) vs trials 40+ (the query set)."""
    liquids = load_liquids()
    names = sorted(liquids)
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.5), layout="constrained", sharex=True, sharey=True)
    rows = []
    for ax, name in zip(axes.flat, names):
        s = liquids[name].first_run().absolute
        y = s.mean.numpy() * 100
        ax.axvspan(-0.5, 9.5, color="#fdae61", alpha=0.25, lw=0)
        ax.axvspan(39.5, len(y) - 0.5, color="#abd9e9", alpha=0.35, lw=0)
        ax.plot(np.arange(len(y)), y, ".", ms=3, color="0.2")
        ax.plot(np.arange(len(y)), np.minimum.accumulate(y), color="#d7191c", lw=1.0)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=8.5)
        rows.append({"liquid": name, "context_median_pct": np.median(y[:10]), "query_median_pct": np.median(y[40:]),
                     "ratio": np.median(y[:10]) / np.median(y[40:])})
    for ax in axes[-1]:
        ax.set_xlabel("Trial index")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean |error| (% of volume)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#fdae61", alpha=0.4, label="trials 0-9: centre + Sobol (context at k ≤ 10)"),
               plt.Rectangle((0, 0), 1, 1, color="#abd9e9", alpha=0.6, label="trials 40+: query set"),
               Line2D([], [], color="#d7191c", lw=1, label="best so far")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Each liquid's optimization run: the trials a k ≤ 10 model sees are far worse than the trials it is scored on")
    c.save(fig, "08a_trial_trajectories")

    t = pd.DataFrame(rows).sort_values("ratio")
    c.save_table(t, "08_context_vs_query_shift")
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    y = np.arange(len(t))
    ax.hlines(y, t.query_median_pct, t.context_median_pct, color="0.75", lw=2)
    ax.plot(t.context_median_pct, y, "o", color="#e66101", label="trials 0-9 (centre + Sobol)")
    ax.plot(t.query_median_pct, y, "o", color="#2c7bb6", label="trials 40+ (query)")
    for yi, (r, x) in enumerate(zip(t.ratio, t.context_median_pct)):
        ax.annotate(f"×{r:.1f}", (x, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(y, t.liquid)
    ax.set_xscale("log")
    ax.set_xlabel("Median trial mean |error| (% of volume, log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("Context-to-query shift per liquid (ratio = how many times worse the first 10 trials are)")
    c.save(fig, "08b_context_vs_query_shift")


def descriptor_distance():
    """Fig 9: rule-A gain per liquid vs the target's distance to its nearest source liquid in standardized
    descriptor space (standardized on the 14 sources, as the models see it)."""
    D = load_descriptors()
    names = sorted(D)
    dist = {}
    for t in names:
        src = [n for n in names if n != t]
        Z = np.stack([D[n].numpy() for n in src])
        mu, sd = Z.mean(0), Z.std(0, ddof=1)
        zs, zt = (Z - mu) / sd, (D[t].numpy() - mu) / sd
        dist[t] = np.sqrt(((zs - zt) ** 2).sum(1)).min()
    d = c.paired_diffs()
    d["distance"] = d.target.map(dist)
    models = ["ScaML desc-fixed", "Pooled + desc", "HyperBO+ empirical", "PACOH MAP"]
    fig, axes = plt.subplots(3, len(models), figsize=(12.5, 8.5), layout="constrained", sharex=True)
    table = []
    for i, o in enumerate(c.OUTCOMES):
        for j, m in enumerate(models):
            ax = axes[i, j]
            g = d[(d.outcome == o) & (d.label == m)]
            rho, p = spearmanr(g.distance, g["diff"])
            table.append({"outcome": o, "label": m, "spearman_rho": rho, "p": p})
            ax.axhline(0, color="0.4", lw=0.8)
            ax.scatter(g.distance, g["diff"], s=18, color=c.STYLE[m][0], alpha=0.85, lw=0)
            for _, r in g.iterrows():
                if r.distance > 1.0:                        # the three outlying liquids
                    ax.annotate(r.target, (r.distance, r["diff"]), xytext=(-4, 4), textcoords="offset points",
                                fontsize=7, ha="right")
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xscale("log")
            ax.set_title(f"ρ = {rho:.2f}, p = {p:.2f}", fontsize=7.5, loc="left")
            if i == 0:
                ax.annotate(m, (0.5, 1.18), xycoords="axes fraction", ha="center", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{c.OUTCOME_LABEL[o]}\nΔNLPD vs single (symlog)")
            if i == 2:
                ax.set_xlabel("Distance to nearest source liquid\n(standardized descriptors, log)")
    fig.suptitle("Does transfer help less for unusual liquids? Rule-A gain (< 0 = transfer better) vs descriptor distance "
                 "(ρ = Spearman over 15 liquids)")
    c.save(fig, "09_gain_vs_descriptor_distance")
    c.save_table(pd.DataFrame(table), "09_gain_vs_distance_spearman")
    c.save_table(pd.DataFrame({"liquid": list(dist), "nearest_source_distance": list(dist.values())}), "09_descriptor_distance")


def tuning():
    """Fig 10: inner tuning score (mean inner NLPD) relative to the best setting, per outer target, for ScaML
    descriptor-prior strength and the PACOH MAP grid; the chosen cell is boxed. Bottom: how often each value won."""
    t = pd.read_csv(c.RESULTS / "tune" / "summary.csv")
    t = t[t.status == "finished"].copy()
    t["p"] = t.params.apply(json.loads)
    grids = {"scaml": lambda p: f"conc. {p['descriptor_concentration']:g}",
             "pacoh": lambda p: f"pf {p['prior_factor']:g}, fd {p['feature_dim']}"}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1]})
    vmax = 1.0
    for i, (model, name) in enumerate(grids.items()):
        g = t[t.model == model].copy()
        g["setting"] = g.p.apply(name)
        order = sorted(g.setting.unique(), key=lambda s: [float(x.split()[-1]) if x.split()[-1].replace(".", "").isdigit() else x for x in s.replace(",", "").split(" ")[1::2]])
        for j, o in enumerate(c.OUTCOMES):
            ax = axes[i, j]
            m = g[g.outcome == o].pivot(index="target", columns="setting", values="score")[order]
            rel = m.sub(m.min(axis=1), axis=0)
            im = ax.imshow(rel.to_numpy(), cmap="magma_r", vmin=0, vmax=vmax, aspect="auto")
            best = rel.to_numpy().argmin(1)
            for r, b in enumerate(best):
                ax.add_patch(plt.Rectangle((b - 0.5, r - 0.5), 1, 1, fill=False, ec="#00a0ff", lw=1.6))
            ax.set_xticks(range(len(order)), order, rotation=50, ha="right", fontsize=7)
            ax.set_yticks(range(len(rel)), rel.index, fontsize=7)
            counts = pd.Series(best).value_counts().reindex(range(len(order)), fill_value=0)
            ax.set_title(f"{'ScaML desc-prior' if model == 'scaml' else 'PACOH MAP'}: {c.OUTCOME_LABEL[o]}\n"
                         f"chosen: " + ", ".join(f"{n}" for n in counts.to_numpy()), fontsize=8)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, extend="max")
    cb.set_label("Inner NLPD above the best setting for that target (0 = chosen)")
    fig.suptitle("Nested tuning: per outer target, inner score relative to its best setting (box = chosen). "
                 "Title counts = how often each column was chosen. Choices at a grid edge suggest the grid is too narrow")
    c.save(fig, "10_tuning_grids")


def cost_accuracy():
    """Fig 11: median CPU seconds per cell vs median rule-A ΔNLPD, per outcome."""
    s = c.summary()
    cost = s.groupby("label").seconds.median()
    d = c.paired_diffs().groupby(["label", "outcome"])["diff"].median().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained", sharex=True)
    for ax, o in zip(axes, c.OUTCOMES):
        g = d[d.outcome == o]
        ax.axhline(0, color="0.4", lw=0.8)
        ax.plot(cost[c.BASELINE], 0, marker="o", color="black", ms=7)
        for _, r in g.iterrows():
            st = c.STYLE[r.label]
            ax.plot(cost[r.label], r["diff"], marker=st[2], color=st[0], ms=7, ls="", mec="white", mew=0.5)
        ax.set_xscale("log")
        wide = g["diff"].abs().max() > 3
        if wide:
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(c.OUTCOME_LABEL[o])
        ax.set_xlabel("Median CPU time per cell (s, log; 2 cores on Hazel)")
        ax.set_ylabel("Median ΔNLPD vs single-task" + (" (symlog)" if wide else "") + "\n< 0 = better")
    labels = [l for l in c.MODEL_ORDER if l == c.BASELINE or l in set(d.label)]
    handles = [Line2D([], [], ls="", marker=c.STYLE[l][2], color=c.STYLE[l][0], ms=7, label=l) for l in labels]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Cost vs accuracy: a cell = one target liquid, all six context sizes")
    c.save(fig, "11_cost_vs_accuracy")


def main():
    phase_shift()
    descriptor_distance()
    tuning()
    cost_accuracy()


if __name__ == "__main__":
    main()

"""Figure 12: E|e| on the raw scale (% of volume), the quantity the optimizer minimizes. Two routes per model:
  folded   E|e| = folded-normal mean of the signed-error prediction (mu) and the log-SD prediction (log sigma),
           by Monte Carlo over both posteriors (independent); the observation interval adds the sampling
           scatter of a mean of n replicates (allmeta.noise.folded)
  lognorm  exp of the log-mean-|e| prediction (median back-transform); interval exp(m +- 1.96 sd_obs)
Scored on the query trials against the measured trial mean |e|:
  log10 RMSE (relative accuracy, since |e| spans 0.3-90%), 95% interval coverage, Spearman rank correlation, and
  regret = measured mean |e| of the query trial the model ranks best minus the best measured (percentage points).
Single-task pairing for the folded route: signed noise level X with log SD fixed (the best log-SD model in CV),
except homoskedastic, which pairs with homoskedastic.
    python analysis/fig_raw_abs_error.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

import common as c
from allmeta.noise.folded import folded_mean, folded_variance
from allmeta.evaluation.tasks import load_liquids
import torch

S = 400
KEY = ["label", "seed", "target", "k", "row"]
SHOW = ["Single (homosk.)", "ScaML desc-fixed", "HyperBO+ empirical", "Pooled + desc", "PACOH MAP"]


def measured():
    rows = []
    for name, l in load_liquids().items():
        a = l.first_run().absolute
        rows.append(pd.DataFrame({"target": name, "row": np.arange(len(a.mean)), "abs_pct": a.mean.numpy() * 100}))
    return pd.concat(rows)


def folded_route(p):
    s = p[p.outcome == "signed"].copy()
    l = p[p.outcome == "log_sd"].copy()
    s["pair"] = s.label.where(~s.label.isin(["Single (smoothed)", "Single (hetGP)"]), "Single (fixed)")
    l = l.rename(columns={"label": "pair"})
    m = s.merge(l[["pair", "seed", "target", "k", "row", "mean", "latent_var"]], on=["pair", "seed", "target", "k", "row"],
                suffixes=("_mu", "_ls"))
    rng = np.random.default_rng(0)
    out = []
    for lbl, g in m.groupby("label"):
        mu = g.mean_mu.to_numpy()[:, None] + np.sqrt(g.latent_var_mu.clip(lower=0).to_numpy())[:, None] * rng.standard_normal((len(g), S))
        ls = g.mean_ls.to_numpy()[:, None] + np.sqrt(g.latent_var_ls.clip(lower=0).to_numpy())[:, None] * rng.standard_normal((len(g), S))
        mu_t, sig_t = torch.as_tensor(mu), torch.as_tensor(np.exp(ls))
        val = folded_mean(mu_t, sig_t).numpy()                                   # E|e| per draw
        scatter = np.sqrt(folded_variance(mu_t, sig_t).numpy() / g["count"].to_numpy()[:, None])
        draws = val + scatter * rng.standard_normal(val.shape)                  # a new trial's measured mean |e|
        out.append(g[KEY].assign(route="folded", pred=val.mean(1) * 100,
                                  lo=np.quantile(draws, 0.025, axis=1) * 100, hi=np.quantile(draws, 0.975, axis=1) * 100))
    return pd.concat(out)


def lognormal_route(p):
    g = p[p.outcome == "log_abs"]
    sd = np.sqrt(g.obs_var.clip(lower=0))
    return g[KEY].assign(route="lognorm", pred=np.exp(g["mean"]) * 100, lo=np.exp(g["mean"] - 1.96 * sd) * 100,
                         hi=np.exp(g["mean"] + 1.96 * sd) * 100)


def score(df):
    def per(g):
        y, pr = g.abs_pct.to_numpy(), g.pred.to_numpy()
        best = np.argmin(pr)
        return pd.Series({"log_rmse": np.sqrt(np.mean((np.log10(pr) - np.log10(y)) ** 2)),
                          "cover95": np.mean((y >= g.lo) & (y <= g.hi)),
                          "spearman": spearmanr(pr, y).statistic if np.std(pr) > 0 else np.nan,
                          "regret_pp": y[best] - y.min(), "best_measured_pp": y.min()})
    s = df.groupby(["label", "route", "seed", "target", "k"]).apply(per, include_groups=False).reset_index()
    return s.groupby(["label", "route", "target", "k"], as_index=False).mean(numeric_only=True).drop(columns="seed")


def main():
    p = c.all_predictions()
    pred = pd.concat([folded_route(p), lognormal_route(p)]).merge(measured(), on=["target", "row"])
    s = score(pred)
    c.save_table(s, "12_raw_abs_error_scores")
    med = s.groupby(["label", "route", "k"], as_index=False).median(numeric_only=True)
    c.save_table(med, "12_raw_abs_error_medians")
    xpos = {k: i for i, k in enumerate(c.KS)}

    # 12a: route comparison for five models
    metrics = [("log_rmse", "log10 RMSE of mean |e|\n(0.3 = factor 2)"), ("cover95", "95% interval coverage"),
               ("spearman", "Spearman ρ (ranking)"), ("regret_pp", "Regret (percentage points of volume)")]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3), layout="constrained", sharex=True)
    for ax, (mcol, ylab) in zip(axes, metrics):
        for lbl in SHOW:
            for route, ls in [("folded", "-"), ("lognorm", ":")]:
                g = med[(med.label == lbl) & (med.route == route)].sort_values("k")
                st = c.style(lbl)
                ax.plot([xpos[k] for k in g.k], g[mcol], color=st["color"], marker=st["marker"], ls=ls, ms=4, lw=1.4)
        if mcol == "cover95":
            ax.axhline(0.95, color="0.5", lw=0.9, ls=(0, (4, 3)))
            ax.set_ylim(0, 1.02)
        ax.set_xticks(range(len(c.KS)), [str(k) for k in c.KS])
        ax.set_xlabel("Context size k")
        ax.set_ylabel(ylab)
    handles = [Line2D([], [], color=c.STYLE[l][0], marker=c.STYLE[l][2], ls="-", label=l) for l in SHOW]
    handles += [Line2D([], [], color="0.3", ls="-", label="folded normal (signed + log SD)"),
                Line2D([], [], color="0.3", ls=":", label="exp(log mean |e|)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False)
    fig.suptitle("Mean |error| on the raw scale: folded-normal route vs log-normal route (median over 15 liquids)")
    c.save(fig, "12a_raw_abs_error_routes")

    # 12b: regret, every model, best route per model marked
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained", sharey=True)
    labels = [l for l in c.MODEL_ORDER if l in set(med.label)]
    for ax, route, title in [(axes[0], "folded", "Folded normal (signed + log SD)"), (axes[1], "lognorm", "exp(log mean |e|)")]:
        for lbl in labels:
            g = med[(med.label == lbl) & (med.route == route)].sort_values("k")
            if len(g):
                ax.plot([xpos[k] for k in g.k], g.regret_pp, ms=4, lw=1.3, **c.style(lbl))
        ax.set_title(title)
        ax.set_xticks(range(len(c.KS)), [str(k) for k in c.KS])
        ax.set_xlabel("Context size k")
        ax.set_yscale("log")
    axes[0].set_ylabel("Median regret (percentage points, log)\nmeasured |e| of the predicted-best trial − best measured")
    handles = [Line2D([], [], lw=1.3, ms=4, label=l, **c.style(l)) for l in labels]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False)
    fig.suptitle("Would the model pick a good setting? Regret among the 60 query trials (lower is better)")
    c.save(fig, "12b_raw_abs_error_regret")

    # 12c: predicted vs measured at k = 10, folded route
    k10 = pred[(pred.k == 10) & (pred.route == "folded") & (pred.label.isin(SHOW))]
    fig, axes = plt.subplots(1, len(SHOW), figsize=(14, 3.4), layout="constrained", sharex=True, sharey=True)
    for ax, lbl in zip(axes, SHOW):
        g = k10[k10.label == lbl]
        ax.scatter(g.abs_pct, g.pred, s=4, alpha=0.3, color=c.STYLE[lbl][0], lw=0, rasterized=True)
        ax.plot([0.1, 100], [0.1, 100], color="0.3", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(lbl)
        ax.set_xlabel("Measured mean |e| (% of volume)")
    axes[0].set_ylabel("Predicted E|e| (% of volume)")
    fig.suptitle("Predicted vs measured mean |error| at k = 10, folded route (all query trials of 15 liquids; line = y = x)")
    c.save(fig, "12c_raw_abs_error_pred_vs_measured_k10")


if __name__ == "__main__":
    main()

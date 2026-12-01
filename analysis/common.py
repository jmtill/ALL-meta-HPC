"""Shared pieces for the result analysis: loading the Hazel outputs, model labels and colours, per-liquid paired
differences (rule A), and saving every figure as PNG + SVG after an automated layout check.

Layout assumed (repo root = ALL-meta-HPC):  hazel_results/{main,tune}/...,  allmeta/ (code + data),
analysis/figures/<name>.{png,svg},  analysis/tables/<name>.csv."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "hazel_results"
FIGURES = ROOT / "analysis" / "figures"
TABLES = ROOT / "analysis" / "tables"
sys.path.insert(0, str(ROOT))                    # allmeta at the repo root
sys.path.insert(0, str(ROOT / "src"))            # or under src/

KS = (0, 3, 5, 10, 20, 40)
RULE_A_KS = (3, 5, 10)
OUTCOMES = ("signed", "log_sd", "log_abs")
OUTCOME_LABEL = {"signed": "Signed error (trial mean)", "log_sd": "log SD of the error",
                 "log_abs": "log mean |error|", "abs_raw": "Mean |error| (raw scale)"}
BASELINE = "Single (homosk.)"

# label: (colour, linestyle, marker). One hue per model family; variants differ by linestyle and marker.
STYLE = {
    "Single (homosk.)":   ("#000000", "-",  "o"),
    "Single (fixed)":     ("#7f7f7f", "--", "s"),
    "Single (smoothed)":  ("#7f7f7f", ":",  "^"),
    "Single (hetGP)":     ("#7f7f7f", "-.", "D"),
    "ScaML data":         ("#1f77b4", ":",  "v"),
    "ScaML desc-fixed":   ("#1f77b4", "-",  "o"),
    "ScaML desc-prior":   ("#1f77b4", "--", "s"),
    "HyperBO+ gamma":     ("#2ca02c", "--", "s"),
    "HyperBO+ empirical": ("#2ca02c", "-",  "o"),
    "Pooled":             ("#ff7f0e", "--", "s"),
    "Pooled + desc":      ("#ff7f0e", "-",  "o"),
    "PACOH MAP":          ("#9467bd", "-",  "o"),
    "PACOH SVGD":         ("#9467bd", "--", "s"),
}
MODEL_ORDER = list(STYLE)
TRANSFER = [m for m in MODEL_ORDER if not m.startswith("Single")]


def label(row) -> str:
    model, v = row["model"], json.loads(row["variant"]) if isinstance(row["variant"], str) else {}
    if model == "single":
        return {"homoskedastic": "Single (homosk.)", "fixed": "Single (fixed)", "smoothed": "Single (smoothed)",
                "hetgp": "Single (hetGP)"}[row["noise"]]
    if model == "scaml":
        return {"data": "ScaML data", "descriptor_fixed": "ScaML desc-fixed",
                "descriptor_prior": "ScaML desc-prior"}[v.get("weight_source")]
    if model == "hyperbo":
        return f"HyperBO+ {v.get('prior')}"
    if model == "pooled":
        return "Pooled + desc" if v.get("use_descriptors") else "Pooled"
    if model == "pacoh":
        return "PACOH SVGD" if v.get("n_particles", 1) > 1 else "PACOH MAP"
    raise ValueError(model)


def summary(protocol="kshot") -> pd.DataFrame:
    s = pd.read_csv(RESULTS / "main" / "summary.csv")
    s = s[(s.status == "finished") & (s.protocol == protocol)].copy()
    s["label"] = s.apply(label, axis=1)
    return s


def per_liquid(metric="nlpd", ks=KS, protocol="kshot") -> pd.DataFrame:
    """One value per label x outcome x target x k (seeds averaged). Long format: label, outcome, target, k, value."""
    s = summary(protocol)
    cols = [f"k{k}.{metric}" for k in ks]
    long = s.melt(id_vars=["label", "outcome", "target", "seed"], value_vars=cols, var_name="k", value_name="value")
    long["k"] = long.k.str.extract(r"k(\d+)\.").astype(int)
    return long.groupby(["label", "outcome", "target", "k"], as_index=False)["value"].mean()


def paired_diffs(metric="nlpd", ks=RULE_A_KS) -> pd.DataFrame:
    """Rule A per liquid: mean over ks of (model - single homoskedastic). Columns label, outcome, target, diff."""
    p = per_liquid(metric, ks)
    m = p.groupby(["label", "outcome", "target"], as_index=False)["value"].mean()
    base = m[m.label == BASELINE].set_index(["outcome", "target"])["value"]
    m["diff"] = m["value"] - base.reindex(list(zip(m.outcome, m.target))).to_numpy()
    return m[m.label != BASELINE].dropna(subset=["diff"])


def predictions(block) -> pd.DataFrame:
    """Per-query predictions of one main block, joined with the cell config and its label."""
    p = pd.read_csv(RESULTS / "main" / block / "predictions.csv.gz")
    if "cell" not in p:                     # results collected before 2026-11-24: "id" holds the cell, trial id lost
        p = p.rename(columns={"id": "cell"})
    s = pd.read_csv(RESULTS / "main" / "summary.csv")
    s = s[s.block == block].copy()
    s["label"] = s.apply(label, axis=1)
    return p.merge(s[["id", "label", "outcome", "seed", "noise", "model"]].rename(columns={"id": "cell"}), on="cell")


def all_predictions(blocks=("single_kshot", "scaml", "scaml_tuned", "hyperbo", "pooled", "pacoh_map", "pacoh_svgd")):
    return pd.concat([predictions(b) for b in blocks], ignore_index=True)


def style(lbl):
    c, ls, mk = STYLE[lbl]
    return {"color": c, "linestyle": ls, "marker": mk}


def save(fig, name, *, check=True):
    """Layout check, then analysis/figures/<name>.png (300 dpi) and .svg."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    if check:
        try:
            from check_figure import check_figure, print_report
            report = check_figure(fig, publication=True, target_dpi=300)
            if any(i.severity in ("error", "warning") for i in report.issues):
                print(f"[{name}] layout check:")
                print_report(report)
        except ImportError:
            pass
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.png / .svg")


def save_table(frame, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / f"{name}.csv", index=False)


plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})

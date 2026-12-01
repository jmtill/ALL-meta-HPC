"""
check_figure.py — Automated layout QA for matplotlib figures.

Catches the failure modes that are easy to miss by eye until a reviewer (or
future-you) points them out: clipped labels, overlapping text, legends
sitting on top of data, and text too small to read at the intended output
size. This does NOT judge whether the plot is the right *type* of chart or
whether the data is displayed honestly — it only checks physical layout.

Usage (call this BEFORE plt.savefig, on the live Figure object — it needs
a renderer to measure real text extents, so it can't work from a saved
PNG):

    from check_figure import check_figure, print_report

    fig, ax = plt.subplots()
    ax.plot(x, y, label="signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage (mV)")
    ax.legend()

    report = check_figure(fig)
    print_report(report)          # human-readable
    if report.has_errors:
        # fix the issues before saving — see report.issues for specifics
        ...
    fig.savefig("plot.png", dpi=300)

Can also annotate a copy of the figure with red boxes around problem
artists, which is often faster than reading text output:

    check_figure(fig, annotate_path="debug_layout.png")
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox


@dataclass
class Issue:
    severity: str  # "error" | "warning" | "info"
    category: str  # "clipping" | "overlap" | "legend" | "font_size" | "units" | "resolution"
    message: str
    bboxes: list = field(default_factory=list, repr=False)  # display-coord Bboxes involved


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(i.severity == "warning" for i in self.issues)


# ---- tunable thresholds -----------------------------------------------
MIN_FONT_PT = 7.0          # below this, text is unreadable at normal print/screen size
OVERLAP_AREA_FRAC = 0.10   # fraction of the smaller bbox's area that counts as "overlapping"
LEGEND_DATA_OVERLAP_FRAC = 0.12
CLIP_TOLERANCE_PX = 1.0    # allow a hair of rounding error before flagging clipping
MIN_PUBLICATION_DPI = 150
SUMMARIZE_THRESHOLD = 3    # group same-role issues into one line once there are more than this many


def _bbox_area(b: Bbox) -> float:
    return max(0.0, b.width) * max(0.0, b.height)


def _overlap_frac(a: Bbox, b: Bbox) -> float:
    """Fraction of the smaller box's area covered by the intersection."""
    if not a.overlaps(b):
        return 0.0
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    smaller = min(_bbox_area(a), _bbox_area(b))
    if smaller <= 0:
        return 0.0
    return inter / smaller


def _looks_unitless(label: str) -> bool:
    """Heuristic only — used for an informational nudge, never an error.

    A label is treated as 'probably fine without units' if it names a
    dimensionless ML/stats quantity, a categorical axis, or already
    contains a unit-like marker.
    """
    if not label or not label.strip():
        return True
    lower = label.lower()
    unit_markers = ("(", "[", "%", "/", "°")
    if any(m in label for m in unit_markers):
        return True
    dimensionless_terms = (
        "epoch", "iteration", "step", "accuracy", "loss", "score",
        "probability", "count", "frequency", "index", "category", "class",
        "label", "rank", "ratio", "r2", "r-squared", "auc", "f1", "precision",
        "recall", "correlation", "log likelihood",
    )
    return any(term in lower for term in dimensionless_terms)


def check_figure(
    fig: matplotlib.figure.Figure,
    publication: bool = False,
    min_font_pt: float = MIN_FONT_PT,
    annotate_path: Optional[str] = None,
    target_dpi: Optional[float] = None,
) -> Report:
    """Inspect a matplotlib Figure for layout problems.

    Args:
        fig: the Figure to inspect (call before savefig)
        publication: if True, also enforce stricter resolution/font checks
        min_font_pt: font sizes below this are flagged
        annotate_path: if given, save a copy of the figure with red/orange
            boxes drawn around every flagged artist, for quick visual triage
        target_dpi: the dpi you plan to pass to savefig(). Most code sets
            resolution at save time (`fig.savefig(path, dpi=300)`) rather
            than on the Figure itself, so checking `fig.dpi` directly would
            false-positive on a perfectly fine plot. Pass the dpi you
            actually intend to save at; defaults to `fig.dpi` if omitted.

    Returns:
        Report with .issues (list of Issue) and .has_errors / .has_warnings
    """
    report = Report()

    canvas = fig.canvas
    canvas.draw()  # force a real layout pass so extents are accurate
    renderer = canvas.get_renderer()

    fig_bbox = fig.bbox  # display-coordinate bbox of the whole canvas

    # Collect every meaningful text artist, tagged by role, per axes.
    text_items = []  # list of (role, axes_index, text_obj, bbox)
    clip_groups = defaultdict(list)  # (ax_idx, role) -> [(text, bbox), ...]

    for ax_idx, ax in enumerate(fig.axes):
        candidates = []
        if ax.get_title():
            candidates.append(("title", ax.title))
        if ax.get_xlabel():
            candidates.append(("xlabel", ax.xaxis.label))
        if ax.get_ylabel():
            candidates.append(("ylabel", ax.yaxis.label))
        # Matplotlib's locators generate a couple of tick positions just
        # beyond the visible view range (for internal bookkeeping); those
        # Text artists report get_visible()==True and have a real extent,
        # but are actually clipped to the axes and never appear in the
        # rendered output. Skip anything whose data position falls outside
        # the current view limits so we don't flag phantom clipping.
        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        for t in ax.get_xticklabels():
            if t.get_text() and xlo <= t.get_position()[0] <= xhi:
                candidates.append(("xticklabel", t))
        for t in ax.get_yticklabels():
            if t.get_text() and ylo <= t.get_position()[1] <= yhi:
                candidates.append(("yticklabel", t))
        for t in ax.texts:
            if t.get_text():
                candidates.append(("annotation", t))

        legend = ax.get_legend()
        if legend is not None:
            for t in legend.get_texts():
                if t.get_text():
                    candidates.append(("legend_text", t))

        for role, obj in candidates:
            try:
                bbox = obj.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if bbox.width <= 0 or bbox.height <= 0:
                continue
            text_items.append((role, ax_idx, obj, bbox))

            # --- font size check ---
            try:
                size = obj.get_fontsize()
            except Exception:
                size = None
            if size is not None and size < min_font_pt:
                report.issues.append(
                    Issue(
                        "warning" if not publication else "error",
                        "font_size",
                        f"{role} on axes[{ax_idx}] is {size:.1f}pt, below the "
                        f"{min_font_pt:.0f}pt readability floor "
                        f'("{obj.get_text()[:30]}").',
                        [bbox],
                    )
                )

            # --- clipping check (bucketed for later summarization) ---
            if (
                bbox.x0 < fig_bbox.x0 - CLIP_TOLERANCE_PX
                or bbox.x1 > fig_bbox.x1 + CLIP_TOLERANCE_PX
                or bbox.y0 < fig_bbox.y0 - CLIP_TOLERANCE_PX
                or bbox.y1 > fig_bbox.y1 + CLIP_TOLERANCE_PX
            ):
                clip_groups[(ax_idx, role)].append((obj.get_text(), bbox))

        # --- units nudge (informational, not an error) ---
        for role, label_text in (("xlabel", ax.get_xlabel()), ("ylabel", ax.get_ylabel())):
            if label_text and not _looks_unitless(label_text):
                report.issues.append(
                    Issue(
                        "info",
                        "units",
                        f'axes[{ax_idx}] {role} "{label_text}" has no visible units — '
                        "if this is a physical quantity, add units in parentheses, "
                        'e.g. "Temperature (K)".',
                        [],
                    )
                )

    # --- emit clipping issues, summarizing when many labels of the same role clip ---
    for (ax_idx, role), items in clip_groups.items():
        bboxes = [b for _, b in items]
        if len(items) > SUMMARIZE_THRESHOLD:
            examples = ", ".join(f'"{t[:12]}"' for t, _ in items[:3])
            report.issues.append(
                Issue(
                    "error",
                    "clipping",
                    f"{len(items)} {role}s on axes[{ax_idx}] extend outside the figure "
                    f"canvas and will be cut off when saved (e.g. {examples}, ...). "
                    "Use a constrained/tight layout or a larger figsize.",
                    bboxes,
                )
            )
        else:
            for text, bbox in items:
                report.issues.append(
                    Issue(
                        "error",
                        "clipping",
                        f'{role} on axes[{ax_idx}] extends outside the figure canvas '
                        f'and will be cut off when saved: "{text[:30]}". '
                        "Use a constrained/tight layout or a larger figsize.",
                        [bbox],
                    )
                )

    # --- pairwise overlap check among text artists, grouped by (axes, role pair) ---
    overlap_groups = defaultdict(list)  # (ax_idx, role_pair) -> [(text1, text2, frac), ...]
    n = len(text_items)
    for i in range(n):
        role_i, axi, obj_i, bbox_i = text_items[i]
        for j in range(i + 1, n):
            role_j, axj, obj_j, bbox_j = text_items[j]
            if axi != axj:
                continue
            frac = _overlap_frac(bbox_i, bbox_j)
            if frac >= OVERLAP_AREA_FRAC:
                key = (axi, tuple(sorted((role_i, role_j))))
                overlap_groups[key].append((obj_i.get_text(), obj_j.get_text(), frac))

    for (ax_idx, roles), pairs in overlap_groups.items():
        role1, role2 = roles
        max_frac = max(p[2] for p in pairs)
        severity = "error" if max_frac > 0.4 else "warning"
        if len(pairs) > SUMMARIZE_THRESHOLD:
            t1, t2, _ = pairs[0]
            same = role1 == role2
            noun = f"{role1}s" if same else f"{role1}/{role2} pairs"
            report.issues.append(
                Issue(
                    severity,
                    "overlap",
                    f"{len(pairs)} {noun} overlap on axes[{ax_idx}] (up to "
                    f'{max_frac * 100:.0f}% coverage), e.g. "{t1[:15]}" vs "{t2[:15]}". '
                    + (
                        "Too many ticks for the available width — try a MaxNLocator, "
                        "rotate labels, or enlarge figsize."
                        if same and role1 in ("xticklabel", "yticklabel")
                        else "Reduce clutter, shrink font, reposition, or enlarge the figure."
                    ),
                    [],
                )
            )
        else:
            for t1, t2, frac in pairs:
                report.issues.append(
                    Issue(
                        "error" if frac > 0.4 else "warning",
                        "overlap",
                        f"{role1} and {role2} overlap (~{frac * 100:.0f}% of the "
                        f'smaller element) on axes[{ax_idx}]: "{t1[:20]}" vs "{t2[:20]}". '
                        "Reduce tick density, shrink font, rotate labels, or enlarge the figure.",
                        [],
                    )
                )

    # --- legend-over-data check ---
    # Bounding-box comparison is the wrong tool here: a Line2D's
    # get_window_extent() is the axis-aligned box spanning ALL of its
    # vertices, which for any wide-ranging curve covers most of the axes
    # regardless of where the actual stroke passes through. Instead, test
    # whether real data points/vertices fall inside the legend's box —
    # that's a much closer proxy for "is there visible ink under here".
    for ax_idx, ax in enumerate(fig.axes):
        legend = ax.get_legend()
        if legend is None:
            continue
        try:
            legend_bbox = legend.get_window_extent(renderer=renderer)
        except Exception:
            continue

        def _frac_points_inside(points: "np.ndarray") -> float:
            if points.size == 0:
                return 0.0
            inside = (
                (points[:, 0] >= legend_bbox.x0) & (points[:, 0] <= legend_bbox.x1)
                & (points[:, 1] >= legend_bbox.y0) & (points[:, 1] <= legend_bbox.y1)
            )
            return float(inside.sum()) / len(points)

        flagged = False

        # Lines and scatter: point/vertex-based hit test.
        for line in ax.lines:
            try:
                alpha = line.get_alpha()
            except Exception:
                alpha = None
            if alpha is not None and alpha < 0.5:
                continue
            try:
                verts = line.get_path().vertices
                pts = line.get_transform().transform(verts)
            except Exception:
                continue
            if _frac_points_inside(pts) > 0.03 and (pts[:, 0].size >= 3):
                flagged = True
                break

        if not flagged:
            for coll in ax.collections:
                try:
                    alpha = coll.get_alpha()
                except Exception:
                    alpha = None
                if alpha is not None and alpha < 0.5:
                    continue
                offsets = None
                try:
                    offsets = coll.get_offsets()
                except Exception:
                    pass
                if offsets is not None and len(offsets) > 0:
                    try:
                        pts = coll.get_offset_transform().transform(offsets)
                    except Exception:
                        continue
                    if _frac_points_inside(pts) > 0.03:
                        flagged = True
                        break
                else:
                    # No point offsets (e.g. a filled polygon like fill_between) —
                    # fall back to bbox overlap as a coarser approximation.
                    try:
                        a_bbox = coll.get_window_extent(renderer=renderer)
                    except Exception:
                        continue
                    if a_bbox.width > 0 and a_bbox.height > 0 and _overlap_frac(legend_bbox, a_bbox) >= LEGEND_DATA_OVERLAP_FRAC:
                        flagged = True
                        break

        if not flagged:
            # Bars/rectangles: their bbox genuinely is their ink, bbox check is fine.
            for patch in ax.patches:
                try:
                    alpha = patch.get_alpha()
                except Exception:
                    alpha = None
                if alpha is not None and alpha < 0.5:
                    continue
                try:
                    a_bbox = patch.get_window_extent(renderer=renderer)
                except Exception:
                    continue
                if a_bbox.width <= 0 or a_bbox.height <= 0:
                    continue
                if _overlap_frac(legend_bbox, a_bbox) >= LEGEND_DATA_OVERLAP_FRAC:
                    flagged = True
                    break

        if flagged:
            report.issues.append(
                Issue(
                    "warning",
                    "legend",
                    f"Legend on axes[{ax_idx}] sits on top of visible plotted data. "
                    "Consider bbox_to_anchor=(1.02, 1) to move it outside the axes, "
                    "a different loc, or framealpha=1.0 if a partial overlap is "
                    "acceptable with an opaque backing.",
                    [legend_bbox],
                )
            )

    # --- resolution check ---
    dpi = target_dpi if target_dpi is not None else fig.dpi
    if publication and dpi < MIN_PUBLICATION_DPI:
        report.issues.append(
            Issue(
                "warning",
                "resolution",
                f"Target dpi is {dpi:.0f}, below the {MIN_PUBLICATION_DPI}dpi "
                "usually expected for print/publication. Pass dpi=300 (or higher) "
                "to savefig() — or pass target_dpi=... to check_figure() if you "
                "already plan to.",
                [],
            )
        )

    if annotate_path:
        _save_annotated(fig, report, annotate_path)

    return report


def _save_annotated(fig, report: Report, path: str) -> None:
    """Save a copy of the figure with red/orange rectangles around flagged artists."""
    import matplotlib.patches as mpatches

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for issue in report.issues:
        color = {"error": "red", "warning": "orange", "info": "none"}[issue.severity]
        if color == "none":
            continue
        for bbox in issue.bboxes:
            (x0, y0), (x1, y1) = inv.transform(bbox.get_points())
            rect = mpatches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                transform=fig.transFigure, fill=False,
                edgecolor=color, linewidth=1.5, zorder=1000,
            )
            fig.add_artist(rect)
    fig.savefig(path, dpi=fig.dpi)


def print_report(report: Report) -> None:
    if not report.issues:
        print("check_figure: no layout issues found.")
        return
    order = {"error": 0, "warning": 1, "info": 2}
    for issue in sorted(report.issues, key=lambda i: order[i.severity]):
        tag = {"error": "ERROR", "warning": "WARN ", "info": "INFO "}[issue.severity]
        print(f"[{tag}] ({issue.category}) {issue.message}")
    n_err = sum(1 for i in report.issues if i.severity == "error")
    n_warn = sum(1 for i in report.issues if i.severity == "warning")
    n_info = sum(1 for i in report.issues if i.severity == "info")
    print(f"\n{n_err} error(s), {n_warn} warning(s), {n_info} info note(s).")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Demo: build a deliberately bad figure and check it."
    )
    parser.add_argument("--annotate", default=None, help="path to save annotated debug image")
    args = parser.parse_args()

    import numpy as np

    fig, ax = plt.subplots(figsize=(3, 2))
    x = np.linspace(0, 10, 200)
    for k in range(6):
        ax.plot(x, np.sin(x + k) * (k + 1), label=f"very long series name {k}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Signal")
    ax.set_xticks(np.arange(0, 10, 0.2))
    ax.legend(loc="upper center", fontsize=6)

    rep = check_figure(fig, annotate_path=args.annotate)
    print_report(rep)

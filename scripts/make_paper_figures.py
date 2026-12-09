"""Regenerate the figures of the paper (paper_draft/figs/) at the size they are printed, with readable fonts.

Usage (from the repository root):
    python scripts/make_paper_figures.py              # all figures
    python scripts/make_paper_figures.py fm_fig_c_survival 2d_gmm2d_real_seed0   # only these

Each figure is drawn by the same function as in the per-experiment plotting scripts, from the same results
(results_final/ for the 2D testbed, results/fmnist/ for Fashion-MNIST), but inside paper_style():
  - the canvas is scaled so that its width equals the width the figure is printed at in main.tex
    (\\textwidth = 6.69 in, \\columnwidth = 3.21 in, or a fraction of these), so 1 pt in the figure is 1 pt on paper;
  - every font size is clamped to [MIN_PT, MAX_PT], so no text is smaller than MIN_PT on paper;
  - figure suptitles are hidden, since the LaTeX caption describes the figure.
Only figures are written; no summary or table CSV is touched.
"""

import contextlib
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure as mfigure  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "paper_draft" / "figs"
TEXTWIDTH = 6.69  # in, a4paper with 2 cm margins
COLUMNWIDTH = 3.21  # in, (TEXTWIDTH - 0.7 cm column separation) / 2
MIN_PT, MAX_PT = 5.5, 7.0
MAX_MARKER_PT = 4.0  # largest marker diameter on paper


def _overlap(a, b, gap=2):
    """True if two text bounding boxes overlap (with a gap in pixels)."""
    return a.x1 + gap > b.x0 and b.x1 + gap > a.x0 and a.y1 > b.y0 and b.y1 > a.y0


def _wrap(text, n):
    """`text` in n lines of about equal length, broken at spaces."""
    words, lines = text.split(), []
    target = len(" ".join(words)) / n
    for w in words:
        if lines and len(lines) < n and len(lines[-1]) + 1 + len(w) > target * 1.05:
            lines.append(w)
        elif lines:
            lines[-1] += " " + w
        else:
            lines.append(w)
    return "\n".join(lines)


def _fit_label(label, limit, size, renderer):
    """Rewrap an axis label over as many lines as it needs to fit `limit` pixels along `size` (width/height)."""
    text = " ".join(label.get_text().split())
    for n in range(1, 6):
        label.set_text(_wrap(text, n))
        if getattr(label.get_window_extent(renderer), size) <= limit:
            return


def _take_legends(legends):
    """Remove `legends` and return their (handles, labels), without duplicate labels."""
    handles, labels = [], []
    for leg in legends:
        for h, t in zip(leg.legend_handles, leg.get_texts()):
            if t.get_text() not in labels:
                handles.append(h)
                labels.append(t.get_text())
        leg.remove()
    return handles, labels


def _legend_below(fig, handles, labels, renderer):
    """One figure legend centred below all axes, with as many columns as fit the figure width."""
    bottom = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes if ax.get_visible())
    y = bottom / fig.bbox.height - 0.01
    for ncol in range(len(labels), 0, -1):
        new = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, y),
            ncol=ncol,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.2,
        )
        if new.get_window_extent(renderer).width <= fig.bbox.width or ncol == 1:
            return
        new.remove()


def _tick_labels_overlap(ax, r):
    """True if any two neighbouring visible x tick labels of ax overlap when rendered with r."""
    boxes = [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
    return any(_overlap(a, b) for a, b in zip(boxes, boxes[1:]))


ABBREVIATIONS = [(r"\bacc\b", "accuracy"), (r"\bgen (\d)", r"generation \1")]


def _expand_abbreviations(fig):
    """Write out informal abbreviations in all text of the figure (labels, legends, tick labels, annotations)."""
    import matplotlib.text as mtext

    for ax in fig.axes:  # tick labels come from formatters: set them through the axis
        labels = [t.get_text() for t in ax.get_xticklabels()]
        new = [_expand(lab) for lab in labels]
        if new != labels and any(labels):
            ax.set_xticks(ax.get_xticks(), new)
    for t in fig.findobj(mtext.Text):
        if t.get_text() and _expand(t.get_text()) != t.get_text():
            t.set_text(_expand(t.get_text()))


def _expand(text):
    for pattern, repl in ABBREVIATIONS:
        text = re.sub(pattern, repl, text)
    return text


def tidy(fig, legend_below=False, fix=None):
    """Make a figure drawn at paper size readable, then lay it out again:
    - titles wider than their axes: cut before the first " (" in multi-panel figures, hidden otherwise (the LaTeX
      caption says what a single-panel figure shows);
    - overlapping x tick labels: broken after ", ", else rotated;
    - axis labels longer than their axes: rewrapped over more lines;
    - figure legends, and axes legends that stick out of the canvas (all legends with legend_below): moved below
      the axes, as one legend with as many columns as fit."""
    if fix is not None:
        fix(fig)
    _expand_abbreviations(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    multi = sum(ax.get_visible() for ax in fig.axes) > 1
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text() and t.get_window_extent(r).width > 1.02 * ax.bbox.width:
                short = t.get_text().split(" (")[0]
                t.set_text(short if multi else "")
                if t.get_window_extent(r).width > 1.02 * ax.bbox.width:
                    t.set_text("")
        if _tick_labels_overlap(ax, r):
            ax.set_xticks(ax.get_xticks(), [t.get_text().replace(", ", ",\n") for t in ax.get_xticklabels()])
            fig.canvas.draw()
            if _tick_labels_overlap(ax, r):
                ax.tick_params(axis="x", labelrotation=45)
                for t in ax.get_xticklabels():
                    t.set_horizontalalignment("right")
                    t.set_rotation_mode("anchor")
        if ax.yaxis.label.get_text() and ax.yaxis.label.get_window_extent(r).height > ax.bbox.height:
            _fit_label(ax.yaxis.label, ax.bbox.height, "height", r)
        if ax.xaxis.label.get_text() and ax.xaxis.label.get_window_extent(r).width > ax.bbox.width:
            _fit_label(ax.xaxis.label, ax.bbox.width, "width", r)
    fig.canvas.draw()
    axes_legends = [leg for ax in fig.axes if (leg := ax.get_legend()) is not None]
    move = list(fig.legends) + [
        leg
        for leg in axes_legends
        if legend_below or leg.get_window_extent(r).x1 > fig.bbox.width + 1 or leg.get_window_extent(r).x0 < -1
    ]
    handles, labels = _take_legends(move)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()
    fig.canvas.draw()
    if labels:
        _legend_below(fig, handles, labels, r)
    _shrink_markers(fig)


def _shrink_markers(fig, max_size=MAX_MARKER_PT):
    """Cap marker diameters (points, triangles, squares; in the plots and legends) at `max_size` pt on paper,
    so that markers of neighbouring conditions no longer overlap. The plotting functions set marker sizes for
    on-screen figures, which are too large at printed size. Error-bar caps are left as they are."""
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.lines import Line2D

    for line in fig.findobj(Line2D):
        if line.get_marker() not in (None, "", "None", " ", "_", "|") and line.get_markersize() > max_size:
            line.set_markersize(max_size)
    for coll in fig.findobj(PathCollection):
        sizes = coll.get_sizes()  # area in pt^2
        if len(sizes):
            coll.set_sizes(np.minimum(sizes, max_size**2))
    max_lw = getattr(fig, "_max_legend_lw", None)
    if max_lw is not None:
        legends = list(fig.legends) + [leg for ax in fig.axes if (leg := ax.get_legend()) is not None]
        for legend in legends:  # error-bar entries are drawn as a LineCollection plus Line2D markers
            for h in legend.findobj(lambda a: isinstance(a, (Line2D, LineCollection))):
                h.set_linewidth(np.minimum(h.get_linewidth(), max_lw))


@contextlib.contextmanager
def paper_style(width, legend_below=False, fix=None):
    """Draw figures `width` inches wide (aspect ratio kept), with every font size in [MIN_PT, MAX_PT], no
    suptitle, and tidy() applied before saving."""
    orig_figure, orig_set_size = plt.figure, fm.FontProperties.set_size
    orig_suptitle, orig_savefig = mfigure.Figure.suptitle, mfigure.Figure.savefig

    def figure(*args, figsize=None, **kw):
        w, h = figsize or plt.rcParams["figure.figsize"]
        return orig_figure(*args, figsize=(width, h * width / w), **kw)

    def set_size(self, size):
        orig_set_size(self, size)
        self._size = float(min(max(self._size, MIN_PT), MAX_PT))

    def suptitle(self, *args, **kw):
        t = orig_suptitle(self, *args, **kw)
        t.set_visible(False)
        return t

    def savefig(self, fname, **kw):
        tidy(self, legend_below, fix)
        kw.update(dpi=300, bbox_inches="tight", pad_inches=0.02)
        return orig_savefig(self, fname, **kw)

    plt.figure, fm.FontProperties.set_size = figure, set_size
    mfigure.Figure.suptitle, mfigure.Figure.savefig = suptitle, savefig
    try:
        with plt.rc_context(
            {
                "font.size": 6,
                "axes.titlesize": 6.5,
                "axes.labelsize": 6,
                "xtick.labelsize": 5.5,
                "ytick.labelsize": 5.5,
                "legend.fontsize": 5.5,
                "lines.markersize": 3,
            }
        ):
            yield
    finally:
        plt.figure, fm.FontProperties.set_size = orig_figure, orig_set_size
        mfigure.Figure.suptitle, mfigure.Figure.savefig = orig_suptitle, orig_savefig


# ---------------------------------------------------------------- 2D testbed (results_final)


def strategies(experiment):
    """(plot_strategies module, loaded conditions, mixture config) of one 2D experiment from results_final/."""
    import scripts.plot_strategies as ps

    ps.RESULTS_ROOT = "results_final"
    default = {
        "exp2": ps.CONDITIONS,
        "exp4": ps.EXP4_CONDITIONS,
        "exp5": ps.EXP5_CONDITIONS,
        "exp6": ps.EXP6_CONDITIONS,
    }[experiment]
    pairs = [(name, ps.at_root(folder)) for name, folder, *_ in default]
    conditions = ps.load_conditions(pairs)
    config = ps.GMMConfig.from_dict(next(iter(conditions.values()))[0]["samples"])
    return ps, conditions, config


def fig_2d_dataset(out):
    """Paper Figure 1: the 2D dataset of seed 0 (scatter)."""
    from scripts.make_dataset import dataset_path
    from scripts.plot_dataset import GMMConfig, plot_scatter

    d = np.load(dataset_path(0, None))
    plot_scatter(d["x_train"], d["y_train"], GMMConfig.from_dict(d), 0, out)


def fig_2d_survival(out):
    """Paper Figure 2a: survival of the rare clusters without prevention (2D)."""
    import scripts.plot_no_prevention as pn

    runs = pn.load_runs(ROOT / "results_final" / "no_prevention")
    pn.figure_d(runs, pn.GMMConfig.from_dict(runs[0]["samples"]), out, pn.EXTINCTION_THRESHOLD)


def fig_2d_injection(out):
    """Paper Figure 3a: equilibrium share / true weight against x for real-data injection (2D)."""
    import scripts.plot_real_data_injection as pr

    groups = pr.load_experiment(ROOT / "results_final" / "real_data_injection")
    pr.figure_e(groups, pr.GMMConfig.from_dict(next(iter(groups.values()))[0]["samples"]), out, ref="weight")


def fig_2d_provenance(out):
    """Paper Figure 4: retention under provenance filtering (2D)."""
    ps, conditions, config = strategies("exp2")
    ps.figure_d(conditions, config, out)


def fig_2d_quality(out):
    """Paper Figure 5: quality against rare data under quality filtering (2D)."""
    ps, conditions, config = strategies("exp4")
    ps.figure_tradeoff(conditions, config, out)


def _short_cluster_ticks(fig):
    """ "cluster 3\n(w=0.07, rare)" -> "7%\n(rare)": clusters named by their weight, as in the text, so the tick
    labels fit side by side at small widths."""

    def short(text):
        text = " ".join(text.split())
        m = re.match(r"cluster (\d+)\s*\(w=([\d.]+)(, rare)?\)", text)
        if m:
            return f"{float(m[2]) * 100:g}%" + ("\n(rare)" if m[3] else "")
        return text.replace(" ", "\n", 1) if " " in text else text

    for ax in fig.axes:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if any(lab.startswith("cluster") for lab in labels):
            ax.set_xticks(ax.get_xticks(), [short(lab) for lab in labels])
            ax.set_xlabel("cluster (true weight)")


def thin_errorbars(fig, lw=1.0, ms=3.0, cap=2.5):
    """Thinner lines, smaller markers and shorter caps for error-bar plots, whose on-screen styling
    (lw 1.8-2, ms 6, capsize 4) crowds the points at printed size; legend lines are thinned to match
    (after tidy(), which rebuilds the legends)."""
    for ax in fig.axes:
        for container in ax.containers:
            if not isinstance(container, ErrorbarContainer):
                continue
            line, caps, bars = container.lines
            if line is not None:
                line.set_linewidth(lw)
                line.set_markersize(ms)
            for c in caps:
                c.set_markersize(cap)
                c.set_markeredgewidth(0.8 * lw)
            for b in bars:
                b.set_linewidth(0.8 * lw)
    fig._max_legend_lw = 1.2 * lw  # applied by _shrink_markers() after tidy() has rebuilt the legends


def fix_2d_injection(fig):
    """Short y label: the caption gives the averaging window (last 10 generations)."""
    fig.axes[0].set_ylabel("share / true weight")
    thin_errorbars(fig)


def fix_2d_real_data(fig):
    """Point labels "Exp 3: 25% fresh real" -> "25%" (the marker legend says what squares and triangles are), so
    they no longer overlap; the long x label is shortened (the caption explains reused points)."""
    ax = fig.axes[0]
    for t in ax.texts:
        text = t.get_text()
        if text.startswith("Exp 3: "):
            t.set_text(text[len("Exp 3: ") :].replace(" fresh real", ""))
        elif text.startswith("Exp 4: "):
            t.set_text("quality filter + 10% real")
        elif text.startswith("left of 1,000"):
            n = re.search(r"(\d+) Exp", text)
            t.set_text(
                f"left of 1,000: {n[1] if n else 'the'} conditions without new real data\n"
                "(no injection and the quality filters), log deviation 6.91"
            )
    legend = ax.get_legend()
    for t in legend.get_texts() if legend else []:
        t.set_text(
            {
                "Experiment 3 (fresh real injection x)": "real-data injection (share x)",
                "Experiment 4 (quality filtering)": "quality filtering",
            }.get(t.get_text(), t.get_text())
        )
    ax.set_xlabel("total real points used per run (log scale): 1,000 at generation 0 + new real points")
    ax.set_ylabel("log deviation of the 1% cluster\n(0 = exact, lower = better)")


def fix_2d_quality(fig):
    """Same x label on both panels: keep it short (the caption says that points are shifted for visibility);
    no panel titles (the y labels name the metric; the coverage title collides with the real-data line)."""
    for ax in fig.axes:
        ax.set_title("")
        ax.set_xlabel("late share / true weight (generations 51-100)")
        for t in ax.texts:  # real-data line label: below the line, clear of the top of the axes
            if t.get_text().startswith("real data ("):
                t.set_verticalalignment("top")
                t.xyann = (0, -2)


def fig_2d_verification(out):
    """Paper Figure 7: acceptance under multi-agent verification (2D)."""
    ps, conditions, config = strategies("exp5")
    ps.figure_acceptance(conditions, config, out)


def fig_2d_real_data(out):
    """Paper Figure 10: real data used against rare data kept (2D, Experiment 6)."""
    ps, conditions, config = strategies("exp6")
    ps.figure_real_data(conditions, config, out, metric="log_dev")


# ---------------------------------------------------------------- Fashion-MNIST (results/fmnist)

FM = ROOT / "results" / "fmnist"


def fm_reference():
    """Perfect-model reference shares of the evaluation classifier (results/fmnist/classifier)."""
    clf = json.loads((FM / "classifier" / "classifier.json").read_text())
    return {
        "share_over_weight": np.asarray(clf["reference_share_over_weight"]),
        "typical_share": clf["reference_typical_share"],
    }


def fig_fm_survival(out):
    """Paper Figure 2b: survival of the rare classes without prevention (Fashion-MNIST)."""
    import scripts.plot_fmnist as pf

    conditions = {name: r for name, *_ in pf.CONDITIONS if (r := pf.load_runs(FM / name))}
    config = pf.FMNISTConfig.from_dict(next(iter(conditions.values()))[0]["info"]["config"])
    pf.figure_survival(conditions, config, out)


def fig_fm_injection(out):
    """Paper Figure 3b: equilibrium share against x for real-data injection (Fashion-MNIST)."""
    import scripts.plot_fmnist_injection as pi

    groups, _ = pi.load_groups(FM)
    config = pi.FMNISTConfig.from_dict(next(iter(groups.values()))[0]["info"]["config"])
    pi.figure_equilibrium_vs_x(groups, config, fm_reference(), out)


def fig_fm_quality_samples(out):
    """Paper Figure 6: evaluation images under quality filtering (Fashion-MNIST)."""
    import scripts.plot_fmnist_quality as pq

    runs = pq.load_runs(FM / pq.CONDITION)
    pq.figure_samples(runs, out, title="Quality filter (confidence, keep 50%): evaluation images (first 64 of 10,000)")


def fig_fm_verification(out):
    """Paper Figure 8: acceptance under multi-agent verification (Fashion-MNIST)."""
    import scripts.plot_fmnist_verification as pv

    conds = pv.load_conditions(FM)
    G = min(int(runs[0]["metrics"]["generation"][-1]) for k, runs in conds.items() if k in pv.VERIFICATION)
    for runs in conds.values():
        for r in runs:
            r["metrics"] = {c: v[: G + 1] for c, v in r["metrics"].items()}
    pv.figure_acceptance(conds, out)


def fig_fm_pairs(out):
    """Paper Figure 9: bank images and their anchored images, retrieval anchoring (Fashion-MNIST, first seed)."""
    import scripts.plot_fmnist_retrieval as pr

    runs = pr.load_runs(FM / pr.CONDITION)
    config = pr.FMNISTConfig.from_dict(runs[0]["info"]["config"])
    seed0 = min(r["seed"] for r in runs)
    pr.figure_pairs(next(r for r in runs if r["seed"] == seed0), config, out)


# file name in paper_draft/figs -> (function, printed width in inches as set in main.tex, move all legends below
# [, fix(fig) applied before tidy()]).
# fm_quality_fig_f_samples and fm_retrieval_fig_g_pairs are image grids that need the runs' samples.npz /
# anchor_pairs.npz; where these are missing (runs made on another computer) the existing file is kept.
FIGURES = {
    "2d_gmm2d_real_seed0": (fig_2d_dataset, 0.8 * COLUMNWIDTH, True),
    "2d_no_prevention_fig_d_survival": (fig_2d_survival, 0.55 * TEXTWIDTH, False),
    "fm_fig_c_survival": (fig_fm_survival, 0.8 * TEXTWIDTH, True),
    "2d_real_data_injection_fig_e_equilibrium_vs_x": (fig_2d_injection, 0.45 * TEXTWIDTH, True, fix_2d_injection),
    "fm_real_data_injection_fig_c_equilibrium_vs_x": (fig_fm_injection, 0.45 * TEXTWIDTH, False, thin_errorbars),
    "2d_exp2_provenance_fig_d_retention": (fig_2d_provenance, 0.65 * TEXTWIDTH, False, _short_cluster_ticks),
    "2d_exp4_quality_fig_d_quality_vs_rare": (fig_2d_quality, 0.8 * TEXTWIDTH, False, fix_2d_quality),
    "fm_quality_fig_f_samples": (fig_fm_quality_samples, COLUMNWIDTH, False),
    "2d_exp5_verification_fig_c_acceptance": (fig_2d_verification, 0.65 * TEXTWIDTH, False, _short_cluster_ticks),
    "fm_verification_fig_c_acceptance": (fig_fm_verification, 0.6 * TEXTWIDTH, False),
    "fm_retrieval_fig_g_pairs": (fig_fm_pairs, 0.7 * TEXTWIDTH, False),
    "2d_exp6_retrieval_fig_g_real_data": (fig_2d_real_data, 0.65 * TEXTWIDTH, False, fix_2d_real_data),
}


def main(argv=None):
    """Command line: regenerate the named paper figures (default: all) into paper_draft/figs/."""
    names = (argv if argv is not None else sys.argv[1:]) or list(FIGURES)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure(s): {unknown}; choose from {list(FIGURES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        make, width, below, *fix = FIGURES[name]
        out = OUT / f"{name}.png"
        before = out.stat().st_mtime if out.exists() else None
        with paper_style(width, below, fix[0] if fix else None):
            make(out)
        plt.close("all")
        written = out.exists() and out.stat().st_mtime != before
        print(f"{'Saved' if written else 'NOT regenerated (data missing), kept'} {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

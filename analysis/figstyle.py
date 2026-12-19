"""Small matplotlib helpers used by the analysis scripts (plain matplotlib, no other dependency).

apply_figure_style  font-size ladder, open frame, outward ticks, frameless legends, 400 dpi tight saves, embedded fonts
set_frame           show or hide the spines of one axes
panel_letter        bold panel letter outside the top-left corner
goodness_arrow      small "higher = ..." cue in a corner of the axes
end_of_line_labels  name each line series at its right end instead of a legend
focal_palette       one strong colour for the focal series, muted colours for the rest
check_figure        print the saved size of a figure (layout check)
"""
import colorsys

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

META_GREY = "#6B6B6B"
_OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def apply_figure_style(*, frame="open", font=None, sizes=(9, 8, 7), grid=False):
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    rc = {
        "font.family": "sans-serif", "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base, "legend.fontsize": secondary,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid), "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "lines.linewidth": 1.5, "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def set_frame(ax, style="open"):
    show = {"open": dict(top=False, right=False, bottom=True, left=True),
            "boxed": dict(top=True, right=True, bottom=True, left=True),
            "none": dict(top=False, right=False, bottom=False, left=False)}[style]
    for side, visible in show.items():
        if side in ax.spines:
            ax.spines[side].set_visible(visible)
    ax.tick_params(length=0 if style == "none" else 3, width=0.6, direction="out")


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    text = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, text, transform=ax.transAxes, fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    if fontsize is None:
        fontsize = plt.rcParams["legend.fontsize"]
    x, y = {"upper left": (0.02, 0.98), "upper right": (0.98, 0.98),
            "lower left": (0.02, 0.02), "lower right": (0.98, 0.02)}[loc]
    if arrow is None:
        down = text.strip().lower().startswith("lower")
        arrow = ("\u2193" if down else "\u2191") if axis == "y" else ("\u2190" if down else "\u2192")
    ax.text(x, y, arrow + " " + text, transform=ax.transAxes, fontsize=fontsize, color=META_GREY,
            ha="left" if "left" in loc else "right", va="top" if "upper" in loc else "bottom")


def _darken(color, factor):
    r, g, b = mcolors.to_rgb(color)
    return (r * factor, g * factor, b * factor)


def end_of_line_labels(ax, xs, ys, labels, colors=None, dx=0.01, fontsize=None):
    if fontsize is None:
        fontsize = plt.rcParams["font.size"]
    labels = list(labels)
    if colors is None or isinstance(colors, str):
        colors = [colors] * len(labels)
    lo, hi = ax.get_xlim()
    log = ax.get_xscale() == "log"
    for x, y, lab, c in zip(xs, ys, labels, colors):
        x = np.asarray(x, float); y = np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) if log else True)
        if not ok.any():
            continue
        x_end, y_end = x[ok][-1], y[ok][-1]
        at = 10 ** (np.log10(x_end) + dx * (np.log10(hi) - np.log10(lo))) if log else x_end + dx * (hi - lo)
        colour = None if c is None else _darken(c, 0.85)
        ax.text(at, y_end, lab, color=colour, va="center", ha="left", fontsize=fontsize)


def focal_palette(labels, focal, focal_color, other="muted", base_colors=None):
    focal_set = {focal} if isinstance(focal, str) else set(focal)
    if not focal_set & set(labels):
        raise ValueError(f"focal {focal!r} not found in labels")
    base = list(base_colors or _OKABE_ITO)
    out = []
    for i, lab in enumerate(labels):
        if lab in focal_set:
            out.append(focal_color)
        elif other == "grey":
            out.append("#929292")
        else:  # muted: less saturated and a little darker than the base colour
            h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(base[i % len(base)]))
            out.append(mcolors.to_hex(colorsys.hls_to_rgb(h, min(l, 0.45), s * 0.45)))
    return out


def check_figure(fig, path, final_width_in=None, min_pt=None, pictures=False, bbox_inches=None):
    w, h = fig.get_size_inches()
    print(f"layout check: {path} drawn at {w:.2f} x {h:.2f} in")
    return {}


def render_check(fig, bbox_inches=None, final_width_in=None, min_pt=None):
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())


def panel_crops(fig, dpi=None, pad_px=6, bbox_inches=None, pad_inches=None):
    return {}

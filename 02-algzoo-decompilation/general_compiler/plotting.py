from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Editorial palette: royal blue, burnt orange, emerald, violet, rose (+ muted slate)
PALETTE = ["#3b5bdb", "#e8590c", "#0ca678", "#7048e8", "#d6336c"]
BLUE, ORANGE, TEAL, VIOLET, ROSE = PALETTE
SLATE = "#868e96"
INK_DARK = "#1f2937"
INK_MID = "#374151"
INK_MUTED = "#4b5563"


def apply_style(dpi: int = 150) -> None:
    """Apply the project's clean white-background editorial matplotlib theme."""
    plt.rcParams.update({
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "axes.edgecolor": "#d1d5db",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e7eb",
        "grid.linestyle": "--",
        "grid.alpha": 0.9,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Georgia", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "text.color": INK_DARK,
        "axes.labelcolor": INK_MID,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "legend.frameon": False,
    })


def style_ax(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> plt.Axes:
    """Apply consistent left-aligned title, Unicode arrows, and clean axis labels."""
    if title:
        ax.set_title(title.replace("->", "→"), fontweight="normal", fontsize=12.5, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return ax


def plot_matrix_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    xticklabels: list[str] | None = None,
    yticklabels: list[str] | None = None,
    cbar_label: str = "",
    annotate: bool = True,
    annot_threshold: float = 0.15,
) -> plt.Axes:
    """Plot a symmetric diverging RdBu heatmap (ideal for W_hh, W_out, and Jacobians)."""
    vmax = float(max(abs(mat.min()), abs(mat.max()), 1e-6))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.grid(False)

    if annotate:
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if abs(val) > annot_threshold * vmax:
                    txt_color = "white" if abs(val) > 0.55 * vmax else INK_DARK
                    ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=7.5, color=txt_color)

    if xticklabels is not None:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels)
    if yticklabels is not None:
        ax.set_yticks(range(len(yticklabels)))
        ax.set_yticklabels(yticklabels)

    style_ax(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.86, pad=0.02)
    if cbar_label:
        cbar.set_label(cbar_label)
    return ax


def plot_grouped_bars(
    ax: plt.Axes,
    categories: list[str],
    series: dict[str, list[float] | np.ndarray],
    title: str = "",
    ylabel: str = "",
    fmt: str = "{:.1f}%",
    colors: list[str] | None = None,
    headroom: float = 1.22,
) -> plt.Axes:
    """Plot clean grouped bars with automatic top value labels and overlap-free headroom."""
    names = list(series.keys())
    n_groups = len(categories)
    n_series = len(names)
    x = np.arange(n_groups)
    width = min(0.75 / max(n_series, 1), 0.28)
    cols = colors or PALETTE

    ymax = 0.0
    for i, name in enumerate(names):
        vals = np.asarray(series[name], dtype=float)
        ymax = max(ymax, float(np.max(vals)) if len(vals) else 0.0)
        offset = (i - (n_series - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, color=cols[i % len(cols)], edgecolor="none", label=name, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + ymax * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=INK_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    if ymax > 0:
        ax.set_ylim(0, ymax * headroom)
    ax.legend(ncol=min(n_series, 3), loc="upper center", fontsize=8.5)
    return style_ax(ax, title=title, ylabel=ylabel)


def plot_stacked_bars(
    ax: plt.Axes,
    categories: list[str],
    series: dict[str, list[float] | np.ndarray],
    title: str = "",
    ylabel: str = "",
    top_notes: list[str] | None = None,
    colors: list[str] | None = None,
    headroom: float = 1.32,
) -> plt.Axes:
    """Plot 100%-partition stacked bars (ideal for 4-obstruction error decompositions across seeds)."""
    x = np.arange(len(categories))
    bottom = np.zeros(len(categories), dtype=float)
    cols = colors or PALETTE

    for i, (name, vals_raw) in enumerate(series.items()):
        vals = np.asarray(vals_raw, dtype=float)
        ax.bar(x, vals, bottom=bottom, width=0.56, color=cols[i % len(cols)], edgecolor="none", label=name, zorder=3)
        bottom = bottom + vals

    ymax = float(np.max(bottom)) if len(bottom) else 1.0
    if top_notes is not None:
        for i, note in enumerate(top_notes):
            ax.text(i, bottom[i] + ymax * 0.025, note, ha="center", va="bottom", fontsize=8.0, color=INK_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, ymax * headroom)
    ax.legend(ncol=2, loc="upper left", fontsize=8.3)
    return style_ax(ax, title=title, ylabel=ylabel)


def plot_complex_eigenvalues(
    ax: plt.Axes,
    W_hh: np.ndarray,
    title: str = "Complex Eigenvalues of $W_{hh}$",
    color: str = BLUE,
) -> plt.Axes:
    """Plot eigenvalues of W_hh against the unit circle (reveals rotational wave clocks)."""
    eigs = np.linalg.eigvals(W_hh)
    theta = np.linspace(0, 2 * np.pi, 240)
    ax.plot(np.cos(theta), np.sin(theta), ls="--", lw=1.0, color="#9ca3af", zorder=1)
    ax.axhline(0, color="#e5e7eb", lw=0.8, zorder=1)
    ax.axvline(0, color="#e5e7eb", lw=0.8, zorder=1)
    ax.scatter(eigs.real, eigs.imag, s=42, color=color, edgecolors="white", linewidths=0.6, zorder=3)
    lim = max(1.25, float(np.max(np.abs(eigs))) * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    return style_ax(ax, title=title, xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$")


def save_fig(fig: plt.Figure, out_path: str | Path) -> Path:
    """Save a crisp white-background figure and close it cleanly."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return path

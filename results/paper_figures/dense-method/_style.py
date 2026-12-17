"""Shared matplotlib style for dense-method paper figures."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.abspath(os.path.dirname(os.path.realpath(__file__)))
FIGS = os.path.join(HERE, "figs")
DATA = os.path.join(HERE, "data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

C = {
    "ink": "#1F2328",
    "mute": "#5C6370",
    "grid": "#dde3ea",
    "blue": "#2C6EAA",
    "orange": "#C45C26",
    "green": "#2E7D4F",
    "red": "#B33B3B",
    "gray": "#5B6570",
    "gold": "#C47A2C",
    "purple": "#6B4C9A",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 1.05,
            "axes.edgecolor": C["ink"],
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": C["grid"],
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save(fig, directory: str, stem: str) -> str:
    os.makedirs(directory, exist_ok=True)
    png = os.path.join(directory, f"{stem}.png")
    pdf = os.path.join(directory, f"{stem}.pdf")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(png, flush=True)
    return png

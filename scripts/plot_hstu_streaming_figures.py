#!/usr/bin/env python3
"""Draw the numbered figures in HSTU_Streaming.pdf from existing data only.

This entry point intentionally runs plot scripts, not build_data.py, benchmark
programs, or training jobs.  It copies the resulting PNG/PDF files into one
numbered output directory and builds a raster contact sheet for quick review.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(REPO, "results", "paper_figures", "hstu_streaming")


@dataclass(frozen=True)
class FigureSpec:
    number: int
    title: str
    script: str
    source_stem: str
    output_stem: str

    @property
    def script_path(self) -> str:
        return os.path.join(REPO, self.script)

    @property
    def source_base(self) -> str:
        return os.path.join(os.path.dirname(self.script_path), self.source_stem)


FIGURES: Sequence[FigureSpec] = (
    FigureSpec(
        1,
        "HSTU model structure",
        "results/paper_figures/background_motivation/hstu-structure/plot.py",
        "fig_hstu_structure",
        "fig_01_hstu_structure",
    ),
    FigureSpec(
        2,
        "GR training and inference",
        "results/paper_figures/background_motivation/online-update/plot.py",
        "figure",
        "fig_02_gr_system",
    ),
    FigureSpec(
        3,
        "Update-strategy accuracy",
        "results/paper_figures/background_motivation/emb-dense-update/plot.py",
        "hero",
        "fig_03_update_accuracy",
    ),
    FigureSpec(
        4,
        "Sparse and dense KV latency",
        "results/paper_figures/background_motivation/update-latency/plot.py",
        "figure",
        "fig_04_update_latency",
    ),
    FigureSpec(
        5,
        "Representation drift and fidelity",
        "results/paper_figures/background_motivation/delta-quality/plot.py",
        "figure",
        "fig_05_representation_drift",
    ),
    FigureSpec(
        6,
        "GRUpdate training-to-serving pipeline",
        "results/paper_figures/method/plot_overall_pipeline.py",
        "fig_our_system",
        "fig_06_our_system",
    ),
    FigureSpec(
        7,
        "Update locality and user recency",
        "results/paper_figures/background_motivation/dense-motivation/plot.py",
        "figure",
        "fig_07_update_locality",
    ),
    FigureSpec(
        8,
        "AngularAdapter",
        "results/paper_figures/method/plot_smart_adaptor.py",
        "fig_smart_adaptor",
        "fig_08_smart_adaptor",
    ),
    FigureSpec(
        9,
        "Serving slack and request concentration",
        "results/paper_figures/background_motivation/dense-slack-value/plot.py",
        "figure",
        "fig_09_idle_user_value",
    ),
    FigureSpec(
        10,
        "QoS-aware dense migration",
        "results/paper_figures/dense-method/plot_timeline.py",
        "figs/fig_dense_timeline",
        "fig_10_dense_timeline",
    ),
    FigureSpec(
        11,
        "CPU Green-KV rebuild pipeline",
        "results/paper_figures/dense-method/plot_pipeline.py",
        "figs/fig_cpu_pipeline",
        "fig_11_cpu_pipeline",
    ),
    FigureSpec(
        12,
        "CPU kernel, isolation, coverage",
        "results/paper_figures/dense-method/plot_appendix_kernels.py",
        "figs/fig_appendix_kernels",
        "fig_12_cpu_dense_update",
    ),
    FigureSpec(
        13,
        "Eight-GPU dual-socket leftover packing",
        "results/paper_figures/dense-method/plot_8gpu.py",
        "figs/fig_8gpu_node",
        "fig_13_8gpu_node",
    ),
)


def parse_numbers(raw: str | None) -> set[int] | None:
    if raw is None:
        return None
    numbers = {int(part.strip()) for part in raw.split(",") if part.strip()}
    known = {spec.number for spec in FIGURES}
    unknown = numbers - known
    if unknown:
        raise ValueError(f"unknown figure numbers: {sorted(unknown)}")
    return numbers


def selected_specs(numbers: set[int] | None) -> list[FigureSpec]:
    return [spec for spec in FIGURES if numbers is None or spec.number in numbers]


def run_plot(spec: FigureSpec) -> None:
    if not os.path.isfile(spec.script_path):
        raise FileNotFoundError(spec.script_path)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    print(f"[Figure {spec.number}] {spec.title}", flush=True)
    subprocess.run(
        [sys.executable, spec.script_path],
        cwd=os.path.dirname(spec.script_path),
        env=env,
        check=True,
    )


def copy_outputs(spec: FigureSpec) -> str:
    png_destination = ""
    for extension in (".png", ".pdf"):
        source = f"{spec.source_base}{extension}"
        if not os.path.isfile(source) or os.path.getsize(source) == 0:
            raise RuntimeError(f"missing or empty plot output: {source}")
        destination = os.path.join(OUTPUT_DIR, f"{spec.output_stem}{extension}")
        shutil.copy2(source, destination)
        if extension == ".png":
            png_destination = destination
        print(f"  -> {destination}", flush=True)
    return png_destination


def build_contact_sheet(specs: Iterable[FigureSpec]) -> str:
    specs = list(specs)
    if not specs:
        raise ValueError("cannot build an empty contact sheet")
    ncols = 2
    nrows = (len(specs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 4.8 * nrows))
    flat_axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for axis, spec in zip(flat_axes, specs):
        path = os.path.join(OUTPUT_DIR, f"{spec.output_stem}.png")
        axis.imshow(plt.imread(path))
        axis.set_title(
            f"Figure {spec.number}. {spec.title}",
            loc="left",
            fontsize=13,
            fontweight="bold",
            pad=8,
        )
        axis.axis("off")
    for axis in flat_axes[len(specs) :]:
        axis.axis("off")
    fig.tight_layout(pad=1.5)
    output = os.path.join(OUTPUT_DIR, "figures_overview.png")
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Contact sheet -> {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        help="comma-separated figure numbers; default draws every registered figure",
    )
    parser.add_argument(
        "--skip-contact-sheet",
        action="store_true",
        help="do not build the PNG overview",
    )
    args = parser.parse_args()

    specs = selected_specs(parse_numbers(args.only))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for spec in specs:
        run_plot(spec)
        copy_outputs(spec)
    if not args.skip_contact_sheet and len(specs) > 1:
        build_contact_sheet(specs)


if __name__ == "__main__":
    main()

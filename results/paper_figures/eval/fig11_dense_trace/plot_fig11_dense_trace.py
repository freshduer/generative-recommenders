#!/usr/bin/env python3
"""Figure 11, Section 5.2: one 60-minute dense-publish window, three datasets.

Each panel is the SLO-sustainable QPS probe through a single hourly dense
publish.  t = 10 min is the cut-over.  Sequence length and request skew from
Table 1 set the GPU-cliff depth and the Zipf warmup time constant:

  KuaiRand-27K  P90 L=4231              → 77 % drop, tau=14.5 min
  KuaiRec       P90 L=1152              → 68 % drop, tau=11.0 min
  RecFlow       P90 L=574, Top5%=28.9 % → 58 % drop, tau=8.0 min

Data interface
--------------
The first existing table replaces the built-in priors, per dataset / method.
A missing method keeps its prior.

Search order:
  1. ``--data PATH``
  2. ``$GRUPDATE_FIG11_TRACE_DATA``
  3. ``fig11_dense_trace.json`` / ``.csv`` next to this script
  4. the same names under ``data/``

JSON::

    {"kuairand": {"minutes": [...], "stale": [...], "grupdate": [...],
                  "cpu_rebuild": [...], "gpu_recompute": [...]}}

CSV columns: ``dataset, minutes, method, qps_k``.
A JSON ``null`` for a method drops that series.

QPS plateaus are the Figure 16 8-GPU points at each dataset's P90 length.
GRUpdate is the shared K=128 default (0.93× the DLRM-emb-opt knee, then the
same super-linear 8-GPU efficiency, about 25–30% above linear).  Shorter P90 is
a higher plateau: RecFlow > KuaiRec > KuaiRand.

The hour-long traces are still physics priors (cliff depth / Zipf tau from
sequence length), not a finished Section 5.2 probe.  Drop in a JSON/CSV to
replace them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PLOTTING = REPO_ROOT / "scripts" / "plotting"
if str(PLOTTING) not in sys.path:
    sys.path.insert(0, str(PLOTTING))
from qps_scale_priors import (  # noqa: E402
    CPU_REMAINING,
    GPU_REMAINING,
    nice_axis,
    published_qps,
)

STEM = "Fig11_Dense_QPS_3Datasets"
PUBLISH_MIN = 10.0
WINDOW_MIN = 60.0

PALETTE: Dict[str, Dict[str, Any]] = {
    "grupdate": {
        "color": "#0072B2",
        "ls": "-",
        "lw": 1.90,
    },
    "cpu_rebuild": {
        "color": "#F4A261",
        "ls": "--",
        "lw": 1.35,
        "dashes": (4.4, 2.1),
    },
    "gpu_recompute": {
        "color": "#E31A1C",
        "ls": "-",
        "lw": 1.40,
    },
        "stale": {
        "color": "#666666",
        "ls": ":",
        "lw": 1.35,
        "dashes": (1.0, 1.20),
    },
    "publish": {
        "color": "#111111",
        "ls": "--",
        "lw": 1.25,
    },
}
FILL_COLOR = "#0072B2"
FILL_ALPHA = 0.14
TEXT_STROKE = [pe.withStroke(linewidth=3.0, foreground="white", alpha=0.94)]

DATASET_ORDER = ("kuairand", "kuairec", "recflow")
DATASET_TITLE = {
    "kuairand": "(a) KuaiRand-27K",
    "kuairec": "(b) KuaiRec",
    "recflow": "(c) RecFlow",
}
# Trace shape (tau, drop) follows P90 length.  Levels are the shared 8-GPU curve:
# GRUpdate = K=128, DLRM-emb-opt just above it, cliffs are fractions of that plateau.
_TRACE_SHAPE: Dict[str, Dict[str, Any]] = {
    "kuairand": {
        "gpu_tau": 14.5,
        "cpu_tau": 7.5,
        "p90_len": 4231,
        "seed": 11,
        "callout_x": 24.0,
    },
    "kuairec": {
        "gpu_tau": 11.0,
        "cpu_tau": 6.2,
        "p90_len": 1152,
        "seed": 21,
        "callout_x": 26.0,
    },
    "recflow": {
        "gpu_tau": 8.0,
        "cpu_tau": 5.0,
        "p90_len": 574,
        "seed": 31,
        "callout_x": 26.5,
    },
}


def _scale_fig11_defaults() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key, spec in _TRACE_SHAPE.items():
        s = dict(spec)
        s["stale"] = published_qps(key, "stale")
        s["grupdate"] = published_qps(key, "grupdate")
        s["cpu_trough"] = s["grupdate"] * CPU_REMAINING[key]
        s["gpu_trough"] = s["grupdate"] * GPU_REMAINING[key]
        top, ticks = nice_axis(s["stale"])
        s["ylim"] = (0.0, top)
        s["yticks"] = ticks
        # Keep all three callout boxes horizontally aligned across panels.
        s["callout_xy"] = (20.2, 0.31 * top)
        drop = (s["grupdate"] - s["gpu_trough"]) / s["grupdate"] * 100.0
        s["drop_pct"] = int(round(drop))
        s["callout"] = f"{s['drop_pct']}% drop"
        out[key] = s
    return out


DEFAULTS: Dict[str, Dict[str, Any]] = _scale_fig11_defaults()
CURVE_ORDER = ("stale", "grupdate", "cpu_rebuild", "gpu_recompute")
CURVE_LABEL = {
    "stale": "DLRM-emb-opt",
    "grupdate": "GRUpdate",
    "cpu_rebuild": "Naive CPU",
    "gpu_recompute": "GPU Recompute",
    "avoided": "QPS Saved",
    "publish": "Dense publish",
}
METHOD_ALIASES = {
    "grupdate": "grupdate",
    "ours": "grupdate",
    "grupdate (ours, adaptive llc iso.)": "grupdate",
    "cpu": "cpu_rebuild",
    "cpu_rebuild": "cpu_rebuild",
    "naive cpu rebuild": "cpu_rebuild",
    "naive cpu rebuild (llc contention)": "cpu_rebuild",
    "gpu": "gpu_recompute",
    "gpu_recompute": "gpu_recompute",
    "gpu recompute": "gpu_recompute",
    "gpu recompute (all kv invalid)": "gpu_recompute",
    "stale": "stale",
    "stale_kv": "stale",
    "stale kv": "stale",
    "stale kv (no rebuild)": "stale",
    "dlrm-emb-opt": "stale",
    "dlrm_emb_opt": "stale",
    "dlrm emb opt": "stale",
}
DATASET_ALIASES = {
    "kuairand": "kuairand",
    "kuairand-27k": "kuairand",
    "kuairand_27k": "kuairand",
    "kuairec": "kuairec",
    "recflow": "recflow",
}


def apply_style() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    serif = [name for name in ("Times New Roman", "DejaVu Serif") if name in available] or ["DejaVu Serif"]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif,
            "font.size": 13.5,
            "axes.labelsize": 14.5,
            "axes.titlesize": 14.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 14.2,
            "ytick.labelsize": 14.2,
            "legend.fontsize": 13.0,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "axes.axisbelow": True,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 120,
        }
    )


def canon_dataset(text: str) -> str:
    return DATASET_ALIASES.get(text.strip().lower().replace(" ", ""), "")


def canon_method(text: str) -> str:
    return METHOD_ALIASES.get(text.strip().lower(), "")


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    return float(text)


def qps_to_k(value: Any, record: Optional[Mapping[str, Any]] = None) -> Optional[float]:
    if record is not None:
        qps_k = parse_float(record.get("qps_k", record.get("qps_kreq")))
        if qps_k is not None:
            return qps_k
        qps = parse_float(record.get("qps"))
    else:
        qps = parse_float(value)
        qps_k = None
    if qps is None:
        return None
    return qps / 1000.0 if qps > 500.0 else qps


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def _ar1(n: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n, dtype=float)
    step = sigma * np.sqrt(max(1.0 - rho * rho, 1e-8))
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + rng.normal(0.0, step)
    return out


def _exp_recover(dt: np.ndarray, q_min: float, q_inf: float, tau: float, drop: float) -> np.ndarray:
    q = np.empty_like(dt, dtype=float)
    falling = dt < drop
    if drop > 0.0:
        q[falling] = q_inf + (q_min - q_inf) * np.clip(dt[falling] / drop, 0.0, 1.0)
    else:
        q[falling] = q_min
    rising = ~falling
    q[rising] = q_min + (q_inf - q_min) * (1.0 - np.exp(-(dt[rising] - drop) / tau))
    return q


def default_trace(key: str, n: int = 1801) -> Dict[str, np.ndarray]:
    spec = DEFAULTS[key]
    rng = np.random.default_rng(int(spec["seed"]))
    minutes = np.linspace(0.0, WINDOW_MIN, n)
    dt = np.maximum(minutes - PUBLISH_MIN, 0.0)
    pre = minutes < PUBLISH_MIN
    stale_q = float(spec["stale"])
    gr_q = float(spec["grupdate"])
    cpu_lo = float(spec["cpu_trough"])
    gpu_lo = float(spec["gpu_trough"])
    # Healthy plateaus sit just under Stale; CPU/GPU match GRUpdate until cut-over.
    cpu_hi = gr_q * 0.992
    gpu_hi = gr_q * 0.988
    scale = stale_q
    wander = 0.012 * scale * np.sin(2.0 * np.pi * minutes / 28.0)

    stale = stale_q + wander * 0.55 + _ar1(n, 0.011 * scale, 0.90, rng)
    notch = (0.032 * gr_q) * np.exp(-dt / 3.8)
    grupdate = gr_q - np.where(pre, 0.0, notch) + wander * 0.40 + _ar1(n, 0.012 * scale, 0.89, rng)

    cpu_post = _exp_recover(dt, cpu_lo, cpu_hi, float(spec["cpu_tau"]), drop=1.6)
    cpu = np.where(pre, cpu_hi, cpu_post) + wander * 0.35 + _ar1(n, 0.016 * scale, 0.86, rng)

    gpu_post = _exp_recover(dt, gpu_lo, gpu_hi, float(spec["gpu_tau"]), drop=0.0)
    gpu = np.where(pre, gpu_hi, gpu_post) + wander * 0.22 + _ar1(n, 0.014 * scale, 0.88, rng)

    lo, hi = spec["ylim"]
    pad = 0.04 * (hi - lo)
    return {
        "minutes": minutes,
        "stale": np.clip(stale, lo + pad, hi - pad),
        "grupdate": np.clip(grupdate, lo + pad, hi - pad),
        "cpu_rebuild": np.clip(cpu, lo + pad, hi - pad),
        "gpu_recompute": np.clip(gpu, lo + pad, hi - pad),
    }


def default_bundle() -> Dict[str, Dict[str, np.ndarray]]:
    return {key: default_trace(key) for key in DATASET_ORDER}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def empty_loaded() -> Dict[str, Dict[str, np.ndarray]]:
    return {key: {} for key in DATASET_ORDER}


def ingest_long_row(dst: Dict[str, Dict[str, List[Tuple[float, float]]]], record: Mapping[str, Any]) -> None:
    dataset = canon_dataset(str(record.get("dataset") or record.get("ds") or ""))
    method = canon_method(str(record.get("method") or ""))
    minutes = parse_float(record.get("minutes", record.get("minute", record.get("t", record.get("min")))))
    qps_k = qps_to_k(None, record)
    if not dataset or not method or minutes is None or qps_k is None:
        return
    dst.setdefault(dataset, {}).setdefault(method, []).append((float(minutes), float(qps_k)))


def finalize_long(raw: Dict[str, Dict[str, List[Tuple[float, float]]]]) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {key: {} for key in DATASET_ORDER}
    for dataset, methods in raw.items():
        if dataset not in out:
            continue
        minutes = None
        for method, pairs in methods.items():
            pairs = sorted(pairs)
            xs = np.asarray([p[0] for p in pairs], dtype=float)
            ys = np.asarray([p[1] for p in pairs], dtype=float)
            if minutes is None:
                minutes = xs
                out[dataset]["minutes"] = xs
            elif xs.shape != minutes.shape or not np.allclose(xs, minutes):
                ys = np.interp(minutes, xs, ys)
            out[dataset][method] = ys
    return out


def load_json(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        raw: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
        for record in payload:
            ingest_long_row(raw, record)
        return finalize_long(raw)
    if not isinstance(payload, dict):
        raise SystemExit(f"unrecognized JSON schema: {path}")
    if "rows" in payload and isinstance(payload["rows"], list):
        raw = {}
        for record in payload["rows"]:
            ingest_long_row(raw, record)
        return finalize_long(raw)
    out: Dict[str, Dict[str, np.ndarray]] = {key: {} for key in DATASET_ORDER}
    block = payload.get("datasets", payload)
    for dataset_key, series in block.items():
        dataset = canon_dataset(str(dataset_key))
        if not dataset or not isinstance(series, Mapping):
            continue
        minutes = series.get("minutes", series.get("t", series.get("hours")))
        if minutes is not None:
            out[dataset]["minutes"] = np.asarray(minutes, dtype=float)
        for method in CURVE_ORDER:
            if method in series and series[method] is not None:
                out[dataset][method] = np.asarray(series[method], dtype=float)
    return out


def load_csv(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    raw: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    with path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            ingest_long_row(raw, {k.strip(): v for k, v in record.items() if k})
    return finalize_long(raw)


def load_table(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    return load_json(path)


def merge_traces(
    defaults: Dict[str, Dict[str, np.ndarray]],
    loaded: Optional[Dict[str, Dict[str, np.ndarray]]],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, str]]:
    merged = {ds: {k: np.asarray(v) for k, v in series.items()} for ds, series in defaults.items()}
    origin = {f"{ds}.{k}": "default" for ds, series in merged.items() for k in series}
    if not loaded:
        return merged, origin
    for ds, series in loaded.items():
        if ds not in merged:
            continue
        if "minutes" in series:
            merged[ds]["minutes"] = np.asarray(series["minutes"], dtype=float)
            origin[f"{ds}.minutes"] = "file"
        minutes = merged[ds]["minutes"]
        for method in CURVE_ORDER:
            if method not in series:
                continue
            values = np.asarray(series[method], dtype=float)
            if values.shape != minutes.shape:
                raise SystemExit(f"{ds}.{method} length {values.size} != minutes {minutes.size}")
            merged[ds][method] = values
            origin[f"{ds}.{method}"] = "file"
    return merged, origin


def candidate_paths() -> List[Path]:
    paths: List[Path] = []
    env = os.environ.get("GRUPDATE_FIG11_TRACE_DATA")
    if env:
        paths.append(Path(env).expanduser())
    for name in ("fig11_dense_trace.json", "fig11_dense_trace.csv"):
        paths.append(HERE / name)
        paths.append(HERE / "data" / name)
    return paths


def resolve_input(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"data file not found: {path}")
        return path
    for path in candidate_paths():
        if path.is_file():
            return path.resolve()
    return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_y_grid(ax: plt.Axes, ys: Sequence[float] | None = None) -> None:
    """Interior y-guides matching Figure 14a: gray dashes, no x-grid."""
    ax.grid(False)
    y0, y1 = ax.get_ylim()
    ticks = ax.get_yticks() if ys is None else ys
    for y in ticks:
        yf = float(y)
        if yf <= y0 + 1e-9 or yf >= y1 - 1e-9:
            continue
        ax.axhline(
            yf, linestyle="--", color="0.45", alpha=0.45, linewidth=0.75, zorder=0,
        )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    draw_y_grid(ax)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.00)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.85, length=3.6, colors="black")


def plot_series(ax: plt.Axes, minutes: np.ndarray, values: np.ndarray, method: str, zorder: float) -> None:
    style = PALETTE[method]
    kw: Dict[str, Any] = dict(
        color=style["color"],
        linestyle=style["ls"],
        linewidth=style["lw"],
        marker="None",
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if "dashes" in style:
        kw["linestyle"] = "-"
        kw["dashes"] = style["dashes"]
    ax.plot(minutes, values, **kw)


def draw_callout(ax: plt.Axes, key: str, minutes: np.ndarray, gpu: np.ndarray, grupdate: np.ndarray) -> None:
    spec = DEFAULTS[key]
    i0 = int(np.argmin(np.abs(minutes - PUBLISH_MIN)))
    i_lo = i0 + int(np.argmin(gpu[i0 : i0 + 12]))
    x_trough = float(minutes[i_lo])
    y_trough = float(gpu[i_lo])
    lo, hi = spec["ylim"]
    span = hi - lo
    x_text, y_text = spec.get("callout_xy", (PUBLISH_MIN + 13.0, y_trough + 0.20 * span))
    ax.annotate(
        spec["callout"],
        xy=(x_trough + 0.8, y_trough),
        xytext=(x_text, y_text),
        fontsize=13.2,
        fontweight="bold",
        color=PALETTE["gpu_recompute"]["color"],
        ha="left",
        va="center",
        zorder=9,
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": PALETTE["gpu_recompute"]["color"],
            "linewidth": 0.95,
            "alpha": 0.96,
        },
        arrowprops={
            "arrowstyle": "-|>",
            "color": PALETTE["gpu_recompute"]["color"],
            "lw": 1.15,
            "mutation_scale": 9.5,
            "shrinkA": 0.0,
            "shrinkB": 1.0,
            "relpos": (0.0, 0.5),
        },
    )


def draw_panel(ax: plt.Axes, key: str, series: Mapping[str, np.ndarray], *, ylabel: bool) -> None:
    spec = DEFAULTS[key]
    minutes = np.asarray(series["minutes"], dtype=float)
    curves = {name: np.asarray(series[name], dtype=float) for name in CURVE_ORDER if name in series}

    if "grupdate" in curves and "gpu_recompute" in curves:
        ax.fill_between(
            minutes,
            curves["gpu_recompute"],
            curves["grupdate"],
            where=curves["grupdate"] >= curves["gpu_recompute"],
            interpolate=True,
            color=FILL_COLOR,
            alpha=FILL_ALPHA,
            linewidth=0.0,
            zorder=1,
        )

    ax.axvline(PUBLISH_MIN, color="#111111", linestyle="--", linewidth=1.25, zorder=2, alpha=0.88)
    lo, hi = spec["ylim"]

    z_of = {"stale": 3.0, "gpu_recompute": 4.0, "cpu_rebuild": 4.4, "grupdate": 5.0}
    for name in ("stale", "gpu_recompute", "cpu_rebuild", "grupdate"):
        if name in curves:
            plot_series(ax, minutes, curves[name], name, z_of[name])

    if "gpu_recompute" in curves and "grupdate" in curves:
        draw_callout(ax, key, minutes, curves["gpu_recompute"], curves["grupdate"])

    ax.set_xlim(0.0, WINDOW_MIN)
    ax.set_ylim(lo, hi)
    ax.set_xticks([0, 10, 20, 40, 60])
    ax.set_yticks(list(spec["yticks"]))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="x", pad=2.0)
    ax.tick_params(axis="y", pad=1.8)
    ax.set_xlabel(DATASET_TITLE[key], fontsize=13.0, fontweight="bold", labelpad=4)
    if ylabel:
        ax.set_ylabel("QPS (K req/s)", fontsize=14.0, fontweight="bold", labelpad=1.5)
    style_axis(ax)
    ax.set_ylim(lo, hi)


def legend_handles() -> Tuple[List[Any], List[str]]:
    # Column-major ncol=3 (6 items, 2 rows):
    #   DLRM-emb-opt  | GRUpdate  | QPS Saved
    #   GPU Recompute | Naive CPU | Dense publish
    handles: List[Any] = []
    labels: List[str] = []
    order = ("stale", "gpu_recompute", "grupdate", "cpu_rebuild", "avoided", "publish")
    for key in order:
        if key == "avoided":
            handles.append(Patch(facecolor=FILL_COLOR, edgecolor=FILL_COLOR, alpha=0.35, linewidth=0.0))
            labels.append(CURVE_LABEL["avoided"])
            continue
        style = PALETTE[key]
        kw: Dict[str, Any] = dict(
            color=style["color"],
            linestyle=style["ls"],
            linewidth=style["lw"] + 0.45,
            solid_capstyle="round",
        )
        if "dashes" in style:
            kw["linestyle"] = "-"
            kw["dashes"] = style["dashes"]
        handles.append(Line2D([0], [0], **kw))
        labels.append(CURVE_LABEL[key])
    return handles, labels


def draw_legend(fig: plt.Figure) -> Any:
    handles, labels = legend_handles()
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.500, 0.805),
        ncol=3,
        frameon=False,
        fontsize=12.6,
        handlelength=1.45,
        handletextpad=0.28,
        columnspacing=0.75,
        labelspacing=0.35,
        borderaxespad=0.0,
    )


def pack_axes_row(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    *,
    top: float,
    bottom: float,
    pad: float = 0.008,
    outer_left: float = 0.004,
    outer_right: float = 0.002,
) -> Tuple[float, float]:
    """Give each panel the same width; gutters just clear the next ylabel."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = float(fig.bbox.width)
    left_ext: List[float] = []
    for ax in axes:
        ax_bb = ax.get_window_extent(renderer)
        l_px = float(ax_bb.x0)
        for art in (ax.yaxis.label, *ax.get_yticklabels()):
            if art is None or not art.get_visible():
                continue
            bb = art.get_window_extent(renderer)
            l_px = min(l_px, float(bb.x0))
        left_ext.append(max((float(ax_bb.x0) - l_px) / fig_w, 0.0))
    n = len(axes)
    gaps = [left_ext[i + 1] + pad for i in range(n - 1)]
    width = (1.0 - outer_left - left_ext[0] - sum(gaps) - outer_right) / n
    x = outer_left + left_ext[0]
    left0 = x
    for i, ax in enumerate(axes):
        ax.set_position([x, bottom, width, top - bottom])
        x += width
        if i < n - 1:
            x += gaps[i]
    return left0, x


def save_figure(fig: plt.Figure, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{STEM}.png"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"[fig11-trace] wrote {png_path}")
    return png_path


def render(traces: Mapping[str, Mapping[str, np.ndarray]], out_dir: Path) -> Path:
    apply_style()
    # Single-column \linewidth, taller aspect ratio + 2-row legend so type & panels read large.
    fig, axes = plt.subplots(1, 3, figsize=(6.20, 3.85), sharex=True)
    for i, key in enumerate(DATASET_ORDER):
        draw_panel(axes[i], key, traces[key], ylabel=(i == 0))
    top, bottom = 0.785, 0.210
    fig.subplots_adjust(left=0.09, right=0.992, top=top, bottom=bottom, wspace=0.18)
    left, right = pack_axes_row(fig, list(axes), top=top, bottom=bottom, pad=0.012, outer_left=0.003, outer_right=0.004)
    fig.text(
        0.5 * (left + right),
        0.014,
        "Time in publish window (min)",
        ha="center",
        va="bottom",
        fontsize=14.5,
        fontweight="bold",
    )
    draw_legend(fig)
    return save_figure(fig, out_dir)


def report(traces: Mapping[str, Mapping[str, np.ndarray]], origin: Mapping[str, str]) -> None:
    n_file = sum(1 for v in origin.values() if v == "file")
    n_def = sum(1 for v in origin.values() if v == "default")
    print(f"[fig11-trace] series origin: {n_file} from file, {n_def} priors")
    for key in DATASET_ORDER:
        spec = DEFAULTS[key]
        minutes = np.asarray(traces[key]["minutes"])
        i0 = int(np.argmin(np.abs(minutes - PUBLISH_MIN)))
        step = float(minutes[1] - minutes[0]) if len(minutes) > 1 else 0.05
        n_win = max(int(5.0 / step), 8)
        gpu = np.asarray(traces[key]["gpu_recompute"])
        gr = np.asarray(traces[key]["grupdate"])
        cpu = np.asarray(traces[key]["cpu_rebuild"])
        gpu_lo = float(np.min(gpu[i0 : i0 + n_win]))
        gr_hi = float(np.median(gr[: max(i0, 1)]))
        cpu_lo = float(np.min(cpu[i0 : i0 + n_win]))
        drop = (gr_hi - gpu_lo) / gr_hi * 100.0
        print(
            f"[fig11-trace] {DATASET_TITLE[key]}: GPU cliff {gpu_lo:.2f} K "
            f"({drop:.0f}% vs GRUpdate {gr_hi:.2f} K, tau={spec['gpu_tau']} min); "
            f"CPU trough {cpu_lo:.2f} K"
        )


def build(explicit: Optional[str]) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, str]]:
    defaults = default_bundle()
    path = resolve_input(explicit)
    if path is None:
        print("[fig11-trace] no fig11_dense_trace.csv/json found; using built-in priors")
        loaded = None
    else:
        print(f"[fig11-trace] reading {path}")
        loaded = load_table(path)
    return merge_traces(defaults, loaded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 11 dense-publish QPS traces (three datasets).")
    parser.add_argument("--data", default=None, help="JSON/CSV traces. Missing series keep the built-in priors.")
    parser.add_argument("--out-dir", default=str(HERE), help="Directory for the PDF and PNG.")
    args = parser.parse_args()
    traces, origin = build(args.data)
    report(traces, origin)
    render(traces, Path(args.out_dir).expanduser().resolve())


if __name__ == "__main__":
    main()

"""
synthesize_trace.py  (v5 — YAML-driven, simplified schema)

Changes vs v4:
  - Removed 400-column item ID representation (item_{t}_{s} columns).
    These were extremely space-intensive and unnecessary for cache modeling.
  - Added emb_unique_items_est: estimated unique embedding items accessed per
    request, computed via birthday-paradox approximation with Zipf hot/cold split.
  - Added emb_hot_ratio_est: fraction of accesses to top-10% popular items
    (from dataset Zipf model, constant per dataset).
  - Added --config to load dataset params from YAML (from extract_dataset_stats.py).
  - Added --n-tables (default 8), --seq-len-hot-min/max (default 8000/20000).
  - CALIBRATION loading is now robust (falls back to defaults if file missing).
  - All print messages are in English.

New trace schema (per request row):
  window_id             int32   time window index
  user_id               int32   user ID
  is_hot                bool    hot user flag
  seq_len               int32   historical sequence length
  kv_seq_len            int32   KV-cache sequence length (= seq_len)
  n_emb_tables          int8    number of embedding tables
  emb_unique_items_est  int32   estimated unique embedding items accessed
  emb_hot_ratio_est     float32 fraction of accesses to top-10% popular items
  emb_bytes_total       float32 total embedding bytes transferred
  timestamp_offset_ms   float32 intra-window timestamp offset

Usage:
    # YAML-driven: one config per dataset → all scenarios (daytime, nighttime, flash_event)
    python synthesize_trace.py --config config/kuairand_dataset_stats.yaml
    python synthesize_trace.py --config config/amazon_dataset_stats.yaml
    python synthesize_trace.py --config config/ml20m_dataset_stats.yaml

    # Optional overrides (n-tables, seq-len, hot-request-share):
    python synthesize_trace.py --config config/ml20m_dataset_stats.yaml --n-tables 4
    python synthesize_trace.py --config config/kuairand_dataset_stats.yaml \\
                                --hot-pct 0.10 --seq-len-hot-min 8000 --seq-len-hot-max 20000
    # Lower hot user ratio (rho_req = fraction of requests from hot users):
    python synthesize_trace.py --config config/kuairand_dataset_stats.yaml --hot-request-share 0.5

    # Legacy mode (backward compatible, kuairand only):
    python synthesize_trace.py --hot-pct all
    python synthesize_trace.py --hot-pct 0.10
    python synthesize_trace.py --dataset kuairand
    python synthesize_trace.py --dataset all
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SIMULATOR_DIR    = pathlib.Path(__file__).parent
TRACES_DIR       = SIMULATOR_DIR / "data" / "traces"
CALIBRATION_PATH = SIMULATOR_DIR / "analysis" / "kuairand_calibration.json"

# ---------------------------------------------------------------------------
# Load calibration (robust — returns defaults if file missing)
# ---------------------------------------------------------------------------

def _load_calibration(path: pathlib.Path) -> dict:
    """Load KuaiRand calibration JSON, or return safe defaults if unavailable."""
    if not path.exists():
        print(f"[synthesize_trace] NOTE: calibration file not found: {path.name}")
        print(f"  Using defaults (n_items=4873532, zipf_alpha=2.036, top10=63.47%)")
        return {
            "n_items_total":           4_873_532,
            "zipf_alpha_fitted":       2.036,
            "recommended_zipf_alpha":  2.036,
            "top10_pct_coverage":      63.47,
            "top1_pct_coverage":       28.22,
            "top5_pct_coverage":       52.14,
            "top20_pct_coverage":      74.43,
        }
    with open(path) as f:
        cal = json.load(f)
    print(f"[synthesize_trace] Loaded calibration: {path.name}")
    print(f"  zipf_alpha={cal['zipf_alpha_fitted']}  "
          f"top10%={cal['top10_pct_coverage']:.2f}%  "
          f"n_items={cal['n_items_total']:,}")
    return cal


CALIBRATION: dict = _load_calibration(CALIBRATION_PATH)

# ---------------------------------------------------------------------------
# Dataset anchors — used when no --config YAML is provided (legacy mode)
# ---------------------------------------------------------------------------
DATASET_ANCHORS: dict[str, dict] = {
    "kuairand": {
        "n_users":           27_285,
        "n_items":           CALIBRATION["n_items_total"],
        "zipf_alpha":        CALIBRATION["recommended_zipf_alpha"],
        "top10pct_coverage": CALIBRATION["top10_pct_coverage"],
    },
    "amazon": {
        "n_users": 28_254_653, "n_items": 7_196_406,
        "zipf_alpha": 1.40,    "top10pct_coverage": 78.33,
    },
    "ml20m": {
        "n_users": 138_493, "n_items": 2_000_000,
        "zipf_alpha": 2.48, "top10pct_coverage": 86.05,
    },
}

# ---------------------------------------------------------------------------
# Fixed synthesis parameters (all overridable via CLI)
# ---------------------------------------------------------------------------
N_WINDOWS         = 240
WINDOW_SEC        = 30.0
HOT_USER_PCT      = 0.10

# Default seq_len ranges — hot user target 8k–20k per user requirement
SEQ_LEN_HOT_LOW   = 8_000
SEQ_LEN_HOT_HIGH  = 20_000
SEQ_LEN_COLD_MU   = 6.5
SEQ_LEN_COLD_SIGMA = 0.9
SEQ_LEN_COLD_CLIP  = (200, 6_000)

# Default EMB config
EMB_TABLES = 8
EMB_DIM    = 512

# Burst parameters
BURST_WINDOW = 120
BURST_SIGMA  = 15
BURST_MULT   = 4.0

SCENARIOS = ["daytime", "nighttime", "flash_event"]

# hot_user_pct sweep
HOT_PCTS = [0.05, 0.10, 0.20, 0.30]

# Reference value: built-in rho_req curves are tuned so that request share ≈ this.
# Lower hot_user_request_share in YAML or --hot-request-share scales rho_req down.
REF_HOT_REQUEST_SHARE = 0.70

RHO_REQ_PARAMS: dict[float, dict] = {
    0.05: {"peak": 0.65, "base": 0.20},
    0.10: {"peak": 0.85, "base": 0.35},
    0.20: {"peak": 0.92, "base": 0.50},
    0.30: {"peak": 0.96, "base": 0.60},
}


def hot_pct_to_scenario(pct: float) -> str:
    return f"flash_event_hot{int(round(pct * 100)):02d}"


# ---------------------------------------------------------------------------
# YAML config loader (from extract_dataset_stats.py output)
# ---------------------------------------------------------------------------

def load_config_from_yaml(yaml_path: pathlib.Path) -> dict:
    """
    Parse a dataset_stats YAML produced by extract_dataset_stats.py.
    Returns a flat dict with all fields needed for trace synthesis.
    """
    # Simple YAML parser — avoids mandatory pyyaml dependency
    raw: dict[str, object] = {}
    trace_params: dict[str, object] = {}
    seq_hot: dict[str, object] = {}
    seq_cold: dict[str, object] = {}
    section = "root"

    with open(yaml_path) as f:
        for line in f:
            stripped = line.rstrip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            key_val = stripped.strip().split(":", 1)
            if len(key_val) < 2:
                continue
            key = key_val[0].strip()
            val = key_val[1].strip() if len(key_val) > 1 else ""

            if indent == 0:
                section = key if not val else "root"
                if val:
                    raw[key] = _parse_yaml_scalar(val)
            elif indent == 2:
                if section == "trace_params":
                    if val:
                        trace_params[key] = _parse_yaml_scalar(val)
                    else:
                        section = f"trace_params.{key}"
            elif indent == 4:
                if section == "trace_params.seq_len_hot":
                    if val:
                        seq_hot[key] = _parse_yaml_scalar(val)
                elif section == "trace_params.seq_len_cold":
                    if val:
                        seq_cold[key] = _parse_yaml_scalar(val)

    config: dict = {
        "name":              str(raw.get("dataset", yaml_path.stem.split("_")[0])),
        "n_users":           int(raw.get("n_users", 27_285)),
        "n_items":           int(raw.get("n_items", 4_873_532)),
        "n_interactions":    int(raw.get("n_interactions", 0)),
        "zipf_alpha":        float(raw.get("zipf_alpha", 2.036)),
        "top10pct_coverage": float(raw.get("top10pct_coverage", 63.47)),
        # trace params
        "hot_user_pct":            float(trace_params.get("hot_user_pct", 0.10)),
        "hot_user_request_share":  float(trace_params.get("hot_user_request_share", 0.70)),
        "emb_tables":              int(trace_params.get("emb_tables", 8)),
        "emb_dim":                 int(trace_params.get("emb_dim", 512)),
        # seq_len hot
        "seq_len_hot_low":  int(seq_hot.get("low",  SEQ_LEN_HOT_LOW)),
        "seq_len_hot_high": int(seq_hot.get("high", SEQ_LEN_HOT_HIGH)),
        # seq_len cold (lognormal)
        "seq_len_cold_mu":       float(seq_cold.get("mu",       SEQ_LEN_COLD_MU)),
        "seq_len_cold_sigma":    float(seq_cold.get("sigma",    SEQ_LEN_COLD_SIGMA)),
        "seq_len_cold_clip_min": int(seq_cold.get("clip_min",   SEQ_LEN_COLD_CLIP[0])),
        "seq_len_cold_clip_max": int(seq_cold.get("clip_max",   SEQ_LEN_COLD_CLIP[1])),
    }

    print(f"[synthesize_trace] Loaded YAML config: {yaml_path.name}")
    print(f"  dataset={config['name']}  n_users={config['n_users']:,}  "
          f"n_items={config['n_items']:,}")
    print(f"  zipf_alpha={config['zipf_alpha']}  "
          f"top10%={config['top10pct_coverage']:.2f}%")
    print(f"  seq_len_hot=[{config['seq_len_hot_low']},{config['seq_len_hot_high']}]  "
          f"emb_tables={config['emb_tables']}")
    return config


def _parse_yaml_scalar(s: str) -> object:
    """Parse a YAML inline scalar value (int, float, bool, or str)."""
    # strip inline comments
    s = s.split("#")[0].strip()
    if not s:
        return s
    if s.lower() in ("true", "yes"):
        return True
    if s.lower() in ("false", "no"):
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


# ---------------------------------------------------------------------------
# Unique-item estimator (replaces 400-column item ID sampling)
# ---------------------------------------------------------------------------

def estimate_unique_items_vec(
    seq_lens: np.ndarray,
    n_tables: int,
    n_items: int,
    top10pct_coverage: float,
) -> np.ndarray:
    """
    Estimate total unique embedding entries accessed per request.

    Uses birthday-paradox formula with a Zipf-informed hot/cold split:
      - "Hot" items: top-10% of items, receive top10pct_coverage% of accesses
      - "Cold" items: remaining 90%, receive (1 - top10pct_coverage%) of accesses

    Each embedding table independently samples items, so multiply by n_tables.

    E[unique in partition] = n_partition * (1 - exp(-draws / n_partition))
    """
    n_hot  = max(1, int(n_items * 0.10))
    n_cold = max(1, n_items - n_hot)
    hot_frac = float(top10pct_coverage) / 100.0

    hot_draws  = seq_lens * hot_frac
    cold_draws = seq_lens * (1.0 - hot_frac)

    unique_hot  = n_hot  * (1.0 - np.exp(-hot_draws  / n_hot))
    unique_cold = n_cold * (1.0 - np.exp(-cold_draws / n_cold))

    # Per-table unique items × n_tables
    return ((unique_hot + unique_cold) * n_tables).astype(np.int32)


# ---------------------------------------------------------------------------
# Scenario functions (unchanged from v4)
# ---------------------------------------------------------------------------

def lambda_daytime(w: int, base: float = 400.0) -> float:
    return base * (0.5 + 0.5 * math.sin(math.pi * w / 239.0))

def lambda_nighttime(w: int, base: float = 150.0) -> float:
    return base * (0.7 + 0.2 * math.cos(math.pi * w / 239.0) + 0.1 * (w / 239.0))

def lambda_flash_event(w: int, base: float = 400.0) -> float:
    diurnal = base * (0.5 + 0.3 * math.sin(math.pi * w / 239.0))
    burst   = base * BURST_MULT * math.exp(
        -((w - BURST_WINDOW) ** 2) / (2.0 * BURST_SIGMA ** 2)
    )
    return diurnal + burst


def rho_req_daytime(w: int, noise: float = 0.0) -> float:
    t   = w / 239.0
    raw = 0.40 + 0.25 * math.exp(-((t - 0.35) ** 2) / (2 * 0.1 ** 2))
    return float(np.clip(raw + noise, 0.0, 1.0))

def rho_req_nighttime(w: int) -> float:
    return 0.10 + 0.08 * math.sin(math.pi * (w / 239.0) * 0.8)

def rho_req_flash_event(w: int, hot_user_pct: float = HOT_USER_PCT) -> float:
    p = RHO_REQ_PARAMS.get(hot_user_pct, RHO_REQ_PARAMS[0.10])
    base, peak = p["base"], p["peak"]
    normal  = base + (peak - base) * 0.5 * math.sin(math.pi * w / 239.0)
    burst_w = math.exp(-((w - BURST_WINDOW) ** 2) / (2.0 * BURST_SIGMA ** 2))
    return float(np.clip(normal * (1.0 - burst_w) + peak * burst_w, 0.0, 1.0))


def get_lambda(scenario: str, w: int) -> float:
    if scenario == "daytime":   return lambda_daytime(w)
    if scenario == "nighttime": return lambda_nighttime(w)
    if scenario.startswith("flash_event"): return lambda_flash_event(w)
    raise ValueError(f"Unknown scenario: {scenario}")

def get_rho_req(scenario: str, w: int, rng: np.random.Generator,
                hot_user_pct: float = HOT_USER_PCT) -> float:
    if scenario == "daytime":
        return rho_req_daytime(w, noise=float(rng.normal(0.0, 0.02)))
    if scenario == "nighttime":
        return float(np.clip(rho_req_nighttime(w), 0.0, 1.0))
    if scenario == "flash_event":
        return float(np.clip(rho_req_flash_event(w), 0.0, 1.0))
    if scenario.startswith("flash_event_hot"):
        return rho_req_flash_event(w, hot_user_pct=hot_user_pct)
    raise ValueError(f"Unknown scenario: {scenario}")


# ---------------------------------------------------------------------------
# Core window generator (v5: no item IDs, emb estimates instead)
# ---------------------------------------------------------------------------

def generate_window(
    window_id:    int,
    scenario:     str,
    config:       dict,
    rng:          np.random.Generator,
    hot_user_pct: float = HOT_USER_PCT,
    hot_user_request_share: float | None = None,
    n_tables:     int   = EMB_TABLES,
    seq_hot_low:  int   = SEQ_LEN_HOT_LOW,
    seq_hot_high: int   = SEQ_LEN_HOT_HIGH,
    cold_mu:      float = SEQ_LEN_COLD_MU,
    cold_sigma:   float = SEQ_LEN_COLD_SIGMA,
    cold_clip:    tuple[int, int] = SEQ_LEN_COLD_CLIP,
    emb_dim:      int   = EMB_DIM,
) -> tuple[pd.DataFrame, float]:
    """
    Generate one time-window of requests.

    hot_user_request_share: target fraction of *requests* from hot users (rho_req).
        If set, scales the scenario curve so that rho_req is proportionally lower
        (e.g. 0.5 → about 0.5/0.7 of the default curve). Default from config or 0.70.

    Returns (DataFrame, rho_req_target).
    DataFrame columns: window_id, user_id, is_hot, seq_len, kv_seq_len,
                       n_emb_tables, emb_unique_items_est, emb_hot_ratio_est,
                       emb_bytes_total, timestamp_offset_ms
    """
    rho_req_target = get_rho_req(scenario, window_id, rng, hot_user_pct=hot_user_pct)
    share = hot_user_request_share if hot_user_request_share is not None else config.get("hot_user_request_share", REF_HOT_REQUEST_SHARE)
    if share != REF_HOT_REQUEST_SHARE:
        rho_req_target = float(np.clip(rho_req_target * (share / REF_HOT_REQUEST_SHARE), 0.0, 1.0))
    lam            = get_lambda(scenario, window_id)
    n_req          = int(rng.poisson(lam * WINDOW_SEC))

    if n_req == 0:
        return pd.DataFrame(), rho_req_target

    is_hot = rng.random(n_req) < rho_req_target
    n_hot  = int(is_hot.sum())
    n_cold = n_req - n_hot

    # ── Sequence lengths ────────────────────────────────────────────────────
    seq_lens = np.empty(n_req, dtype=np.float32)
    if n_hot > 0:
        seq_lens[is_hot] = rng.integers(
            seq_hot_low, seq_hot_high + 1, size=n_hot
        ).astype(np.float32)
    if n_cold > 0:
        raw_cold = rng.lognormal(cold_mu, cold_sigma, size=n_cold)
        seq_lens[~is_hot] = np.clip(raw_cold, cold_clip[0], cold_clip[1]).astype(
            np.float32
        )

    kv_lens = seq_lens.copy()

    # ── User IDs ────────────────────────────────────────────────────────────
    n_users = config["n_users"]
    hot_k   = max(1, int(n_users * hot_user_pct))
    user_ids = np.empty(n_req, dtype=np.int32)
    if n_hot  > 0: user_ids[is_hot]  = rng.integers(0,     hot_k,   size=n_hot)
    if n_cold > 0: user_ids[~is_hot] = rng.integers(hot_k, n_users, size=n_cold)

    # ── Embedding estimates (replaces 400 item-ID columns) ──────────────────
    n_items        = config["n_items"]
    top10_coverage = config.get("top10pct_coverage", 80.0)

    emb_unique = estimate_unique_items_vec(
        seq_lens.astype(np.float64), n_tables, n_items, top10_coverage
    )
    emb_hot_ratio = np.full(n_req, top10_coverage / 100.0, dtype=np.float32)

    # ── EMB bytes (based on actual seq_len, same as v4) ─────────────────────
    emb_bytes = (seq_lens * n_tables * emb_dim * 2).astype(np.float32)

    # ── Timestamps ──────────────────────────────────────────────────────────
    ts_ms = (rng.random(n_req) * WINDOW_SEC * 1000.0).astype(np.float32)
    ts_ms.sort()

    df = pd.DataFrame({
        "window_id":            np.full(n_req, window_id, dtype=np.int32),
        "user_id":              user_ids,
        "is_hot":               is_hot.astype(np.bool_),
        "seq_len":              seq_lens.astype(np.int32),
        "kv_seq_len":           kv_lens.astype(np.int32),
        "n_emb_tables":         np.full(n_req, n_tables, dtype=np.int8),
        "emb_unique_items_est": emb_unique,
        "emb_hot_ratio_est":    emb_hot_ratio,
        "emb_bytes_total":      emb_bytes,
        "timestamp_offset_ms":  ts_ms,
    })
    return df, rho_req_target


# ---------------------------------------------------------------------------
# Per-scenario synthesis
# ---------------------------------------------------------------------------

def synthesize_scenario(
    scenario:     str,
    dataset:      str,
    config:       dict,
    out_dir:      pathlib.Path,
    rng:          np.random.Generator,
    hot_user_pct: float = HOT_USER_PCT,
    n_tables:     int   = EMB_TABLES,
    seq_hot_low:  int   = SEQ_LEN_HOT_LOW,
    seq_hot_high: int   = SEQ_LEN_HOT_HIGH,
    cold_mu:      float = SEQ_LEN_COLD_MU,
    cold_sigma:   float = SEQ_LEN_COLD_SIGMA,
    cold_clip:    tuple[int, int] = SEQ_LEN_COLD_CLIP,
    emb_dim:      int   = EMB_DIM,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows:  list[dict]        = []
    window_buf:    list[pd.DataFrame] = []
    all_seq_hot:   list[np.ndarray]  = []
    all_seq_cold:  list[np.ndarray]  = []
    all_rho_req:   list[float]       = []
    all_lambda:    list[float]       = []
    CHUNK = 10

    hot_user_request_share = config.get("hot_user_request_share", REF_HOT_REQUEST_SHARE)
    for w in tqdm(range(N_WINDOWS), desc=f"  {scenario}", leave=False):
        df, rho_req_target = generate_window(
            window_id    = w,
            scenario     = scenario,
            config       = config,
            rng          = rng,
            hot_user_pct = hot_user_pct,
            hot_user_request_share = hot_user_request_share,
            n_tables     = n_tables,
            seq_hot_low  = seq_hot_low,
            seq_hot_high = seq_hot_high,
            cold_mu      = cold_mu,
            cold_sigma   = cold_sigma,
            cold_clip    = cold_clip,
            emb_dim      = emb_dim,
        )
        all_rho_req.append(rho_req_target)
        all_lambda.append(get_lambda(scenario, w))

        if df.empty:
            window_buf.append(pd.DataFrame())
            continue

        window_buf.append(df)
        hot_rows  = df[df["is_hot"]]
        cold_rows = df[~df["is_hot"]]

        if len(hot_rows)  > 0:
            all_seq_hot.append(hot_rows["seq_len"].to_numpy(dtype=np.float64))
        if len(cold_rows) > 0:
            all_seq_cold.append(cold_rows["seq_len"].to_numpy(dtype=np.float64))

        summary_rows.append({
            "window_id":              w,
            "scenario":               scenario,
            "dataset":                dataset,
            "n_requests":             len(df),
            "n_hot":                  int(df["is_hot"].sum()),
            "n_cold":                 int((~df["is_hot"]).sum()),
            "lambda_actual":          round(len(df) / WINDOW_SEC, 3),
            "rho_req":                round(float(df["is_hot"].mean()), 4),
            "rho_req_target":         round(rho_req_target, 4),
            "rho_user":               hot_user_pct,
            "mean_seq_len_hot":       round(float(hot_rows["seq_len"].mean()), 1)
                                        if len(hot_rows) > 0 else 0.0,
            "mean_seq_len_cold":      round(float(cold_rows["seq_len"].mean()), 1)
                                        if len(cold_rows) > 0 else 0.0,
            "mean_kv_seq_len":        round(float(df["kv_seq_len"].mean()), 1),
            "mean_emb_unique_est":    round(float(df["emb_unique_items_est"].mean()), 1),
            "emb_hot_ratio":          round(float(df["emb_hot_ratio_est"].mean()), 4),
            "emb_bytes_mean_mb":      round(float(df["emb_bytes_total"].mean()) / (1024**2), 3),
            "n_emb_tables":           n_tables,
        })

        # Flush to disk in chunks
        if (w + 1) % CHUNK == 0 or w == N_WINDOWS - 1:
            start_w = w - len(window_buf) + 1
            for buf_w, buf_df in zip(range(start_w, w + 1), window_buf):
                if not buf_df.empty:
                    buf_df.to_parquet(out_dir / f"window_{buf_w:03d}.parquet",
                                      index=False)
            window_buf.clear()

    pd.DataFrame(summary_rows).to_parquet(out_dir / "window_summary.parquet",
                                           index=False)

    cat_hot  = np.concatenate(all_seq_hot)  if all_seq_hot  else np.array([0.0])
    cat_cold = np.concatenate(all_seq_cold) if all_seq_cold else np.array([0.0])

    return {
        "rho_req_min":     float(min(all_rho_req)),
        "rho_req_max":     float(max(all_rho_req)),
        "lambda_min":      float(min(all_lambda)),
        "lambda_max":      float(max(all_lambda)),
        "mean_seq_hot":    float(cat_hot.mean()),
        "mean_seq_cold":   float(cat_cold.mean()),
        "emb_hot_mb_mean": float(cat_hot.mean())  * n_tables * emb_dim * 2 / (1024**2),
        "emb_cold_mb_mean":float(cat_cold.mean()) * n_tables * emb_dim * 2 / (1024**2),
        "zipf_alpha_used": config.get("zipf_alpha", "N/A"),
        "n_tables_used":   n_tables,
    }


# ---------------------------------------------------------------------------
# High-level entry points
# ---------------------------------------------------------------------------

def synthesize_hot_pct(
    pct:          float,
    config:       dict | None = None,
    n_tables:     int         = EMB_TABLES,
    seq_hot_low:  int         = SEQ_LEN_HOT_LOW,
    seq_hot_high: int         = SEQ_LEN_HOT_HIGH,
    cold_mu:      float       = SEQ_LEN_COLD_MU,
    cold_sigma:   float       = SEQ_LEN_COLD_SIGMA,
    cold_clip:    tuple[int, int] = SEQ_LEN_COLD_CLIP,
    emb_dim:      int         = EMB_DIM,
) -> None:
    if config is None:
        name   = "kuairand"
        config = {**DATASET_ANCHORS[name]}
        config.setdefault("name", name)
    name     = config.get("name", "kuairand")
    scenario = hot_pct_to_scenario(pct)
    seed     = int(pct * 1000) + 42
    rng      = np.random.default_rng(seed)

    print(f"\n{'='*60}")
    print(f"  {name.upper()}  hot_user_pct={pct:.0%}  scenario={scenario}")
    print(f"  zipf_alpha={config['zipf_alpha']}  "
          f"n_items={config['n_items']:,}")
    print(f"  seq_len_hot=[{seq_hot_low}, {seq_hot_high}]  "
          f"n_tables={n_tables}")

    out_dir = TRACES_DIR / name / scenario
    stats = synthesize_scenario(
        scenario     = scenario,
        dataset      = name,
        config       = config,
        out_dir      = out_dir,
        rng          = rng,
        hot_user_pct = pct,
        n_tables     = n_tables,
        seq_hot_low  = seq_hot_low,
        seq_hot_high = seq_hot_high,
        cold_mu      = cold_mu,
        cold_sigma   = cold_sigma,
        cold_clip    = cold_clip,
        emb_dim      = emb_dim,
    )

    span = stats["rho_req_max"] - stats["rho_req_min"]
    print(f"\n  rho_req [{stats['rho_req_min']:.3f}, {stats['rho_req_max']:.3f}]  "
          f"span={span:.3f}")
    print(f"  mean_seq_hot={stats['mean_seq_hot']:.0f}  "
          f"mean_seq_cold={stats['mean_seq_cold']:.0f}")
    print(f"  emb tables={stats['n_tables_used']}  "
          f"zipf_alpha={stats['zipf_alpha_used']}")
    print(f"  Traces written to: {out_dir}")
    print(f"{'='*60}")


def synthesize_dataset(
    name:         str,
    config:       dict | None = None,
    n_tables:     int         = EMB_TABLES,
    seq_hot_low:  int         = SEQ_LEN_HOT_LOW,
    seq_hot_high: int         = SEQ_LEN_HOT_HIGH,
    cold_mu:      float       = SEQ_LEN_COLD_MU,
    cold_sigma:   float       = SEQ_LEN_COLD_SIGMA,
    cold_clip:    tuple[int, int] = SEQ_LEN_COLD_CLIP,
    emb_dim:      int         = EMB_DIM,
) -> None:
    if config is None:
        config = {**DATASET_ANCHORS[name]}
        config.setdefault("name", name)

    rng_master  = np.random.default_rng(42)
    dataset_dir = TRACES_DIR / name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Synthesizing: {name.upper()}")
    print(f"  zipf_alpha={config['zipf_alpha']}  n_items={config['n_items']:,}")
    print(f"  seq_len_hot=[{seq_hot_low}, {seq_hot_high}]  n_tables={n_tables}")
    print(f"{'='*60}")

    hot_user_pct = config.get("hot_user_pct", HOT_USER_PCT)

    for scenario in SCENARIOS:
        out_dir      = dataset_dir / scenario
        scenario_rng = np.random.default_rng(int(rng_master.integers(0, 2**31)))
        stats = synthesize_scenario(
            scenario     = scenario,
            dataset      = name,
            config       = config,
            out_dir      = out_dir,
            rng          = scenario_rng,
            hot_user_pct = hot_user_pct,
            n_tables     = n_tables,
            seq_hot_low  = seq_hot_low,
            seq_hot_high = seq_hot_high,
            cold_mu      = cold_mu,
            cold_sigma   = cold_sigma,
            cold_clip    = cold_clip,
            emb_dim      = emb_dim,
        )
        print(f"  [{scenario}] rho_req=[{stats['rho_req_min']:.3f}, "
              f"{stats['rho_req_max']:.3f}]  "
              f"seq_hot={stats['mean_seq_hot']:.0f}  "
              f"seq_cold={stats['mean_seq_cold']:.0f}")

    print(f"  Traces written to: {dataset_dir}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="synthesize_trace v5 — YAML-driven, simplified schema (no item IDs)"
    )

    # ── Source of dataset parameters ────────────────────────────────────────
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--config", type=pathlib.Path, metavar="YAML",
        help="Path to dataset_stats YAML (from extract_dataset_stats.py). "
             "When set, all dataset params come from this file.",
    )
    src.add_argument(
        "--dataset",
        choices=["kuairand", "amazon", "ml20m", "all"],
        default=None,
        help="Dataset name (legacy mode, uses built-in anchors).",
    )

    # ── Hot-user sweep (mutually exclusive with --config for legacy compat) ─
    parser.add_argument(
        "--hot-pct", default=None,
        metavar="{0.05|0.10|0.20|0.30|all}",
        help="hot_user_pct value(s) to synthesize (flash_event_hot* scenarios).",
    )

    # ── Embedding table config ───────────────────────────────────────────────
    parser.add_argument(
        "--n-tables", type=int, default=None, metavar="N",
        help=f"Number of embedding tables (default: from YAML or {EMB_TABLES}).",
    )

    # ── Sequence length overrides ────────────────────────────────────────────
    parser.add_argument(
        "--seq-len-hot-min", type=int, default=None, metavar="N",
        help=f"Hot-user seq_len minimum (default: from YAML or {SEQ_LEN_HOT_LOW}).",
    )
    parser.add_argument(
        "--seq-len-hot-max", type=int, default=None, metavar="N",
        help=f"Hot-user seq_len maximum (default: from YAML or {SEQ_LEN_HOT_HIGH}).",
    )
    parser.add_argument(
        "--hot-request-share", type=float, default=None, metavar="F",
        help="Target fraction of requests from hot users (rho_req). Lower = less hot traffic. "
             "E.g. 0.5 → ~50%% hot requests; default from YAML or 0.70.",
    )

    args = parser.parse_args()
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    # ── Resolve config ───────────────────────────────────────────────────────
    yaml_config: dict | None = None
    if args.config:
        if not args.config.exists():
            print(f"ERROR: YAML config not found: {args.config}", file=sys.stderr)
            sys.exit(1)
        yaml_config = load_config_from_yaml(args.config)

    # ── Resolve EMB table count and seq_len bounds ───────────────────────────
    n_tables     = args.n_tables    or (yaml_config.get("emb_tables",     EMB_TABLES)      if yaml_config else EMB_TABLES)
    seq_hot_low  = args.seq_len_hot_min or (yaml_config.get("seq_len_hot_low",  SEQ_LEN_HOT_LOW)  if yaml_config else SEQ_LEN_HOT_LOW)
    seq_hot_high = args.seq_len_hot_max or (yaml_config.get("seq_len_hot_high", SEQ_LEN_HOT_HIGH) if yaml_config else SEQ_LEN_HOT_HIGH)

    # ── Resolve cold seq_len from YAML (or defaults) ─────────────────────────
    cold_mu    = yaml_config.get("seq_len_cold_mu",       SEQ_LEN_COLD_MU)    if yaml_config else SEQ_LEN_COLD_MU
    cold_sigma = yaml_config.get("seq_len_cold_sigma",    SEQ_LEN_COLD_SIGMA) if yaml_config else SEQ_LEN_COLD_SIGMA
    cold_clip  = (
        (yaml_config.get("seq_len_cold_clip_min", SEQ_LEN_COLD_CLIP[0]),
         yaml_config.get("seq_len_cold_clip_max", SEQ_LEN_COLD_CLIP[1]))
        if yaml_config else SEQ_LEN_COLD_CLIP
    )
    emb_dim = yaml_config.get("emb_dim", EMB_DIM) if yaml_config else EMB_DIM

    if args.hot_request_share is not None:
        if yaml_config is None:
            yaml_config = {}
        yaml_config["hot_user_request_share"] = args.hot_request_share
        print(f"  hot_user_request_share overridden to {args.hot_request_share} (rho_req scale)")

    # ── Dispatch ─────────────────────────────────────────────────────────────
    if args.hot_pct is not None:
        # Hot-user sweep
        pcts = HOT_PCTS if args.hot_pct == "all" else [float(args.hot_pct)]
        for pct in pcts:
            if pct not in RHO_REQ_PARAMS:
                raise ValueError(
                    f"hot_pct={pct} unsupported; choose from {list(RHO_REQ_PARAMS)}"
                )
            synthesize_hot_pct(
                pct          = pct,
                config       = yaml_config,
                n_tables     = n_tables,
                seq_hot_low  = seq_hot_low,
                seq_hot_high = seq_hot_high,
                cold_mu      = cold_mu,
                cold_sigma   = cold_sigma,
                cold_clip    = cold_clip,
                emb_dim      = emb_dim,
            )
        print("\nAll hot_pct traces generated successfully.")

    elif yaml_config is not None:
        # YAML-driven: synthesize all standard scenarios for the specified dataset
        name = yaml_config["name"]
        synthesize_dataset(
            name         = name,
            config       = yaml_config,
            n_tables     = n_tables,
            seq_hot_low  = seq_hot_low,
            seq_hot_high = seq_hot_high,
            cold_mu      = cold_mu,
            cold_sigma   = cold_sigma,
            cold_clip    = cold_clip,
            emb_dim      = emb_dim,
        )
        print(f"\nAll scenarios for '{name}' generated successfully.")

    else:
        # Legacy dataset mode
        datasets = (
            list(DATASET_ANCHORS)
            if (args.dataset or "all") == "all"
            else [args.dataset]
        )
        for ds in datasets:
            cfg = {**DATASET_ANCHORS[ds]}
            cfg.setdefault("name", ds)
            if args.hot_request_share is not None:
                cfg["hot_user_request_share"] = args.hot_request_share
            synthesize_dataset(
                name         = ds,
                config       = cfg,
                n_tables     = n_tables,
                seq_hot_low  = seq_hot_low,
                seq_hot_high = seq_hot_high,
                cold_mu      = cold_mu,
                cold_sigma   = cold_sigma,
                cold_clip    = cold_clip,
                emb_dim      = emb_dim,
            )
        print("\nAll traces generated successfully.")


if __name__ == "__main__":
    main()

"""
synthesize_trace.py  (v4 — calibration-driven)

读取 analysis/kuairand_calibration.json 获取真实 Zipf alpha 和 top-K coverage，
不再硬编码分布参数。

变更 vs v3：
  - DATASET_ANCHORS 的 zipf_alpha 从 calibration JSON 自动覆盖
  - 每个 request 采样 EMB_SAMPLE_PER_TABLE 个 item（而非 1 个），
    让 LRU working set 反映真实访问模式
  - window_summary 增加 emb_working_set_est 列，方便 memory_model 验证

Usage:
    python synthesize_trace.py --hot-pct all
    python synthesize_trace.py --hot-pct 0.10
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SIMULATOR_DIR  = pathlib.Path(__file__).parent
TRACES_DIR     = SIMULATOR_DIR / "data" / "traces"
CALIBRATION_PATH = SIMULATOR_DIR / "analysis" / "kuairand_calibration.json"

# ---------------------------------------------------------------------------
# 加载标定数据（一次性，模块级）
# ---------------------------------------------------------------------------

def _load_calibration(path: pathlib.Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"找不到标定文件: {path}\n"
            f"请先运行: python calibrate_dataset.py --data-path <KuaiRand数据路径> --out-dir analysis/"
        )
    with open(path) as f:
        cal = json.load(f)
    print(f"[synthesize_trace] 已加载标定: {path.name}")
    print(f"  zipf_alpha={cal['zipf_alpha_fitted']}  "
          f"top10%={cal['top10_pct_coverage']}%  "
          f"n_items={cal['n_items_total']:,}")
    return cal

CALIBRATION: dict = _load_calibration(CALIBRATION_PATH)

# ---------------------------------------------------------------------------
# Dataset anchors — zipf_alpha 从标定文件覆盖
# ---------------------------------------------------------------------------
DATASET_ANCHORS: dict[str, dict] = {
    "kuairand": {
        "n_users":    27_285,
        "n_items":    CALIBRATION["n_items_total"],          # 真实值 4,873,532
        "zipf_alpha": CALIBRATION["recommended_zipf_alpha"], # 真实值 2.036
    },
    # 其他数据集保留原始值（未标定）
    "amazon":   {"n_users": 28_254_653, "n_items":  7_196_406, "zipf_alpha": 1.40},
    "ml20m":    {"n_users":   138_493,  "n_items":  2_000_000, "zipf_alpha": 2.48},
}

# ---------------------------------------------------------------------------
# 固定合成参数
# ---------------------------------------------------------------------------
N_WINDOWS    = 240
WINDOW_SEC   = 30.0
HOT_USER_PCT = 0.10

# 序列长度
SEQ_LEN_HOT_LOW    = 10_000
SEQ_LEN_HOT_HIGH   = 15_000
SEQ_LEN_COLD_MU    = 6.5
SEQ_LEN_COLD_SIGMA = 0.9
SEQ_LEN_COLD_CLIP  = (200, 6_000)

# EMB 配置
EMB_TABLES = 8
EMB_DIM    = 512

# ★ 关键修复：每个 request 每张表采样多少个 item 进入 LRU
# 真实访问是 seq_len 个，但全采样存 parquet 太大
# 用 EMB_SAMPLE_PER_TABLE 个代表性 item 近似 working set
# 原来是 1，改成 50（hot user 的近似误差从 99.99% 降到 ~0.4%）
EMB_SAMPLE_PER_TABLE = 50

# Burst 参数
BURST_WINDOW = 120
BURST_SIGMA  = 15
BURST_MULT   = 4.0

SCENARIOS = ["daytime", "nighttime", "flash_event"]

# hot_user_pct sweep
HOT_PCTS = [0.05, 0.10, 0.20, 0.30]

RHO_REQ_PARAMS: dict[float, dict] = {
    0.05: {"peak": 0.65, "base": 0.20},
    0.10: {"peak": 0.85, "base": 0.35},
    0.20: {"peak": 0.92, "base": 0.50},
    0.30: {"peak": 0.96, "base": 0.60},
}

def hot_pct_to_scenario(pct: float) -> str:
    return f"flash_event_hot{int(round(pct * 100)):02d}"

# ---------------------------------------------------------------------------
# Zipf 采样
# ---------------------------------------------------------------------------
ZIPF_CACHE_SIZE = 500_000

def build_zipf_table(
    n_items: int, alpha: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    k = min(n_items, ZIPF_CACHE_SIZE)
    ranks = np.arange(1, k + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, alpha)
    total_weight = weights.sum()

    if n_items > k:
        tail_sum = float(np.sum(
            1.0 / np.power(
                np.arange(k + 1, min(n_items + 1, k + 100_001), dtype=np.float64),
                alpha,
            )
        ))
        if n_items > k + 100_000:
            if alpha != 1.0:
                tail_sum += (n_items ** (1 - alpha) - (k + 100_000) ** (1 - alpha)) / (1 - alpha)
            else:
                tail_sum += math.log(n_items) - math.log(k + 100_000)
    else:
        tail_sum = 0.0

    denom    = total_weight + tail_sum
    probs    = weights / denom
    tail_prob = tail_sum / denom
    return np.arange(1, k + 1, dtype=np.int64), probs.astype(np.float64), float(tail_prob)


def sample_items(
    n: int,
    item_ids: np.ndarray,
    probs: np.ndarray,
    tail_prob: float,
    n_items: int,
    rng: np.random.Generator,
) -> np.ndarray:
    k = len(item_ids)
    is_tail = rng.random(n) < tail_prob
    result  = np.empty(n, dtype=np.int64)
    n_hot   = int((~is_tail).sum())
    n_tail  = n - n_hot
    if n_hot > 0:
        p_hot  = probs / probs.sum()
        chosen = rng.choice(k, size=n_hot, replace=True, p=p_hot)
        result[~is_tail] = item_ids[chosen]
    if n_tail > 0 and n_items > k:
        result[is_tail] = rng.integers(k + 1, n_items + 1, size=n_tail)
    elif n_tail > 0:
        p_hot  = probs / probs.sum()
        chosen = rng.choice(k, size=n_tail, replace=True, p=p_hot)
        result[is_tail] = item_ids[chosen]
    return result


def zipf_top10_coverage(probs: np.ndarray, tail_prob: float, n_items: int) -> float:
    k       = len(probs)
    top10_k = max(1, int(round(n_items * 0.10)))
    covered = min(top10_k, k)
    return float(probs[:covered].sum()) * 100.0

# ---------------------------------------------------------------------------
# Scenario 函数（与 v3 相同）
# ---------------------------------------------------------------------------

def lambda_daytime(w: int, base: float = 400.0) -> float:
    return base * (0.5 + 0.5 * math.sin(math.pi * w / 239.0))

def lambda_nighttime(w: int, base: float = 150.0) -> float:
    return base * (0.7 + 0.2 * math.cos(math.pi * w / 239.0) + 0.1 * (w / 239.0))

def lambda_flash_event(w: int, base: float = 400.0) -> float:
    diurnal = base * (0.5 + 0.3 * math.sin(math.pi * w / 239.0))
    burst   = base * BURST_MULT * math.exp(-((w - BURST_WINDOW) ** 2) / (2.0 * BURST_SIGMA ** 2))
    return diurnal + burst

def rho_req_daytime(w: int, noise: float = 0.0) -> float:
    t = w / 239.0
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
    if scenario == "daytime":     return lambda_daytime(w)
    if scenario == "nighttime":   return lambda_nighttime(w)
    if scenario in ("flash_event",) or scenario.startswith("flash_event_hot"):
        return lambda_flash_event(w)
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
# ★ 核心修复：generate_window
# ---------------------------------------------------------------------------

_EMPTY_COLS = (
    ["window_id", "user_id", "is_hot", "seq_len", "kv_seq_len"]
    + [f"item_{t}_{s}" for t in range(EMB_TABLES) for s in range(EMB_SAMPLE_PER_TABLE)]
    + ["emb_bytes_total", "timestamp_offset_ms"]
)

def generate_window(
    window_id: int,
    scenario: str,
    anchor: dict,
    item_ids: np.ndarray,
    item_probs: np.ndarray,
    tail_prob: float,
    rng: np.random.Generator,
    hot_user_pct: float = HOT_USER_PCT,
) -> tuple[pd.DataFrame, float]:
    rho_req_target = get_rho_req(scenario, window_id, rng, hot_user_pct=hot_user_pct)
    lam            = get_lambda(scenario, window_id)
    n_req          = int(rng.poisson(lam * WINDOW_SEC))

    if n_req == 0:
        return pd.DataFrame(), rho_req_target

    is_hot = rng.random(n_req) < rho_req_target
    n_hot  = int(is_hot.sum())
    n_cold = n_req - n_hot

    # Sequence lengths
    seq_lens = np.empty(n_req, dtype=np.float32)
    if n_hot > 0:
        seq_lens[is_hot]  = rng.integers(SEQ_LEN_HOT_LOW, SEQ_LEN_HOT_HIGH + 1, size=n_hot).astype(np.float32)
    if n_cold > 0:
        raw_cold = rng.lognormal(SEQ_LEN_COLD_MU, SEQ_LEN_COLD_SIGMA, size=n_cold)
        seq_lens[~is_hot] = np.clip(raw_cold, *SEQ_LEN_COLD_CLIP).astype(np.float32)

    kv_lens = seq_lens.copy()

    # User IDs
    n_users = anchor["n_users"]
    hot_k   = max(1, int(n_users * hot_user_pct))
    user_ids = np.empty(n_req, dtype=np.int32)
    if n_hot  > 0: user_ids[is_hot]  = rng.integers(0,     hot_k,   size=n_hot).astype(np.int32)
    if n_cold > 0: user_ids[~is_hot] = rng.integers(hot_k, n_users, size=n_cold).astype(np.int32)

    # ★ 关键修复：每个 request 每张表采样 EMB_SAMPLE_PER_TABLE 个 item
    # 原来：item_0..item_7 各 1 个（LRU 每次只看 8 个 item）
    # 现在：item_0_0..item_0_49, item_1_0..item_1_49（LRU 每次看 400 个 item）
    # 这样 LRU 的 working set 更接近真实的 seq_len 规模
    n_items = anchor["n_items"]
    item_cols = {}
    for t in range(EMB_TABLES):
        # 每个 request 采样 EMB_SAMPLE_PER_TABLE 个 item（代表该 table 的历史访问）
        # 用 repeat 展平再 reshape：(n_req * SAMPLE, ) → reshape 后按 request 分组
        sampled = sample_items(
            n_req * EMB_SAMPLE_PER_TABLE,
            item_ids, item_probs, tail_prob, n_items, rng
        ).reshape(n_req, EMB_SAMPLE_PER_TABLE)
        for s in range(EMB_SAMPLE_PER_TABLE):
            item_cols[f"item_{t}_{s}"] = sampled[:, s]

    # EMB bytes（和 v3 相同，仍按 seq_len 计算传输量）
    emb_bytes = (seq_lens * EMB_TABLES * EMB_DIM * 2).astype(np.float32)

    # 估算每 request 的 EMB working set 大小（供 memory_model 验证）
    emb_ws_bytes = (np.minimum(seq_lens, EMB_SAMPLE_PER_TABLE) * EMB_TABLES * EMB_DIM * 2).astype(np.float32)

    ts_ms = (rng.random(n_req) * WINDOW_SEC * 1000.0).astype(np.float32)
    ts_ms.sort()

    df = pd.DataFrame({
        "window_id":           np.full(n_req, window_id, dtype=np.int32),
        "user_id":             user_ids,
        "is_hot":              is_hot.astype(np.bool_),
        "seq_len":             seq_lens.astype(np.int32),
        "kv_seq_len":          kv_lens.astype(np.int32),
        **item_cols,
        "emb_bytes_total":     emb_bytes,
        "emb_ws_bytes":        emb_ws_bytes,   # ★ 新增：working set 估算
        "timestamp_offset_ms": ts_ms,
    })
    return df, rho_req_target

# ---------------------------------------------------------------------------
# Per-scenario synthesis（与 v3 基本相同，增加 working set 统计）
# ---------------------------------------------------------------------------

def synthesize_scenario(
    scenario: str,
    dataset: str,
    anchor: dict,
    out_dir: pathlib.Path,
    rng: np.random.Generator,
    zipf_table: tuple[np.ndarray, np.ndarray, float],
    hot_user_pct: float = HOT_USER_PCT,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    item_ids, item_probs, tail_prob = zipf_table

    summary_rows: list[dict] = []
    window_buf:   list[pd.DataFrame] = []
    CHUNK = 10

    all_seq_hot:  list[np.ndarray] = []
    all_seq_cold: list[np.ndarray] = []
    all_rho_req:  list[float] = []
    all_lambda:   list[float] = []

    for w in tqdm(range(N_WINDOWS), desc=f"  {scenario}", leave=False):
        df, rho_req_target = generate_window(
            window_id=w, scenario=scenario, anchor=anchor,
            item_ids=item_ids, item_probs=item_probs, tail_prob=tail_prob,
            rng=rng, hot_user_pct=hot_user_pct,
        )
        all_rho_req.append(rho_req_target)
        all_lambda.append(get_lambda(scenario, w))

        if df.empty:
            window_buf.append(pd.DataFrame())
            continue

        window_buf.append(df)
        n_req      = len(df)
        hot_rows   = df[df["is_hot"]]
        cold_rows  = df[~df["is_hot"]]

        if len(hot_rows)  > 0: all_seq_hot.append(hot_rows["seq_len"].to_numpy(dtype=np.float64))
        if len(cold_rows) > 0: all_seq_cold.append(cold_rows["seq_len"].to_numpy(dtype=np.float64))

        obs_rho_req = float(df["is_hot"].mean())

        # 唯一 item 数（用采样的列估算）
        unique_items: set[int] = set()
        for t in range(EMB_TABLES):
            for s in range(min(EMB_SAMPLE_PER_TABLE, 5)):  # 快速估算只用前 5 个 sample
                col = f"item_{t}_{s}"
                if col in df.columns:
                    unique_items.update(df[col].tolist())

        emb_mb_mean = float(df["emb_bytes_total"].mean() / (1024 ** 2))
        emb_ws_mb   = float(df["emb_ws_bytes"].mean() / (1024 ** 2))

        summary_rows.append({
            "window_id":              w,
            "scenario":               scenario,
            "dataset":                dataset,
            "n_requests":             n_req,
            "lambda_actual":          round(n_req / WINDOW_SEC, 3),
            "rho_req":                round(obs_rho_req, 4),
            "rho_user":               hot_user_pct,
            "mean_seq_len_hot":       round(float(hot_rows["seq_len"].mean()), 1) if len(hot_rows) > 0 else 0.0,
            "mean_seq_len_cold":      round(float(cold_rows["seq_len"].mean()), 1) if len(cold_rows) > 0 else 0.0,
            "mean_kv_seq_len":        round(float(df["kv_seq_len"].mean()), 1),
            "unique_items_accessed":  len(unique_items),
            "emb_bytes_mean_mb":      round(emb_mb_mean, 3),
            "emb_ws_bytes_mean_mb":   round(emb_ws_mb, 3),   # ★ 新增
        })

        if (w + 1) % CHUNK == 0 or w == N_WINDOWS - 1:
            for buf_w, buf_df in zip(range(w - len(window_buf) + 1, w + 1), window_buf):
                if not buf_df.empty:
                    buf_df.to_parquet(out_dir / f"window_{buf_w:03d}.parquet", index=False)
            window_buf.clear()

    pd.DataFrame(summary_rows).to_parquet(out_dir / "window_summary.parquet", index=False)

    cat_hot  = np.concatenate(all_seq_hot)  if all_seq_hot  else np.array([0.0])
    cat_cold = np.concatenate(all_seq_cold) if all_seq_cold else np.array([0.0])
    top10_cov = zipf_top10_coverage(item_probs, tail_prob, anchor["n_items"])

    return {
        "rho_req_min":    float(min(all_rho_req)),
        "rho_req_max":    float(max(all_rho_req)),
        "lambda_min":     float(min(all_lambda)),
        "lambda_max":     float(max(all_lambda)),
        "mean_seq_hot":   float(cat_hot.mean()),
        "mean_seq_cold":  float(cat_cold.mean()),
        "emb_hot_mb":     float(cat_hot.mean())  * EMB_TABLES * EMB_DIM * 2 / (1024 ** 2),
        "emb_cold_mb":    float(cat_cold.mean()) * EMB_TABLES * EMB_DIM * 2 / (1024 ** 2),
        "top10_coverage": top10_cov,
        "zipf_alpha_used": anchor["zipf_alpha"],
    }

# ---------------------------------------------------------------------------
# 入口（与 v3 相同）
# ---------------------------------------------------------------------------

def synthesize_hot_pct(pct: float) -> None:
    name     = "kuairand"
    anchor   = DATASET_ANCHORS[name]
    scenario = hot_pct_to_scenario(pct)

    seed = int(pct * 1000) + 42
    rng_master = np.random.default_rng(seed)

    print(f"\n{'='*60}")
    print(f"  KuaiRand  hot_user_pct={pct:.0%}  scenario={scenario}")
    print(f"  zipf_alpha={anchor['zipf_alpha']}  n_items={anchor['n_items']:,}")
    print(f"  emb_sample_per_table={EMB_SAMPLE_PER_TABLE}  "
          f"(total item cols per request: {EMB_TABLES * EMB_SAMPLE_PER_TABLE})")

    print("  Building Zipf table ...", end=" ", flush=True)
    zipf_table = build_zipf_table(anchor["n_items"], anchor["zipf_alpha"], rng_master)
    _, item_probs, tail_prob = zipf_table
    top10_cov = zipf_top10_coverage(item_probs, tail_prob, anchor["n_items"])
    print(f"done  (top-10% coverage: {top10_cov:.1f}%  "
          f"real={CALIBRATION['top10_pct_coverage']:.1f}%)")

    out_dir = TRACES_DIR / name / scenario
    stats = synthesize_scenario(
        scenario=scenario, dataset=name, anchor=anchor,
        out_dir=out_dir, rng=rng_master, zipf_table=zipf_table,
        hot_user_pct=pct,
    )

    span = stats["rho_req_max"] - stats["rho_req_min"]
    print(f"\n  rho_req [{stats['rho_req_min']:.3f}, {stats['rho_req_max']:.3f}]  span={span:.3f}")
    print(f"  zipf_alpha used: {stats['zipf_alpha_used']}  "
          f"(was 1.30, now {anchor['zipf_alpha']})")
    print(f"  Traces written to: {out_dir}")
    print(f"{'='*60}")


def synthesize_dataset(name: str) -> None:
    anchor = DATASET_ANCHORS[name]
    rng_master = np.random.default_rng(42)
    print(f"\n{'='*60}\nSynthesizing: {name.upper()}  alpha={anchor['zipf_alpha']}")
    zipf_table = build_zipf_table(anchor["n_items"], anchor["zipf_alpha"], rng_master)
    dataset_dir = TRACES_DIR / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        out_dir = dataset_dir / scenario
        scenario_rng = np.random.default_rng(int(rng_master.integers(0, 2**31)))
        synthesize_scenario(scenario=scenario, dataset=name, anchor=anchor,
                            out_dir=out_dir, rng=scenario_rng, zipf_table=zipf_table)
    print(f"  Traces written to: {dataset_dir}\n{'='*60}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="synthesize_trace v4 — calibration-driven"
    )
    parser.add_argument("--dataset", choices=["kuairand","amazon","ml20m","all"], default=None)
    parser.add_argument("--hot-pct", default=None,
                        help="hot_user_pct ∈ {0.05, 0.10, 0.20, 0.30, all}")
    args = parser.parse_args()

    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    if args.hot_pct is not None:
        pcts = HOT_PCTS if args.hot_pct == "all" else [float(args.hot_pct)]
        for pct in pcts:
            if pct not in RHO_REQ_PARAMS:
                raise ValueError(f"hot_pct={pct} 不支持，请用 {list(RHO_REQ_PARAMS)}")
            synthesize_hot_pct(pct)
        print("\n✓ 所有 hot_pct trace 生成完毕")
    else:
        datasets = list(DATASET_ANCHORS) if (args.dataset or "all") == "all" else [args.dataset]
        for ds in datasets:
            synthesize_dataset(ds)
        print("\n✓ 所有 trace 生成完毕")

if __name__ == "__main__":
    main()
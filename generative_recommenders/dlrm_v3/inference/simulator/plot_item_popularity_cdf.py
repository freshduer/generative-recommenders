#!/usr/bin/env python3
"""
calibrate_dataset.py — KuaiRand-27K item 访问分布标定

功能：
  1. 从真实 CSV 或合成 trace 统计 item 访问频次
  2. 拟合 power-law (Zipf) alpha
  3. 计算 top-K% coverage，p50/p90/p99 频次
  4. 保存标定 JSON（供 synthesize_trace.py 使用）
  5. 保存对比图（真实 CDF vs 拟合 Zipf）

用法：
  # 真实数据（推荐）
  python calibrate_dataset.py --data-path ~/data/KuaiRand-27K/data \
                               --max-rows 5000000 \
                               --out-dir analysis/

  # 合成 trace（对比用）
  python calibrate_dataset.py --trace-dir data/traces/kuairand/flash_event_hot10 \
                               --out-dir analysis/

输出（在 --out-dir 下）：
  kuairand_calibration.json   ← 主要输出，供 synthesize_trace.py 读取
  kuairand_cdf.png            ← 真实 CDF vs 拟合 Zipf 对比图
  kuairand_cdf.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------

def _detect_item_col(path: Path) -> str | None:
    """自动检测 CSV 中的 item ID 列名。"""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        try:
            header = next(csv.reader(f))
        except StopIteration:
            return None
    candidates = ["video_id", "item_id", "photo_id", "itemid", "item"]
    cols_lower = {c.strip().lower(): c for c in header}
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    # 宽松匹配
    for orig in header:
        lo = orig.strip().lower()
        if "item" in lo or "video" in lo or "photo" in lo:
            return orig
    return None


def load_item_counts_csv(
    data_path: Path,
    max_rows: int | None = None,
) -> dict[str, int]:
    """从 CSV 文件或目录流式统计 item 访问次数。"""
    try:
        import pandas as pd
        _has_pd = True
    except ImportError:
        _has_pd = False

    files = [data_path] if data_path.is_file() else sorted(data_path.glob("**/*.csv"))
    if not files:
        raise FileNotFoundError(f"未找到 CSV 文件: {data_path}")

    item_c: dict[str, int] = defaultdict(int)
    total_read = 0

    for fpath in files:
        if max_rows and total_read >= max_rows:
            print(f"  已达 --max-rows {max_rows:,}，停止", file=sys.stderr)
            break

        i_col = _detect_item_col(fpath)
        if not i_col:
            print(f"  跳过（无 item 列）: {fpath.name}", file=sys.stderr)
            continue

        remaining = (max_rows - total_read) if max_rows else None
        print(f"  读取: {fpath.name}  (item 列='{i_col}')", file=sys.stderr)

        if _has_pd:
            import pandas as pd
            chunk_size = 500_000
            try:
                for chunk in pd.read_csv(
                    fpath, usecols=[i_col], chunksize=chunk_size,
                    on_bad_lines="skip", dtype=str,
                ):
                    if remaining and total_read >= max_rows:
                        break
                    if remaining:
                        take = min(len(chunk), max_rows - total_read)
                        chunk = chunk.iloc[:take]
                    for v in chunk[i_col]:
                        if v and v != "nan":
                            item_c[v] += 1
                    total_read += len(chunk)
                    print(f"    累计 {total_read:,} 行，{len(item_c):,} 个 item", file=sys.stderr)
                continue
            except Exception as e:
                print(f"  pandas 失败({e})，换 csv 模块", file=sys.stderr)

        # csv fallback
        with open(fpath, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.DictReader(fp)
            if i_col not in (reader.fieldnames or []):
                continue
            for row in reader:
                if remaining and total_read >= max_rows:
                    break
                v = row.get(i_col, "").strip()
                if v:
                    item_c[v] += 1
                total_read += 1

        print(f"    累计 {total_read:,} 行，{len(item_c):,} 个 item", file=sys.stderr)

    return dict(item_c)


def load_item_counts_trace(trace_dir: Path) -> dict[str, int]:
    """从合成 trace parquet 目录统计 item 访问次数（item_0..item_7）。"""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("需要 pyarrow: pip install pyarrow")

    files = sorted(trace_dir.glob("window_*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到 parquet: {trace_dir}")

    item_cols = [f"item_{i}" for i in range(8)]
    item_c: dict[str, int] = defaultdict(int)

    for idx, f in enumerate(files):
        schema_names = pq.read_schema(f).names
        cols = [c for c in item_cols if c in schema_names]
        if not cols:
            continue
        table = pq.read_table(f, columns=cols)
        for col in cols:
            arr = table.column(col)
            for chunk in (arr.chunks if hasattr(arr, "chunks") else [arr]):
                for val in chunk:
                    if val is not None and val.as_py() is not None:
                        item_c[str(val.as_py())] += 1
        if (idx + 1) % 60 == 0 or idx == len(files) - 1:
            print(f"  已读 {idx+1}/{len(files)} windows，{len(item_c):,} items", file=sys.stderr)

    return dict(item_c)


# ---------------------------------------------------------------------------
# 2. CDF 计算
# ---------------------------------------------------------------------------

def compute_cdf(item_counts: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    返回 (x, y)：
      x = 累积 item 占比（0→1，按访问次数降序）
      y = 累积访问量占比（0→1）
    """
    counts = np.array(sorted(item_counts.values(), reverse=True), dtype=np.float64)
    x = np.arange(1, len(counts) + 1) / len(counts)
    y = np.cumsum(counts) / counts.sum()
    return x, y


def topk_coverage(item_counts: dict, k_pct: float) -> float:
    """top k% item 占总访问量的比例（0~100）。"""
    counts = np.array(sorted(item_counts.values(), reverse=True), dtype=np.float64)
    k = max(1, int(len(counts) * k_pct / 100.0))
    return float(counts[:k].sum() / counts.sum() * 100.0)


# ---------------------------------------------------------------------------
# 3. Zipf alpha 拟合（MLE）
# ---------------------------------------------------------------------------

def fit_zipf_alpha(item_counts: dict, x_min: int = 5) -> float:
    """
    用 MLE 拟合 power-law 指数 alpha。
    只用访问次数 >= x_min 的 item（过滤长尾噪声）。
    MLE 公式：alpha = 1 + n / sum(ln(x_i / (x_min - 0.5)))
    参考：Clauset et al. 2009
    """
    counts = np.array([v for v in item_counts.values() if v >= x_min], dtype=np.float64)
    if len(counts) < 10:
        print("  警告：可用数据点太少，alpha 估计可能不准", file=sys.stderr)
        return 1.0
    n = len(counts)
    alpha = 1.0 + n / np.sum(np.log(counts / (x_min - 0.5)))
    return float(alpha)


def zipf_cdf_theoretical(n_items: int, alpha: float, n_points: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """生成理论 Zipf CDF 曲线用于对比。"""
    ranks = np.arange(1, n_items + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, alpha)
    weights /= weights.sum()
    x = np.linspace(1 / n_items, 1.0, n_points)
    k_vals = (x * n_items).astype(int).clip(1, n_items)
    y = np.array([weights[:k].sum() for k in k_vals])
    return x, y


# ---------------------------------------------------------------------------
# 4. 汇总统计
# ---------------------------------------------------------------------------

def summarize(item_counts: dict, alpha: float) -> dict:
    counts = np.array(list(item_counts.values()), dtype=np.float64)
    total = counts.sum()
    n = len(counts)

    return {
        # 基础统计
        "n_items_total":        int(n),
        "n_interactions_total": int(total),
        "mean_accesses_per_item": float(total / n),

        # 拟合参数
        "zipf_alpha_fitted": round(alpha, 4),

        # top-K% coverage（供 memory_model 用）
        "top1_pct_coverage":  round(topk_coverage(item_counts, 1),  2),
        "top5_pct_coverage":  round(topk_coverage(item_counts, 5),  2),
        "top10_pct_coverage": round(topk_coverage(item_counts, 10), 2),
        "top20_pct_coverage": round(topk_coverage(item_counts, 20), 2),

        # 频次分位数
        "item_freq_p50": int(np.percentile(counts, 50)),
        "item_freq_p90": int(np.percentile(counts, 90)),
        "item_freq_p99": int(np.percentile(counts, 99)),
        "item_freq_max": int(counts.max()),

        # 给 synthesize_trace.py 直接用的字段
        "recommended_zipf_alpha": round(alpha, 3),

        # 验证：理论 Zipf 的 top10 覆盖 vs 真实
        "zipf_theoretical_top10_coverage": round(
            float(np.sum(1.0 / np.power(np.arange(1, max(2, int(n * 0.1)) + 1), alpha))
                  / np.sum(1.0 / np.power(np.arange(1, n + 1), alpha)) * 100.0), 2
        ),
    }


# ---------------------------------------------------------------------------
# 5. 画图
# ---------------------------------------------------------------------------

def plot_cdf(
    x_real: np.ndarray,
    y_real: np.ndarray,
    x_zipf: np.ndarray,
    y_zipf: np.ndarray,
    stats: dict,
    out_path: Path,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图", file=sys.stderr)
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # --- 左图：完整 CDF ---
    ax = axes[0]
    ax.plot(x_real * 100, y_real * 100, color="#2563eb", linewidth=1.5,
            label="Real KuaiRand-27K")
    ax.plot(x_zipf * 100, y_zipf * 100, color="#dc2626", linewidth=1.5,
            linestyle="--", label=f"Fitted Zipf α={stats['zipf_alpha_fitted']:.3f}")

    # top-10% 标注
    t10 = stats["top10_pct_coverage"]
    ax.axvline(x=10, color="gray", linestyle=":", alpha=0.7)
    ax.axhline(y=t10, color="gray", linestyle=":", alpha=0.7)
    ax.scatter([10], [t10], color="#f59e0b", s=60, zorder=5,
               label=f"Top 10% → {t10:.1f}% accesses")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Item 占比 % (按访问频次降序)")
    ax.set_ylabel("累积访问量占比 %")
    ax.set_title("Item 访问热度 CDF")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- 右图：log-log（看 power-law 拟合）---
    ax2 = axes[1]
    counts = np.array(sorted(
        [v for v in [stats.get("item_freq_p50", 1)] * 100],  # placeholder
        reverse=True
    ), dtype=float)

    # 重新计算真实 log-log
    # x = rank, y = count（直接从 CDF 反推）
    # 用近似：y_real 是 cumulative，取 diff 得到每 item 的频次
    n = stats["n_items_total"]
    total = stats["n_interactions_total"]
    # 近似 rank-frequency
    dx = np.diff(np.concatenate([[0], y_real])) * total
    dx = np.maximum(dx, 1e-3)
    ranks = np.arange(1, len(dx) + 1)
    # subsample for plot
    step = max(1, len(ranks) // 2000)
    r_sub = ranks[::step]
    f_sub = dx[::step]
    mask = f_sub > 0

    ax2.loglog(r_sub[mask], f_sub[mask], color="#2563eb", linewidth=1,
               alpha=0.7, label="Real (approx)")
    # Zipf reference line
    alpha = stats["zipf_alpha_fitted"]
    r_ref = np.logspace(0, np.log10(n), 200)
    f_ref = (r_ref ** (-alpha))
    f_ref = f_ref / f_ref[0] * f_sub[mask][0] if mask.any() else f_ref
    ax2.loglog(r_ref, f_ref, color="#dc2626", linewidth=1.5, linestyle="--",
               label=f"Zipf α={alpha:.3f}")

    ax2.set_xlabel("Item rank (log)")
    ax2.set_ylabel("访问频次 (log)")
    ax2.set_title("Rank-Frequency (log-log)")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, which="both")

    # 右图右上角放统计信息
    info = (
        f"n_items: {n:,}\n"
        f"n_interactions: {total:,}\n"
        f"Top 1%:  {stats['top1_pct_coverage']:.1f}%\n"
        f"Top 5%:  {stats['top5_pct_coverage']:.1f}%\n"
        f"Top 10%: {stats['top10_pct_coverage']:.1f}%\n"
        f"Top 20%: {stats['top20_pct_coverage']:.1f}%\n"
        f"Freq p50/p90/p99: {stats['item_freq_p50']}/{stats['item_freq_p90']}/{stats['item_freq_p99']}"
    )
    ax2.text(0.97, 0.05, info, transform=ax2.transAxes, fontsize=8,
             verticalalignment="bottom", horizontalalignment="right",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.suptitle("KuaiRand-27K Embedding 访问分布标定", fontsize=13, fontweight="bold")
    fig.tight_layout()

    png_path = out_path.with_suffix(".png")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"图已保存: {png_path}")
    print(f"图已保存: {pdf_path}")


# ---------------------------------------------------------------------------
# 6. 主程序
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="KuaiRand-27K item 访问分布标定 → calibration.json + CDF 图"
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-path", type=Path,
                   help="真实数据：KuaiRand-27K 目录或单个 CSV")
    g.add_argument("--trace-dir", type=Path,
                   help="合成 trace 目录（如 data/traces/kuairand/flash_event_hot10）")
    ap.add_argument("--max-rows", type=int, default=None, metavar="N",
                    help="仅 --data-path 有效：最多读 N 行（如 5000000）")
    ap.add_argument("--out-dir", type=Path, default=Path("analysis"),
                    help="输出目录（默认 analysis/）")
    ap.add_argument("--xmin", type=int, default=5,
                    help="Zipf MLE 的 x_min 截断（默认 5）")
    ap.add_argument("--no-plot", action="store_true",
                    help="只输出 JSON，不画图")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- 加载数据 ---
    if args.data_path:
        data_path = args.data_path.expanduser().resolve()
        if not data_path.exists():
            raise SystemExit(f"路径不存在: {data_path}")
        print(f"\n从 CSV 加载（max_rows={args.max_rows}）...", file=sys.stderr)
        item_counts = load_item_counts_csv(data_path, max_rows=args.max_rows)
        source = "kuairand_real"
    else:
        trace_dir = args.trace_dir.expanduser().resolve()
        if not trace_dir.is_dir():
            raise SystemExit(f"目录不存在: {trace_dir}")
        print(f"\n从 trace 加载: {trace_dir.name}...", file=sys.stderr)
        item_counts = load_item_counts_trace(trace_dir)
        source = f"trace_{trace_dir.name}"

    if not item_counts:
        raise SystemExit("没有读到任何 item 访问记录")

    n_items = len(item_counts)
    n_total = sum(item_counts.values())
    print(f"\n共 {n_items:,} items，{n_total:,} 次访问", file=sys.stderr)

    # --- 拟合 alpha ---
    print(f"\n拟合 Zipf alpha（x_min={args.xmin}）...", file=sys.stderr)
    alpha = fit_zipf_alpha(item_counts, x_min=args.xmin)
    print(f"  fitted alpha = {alpha:.4f}", file=sys.stderr)

    # --- 统计 ---
    stats = summarize(item_counts, alpha)

    # --- 打印关键结果 ---
    print("\n" + "=" * 60)
    print("  KuaiRand-27K Embedding 访问分布标定结果")
    print("=" * 60)
    print(f"  n_items:           {stats['n_items_total']:>12,}")
    print(f"  n_interactions:    {stats['n_interactions_total']:>12,}")
    print(f"  Zipf alpha (MLE):  {stats['zipf_alpha_fitted']:>12.4f}")
    print(f"  Top  1% coverage:  {stats['top1_pct_coverage']:>11.1f}%")
    print(f"  Top  5% coverage:  {stats['top5_pct_coverage']:>11.1f}%")
    print(f"  Top 10% coverage:  {stats['top10_pct_coverage']:>11.1f}%")
    print(f"  Top 20% coverage:  {stats['top20_pct_coverage']:>11.1f}%")
    print(f"  Freq p50/p90/p99:  {stats['item_freq_p50']} / {stats['item_freq_p90']} / {stats['item_freq_p99']}")
    print("=" * 60)
    print(f"\n  → synthesize_trace.py 应使用 zipf_alpha = {alpha:.3f}")
    if abs(alpha - 1.30) > 0.1:
        print(f"  ⚠️  与当前硬编码值 1.30 差异较大，建议更新！")
    print()

    # --- 保存 JSON ---
    json_path = args.out_dir / "kuairand_calibration.json"
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"标定 JSON 已保存: {json_path}")

    # --- 画图 ---
    if not args.no_plot:
        print("\n计算 CDF...", file=sys.stderr)
        x_real, y_real = compute_cdf(item_counts)
        x_zipf, y_zipf = zipf_cdf_theoretical(n_items, alpha)
        plot_cdf(
            x_real, y_real, x_zipf, y_zipf, stats,
            out_path=args.out_dir / "kuairand_cdf"
        )

    print("\n完成！")


if __name__ == "__main__":
    main()
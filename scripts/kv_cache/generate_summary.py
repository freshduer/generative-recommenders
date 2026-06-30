#!/usr/bin/env python3
"""Generate SUMMARY.md from Phase 0/1/2 JSON reports."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Optional


def _load(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {"status": "missing", "error": f"file not found: {path}"}
    with open(path) as f:
        return json.load(f)


def _phase_flag(status: str) -> str:
    s = status.lower()
    if s in ("pass", "passed", "ok"):
        return "PASS"
    if s == "skipped":
        return "SKIP"
    return "FAIL"


def _next_steps(p0: Dict, p1: Dict, p2: Dict) -> list[str]:
    steps = []
    if p0.get("status") != "pass":
        steps.append("修复 Phase 0 数据链接或训练环境（`hstu_py310` + `link_data.sh`）。")
    if not p1.get("all_pass", False) and p1.get("status") != "skipped":
        steps.append(
            "调查 STULayer cached_forward 与 full forward 数值偏差（按 case 检查 max_abs_diff）。"
        )
    if p2.get("layer0_kv_position_independent") is False:
        steps.append(
            "Layer-0 K 随位置变化：若要做 item 级 KV cache，需将 positional signal 从 K 计算中解耦或按位置分桶缓存。"
        )
    elif p2.get("layer0_kv_position_independent") is True:
        steps.append(
            "Layer-0 K 近似位置无关：可继续评估多层 stack 与 attention bias 对 cache 复用的影响。"
        )
    if not steps:
        steps.append("Pipeline 全部通过，可进入 Phase 3（多层端到端 cache 命中率 / 延迟 profiling）。")
    return steps[:3]


def build_summary(
    results_dir: str,
    job_id: str = "local",
) -> str:
    p0 = _load(os.path.join(results_dir, "phase0_report.json"))
    p1 = _load(os.path.join(results_dir, "phase1_parity.json"))
    p2 = _load(os.path.join(results_dir, "phase2_position_sensitivity.json"))

    host = p0.get("hostname") or p1.get("hostname") or os.uname().nodename
    gpu = p0.get("gpu_name") or p1.get("gpu_name") or p2.get("gpu_name") or "unknown"

    p1_max_diff = 0.0
    for c in p1.get("cases", []):
        if isinstance(c.get("max_abs_diff"), (int, float)):
            p1_max_diff = max(p1_max_diff, c["max_abs_diff"])

    p2_cos = p2.get("with_positional_encoder", {}).get("pairwise_cosine", {})
    p2_cos_mean = p2_cos.get("mean", "N/A")
    p2_indep = p2.get("layer0_kv_position_independent", "N/A")

    lines = [
        "# KV Cache Pipeline Summary",
        "",
        f"- **Job ID**: {job_id}",
        f"- **Time**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Host**: {host}",
        f"- **GPU**: {gpu}",
        "",
        f"## Phase 0: Training Smoke — {_phase_flag(p0.get('status', 'fail'))}",
        f"- data_files_ok: {p0.get('data_files_ok', False)}",
        f"- last_train_loss: {p0.get('last_train_loss', 'N/A')}",
        f"- exps_log_dir: `{p0.get('exps_log_dir', 'N/A')}`",
        f"- elapsed: {p0.get('elapsed_seconds', 'N/A')}s",
        "",
        f"## Phase 1: KV Cache Parity — {_phase_flag(p1.get('status', 'fail'))}",
        f"- all_pass: {p1.get('all_pass', False)}",
        f"- max_abs_diff (worst case): {p1_max_diff:.6e}" if p1_max_diff else "- max_abs_diff: N/A",
    ]
    for c in p1.get("cases", []):
        flag = "PASS" if c.get("pass_") or c.get("pass") else "FAIL"
        lines.append(
            f"  - {c.get('name')}: {flag} "
            f"(max_abs={c.get('max_abs_diff', '?'):.4e}, max_rel={c.get('max_rel_diff', '?'):.4e})"
        )

    lines.extend(
        [
            "",
            "## Phase 2: Position Sensitivity",
            f"- with_pos cosine mean: {p2_cos_mean}",
            f"- without_pos cosine mean: {p2.get('without_positional_encoder', {}).get('pairwise_cosine', {}).get('mean', 'N/A')}",
            f"- **layer0_kv_position_independent**: {p2_indep} (threshold cosine > {p2.get('cosine_threshold', 0.99)})",
            f"- {p2.get('conclusion', '')}",
            "",
            "## 下一步建议",
        ]
    )
    for i, step in enumerate(_next_steps(p0, p1, p2), 1):
        lines.append(f"{i}. {step}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/kv_cache_pipeline",
    )
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    parser.add_argument(
        "--output",
        default="results/kv_cache_pipeline/SUMMARY.md",
    )
    args = parser.parse_args()

    md = build_summary(args.results_dir, job_id=args.job_id)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()

"""Locate the best (non-throttled) per-node measurement archive."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

HERE = os.path.abspath(os.path.dirname(__file__))
DATA = os.path.join(HERE, "data")


def list_archives() -> List[str]:
    if not os.path.isdir(DATA):
        return []
    out = []
    for name in sorted(os.listdir(DATA)):
        path = os.path.join(DATA, name)
        if os.path.isdir(path) and "throttled" not in name and "partial" not in name:
            out.append(path)
    return out


def _probe_ok(archive: str) -> bool:
    host = os.path.basename(archive).split("_")[0]
    slug = os.path.basename(archive).split("_", 1)[-1]
    for name in (f"probe_{host}_{slug}.json", "probe.json"):
        path = os.path.join(archive, name)
        if os.path.isfile(path):
            try:
                return bool(json.load(open(path)).get("healthy", True))
            except (OSError, ValueError):
                return False
    parent = os.path.join(DATA, f"probe_{os.path.basename(archive)}.json")
    return True if not os.path.isfile(parent) else bool(json.load(open(parent)).get("healthy", True))


def load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def best_archive(need: str = "interference_summary.json") -> Optional[str]:
    ranked: List[Tuple[int, str]] = []
    for path in list_archives():
        if not os.path.isfile(os.path.join(path, need)):
            continue
        score = 2 if _probe_ok(path) else 0
        if "epyc" in path or "xeon" in path:
            score += 1
        bench = os.path.join(path, need)
        mtime = os.path.getmtime(bench) if os.path.isfile(bench) else 0.0
        ranked.append((score, mtime, path))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][2]


def load_summaries() -> Dict[str, dict]:
    """Merge main + followup summaries. Prefer a healthy archive."""
    from summarize_interference import summarize

    archive = best_archive("interference_bench.json")
    if archive:
        main = load_json(os.path.join(archive, "interference_summary.json"))
        follow = load_json(os.path.join(archive, "interference_followup_summary.json"))
        if main is None:
            bench = load_json(os.path.join(archive, "interference_bench.json"))
            main = summarize(bench) if bench else {}
        if follow is None:
            bench = load_json(os.path.join(archive, "interference_followup.json"))
            follow = summarize(bench) if bench else {}
        merged = dict(main or {})
        for k, v in (follow or {}).items():
            merged[k if k in merged else f"{k}*"] = v
            if k not in merged:
                merged[k] = v
        return {"table": merged, "archive": archive, "healthy": _probe_ok(archive)}
    # Top-level files (may be in-flight gpu25 or leftover gpu13).
    main = load_json(os.path.join(HERE, "interference_summary.json")) or {}
    follow = load_json(os.path.join(HERE, "interference_followup_summary.json")) or {}
    merged = dict(main)
    for k, v in follow.items():
        merged[f"{k}*"] = v
        merged.setdefault(k, v)
    return {"table": merged, "archive": HERE, "healthy": False}


def load_profiles(require_healthy: bool = False) -> List[dict]:
    rows = []
    for path in list_archives():
        prof = load_json(os.path.join(path, "rebuild_profile.json"))
        if not prof:
            continue
        healthy = _probe_ok(path)
        if require_healthy and not healthy:
            continue
        rows.append(
            {
                "archive": path,
                "slug": os.path.basename(path),
                "healthy": healthy,
                "rows": prof.get("rows", []),
            }
        )
    if not rows:
        prof = load_json(os.path.join(HERE, "rebuild_profile.json"))
        if prof:
            rows.append({"archive": HERE, "slug": "local", "rows": prof.get("rows", [])})
    return rows

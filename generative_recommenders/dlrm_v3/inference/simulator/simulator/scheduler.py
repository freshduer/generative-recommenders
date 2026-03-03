"""
scheduler.py — Request-to-GPU assignment strategies.

Three assignment modes:

  Mooncake (cpu_emb / split55 — B1 / B2):
    All requests routed by user_id % N_GPU (consistent hash).
    B1 and B2 share identical scheduling so the only experimental
    variable between them is whether an EMB GPU cache exists.

  GR-aware (split55_gr / rl — B2.5 / B3):
    Hot users:  route by user_id hash → KV cache locality.
                Same user always hits the same GPU; KV state stays warm.
    Cold users: route by item_0 hash → EMB cache locality.
                Users accessing the same popular items share the same
                GPU's EMB cache; cold users do NOT evict hot users' KV.

Ablation story:
  B1  vs B2   — isolates EMB cache effect   (same Mooncake scheduling)
  B2  vs B2.5 — isolates scheduling effect  (same emb_ratio=0.55)
  B2.5 vs B3  — isolates dynamic partition  (same GR-aware scheduling)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

N_GPU = 32


def assign_requests(
    window_df,
    mode: str,
    memory_models: dict | None = None,
) -> dict[int, list[int]]:
    """
    Assign each request row to a GPU.

    Parameters
    ----------
    window_df : pd.DataFrame
        Single-window request DataFrame (must contain user_id, is_hot, item_0).
    mode : str
        'cpu_emb'  / 'split55'    → Mooncake (consistent hash by user_id).
        'split55_gr' / 'rl'       → GR-aware (hot by user, cold by item_0).
    memory_models : dict | None
        Unused (kept for API compatibility with callers that pass it).

    Returns
    -------
    dict mapping gpu_id → list of integer positional indices into window_df.
    """
    assignments: dict[int, list[int]] = defaultdict(list)

    if mode in ("cpu_emb", "split55"):
        _assign_mooncake(window_df, assignments)
    else:  # split55_gr, rl
        _assign_gr_aware(window_df, assignments)

    return dict(assignments)


# ---------------------------------------------------------------------------
# Mooncake scheduler (B1 + B2)
# ---------------------------------------------------------------------------

def _assign_mooncake(window_df, assignments) -> None:
    """
    Consistent-hash routing by user_id — O(N_requests).

    Every request from the same user lands on the same GPU, building KV
    cache locality over time.  Both B1 (cpu_emb) and B2 (split55) use this
    so the scheduling variable is held fixed between them.
    """
    user_ids = window_df["user_id"].to_numpy(dtype=np.int64)
    for pos, uid in enumerate(user_ids.tolist()):
        assignments[int(uid) % N_GPU].append(pos)


# ---------------------------------------------------------------------------
# GR-aware scheduler (B2.5 + B3)
# ---------------------------------------------------------------------------

def _assign_gr_aware(window_df, assignments) -> None:
    """
    GR-aware (Generative-Recommender-aware) scheduling — O(N_requests).

    Hot users:  routed by user_id hash.
      - Same user always hits the same GPU.
      - KV attention state accumulates on one GPU → high KV hit rate.

    Cold users: routed by item_0 hash.
      - Users accessing the same popular items land on the same GPU.
      - EMB cache entries shared across cold requests → higher EMB hit rate.
      - Crucially, cold users do NOT compete with hot users for KV space.
    """
    user_ids = window_df["user_id"].to_numpy(dtype=np.int64)
    is_hot   = window_df["is_hot"].to_numpy(dtype=bool)
    item0    = window_df["item_0"].to_numpy(dtype=np.int64)

    gpu_ids = np.where(is_hot, user_ids % N_GPU, item0 % N_GPU)
    for pos, gid in enumerate(gpu_ids.tolist()):
        assignments[int(gid)].append(pos)

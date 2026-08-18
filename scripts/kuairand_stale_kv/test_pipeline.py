"""Lightweight unit tests that do not require a GPU checkpoint."""

from __future__ import annotations

import os
import sys

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

import torch

from metrics import evaluate_embedding
from sidecar import (
    FeatureMLPSidecar,
    PooledSidecar,
    RecencyDeltaAttention,
    apply_correction,
    sidecar_staleness_score,
    stack_transition_samples,
)


def _sample(dim: int = 4, width: int = 6):
    user = torch.nn.functional.normalize(torch.arange(1, dim + 1).float(), dim=0)
    oracle = torch.nn.functional.normalize(user + 0.1, dim=0)
    delta = torch.zeros(width, dim)
    delta[:4] = 0.01
    ages = torch.zeros(width, 3)
    ages[:4, 0] = torch.linspace(1, 0, 4)
    ages[:4, 2] = 1
    candidates = torch.randn(8, dim)
    return {
        "u_stale": user,
        "u_oracle": oracle,
        "delta": delta,
        "age_features": ages,
        "length": torch.tensor(4),
        "candidates": candidates,
        "evaluable": torch.tensor(True),
        "timestamp": torch.tensor(10),
        "user_id": torch.tensor(7),
        "interaction_index": torch.tensor(20),
    }


def test_attention_shapes_and_mask() -> None:
    batch = stack_transition_samples([_sample(), _sample()])
    model = RecencyDeltaAttention(dim=4, hidden=8)
    residual, attention = model(
        batch.u_stale,
        batch.delta.float(),
        batch.age_features.float(),
        batch.lengths,
        return_attention=True,
    )
    assert residual.shape == (2, 4)
    assert attention.shape == (2, 6)
    assert torch.allclose(attention[:, 4:], torch.zeros_like(attention[:, 4:]))
    assert torch.allclose(attention.sum(dim=1), torch.ones(2))
    corrected = apply_correction(batch.u_stale, residual)
    assert torch.allclose(corrected.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_staleness_score_is_nonnegative() -> None:
    batch = stack_transition_samples([_sample()])
    score = sidecar_staleness_score(batch, None)
    assert score >= 0


def test_all_sidecars_are_identity_without_embedding_drift() -> None:
    batch = stack_transition_samples([_sample()])
    batch.delta.zero_()
    models = [
        RecencyDeltaAttention(dim=4, hidden=8),
        FeatureMLPSidecar(dim=4, hidden=8),
        PooledSidecar(dim=4, mode="uniform", hidden=8),
        PooledSidecar(dim=4, mode="decay", hidden=8),
    ]
    for model in models:
        residual = model(
            batch.u_stale,
            batch.delta.float(),
            batch.age_features.float(),
            batch.lengths,
        )
        corrected = apply_correction(batch.u_stale, residual)
        assert torch.allclose(corrected, batch.u_stale, atol=1e-6)


def test_next_click_does_not_skip_oov_items() -> None:
    import pandas as pd
    from data import _map_online

    events = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "video_id": [10, 99, 20],
            "date": [20220422, 20220422, 20220422],
            "time_ms": [1, 2, 3],
            "_row_order": [0, 1, 2],
        }
    )
    mapped, stats = _map_online(events, {10: 1, 20: 2}, [1])
    assert stats["n_oov_next_targets"] == 1
    assert stats["n_missing_next_targets"] == 1
    first = mapped.loc[mapped["item_id"] == 1].iloc[0]
    assert not bool(first["next_is_evaluable"])
    assert pd.isna(first["next_item_id"])
    second = mapped.loc[mapped["item_id"] == 2].iloc[0]
    assert not bool(second["next_is_evaluable"])


def test_probe_selection_builds_fixed_complete_cohort() -> None:
    from data import select_probe_users

    probes, stats = select_probe_users(
        [1, 2, 3],
        anchor_sequences={
            1: [(1, 0)] * 40,
            2: [(1, 0)] * 40,
            3: [(1, 0)] * 50,
        },
        calibration_counts={1: 200, 2: 90, 3: 80},
        test_counts={1: 5, 2: 1000, 3: 1000},
        prefill_len=40,
        min_calibration=80,
        min_test=161,
        n_probe=2,
    )
    assert probes == [2, 3]
    assert stats["n_complete_test_among_selected"] == 2


def test_online_example_leaves_room_for_new_click() -> None:
    history = [(index, index) for index in range(10)]
    max_seq_len = 8
    kept = list(history)[-max(1, max_seq_len - 1) :]
    assert len(kept) == 7
    assert kept[0] == (3, 3)


def test_last_target_supervision_mask_only_new_click() -> None:
    ids = torch.tensor([[1, 2, 3, 9, 0]])
    target_positions = torch.tensor([3])
    mask = torch.zeros_like(ids[:, 1:], dtype=torch.float32)
    supervised_index = (target_positions - 1).clamp(min=0, max=mask.shape[1] - 1)
    mask.scatter_(1, supervised_index.view(-1, 1), 1.0)
    mask = mask * (ids[:, 1:] != 0).float()
    assert mask.tolist() == [[0.0, 0.0, 1.0, 0.0]]


def test_unevaluable_target_keeps_fidelity_metrics() -> None:
    embeddings = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
        ]
    )
    user = torch.tensor([[1.0, 0.0]])
    oracle = torch.tensor([[0.0, 1.0]])
    metrics = evaluate_embedding(user, oracle, None, embeddings, k=2)
    assert metrics["angle_deg_vs_oracle"] > 80
    assert not torch.isfinite(torch.tensor(metrics["ndcg10"]))


def test_online_window_samples_then_clears() -> None:
    import numpy as np

    pending = [{"i": i} for i in range(10)]
    update_every = 8
    train_batch_size = 3
    if len(pending) >= update_every:
        selected = np.random.default_rng(7).choice(
            len(pending), size=train_batch_size, replace=False
        )
        batch = [pending[int(index)] for index in selected]
        pending.clear()
    assert len(batch) == 3
    assert len({row["i"] for row in batch}) == 3
    assert pending == []


def test_embedding_only_trainer_keeps_both_dense_copies_fixed() -> None:
    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._embedding_module = torch.nn.Module()
            self._embedding_module._item_emb = torch.nn.Embedding(4, 2)
            self.dense = torch.nn.Linear(2, 2, bias=False)

    trainer = Toy()
    serving = Toy()
    serving.load_state_dict(trainer.state_dict())
    for parameter in serving.parameters():
        parameter.requires_grad_(False)
    trainer._embedding_module._item_emb.weight.requires_grad_(True)
    trainer.dense.weight.requires_grad_(False)
    trainer_pinned = trainer.dense.weight.detach().clone()
    serving_pinned = serving.dense.weight.detach().clone()
    trainer._embedding_module._item_emb.weight.data.add_(1.0)
    serving._embedding_module._item_emb.weight.data.copy_(
        trainer._embedding_module._item_emb.weight.data
    )
    assert torch.equal(trainer.dense.weight, trainer_pinned)
    assert torch.equal(serving.dense.weight, serving_pinned)
    assert torch.equal(
        serving._embedding_module._item_emb.weight,
        trainer._embedding_module._item_emb.weight,
    )
    assert torch.equal(trainer.dense.weight, serving.dense.weight)


def test_real_and_fidelity_metrics_are_separate() -> None:
    embeddings = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
        ]
    )
    user = torch.tensor([[1.0, 0.0]])
    oracle = torch.tensor([[0.0, 1.0]])
    metrics = evaluate_embedding(user, oracle, 1, embeddings, k=2)
    assert metrics["hr10"] == 1.0
    assert metrics["angle_deg_vs_oracle"] > 80
    assert metrics["top10_overlap_vs_oracle"] < 1.0


def test_sidecar_v2_shapes_clip_and_zero_delta() -> None:
    from sidecar_v2 import RecencyDeltaAttentionV2, attach_tokens

    samples = [_sample(), _sample()]
    batch = attach_tokens(stack_transition_samples(samples), samples)
    model = RecencyDeltaAttentionV2(dim=4, hidden=8, n_heads=2, max_residual=0.5)
    residual, attention = model(
        batch.u_stale,
        batch.delta.float(),
        batch.age_features.float(),
        batch.lengths,
        tokens=torch.zeros_like(batch.delta.float()),
        return_attention=True,
    )
    assert residual.shape == (2, 4)
    assert attention.shape == (2, 6)
    assert float(residual.norm(dim=-1).max()) <= 0.5 + 1e-5
    batch.delta.zero_()
    zero_residual = model(
        batch.u_stale,
        batch.delta.float(),
        batch.age_features.float(),
        batch.lengths,
        tokens=torch.zeros_like(batch.delta.float()),
    )
    corrected = apply_correction(batch.u_stale, zero_residual)
    assert torch.allclose(corrected.norm(dim=-1), torch.ones(2), atol=1e-5)


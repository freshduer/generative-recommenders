# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Log embedding / Layer-0 K drift during training (for Taylor KV-cache motivation).

from __future__ import annotations

import csv
import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import torch

from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.rope import content_kv_modes


def _compute_kv_for_items(
    model: HSTU,
    item_ids: torch.Tensor,
    layer_idx: int = 0,
) -> torch.Tensor:
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    with torch.no_grad():
        emb = model._embedding_module.get_item_embeddings(item_ids)
        content = emb * math.sqrt(d)
        dummy_full = content
        pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
        if pos_emb is not None and kv_mode not in ("rope",):
            pos = torch.zeros(item_ids.size(0), device=item_ids.device, dtype=torch.long)
            dummy_full = content + pos_emb(pos)
        _, _, _, k = layer._compute_uvqk(
            x=dummy_full,
            x_content=content if kv_mode in content_kv_modes() else None,
            kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
        )
    return k.detach()


def _taylor_jacobian_k(
    model: HSTU,
    item_id: int,
    layer_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    device = next(model.parameters()).device

    raw = model._embedding_module._item_emb.weight[item_id].detach().clone()
    raw.requires_grad_(True)
    content = raw * math.sqrt(d)
    dummy_full = content.unsqueeze(0)
    pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
    if pos_emb is not None and kv_mode not in ("rope",):
        pos = torch.zeros(1, device=device, dtype=torch.long)
        dummy_full = content.unsqueeze(0) + pos_emb(pos)

    _, _, _, k = layer._compute_uvqk(
        x=dummy_full,
        x_content=content.unsqueeze(0) if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
    )
    k0 = k.squeeze(0)
    jac_rows = []
    for i in range(k0.numel()):
        if raw.grad is not None:
            raw.grad.zero_()
        k0[i].backward(retain_graph=True)
        jac_rows.append(raw.grad.detach().clone())
    j_k = torch.stack(jac_rows, dim=0)
    return raw.detach(), k0.detach(), j_k.detach()


def _kv_at_emb(model: HSTU, item_id: int, emb_vec: torch.Tensor, layer_idx: int) -> torch.Tensor:
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    device = emb_vec.device
    content = emb_vec * math.sqrt(d)
    dummy_full = content.unsqueeze(0)
    pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
    if pos_emb is not None and kv_mode not in ("rope",):
        pos = torch.zeros(1, device=device, dtype=torch.long)
        dummy_full = content.unsqueeze(0) + pos_emb(pos)
    _, _, _, k = layer._compute_uvqk(
        x=dummy_full,
        x_content=content.unsqueeze(0) if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
    )
    return k.squeeze(0).detach()


class EmbKvDriftMonitor:
    """Tracks per-step / per-epoch ||Δemb||, ||ΔK||, Taylor error on fixed item sample."""

    def __init__(
        self,
        model: torch.nn.Module,
        log_dir: str,
        num_items: int,
        max_item_id: int,
        device: torch.device,
        layer_idx: int = 0,
        jacobian_items: int = 8,
        seed: int = 42,
        burn_in_epochs: int = 20,
    ) -> None:
        self._ddp = model
        self._base: HSTU = model.module if hasattr(model, "module") else model
        self.log_dir = log_dir
        self.layer_idx = layer_idx
        self.device = device
        self.t0 = time.time()
        os.makedirs(log_dir, exist_ok=True)

        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        ids = torch.randperm(max_item_id, generator=g)[:num_items] + 1
        self.sample_ids = ids.to(device)
        self.jacobian_ids = self.sample_ids[:jacobian_items].tolist()
        self.burn_in_epochs = burn_in_epochs

        self._prev_emb: Optional[torch.Tensor] = None
        self._prev_k: Optional[torch.Tensor] = None
        self._epoch_start_emb: Optional[torch.Tensor] = None
        self._epoch_start_k: Optional[torch.Tensor] = None
        self.records: List[Dict[str, Any]] = []

    def _base_model(self) -> HSTU:
        return self._base

    @torch.no_grad()
    def _snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self._base_model()._embedding_module.get_item_embeddings(self.sample_ids)
        k = _compute_kv_for_items(self._base_model(), self.sample_ids, self.layer_idx)
        return emb.detach(), k

    def _taylor_k_rel_err_mean(self, emb_new: torch.Tensor) -> float:
        base = self._base_model()
        was_training = base.training
        base.eval()
        errs: List[float] = []
        try:
            for iid in self.jacobian_ids:
                e_old, k_old, j_k = _taylor_jacobian_k(base, iid, self.layer_idx)
                e_new = base._embedding_module._item_emb.weight[iid].detach()
                k_pred = k_old + j_k @ (e_new - e_old)
                k_true = _kv_at_emb(base, iid, e_new, self.layer_idx)
                rel = (k_true - k_pred).norm() / k_true.norm().clamp(min=1e-8)
                errs.append(float(rel.cpu()))
        finally:
            base.train(was_training)
        return float(sum(errs) / len(errs)) if errs else 0.0

    def start_epoch(self) -> None:
        emb, k = self._snapshot()
        self._epoch_start_emb = emb.clone()
        self._epoch_start_k = k.clone()

    def log(
        self,
        batch_id: int,
        epoch: int,
        tag: str = "step",
        compute_taylor: bool = False,
    ) -> None:
        emb, k = self._snapshot()
        elapsed_s = time.time() - self.t0

        if self._prev_emb is not None and self._prev_k is not None:
            de = emb - self._prev_emb
            dk = k - self._prev_k
            emb_l2 = de.norm(dim=-1)
            emb_rel = emb_l2 / self._prev_emb.norm(dim=-1).clamp(min=1e-8)
            k_rel = dk.norm(dim=-1) / self._prev_k.norm(dim=-1).clamp(min=1e-8)
            taylor_err = (
                self._taylor_k_rel_err_mean(emb) if compute_taylor else float("nan")
            )

            rec = {
                "tag": tag,
                "batch_id": batch_id,
                "epoch": epoch,
                "elapsed_s": elapsed_s,
                "emb_l2_mean": float(emb_l2.mean().cpu()),
                "emb_l2_max": float(emb_l2.max().cpu()),
                "emb_rel_mean": float(emb_rel.mean().cpu()),
                "emb_rel_max": float(emb_rel.max().cpu()),
                "emb_rel_p95": float(torch.quantile(emb_rel, 0.95).cpu()),
                "k_rel_mean": float(k_rel.mean().cpu()),
                "k_rel_max": float(k_rel.max().cpu()),
                "taylor_k_rel_err": taylor_err,
            }
            self.records.append(rec)

        self._prev_emb = emb.clone()
        self._prev_k = k.clone()

    def log_epoch(self, batch_id: int, epoch: int) -> None:
        emb, k = self._snapshot()
        elapsed_s = time.time() - self.t0
        if self._epoch_start_emb is not None and self._epoch_start_k is not None:
            de = emb - self._epoch_start_emb
            dk = k - self._epoch_start_k
            emb_l2 = de.norm(dim=-1)
            emb_rel = emb_l2 / self._epoch_start_emb.norm(dim=-1).clamp(min=1e-8)
            k_rel = dk.norm(dim=-1) / self._epoch_start_k.norm(dim=-1).clamp(min=1e-8)
            taylor_err = self._taylor_k_rel_err_mean(emb)
            rec = {
                "tag": "epoch",
                "batch_id": batch_id,
                "epoch": epoch,
                "elapsed_s": elapsed_s,
                "emb_l2_mean": float(emb_l2.mean().cpu()),
                "emb_l2_max": float(emb_l2.max().cpu()),
                "emb_rel_mean": float(emb_rel.mean().cpu()),
                "emb_rel_max": float(emb_rel.max().cpu()),
                "emb_rel_p95": float(torch.quantile(emb_rel, 0.95).cpu()),
                "k_rel_mean": float(k_rel.mean().cpu()),
                "k_rel_max": float(k_rel.max().cpu()),
                "taylor_k_rel_err": taylor_err,
            }
            self.records.append(rec)
        self._epoch_start_emb = emb.clone()
        self._epoch_start_k = k.clone()

    def flush(self) -> None:
        if not self.records:
            return
        csv_path = os.path.join(self.log_dir, "drift_during_training.csv")
        fields = list(self.records[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.records)

        steps = [r for r in self.records if r["tag"] == "step"]
        epochs = [r for r in self.records if r["tag"] == "epoch"]
        stable_steps = [r for r in steps if r["epoch"] >= self.burn_in_epochs]
        stable_epochs = [r for r in epochs if r["epoch"] >= self.burn_in_epochs]

        def _med(vals: List[float]) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            return float(s[len(s) // 2])

        step_emb = sorted(r["emb_rel_mean"] for r in stable_steps)
        epoch_emb = sorted(r["emb_rel_mean"] for r in stable_epochs)
        epoch_taylor = [
            r["taylor_k_rel_err"]
            for r in stable_epochs
            if r["taylor_k_rel_err"] == r["taylor_k_rel_err"] and r["taylor_k_rel_err"] > 0
        ]
        summary = {
            "num_records": len(self.records),
            "num_step_records": len(steps),
            "num_epoch_records": len(epochs),
            "burn_in_epochs": self.burn_in_epochs,
            "stable_step_emb_rel_mean_median": _med(step_emb),
            "stable_step_emb_rel_mean_p95": float(step_emb[int(0.95 * len(step_emb))])
            if step_emb
            else 0.0,
            "stable_epoch_emb_rel_mean_median": _med(epoch_emb),
            "stable_epoch_taylor_k_rel_err_median": _med(epoch_taylor),
            "stable_epoch_taylor_k_rel_err_last": epoch_taylor[-1] if epoch_taylor else None,
        }
        with open(os.path.join(self.log_dir, "drift_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

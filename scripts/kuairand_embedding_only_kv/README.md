# KuaiRand-1K embedding-only frozen-KV experiment

This directory is the isolated entry point for the corrected protocol.

1. Train an Apr08-Apr21 HSTU anchor normally.
2. Freeze every dense parameter permanently.
3. Continue chronological online training on item embeddings only.
4. Evaluate each probe click before using that click in an online minibatch.
5. Serving appends with current embeddings but never mutates historical KV.
6. Oracle uses the same frozen dense weights and current item table, but fully
   recomputes the history.
7. A recency-aware delta-embedding attention sidecar corrects the stale user
   vector using only online-visible stale-user, embedding-delta, token, and age
   features. Full recomputation is offline supervision/evaluation only and is
   never used as a serving-time trigger.

The selected implementation is `RecencyDeltaAttentionV2`; v1/v3 are not part of
the main experiment. `benchmark_sidecar_v2_serving.py` compares only full
recompute, frozen KV, and sidecar v2. It reports both current implementation
wall-clock and a clearly labeled token-work production projection.

The anchor vocabulary contains item identities from Apr08-May08 so next-click
coverage is not destroyed by an April-only mapping. Online dates contribute no
anchor examples, labels, or parameter updates. Future-only rows remain randomly
initialized until causal online training observes them.

Hard validity checks:

- trainer dense hash never changes;
- trainer and serving dense parameters remain bit-identical;
- only the item table has gradients;
- historical cache slots are immutable between rebuilds;
- the no-item-update incremental/full-recompute gap is recorded as a separate
  raw control and must stay below 2.5 degrees (no baseline subtraction);
- sidecar next-item loss excludes unavailable targets;
- test curves use a fixed activity-conditioned user cohort and report coverage.

Primary outputs are offline raw angle to oracle, full-catalog and sampled NDCG,
and ranking fidelity to oracle.

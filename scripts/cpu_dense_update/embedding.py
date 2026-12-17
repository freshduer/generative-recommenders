"""Host-side embedding mirror used by CPU Green-KV rebuild.

Assumption written into the paper: streaming embedding updates write the
host mirror and the GPU table together, so CPU prefill can look up `E_t`
locally without a D2H pull.
"""

from __future__ import annotations

from typing import Optional

import torch


class HostEmbedding:
    def __init__(
        self,
        num_items: int,
        dim: int,
        seed: int = 0,
        table: Optional[torch.Tensor] = None,
    ) -> None:
        if table is not None:
            if table.dim() != 2 or table.shape[1] != dim:
                raise ValueError(f"table must be [N, {dim}]")
            self.table = table.detach().float().contiguous()
        else:
            g = torch.Generator().manual_seed(int(seed))
            self.table = torch.randn(int(num_items), int(dim), generator=g)
        self.version = 0

    @property
    def num_items(self) -> int:
        return int(self.table.shape[0])

    @property
    def dim(self) -> int:
        return int(self.table.shape[1])

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).to(dtype=torch.int64)
        if flat.numel() == 0:
            return self.table.new_zeros((0, self.dim))
        safe = torch.remainder(flat, self.num_items)
        return self.table[safe]

    def bump(self) -> int:
        self.version += 1
        return self.version

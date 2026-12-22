# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-side canonical quantized weights for rollout ranks.

Only this rank's TP/EP slice is stored, and only in the quantized layout.
A module whose blocks did not change stays ``dirty=False`` and is not copied
back to the device.
"""

from __future__ import annotations

from typing import Optional

import torch

_ORIGIN_ATTR = "_verl_origin_store"


class RolloutOriginStore:
    def __init__(self):
        self._params: dict[str, dict] = {}

    def prime(
        self,
        name: str,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        global_scale: Optional[float] = None,
    ) -> None:
        self._params[name] = {
            "qdata": qdata.detach().to("cpu").contiguous(),
            "scale": scale.detach().to("cpu").contiguous(),
            "global_scale": global_scale,
            "dirty": False,
        }

    def apply_blocks(
        self,
        name: str,
        block_ids: torch.Tensor,
        qdata: torch.Tensor,
        scales: torch.Tensor,
        *,
        rows: int,
        blocks_per_row: int,
        bytes_per_block: int,
    ) -> None:
        rec = self._params.get(name)
        if rec is None:
            raise KeyError(f"origin store has no shard for {name}")
        if block_ids.numel() == 0:
            return
        packed = rec["qdata"].view(rows, blocks_per_row, bytes_per_block)
        scale = rec["scale"].view(rows, blocks_per_row)
        ids = block_ids.to(dtype=torch.int64, device="cpu")
        row = torch.div(ids, blocks_per_row, rounding_mode="floor")
        block = ids - row * blocks_per_row
        packed[row, block] = qdata.detach().to("cpu").view(-1, bytes_per_block)
        scale[row, block] = scales.detach().to(device="cpu", dtype=scale.dtype).view(-1)
        rec["dirty"] = True

    def dirty_names(self) -> list[str]:
        return [name for name, rec in self._params.items() if rec["dirty"]]

    def clear_dirty(self) -> None:
        for rec in self._params.values():
            rec["dirty"] = False

    def get(self, name: str) -> dict:
        return self._params[name]


def origin_store_of(model: torch.nn.Module) -> RolloutOriginStore:
    store = getattr(model, _ORIGIN_ATTR, None)
    if store is None:
        store = RolloutOriginStore()
        setattr(model, _ORIGIN_ATTR, store)
    return store

# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""On-wire schema for delta sync: per-parameter manifest, flush container, checksum.

``indices`` is a uint8 positions blob (int32 or int64 absolute positions) plus
a parameter-dtype values tensor. ``quant_blocks`` reuses that pair for changed
quantized blocks: positions hold uint32 block ids and values hold the packed
block bytes described by :class:`QuantBlockMeta`. ``raw_dense`` is a full
quantized refresh and is decoded like ``dense``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import torch

DeltaEncodingName = Literal["indices", "quant_blocks", "raw_dense", "dense"]


# ---------- diff ----------------------------------------------------------


@dataclass
class DeltaParam:
    """Per-parameter manifest entry for a single chunk / bucket.

    Offsets are byte offsets into the surrounding ``__positions__`` blob and
    element offsets into the surrounding ``__values__`` tensor.
    """

    name: str
    dtype: str
    shape: list[int]
    pos_start: int
    pos_end: int
    pos_width: int  # 4 or 8 bytes per absolute position
    val_start: int
    val_end: int


@dataclass
class QuantBlockMeta:
    """One parameter's changed blocks inside a ``quant_blocks`` flush.

    Block ids are uint32 elements of the positions blob. ``qdata`` and
    ``scales`` are byte ranges of the uint8 values blob.
    """

    name: str
    block_ids_start: int
    block_ids_end: int
    qdata_start: int
    qdata_end: int
    scale_start: int
    scale_end: int
    rows: int
    blocks_per_row: int
    bytes_per_block: int
    scale_dtype: str
    layout: str
    q_suffix: str = "weight_packed"
    s_suffix: str = "weight_scale"
    block_rows: int = 1
    cols: int = 0


def checksum(positions: torch.Tensor, values: torch.Tensor) -> int:
    """Wire-corruption check; sender computes pre-flush, receiver post-recv.

    Uses ``torch.hash_tensor`` (XOR-reduce over uint64 bitcast); one reduction
    plus one ``.item()`` sync per argument.
    """
    p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
    v = int(torch.hash_tensor(values).item()) if values.numel() else 0
    return p ^ (v << 1)


# ---------- encode --------------------------------------------------------


@dataclass
class DeltaFlush:
    """One ready-to-dispatch flush.

    * ``positions_cpu`` is a uint8 positions blob. Despite the name it lives on
      the GPU in the sharded engine (the wire broadcasts from the GPU, so a
      host round-trip would be pure overhead).
    * ``values_gpu`` stays on the GPU until the checkpoint engine broadcasts it
      over NCCL.
    * ``params`` carries the per-parameter manifest the receiver needs to
      decode the blob (sent alongside the data over the zmq side-channel).
    """

    encoding: DeltaEncodingName
    params: list[DeltaParam]
    positions_cpu: torch.Tensor
    values_gpu: torch.Tensor
    checksum: int
    blocks: Optional[list[QuantBlockMeta]] = field(default=None)

    @property
    def nnz(self) -> int:
        return self.values_gpu.numel()

    @property
    def wire_bytes(self) -> int:
        return self.positions_cpu.numel() + self.values_gpu.numel() * self.values_gpu.element_size()

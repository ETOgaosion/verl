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
"""Scatter changed quantized blocks into a canonical live weight."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU test hosts
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _scatter_blocks(
        q_ptr,
        s_ptr,
        ids_ptr,
        src_q_ptr,
        src_s_ptr,
        n_blocks,
        blocks_per_row,
        q_row_stride,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= n_blocks:
            return
        block_id = tl.load(ids_ptr + pid).to(tl.int32)
        row = block_id // blocks_per_row
        col = block_id - row * blocks_per_row
        dst = q_ptr + row * q_row_stride + col * BLOCK
        src = src_q_ptr + pid * BLOCK
        offset = tl.arange(0, BLOCK)
        tl.store(dst + offset, tl.load(src + offset))
        tl.store(s_ptr + block_id, tl.load(src_s_ptr + pid))


def scatter_quant_blocks_(
    live_qdata: torch.Tensor,
    live_scale: torch.Tensor,
    block_ids: torch.Tensor,
    qdata: torch.Tensor,
    scales: torch.Tensor,
    *,
    blocks_per_row: int,
) -> None:
    """Write ``qdata``/``scales`` for ``block_ids`` into row-major canonical storage."""
    if block_ids.numel() == 0:
        return
    if live_qdata.ndim != 2 or live_scale.ndim != 2:
        raise ValueError("canonical quant scatter expects 2D packed weights and scales")
    width = int(qdata.shape[-1])
    if live_qdata.shape[-1] != blocks_per_row * width:
        raise ValueError(f"live packed cols {live_qdata.shape[-1]} != {blocks_per_row} blocks * {width} bytes")
    ids = block_ids.to(device=live_qdata.device, dtype=torch.int32)
    src_q = qdata.to(device=live_qdata.device, dtype=live_qdata.dtype).contiguous().view(-1, width)
    src_s = scales.to(device=live_scale.device, dtype=live_scale.dtype).contiguous().view(-1)
    use_triton = (
        triton is not None
        and live_qdata.is_cuda
        and live_qdata.element_size() == 1
        and live_scale.element_size() == 1
        and width in (16, 32)
        and src_s.numel() == ids.numel()
    )
    if use_triton:
        _scatter_blocks[(ids.numel(),)](
            live_qdata.view(torch.uint8),
            live_scale.view(torch.uint8),
            ids,
            src_q.view(torch.uint8),
            src_s.view(torch.uint8),
            ids.numel(),
            blocks_per_row,
            live_qdata.stride(0),
            BLOCK=width,
        )
        return
    rows = torch.div(ids.to(torch.int64), blocks_per_row, rounding_mode="floor")
    cols = ids.to(torch.int64) - rows * blocks_per_row
    live = live_qdata.view(live_qdata.shape[0], blocks_per_row, width)
    live[rows, cols] = src_q.view(-1, width)
    live_scale.view(live_scale.shape[0], blocks_per_row)[rows, cols] = src_s

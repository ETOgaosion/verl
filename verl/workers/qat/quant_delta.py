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
"""Block-level quantized shard export and delta.

Quantized weights share a scale across a block, so an elementwise BF16 delta
cannot be applied on the rollout. This module quantizes a rank-local shard
when that shard covers whole blocks, diffs the packed blocks against a local
snapshot, and falls back to a full quantized refresh when the change rate,
scale, or shard alignment says a partial write would be wrong.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from verl.workers.engine.spec import BlockPlacement, ShardSpec, translate_flat_indices

_BLOCK_DELTA_PRESETS = {"FP8_BLOCK", "MXFP4", "MXFP8", "NVFP4"}
_REFRESH_RATIO = 0.75
_PACKED_EXPERTS = re.compile(r"(?P<prefix>.*\.experts)\.(?P<proj>gate_up_proj|down_proj)(?:\.weight)?$")


@dataclass(frozen=True)
class QuantPiece:
    """One quantized tensor owned by this rank, addressed as a row or 2D tile slice of ``full_shape``."""

    name: str
    local: torch.Tensor
    full_shape: tuple[int, ...]
    row_offset: int
    col_offset: int = 0
    contributes: bool = True


@dataclass
class QuantVote:
    changed: int = 0
    total: int = 0
    refresh: bool = False
    aligned: bool = True


@dataclass
class BlockPatch:
    name: str
    block_ids: torch.Tensor
    qdata: torch.Tensor
    scales: torch.Tensor
    rows: int
    blocks_per_row: int
    bytes_per_block: int
    scale_dtype: str
    layout: str
    q_suffix: str = "weight_packed"
    s_suffix: str = "weight_scale"
    block_rows: int = 1
    cols: int = 0


@dataclass
class DensePatch:
    name: str
    full_shape: tuple[int, ...]
    indices: torch.Tensor
    values: torch.Tensor
    total_numel: int = 0


def shard_keeps_blocks(
    local_shape: tuple[int, ...],
    global_offset: tuple[int, ...],
    block: tuple[int, ...],
    *,
    full_shape: tuple[int, ...] | None = None,
) -> bool:
    """True when this shard's box starts and ends on block boundaries in every dim."""
    if len(local_shape) != len(block) or len(global_offset) != len(block):
        return False
    for dim, (size, offset, step) in enumerate(zip(local_shape, global_offset, block, strict=True)):
        if step <= 0 or size < 0 or offset < 0:
            return False
        if size == 0:
            continue
        if offset % step:
            return False
        if size % step:
            if full_shape is None or offset + size != full_shape[dim]:
                return False
    return True


def combine_votes(votes: list[QuantVote], threshold: float = _REFRESH_RATIO) -> bool:
    """True when every rank must send a full quantized tensor instead of changed blocks."""
    if any(not vote.aligned or vote.refresh for vote in votes):
        return True
    changed = sum(vote.changed for vote in votes)
    total = sum(vote.total for vote in votes)
    if total <= 0:
        return False
    return changed / total > threshold


def reduce_vote(vote: QuantVote, threshold: float = _REFRESH_RATIO) -> bool:
    """All-reduce one vote. Every rank must call this, including ranks with an empty shard."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return combine_votes([vote], threshold)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    packed = torch.tensor(
        [vote.changed, vote.total, int(vote.refresh), int(vote.aligned)],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    # ``aligned`` was summed; it stays equal to world size only when every rank voted aligned.
    world = dist.get_world_size()
    merged = QuantVote(
        changed=int(packed[0].item()),
        total=int(packed[1].item()),
        refresh=bool(packed[2].item()),
        aligned=int(packed[3].item()) == world,
    )
    return combine_votes([merged], threshold)


def diff_packed_blocks(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    snap_qdata: torch.Tensor | None,
    snap_scale: torch.Tensor | None,
    *,
    block_rows: int = 1,
    block_cols: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return changed ``(block_ids, qdata_blocks, scales)`` and update the snapshots in place.

    For ``block_rows == 1``: ``qdata`` is ``[rows, blocks, bytes_per_block]`` or
    ``[rows, packed_cols]`` with ``packed_cols`` divisible by ``scale.shape[-1]``,
    and ``scale`` is ``[rows, blocks]``.
    For ``block_rows > 1`` (e.g. 128x128 ``FP8_BLOCK``): ``qdata`` is ``[rows, cols]``
    and ``scale`` is ``[ceil(rows / block_rows), ceil(cols / block_cols)]``.
    A missing snapshot treats every block as changed.
    """
    if block_rows > 1:
        tile_rows, tile_cols = int(scale.shape[0]), int(scale.shape[1])
        rows, cols = int(qdata.shape[0]), int(qdata.shape[1])
        bcols = block_cols or (cols // tile_cols if cols % tile_cols == 0 else block_rows)
        pad_r = tile_rows * block_rows - rows
        pad_c = tile_cols * bcols - cols
        if pad_r < 0 or pad_c < 0:
            raise ValueError(
                f"qdata shape {(rows, cols)} exceeds {tile_rows}x{tile_cols} tiles of {(block_rows, bcols)}"
            )
        padded = torch.nn.functional.pad(qdata, (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else qdata
        q_tiles = padded.view(tile_rows, block_rows, tile_cols, bcols).permute(0, 2, 1, 3).contiguous()
        width = block_rows * bcols
        scale = scale.reshape(tile_rows, tile_cols)
        if (
            snap_qdata is None
            or snap_scale is None
            or snap_qdata.shape != q_tiles.shape
            or snap_scale.shape != scale.shape
            or snap_qdata.dtype != q_tiles.dtype
            or snap_scale.dtype != scale.dtype
        ):
            snap_qdata = torch.empty_like(q_tiles, device="cpu")
            snap_scale = torch.empty_like(scale, device="cpu")
            changed = torch.ones(tile_rows, tile_cols, dtype=torch.bool, device=q_tiles.device)
        else:
            snap_q = snap_qdata.to(device=q_tiles.device)
            snap_s = snap_scale.to(device=scale.device)
            q_diff = (q_tiles.view(torch.uint8) != snap_q.view(torch.uint8)).any(dim=(-2, -1))
            s_diff = (scale.unsqueeze(-1).view(torch.uint8) != snap_s.unsqueeze(-1).view(torch.uint8)).any(dim=-1)
            changed = q_diff | s_diff
        ids = changed.nonzero(as_tuple=False)
        flat_ids = (
            (ids[:, 0] * tile_cols + ids[:, 1]).to(torch.int32) if ids.numel() else torch.empty(0, dtype=torch.int32)
        )
        picked_q = q_tiles[ids[:, 0], ids[:, 1]].reshape(-1, width) if ids.numel() else q_tiles.new_empty((0, width))
        picked_s = scale[ids[:, 0], ids[:, 1]] if ids.numel() else scale.new_empty((0,))
        snap_qdata.copy_(q_tiles.detach().to(device=snap_qdata.device, dtype=snap_qdata.dtype))
        snap_scale.copy_(scale.detach().to(device=snap_scale.device, dtype=snap_scale.dtype))
        return flat_ids, picked_q.contiguous(), picked_s.contiguous()

    if qdata.ndim == 2:
        blocks = int(scale.shape[-1])
        if blocks == 0 or qdata.shape[-1] % blocks:
            raise ValueError(f"packed cols {qdata.shape[-1]} are not divisible by {blocks} blocks")
        qdata = qdata.view(qdata.shape[0], blocks, qdata.shape[-1] // blocks)
        if snap_qdata is not None and snap_qdata.ndim == 2:
            snap_qdata = snap_qdata.view_as(qdata)
    rows, blocks, width = qdata.shape
    scale = scale.reshape(rows, blocks)
    if (
        snap_qdata is None
        or snap_scale is None
        or snap_qdata.shape != qdata.shape
        or snap_scale.shape != scale.shape
        or snap_qdata.dtype != qdata.dtype
        or snap_scale.dtype != scale.dtype
    ):
        snap_qdata = torch.empty_like(qdata, device="cpu")
        snap_scale = torch.empty_like(scale, device="cpu")
        changed = torch.ones(rows, blocks, dtype=torch.bool)
    else:
        snap_q = snap_qdata.to(device=qdata.device)
        snap_s = snap_scale.to(device=scale.device)
        changed = (qdata.view(torch.uint8) != snap_q.view(torch.uint8)).any(dim=-1) | (
            scale.view(torch.uint8) != snap_s.view(torch.uint8)
        )
    ids = changed.nonzero(as_tuple=False)
    flat_ids = (ids[:, 0] * blocks + ids[:, 1]).to(torch.int32) if ids.numel() else torch.empty(0, dtype=torch.int32)
    picked_q = qdata[ids[:, 0], ids[:, 1]] if ids.numel() else qdata.new_empty((0, width))
    picked_s = scale[ids[:, 0], ids[:, 1]] if ids.numel() else scale.new_empty((0,))
    snap_qdata.copy_(qdata.detach().to(device=snap_qdata.device, dtype=snap_qdata.dtype))
    snap_scale.copy_(scale.detach().to(device=snap_scale.device, dtype=snap_scale.dtype))
    return flat_ids, picked_q.contiguous(), picked_s.contiguous()


class BlockIndexMap:
    """Static source-block -> destination-block map built once from an int32 probe.

    ``uint8`` / ``fp8`` have no NaN sentinel, so the probe writes block ids and
    checks that each source block lands in a single destination block.
    """

    def __init__(self, dest_of_src: torch.Tensor):
        self.dest_of_src = dest_of_src.to(torch.int32).contiguous()

    def map_ids(self, block_ids: torch.Tensor) -> torch.Tensor:
        if block_ids.numel() == 0:
            return block_ids.to(torch.int32)
        return self.dest_of_src[block_ids.to(torch.int64)].to(torch.int32)

    @classmethod
    def from_probe(cls, src: torch.Tensor, dst: torch.Tensor, block_k: int) -> BlockIndexMap | None:
        if src.shape != dst.shape or src.ndim != 2 or block_k <= 0 or src.shape[-1] % block_k:
            return None
        src_blocks = src[:, ::block_k]
        dst_blocks = dst.reshape(dst.shape[0], dst.shape[-1] // block_k, block_k)
        src_ids = src_blocks.reshape(-1).to(torch.int64)
        if src_ids.numel() == 0:
            return cls(torch.empty(0, dtype=torch.int32))
        dest = torch.empty(int(src_ids.max().item()) + 1, dtype=torch.int32)
        dest[:] = -1
        for src_id, block in zip(src_ids.tolist(), dst_blocks.reshape(-1, block_k), strict=True):
            values = block.unique()
            if values.numel() != 1:
                return None
            if dest[src_id].item() not in (-1, int(values.item())):
                return None
            dest[src_id] = int(values.item())
        if (dest[src_ids] < 0).any():
            return None
        return cls(dest)


def probe_block_ids(rows: int, cols: int, block_k: int) -> torch.Tensor:
    """Row-major block ids expanded across ``block_k`` columns. The probe input."""
    if block_k <= 0 or cols % block_k:
        raise ValueError(f"cols {cols} are not divisible by block_k {block_k}")
    ids = torch.arange(rows * (cols // block_k), dtype=torch.int32).view(rows, cols // block_k)
    return ids.repeat_interleave(block_k, dim=1)


def _reduce_amax(value: torch.Tensor) -> torch.Tensor:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value


def _piece_spec(piece: QuantPiece, gather_group) -> ShardSpec:
    trailing = 1
    for dim in piece.full_shape[1:]:
        trailing *= int(dim)
    full_shape = tuple(int(d) for d in piece.full_shape)
    local_shape = tuple(int(d) for d in piece.local.shape)
    contributes = piece.contributes and piece.local.numel() > 0
    if len(full_shape) == 2 and (piece.col_offset != 0 or local_shape[1] != full_shape[1]):
        place: int | BlockPlacement = BlockPlacement(
            local_shape, (int(piece.row_offset), int(piece.col_offset)), full_shape
        )
    else:
        place = int(piece.row_offset) * trailing
    return ShardSpec(
        full_shape=full_shape,
        place=place,
        contributes=contributes,
        gather_group=gather_group,
    )


def _scale_suffix(quantizer) -> str:
    if hasattr(quantizer, "_compressed_key"):
        return str(quantizer._compressed_key("weight_scale"))
    return "weight_scale"


def _layout_pieces(
    name: str,
    full_shape: tuple[int, ...],
    preset: str,
    device,
    row_offset: int,
    col_offset: int,
    local_rows: int,
    local_cols: int,
    scale_suffix: str = "weight_scale",
):
    rows, cols = int(full_shape[0]), int(full_shape[1])
    prefix = name[: -len("weight")] if name.endswith(".weight") else name
    if preset == "MXFP4":
        specs = (
            (f"{prefix}weight_packed", (rows, cols // 2), torch.uint8, local_cols // 2, col_offset // 2),
            (f"{prefix}{scale_suffix}", (rows, cols // 32), torch.uint8, local_cols // 32, col_offset // 32),
        )
    elif preset == "MXFP8":
        specs = (
            (f"{prefix}weight", (rows, cols), torch.float8_e4m3fn, local_cols, col_offset),
            (f"{prefix}{scale_suffix}", (rows, cols // 32), torch.uint8, local_cols // 32, col_offset // 32),
        )
    elif preset == "FP8_BLOCK":
        s_rows = math.ceil(rows / 128)
        s_cols = math.ceil(cols / 128)
        ls_rows = math.ceil(local_rows / 128) if local_rows else 0
        ls_cols = math.ceil(local_cols / 128) if local_cols else 0
        specs = (
            (f"{prefix}weight", (rows, cols), torch.float8_e4m3fn, local_cols, col_offset),
            (f"{prefix}{scale_suffix}", (s_rows, s_cols), torch.float32, ls_cols, col_offset // 128),
        )
    elif preset == "NVFP4":
        specs = (
            (f"{prefix}weight_packed", (rows, cols // 2), torch.uint8, local_cols // 2, col_offset // 2),
            (f"{prefix}{scale_suffix}", (rows, cols // 16), torch.float8_e4m3fn, local_cols // 16, col_offset // 16),
            (f"{prefix}weight_global_scale", (1,), torch.float32, 1, 0),
            (f"{prefix}input_global_scale", (1,), torch.float32, 1, 0),
        )
    else:
        raise NotImplementedError(f"no quantized shard layout for preset {preset}")
    pieces = []
    for qname, shape, dtype, lcols, coff in specs:
        scalar = shape == (1,)
        scale_rows = preset == "FP8_BLOCK" and qname.endswith(scale_suffix)
        if scalar:
            local_shape = (1,)
            piece_row = 0
            piece_col = 0
        elif scale_rows:
            local_shape = (ls_rows, lcols)
            piece_row = row_offset // 128
            piece_col = coff
        else:
            local_shape = (local_rows, lcols)
            piece_row = row_offset
            piece_col = coff
        local = torch.empty(local_shape, dtype=dtype, device=device)
        contributes = (not scalar and local_rows > 0 and lcols > 0) or (scalar and row_offset == 0 and col_offset == 0)
        pieces.append(
            QuantPiece(
                name=qname,
                local=local,
                full_shape=shape,
                row_offset=piece_row,
                col_offset=piece_col,
                contributes=contributes,
            )
        )
    return pieces


def _quantize_matrix(preset: str, matrix: torch.Tensor, global_scale: torch.Tensor | None) -> dict[str, torch.Tensor]:
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return {}
    if preset == "NVFP4":
        from verl.workers.qat.kernel.nvfp4 import quantize_nvfp4

        packed, scale = quantize_nvfp4(matrix, global_scale)
        return {
            "weight_packed": packed,
            "weight_scale": scale,
            "weight_global_scale": global_scale.reshape(1),
            "input_global_scale": torch.ones(1, dtype=torch.float32, device=global_scale.device),
        }
    from verl.workers.qat.compressed_tensors import _compress_weight
    from verl.workers.qat.quant_config import _scheme_for_preset

    return _compress_weight(matrix, _scheme_for_preset(preset, ["Linear"]))


def _preset_of_weight(quantizer, name: str, matrix: torch.Tensor) -> str | None:
    scheme = quantizer._scheme_for(name, matrix) if hasattr(quantizer, "_scheme_for") else None
    if scheme is None and hasattr(quantizer, "_is_per_token_expert") and quantizer._is_per_token_expert(name, matrix):
        return "NVFP4"
    if scheme is None:
        return None
    from verl.workers.qat.quant_config import _preset_of

    found = _preset_of(scheme)
    return None if found is None else found[0]


def _matrix_view(local: torch.Tensor, spec: ShardSpec) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    full_shape = tuple(int(dim) for dim in spec.full_shape)
    if len(full_shape) != 2:
        raise NotImplementedError(f"quantized shard export supports 2D weights, got {full_shape}")
    cols = int(full_shape[1])
    place = getattr(spec, "place", None)
    if isinstance(place, BlockPlacement):
        lrows, lcols = int(place.local_shape[0]), int(place.local_shape[1])
        r0, c0 = int(place.global_offset[0]), int(place.global_offset[1])
        if local.numel() != lrows * lcols:
            raise NotImplementedError(f"local shard numel {local.numel()} != BlockPlacement {place.local_shape}")
        return local.view(lrows, lcols), (r0, c0), (lrows, lcols)
    if local.numel() % cols:
        raise NotImplementedError(f"local shard of {full_shape} is not a whole-row slice")
    lrows = int(local.numel() // cols)
    r0 = 0 if place is None else int(place) // cols
    return local.view(lrows, cols), (r0, 0), (lrows, cols)


def _is_non_master_replicated(group) -> bool:
    import torch.distributed as dist

    return group is None and dist.is_available() and dist.is_initialized() and dist.get_rank() != 0


def _quantize_2d_shard(name: str, local: torch.Tensor, spec: ShardSpec, quantizer):
    full_shape = tuple(int(dim) for dim in spec.full_shape)
    group = getattr(spec, "gather_group", None)
    if _is_non_master_replicated(group):
        spec = ShardSpec(
            full_shape=full_shape,
            place=getattr(spec, "place", None),
            contributes=False,
            gather_group=None,
        )
        local = local.new_empty(0)
    if len(full_shape) != 2 or not str(name).endswith(".weight"):
        yield name, local, spec
        return
    cols = int(full_shape[1])
    contributes = bool(getattr(spec, "contributes", True)) and local.numel() > 0
    if not contributes:
        matrix = local.new_empty((0, cols))
        offset = (0, 0)
        local_shape = (0, cols)
    else:
        matrix, offset, local_shape = _matrix_view(local, spec)
    local_rows, local_cols = local_shape
    probe_mat = matrix if matrix.numel() else matrix.to(dtype=local.dtype)
    preset = _preset_of_weight(quantizer, name, probe_mat)
    if preset is None:
        yield name, local, spec
        return
    block = {"MXFP4": (1, 32), "MXFP8": (1, 32), "NVFP4": (1, 16), "FP8_BLOCK": (128, 128)}[preset]
    aligned = shard_keeps_blocks(local_shape, offset, block, full_shape=full_shape)
    if preset != "FP8_BLOCK":
        aligned = aligned and cols % block[1] == 0
    vote_aligned = aligned or local_rows == 0 or local_cols == 0
    if not vote_aligned:
        raise NotImplementedError(
            f"{name}: local shard {local_shape} at {offset} (full={full_shape}) does not cover whole {block} blocks; "
            "refusing to quantize a partial block"
        )
    global_scale = None
    if preset == "NVFP4":
        from verl.workers.qat.kernel.nvfp4 import nvfp4_global_scale

        amax = matrix.float().abs().amax() if matrix.numel() else matrix.new_zeros((), dtype=torch.float32)
        amax = _reduce_amax(amax.float().reshape(1)).clamp_min(1e-8)
        # Same reciprocal convention as nvfp4_global_scale, but from the reduced amax.
        global_scale = nvfp4_global_scale(amax.reshape(1))
    produced = _quantize_matrix(preset, matrix, global_scale) if (local_rows and local_cols) else {}
    scale_suffix = _scale_suffix(quantizer)
    for piece in _layout_pieces(
        name,
        full_shape,
        preset,
        local.device,
        offset[0],
        offset[1],
        local_rows,
        local_cols,
        scale_suffix=scale_suffix,
    ):
        key = piece.name.split(".")[-1]
        if key == scale_suffix:
            key = "weight_scale"
        value = produced.get(key)
        if value is not None and not (piece.full_shape == (1,)):
            piece = QuantPiece(
                name=piece.name,
                local=value,
                full_shape=piece.full_shape,
                row_offset=piece.row_offset,
                col_offset=piece.col_offset,
                contributes=piece.contributes,
            )
        elif value is not None:
            piece = QuantPiece(
                name=piece.name,
                local=value.reshape(1),
                full_shape=piece.full_shape,
                row_offset=0,
                col_offset=0,
                contributes=piece.contributes,
            )
        yield piece.name, piece.local, _piece_spec(piece, group)


def _expand_3d_identity_shard(name: str, local: torch.Tensor, spec: ShardSpec, quantizer):
    full_shape = tuple(int(dim) for dim in spec.full_shape)
    group = getattr(spec, "gather_group", None)
    match = _PACKED_EXPERTS.match(str(name))
    assert match is not None
    base, proj = match["prefix"], match["proj"]
    E = int(full_shape[0])
    contributes = (
        bool(getattr(spec, "contributes", True)) and local.numel() > 0 and not _is_non_master_replicated(group)
    )
    place = getattr(spec, "place", None)
    if contributes:
        if isinstance(place, BlockPlacement):
            lshape = tuple(int(d) for d in place.local_shape)
            goff = tuple(int(d) for d in place.global_offset)
        else:
            row_stride = int(full_shape[1]) * int(full_shape[2])
            e0 = 0 if place is None else int(place) // row_stride
            le = int(local.numel() // row_stride)
            lshape = (le, int(full_shape[1]), int(full_shape[2]))
            goff = (e0, 0, 0)
        local_3d = local.view(lshape)
    else:
        lshape = (0, 0, 0)
        goff = (0, 0, 0)
        local_3d = local.new_empty((0, 0, 0))

    empty = local.new_empty(0)
    if proj == "gate_up_proj":
        two_i, hidden = int(full_shape[1]), int(full_shape[2])
        inter = two_i // 2
        r0, c0 = goff[1], goff[2]
        lr, lc = lshape[1], lshape[2]
        for e in range(E):
            in_range = contributes and goff[0] <= e < goff[0] + lshape[0]
            e_slice = local_3d[e - goff[0]] if in_range else None
            for proj_name, p_start, p_end in (("gate_proj", 0, inter), ("up_proj", inter, two_i)):
                sub_name = f"{base}.{e}.{proj_name}.weight"
                sub_shape = (inter, hidden)
                if e_slice is not None:
                    lo = max(r0, p_start)
                    hi = min(r0 + lr, p_end)
                    if lo < hi and lc > 0:
                        sub_local = e_slice[lo - r0 : hi - r0, :].contiguous()
                        sub_place: int | BlockPlacement = (
                            (lo - p_start) * hidden
                            if (c0 == 0 and lc == hidden)
                            else BlockPlacement((hi - lo, lc), (lo - p_start, c0), sub_shape)
                        )
                        sub_spec = ShardSpec(
                            full_shape=sub_shape, place=sub_place, contributes=True, gather_group=group
                        )
                        yield from _quantize_2d_shard(sub_name, sub_local.reshape(-1), sub_spec, quantizer)
                        continue
                sub_spec = ShardSpec(full_shape=sub_shape, place=0, contributes=False, gather_group=group)
                yield from _quantize_2d_shard(sub_name, empty, sub_spec, quantizer)
    else:
        rows, cols = int(full_shape[1]), int(full_shape[2])
        r0, c0 = goff[1], goff[2]
        lr, lc = lshape[1], lshape[2]
        for e in range(E):
            sub_name = f"{base}.{e}.down_proj.weight"
            sub_shape = (rows, cols)
            if contributes and goff[0] <= e < goff[0] + lshape[0] and lr > 0 and lc > 0:
                sub_local = local_3d[e - goff[0]].contiguous()
                sub_place = r0 * cols if (c0 == 0 and lc == cols) else BlockPlacement((lr, lc), (r0, c0), sub_shape)
                sub_spec = ShardSpec(full_shape=sub_shape, place=sub_place, contributes=True, gather_group=group)
                yield from _quantize_2d_shard(sub_name, sub_local.reshape(-1), sub_spec, quantizer)
            else:
                sub_spec = ShardSpec(full_shape=sub_shape, place=0, contributes=False, gather_group=group)
                yield from _quantize_2d_shard(sub_name, empty, sub_spec, quantizer)


def iter_quantized_identity_shards(gen, quantizer):
    """Quantize flat-contiguous or BlockPlacement BF16 shards (2D and 3D MoE) into packed tensors."""
    for name, local, spec in gen:
        local = local.detach()
        full_shape = tuple(int(dim) for dim in spec.full_shape)
        if len(full_shape) == 3 and _PACKED_EXPERTS.match(str(name)):
            yield from _expand_3d_identity_shard(name, local, spec, quantizer)
            continue
        yield from _quantize_2d_shard(name, local, spec, quantizer)


def _runs_to_2d_box(
    slot_runs: list[tuple[int, int, int]], shape: tuple[int, int], values: torch.Tensor
) -> tuple[int, int, int, int, torch.Tensor] | None:
    """Convert contiguous or strided rectangular HF runs into ``(r0, c0, lrows, lcols, local_vals)``."""
    rows, cols = shape
    if len(slot_runs) == 1:
        hf_elem, val_elem, count = slot_runs[0]
        if hf_elem % cols == 0 and count % cols == 0:
            return hf_elem // cols, 0, count // cols, cols, values[val_elem : val_elem + count]
        r0, c0 = hf_elem // cols, hf_elem % cols
        if c0 + count <= cols:
            return r0, c0, 1, count, values[val_elem : val_elem + count]
        return None
    r0 = slot_runs[0][0] // cols
    c0 = slot_runs[0][0] % cols
    w0 = slot_runs[0][2]
    if w0 <= 0 or c0 + w0 > cols or r0 + len(slot_runs) > rows:
        return None
    pieces: list[torch.Tensor] = []
    for k, (hf_k, val_k, w_k) in enumerate(slot_runs):
        if w_k != w0 or hf_k != (r0 + k) * cols + c0:
            return None
        pieces.append(values[val_k : val_k + w_k])
    return r0, c0, len(slot_runs), w0, torch.cat(pieces)


def _emit_2d_hf_slot(
    slot_name: str,
    shape: tuple[int, ...],
    slot_runs: list[tuple[int, int, int]],
    values: torch.Tensor,
    group,
    quantizer,
):
    if not slot_runs or _is_non_master_replicated(group):
        local = values.new_empty(0)
        spec = ShardSpec(full_shape=shape, place=0, contributes=False, gather_group=group)
        yield from _quantize_2d_shard(slot_name, local, spec, quantizer)
        return

    if len(shape) == 2:
        box = _runs_to_2d_box(slot_runs, (int(shape[0]), int(shape[1])), values)
        if box is not None:
            r0, c0, lrows, lcols, local = box
            place: int | BlockPlacement = (
                r0 * int(shape[1])
                if (c0 == 0 and lcols == int(shape[1]))
                else BlockPlacement((lrows, lcols), (r0, c0), shape)
            )
            spec = ShardSpec(full_shape=shape, place=place, contributes=True, gather_group=group)
            yield from _quantize_2d_shard(slot_name, local, spec, quantizer)
            return

    if len(slot_runs) == 1:
        hf_elem, val_elem, count = slot_runs[0]
        local = values[val_elem : val_elem + count]
        spec = ShardSpec(full_shape=shape, place=int(hf_elem), contributes=True, gather_group=group)
        yield from _quantize_2d_shard(slot_name, local, spec, quantizer)
        return

    cols = int(shape[1]) if len(shape) >= 2 else 1
    probe = values.new_empty((0, cols)) if len(shape) == 2 else values.new_empty(0)
    if (
        str(slot_name).endswith(".weight")
        and len(shape) == 2
        and _preset_of_weight(quantizer, slot_name, probe) is not None
    ):
        raise NotImplementedError(
            f"{slot_name}: quantized export requires a contiguous or rectangular 2D HF shard, got {len(slot_runs)} runs"
        )
    for hf_elem, val_elem, count in slot_runs:
        local = values[val_elem : val_elem + count]
        spec = ShardSpec(full_shape=shape, place=int(hf_elem), contributes=True, gather_group=group)
        yield slot_name, local, spec


def iter_quantized_hf_slots(records, quantizer):
    """Quantize HF-coordinate shards (2D, 3D MoE, and RowParallel TP>1 multi-run boxes)."""
    from verl.checkpoint_engine.sharded_p2p_layout import (
        expand_fused_moe_entry,
        index_runs,
        split_indexed_runs_for_expanded,
    )

    for src_name, slots, _dtype_name, counts, indices, values, group in records:
        if indices is None:
            raise NotImplementedError(f"{src_name}: quantized HF export needs indices to find contiguous blocks")
        runs = index_runs(counts, indices)
        for (slot_name, slot_shape), slot_runs in zip(slots, runs, strict=True):
            shape = tuple(int(dim) for dim in slot_shape)
            if len(shape) == 3 and _PACKED_EXPERTS.match(str(slot_name)):
                expanded = expand_fused_moe_entry(str(slot_name), shape, values.dtype)
                active = {sub.name: sub_runs for sub, sub_runs in split_indexed_runs_for_expanded(expanded, slot_runs)}
                for sub in expanded:
                    yield from _emit_2d_hf_slot(
                        sub.name,
                        sub.shape,
                        active.get(sub.name, []),
                        values,
                        group,
                        quantizer,
                    )
            else:
                yield from _emit_2d_hf_slot(slot_name, shape, slot_runs, values, group, quantizer)
        del src_name


def iter_quantized_export(engine, quantizer):
    """HF-coordinate quantized shards when the engine can convert, otherwise identity shards."""
    if hasattr(engine, "get_per_tensor_param_hf_shard"):
        gen, _ = engine.get_per_tensor_param_hf_shard(with_indices=True)
        yield from iter_quantized_hf_slots(gen, quantizer)
        return
    gen, _ = engine.get_per_tensor_param_shard()
    yield from iter_quantized_identity_shards(gen, quantizer)


def _pair_quant_pieces(
    shards: list[tuple[str, torch.Tensor, ShardSpec]],
) -> tuple[dict[str, dict[str, tuple[torch.Tensor, ShardSpec]]], set[str], dict[str, str], dict[str, str]]:
    grouped: dict[str, dict[str, tuple[torch.Tensor, ShardSpec]]] = {}
    q_suffixes: dict[str, str] = {}
    s_suffixes: dict[str, str] = {}
    for name, local, spec in shards:
        if name.endswith(".weight_global_scale") or name.endswith(".input_global_scale"):
            continue
        if name.endswith(".weight_packed"):
            key, kind = name[: -len("weight_packed")], "qdata"
            q_suffixes[key] = "weight_packed"
        elif name.endswith(".weight_scale_inv"):
            key, kind = name[: -len("weight_scale_inv")], "scale"
            s_suffixes[key] = "weight_scale_inv"
        elif name.endswith(".weight_scale"):
            key, kind = name[: -len("weight_scale")], "scale"
            s_suffixes[key] = "weight_scale"
        elif name.endswith(".weight") and (not local.is_floating_point() or local.element_size() == 1):
            key, kind = name[: -len("weight")], "qdata"
            q_suffixes[key] = "weight"
        else:
            continue
        grouped.setdefault(key, {})[kind] = (local, spec)
    paired = {key: parts for key, parts in grouped.items() if "qdata" in parts and "scale" in parts}
    paired_names: set[str] = set()
    for key in paired:
        paired_names.add(f"{key}{q_suffixes[key]}")
        paired_names.add(f"{key}{s_suffixes[key]}")
    return paired, paired_names, q_suffixes, s_suffixes


def _pack_tensor_bytes(tensor: torch.Tensor) -> tuple[str, tuple[int, ...], bytes]:
    cpu = tensor.detach().cpu().contiguous()
    raw = bytes(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return str(cpu.dtype).removeprefix("torch."), tuple(cpu.shape), raw


def _unpack_tensor_bytes(packed: tuple[str, tuple[int, ...], bytes]) -> torch.Tensor:
    dtype_name, shape, raw = packed
    dtype = getattr(torch, dtype_name)
    if not raw:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)


def gather_patches(patches: list[BlockPatch]) -> list[BlockPatch]:
    """Collect every rank's block patches. All ranks must call this."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return patches
    # Serialize tensors as primitive (dtype, shape, bytes) tuples so Megatron's
    # weights_only=True unpickler in all_gather_object never sees torch storages
    # (which fail on UntypedStorage / FP8 / BF16 dtypes).
    payload = [
        (
            patch.name,
            _pack_tensor_bytes(patch.block_ids),
            _pack_tensor_bytes(patch.qdata),
            _pack_tensor_bytes(patch.scales),
            patch.rows,
            patch.blocks_per_row,
            patch.bytes_per_block,
            patch.scale_dtype,
            patch.layout,
            patch.q_suffix,
            patch.s_suffix,
            patch.block_rows,
            patch.cols,
        )
        for patch in patches
    ]
    gathered: list[list[tuple] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    merged: list[BlockPatch] = []
    for part in gathered:
        if part:
            for item in part:
                (
                    name,
                    block_ids_p,
                    qdata_p,
                    scales_p,
                    rows,
                    blocks_per_row,
                    bytes_per_block,
                    scale_dtype,
                    layout,
                    q_suffix,
                    s_suffix,
                    block_rows,
                    cols,
                ) = item
                merged.append(
                    BlockPatch(
                        name=name,
                        block_ids=_unpack_tensor_bytes(block_ids_p),
                        qdata=_unpack_tensor_bytes(qdata_p),
                        scales=_unpack_tensor_bytes(scales_p),
                        rows=rows,
                        blocks_per_row=blocks_per_row,
                        bytes_per_block=bytes_per_block,
                        scale_dtype=scale_dtype,
                        layout=layout,
                        q_suffix=q_suffix,
                        s_suffix=s_suffix,
                        block_rows=block_rows,
                        cols=cols,
                    )
                )
    return merged


def gather_dense_patches(patches: list[DensePatch]) -> list[DensePatch]:
    """Collect every rank's unquantized dense patches. All ranks must call this."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return patches
    payload = [
        (
            patch.name,
            tuple(patch.full_shape),
            _pack_tensor_bytes(patch.indices),
            _pack_tensor_bytes(patch.values),
            patch.total_numel,
        )
        for patch in patches
    ]
    gathered: list[list[tuple] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    merged: list[DensePatch] = []
    for part in gathered:
        if part:
            for name, full_shape, indices_p, values_p, total_numel in part:
                merged.append(
                    DensePatch(
                        name=name,
                        full_shape=tuple(full_shape),
                        indices=_unpack_tensor_bytes(indices_p),
                        values=_unpack_tensor_bytes(values_p),
                        total_numel=total_numel,
                    )
                )
    return merged


def assemble_dense_flush(patches: list[DensePatch]):
    """Pack unquantized element deltas into one ``indices`` flush."""
    from verl.checkpoint_engine.delta_sync.encode import DeltaFlush, checksum

    pos_parts: list[torch.Tensor] = []
    val_parts: list[torch.Tensor] = []
    params: list[dict] = []
    pos_off = 0
    val_off = 0
    for patch in patches:
        idx = patch.indices.detach().cpu().contiguous()
        pos_dtype = torch.int64 if int(torch.tensor(patch.full_shape).prod().item()) >= (1 << 31) else torch.int32
        idx_t = idx.to(pos_dtype)
        pos_b = idx_t.view(torch.uint8)
        vals = patch.values.detach().cpu().contiguous().reshape(-1)
        val_b = vals.view(torch.uint8)
        params.append(
            {
                "name": patch.name,
                "shape": list(patch.full_shape),
                "dtype": str(vals.dtype).replace("torch.", ""),
                "pos_start": pos_off,
                "pos_end": pos_off + int(pos_b.numel()),
                "pos_width": 8 if pos_dtype == torch.int64 else 4,
                "val_start": val_off,
                "val_end": val_off + int(val_b.numel()),
            }
        )
        pos_parts.append(pos_b)
        val_parts.append(val_b)
        pos_off += int(pos_b.numel())
        val_off += int(val_b.numel())
    positions = torch.cat(pos_parts) if pos_parts else torch.empty(0, dtype=torch.uint8)
    values = torch.cat(val_parts) if val_parts else torch.empty(0, dtype=torch.uint8)
    return DeltaFlush(
        encoding="indices",
        params=params,
        positions_cpu=positions,
        values_gpu=values,
        checksum=checksum(positions, values),
    )


def assemble_quant_flush(patches: list[BlockPatch]):
    """Pack changed blocks into one ``quant_blocks`` flush."""
    from verl.checkpoint_engine.delta_sync.encode import DeltaFlush, QuantBlockMeta, checksum

    id_parts: list[torch.Tensor] = []
    payload: list[torch.Tensor] = []
    metas: list[QuantBlockMeta] = []
    id_off = 0
    byte_off = 0
    for patch in patches:
        ids = patch.block_ids.detach().to(torch.int32).cpu().contiguous()
        qbytes = patch.qdata.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
        sbytes = patch.scales.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
        metas.append(
            QuantBlockMeta(
                name=patch.name,
                block_ids_start=id_off,
                block_ids_end=id_off + int(ids.numel()),
                qdata_start=byte_off,
                qdata_end=byte_off + int(qbytes.numel()),
                scale_start=byte_off + int(qbytes.numel()),
                scale_end=byte_off + int(qbytes.numel()) + int(sbytes.numel()),
                rows=patch.rows,
                blocks_per_row=patch.blocks_per_row,
                bytes_per_block=patch.bytes_per_block,
                scale_dtype=patch.scale_dtype,
                layout=patch.layout,
                q_suffix=patch.q_suffix,
                s_suffix=patch.s_suffix,
                block_rows=patch.block_rows,
                cols=patch.cols,
            )
        )
        id_parts.append(ids.view(torch.uint8))
        payload.extend((qbytes, sbytes))
        id_off += int(ids.numel())
        byte_off += int(qbytes.numel()) + int(sbytes.numel())
    positions = torch.cat(id_parts) if id_parts else torch.empty(0, dtype=torch.uint8)
    values = torch.cat(payload) if payload else torch.empty(0, dtype=torch.uint8)
    return DeltaFlush(
        encoding="quant_blocks",
        params=[],
        positions_cpu=positions,
        values_gpu=values,
        checksum=checksum(positions, values),
        blocks=metas,
    )


def _scale_tile_offset(spec_s: ShardSpec) -> tuple[int, int]:
    place = getattr(spec_s, "place", 0)
    if isinstance(place, BlockPlacement):
        return int(place.global_offset[0]), int(place.global_offset[1])
    if isinstance(place, int):
        full_s_cols = int(spec_s.full_shape[1]) if len(spec_s.full_shape) >= 2 else 1
        return (int(place) // full_s_cols, int(place) % full_s_cols) if full_s_cols else (0, 0)
    return 0, 0


def diff_quant_export(shards, snaps: dict, *, layout: str) -> tuple[QuantVote, list[BlockPatch], list[DensePatch]]:
    """Diff paired quantized shards and unquantized floating shards against ``snaps``."""
    vote = QuantVote()
    patches: list[BlockPatch] = []
    dense_patches: list[DensePatch] = []
    listed = list(shards)
    for name, local, spec in listed:
        if not name.endswith(".weight_global_scale") or not getattr(spec, "contributes", True) or local.numel() == 0:
            continue
        key = name[: -len("weight_global_scale")]
        current = local.detach().float().reshape(()).cpu()
        previous = None if snaps.get(key) is None else snaps[key].get("global_scale")
        if previous is not None and not torch.equal(previous, current):
            vote.refresh = True
        snaps.setdefault(key, {})["global_scale"] = current
    paired, paired_names, q_suffixes, s_suffixes = _pair_quant_pieces(listed)
    for key, parts in paired.items():
        qdata, spec_q = parts["qdata"]
        scale, spec_s = parts["scale"]
        if not getattr(spec_q, "contributes", True) or qdata.numel() == 0 or scale.numel() == 0:
            continue
        if qdata.ndim != 2 or scale.ndim != 2 or scale.shape[0] == 0 or scale.shape[-1] == 0:
            vote.aligned = False
            continue
        local_rows, local_cols = int(qdata.shape[0]), int(qdata.shape[1])
        scale_rows, scale_cols = int(scale.shape[0]), int(scale.shape[1])
        if local_rows == scale_rows and local_cols % scale_cols == 0:
            block_rows = 1
            block_cols = local_cols // scale_cols
            width = block_cols
        elif scale_rows == math.ceil(local_rows / 128) and scale_cols == math.ceil(local_cols / 128):
            block_rows = 128
            block_cols = 128
            width = block_rows * block_cols
        else:
            vote.aligned = False
            continue
        snap = snaps.get(key) or {}
        snap_q = snap.get("qdata")
        snap_s = snap.get("scale")
        ids, picked_q, picked_s = diff_packed_blocks(
            qdata,
            scale,
            snap_q,
            snap_s,
            block_rows=block_rows,
            block_cols=block_cols,
        )
        previous_scale = None if snaps.get(key) is None else snaps[key].get("global_scale")
        if block_rows == 1:
            snapped_q = qdata.detach().view(local_rows, scale_cols, width).cpu()
        else:
            pad_r = scale_rows * block_rows - local_rows
            pad_c = scale_cols * block_cols - local_cols
            padded = (
                torch.nn.functional.pad(qdata.detach(), (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else qdata.detach()
            )
            snapped_q = (
                padded.view(scale_rows, block_rows, scale_cols, block_cols).permute(0, 2, 1, 3).contiguous().cpu()
            )
        snaps[key] = {
            "qdata": snapped_q.clone(),
            "scale": scale.detach().to(device="cpu", copy=True),
            "global_scale": previous_scale,
        }
        vote.changed += int(ids.numel())
        vote.total += scale_rows * scale_cols
        if ids.numel():
            r_tile_off, c_tile_off = _scale_tile_offset(spec_s)
            full_rows = int(spec_q.full_shape[0])
            full_cols = int(spec_q.full_shape[1])
            full_tile_cols = int(spec_s.full_shape[1])
            local_br = torch.div(ids.to(torch.int64), scale_cols, rounding_mode="floor")
            local_bc = ids.to(torch.int64) - local_br * scale_cols
            global_ids = ((r_tile_off + local_br) * full_tile_cols + (c_tile_off + local_bc)).to(torch.int32)
            patches.append(
                BlockPatch(
                    name=key,
                    block_ids=global_ids,
                    qdata=picked_q,
                    scales=picked_s,
                    rows=full_rows,
                    blocks_per_row=full_tile_cols,
                    bytes_per_block=width,
                    scale_dtype=str(picked_s.dtype).replace("torch.", ""),
                    layout=layout,
                    q_suffix=q_suffixes[key],
                    s_suffix=s_suffixes[key],
                    block_rows=block_rows,
                    cols=full_cols,
                )
            )
    for name, local, spec in listed:
        if name in paired_names or name.endswith(".weight_global_scale") or name.endswith(".input_global_scale"):
            continue
        if not getattr(spec, "contributes", True) or local.numel() == 0 or not local.is_floating_point():
            continue
        place = getattr(spec, "place", 0)
        if isinstance(place, BlockPlacement):
            place_key = ("block", place.global_offset, place.local_shape)
        elif isinstance(place, int):
            place_key = ("int", place)
        else:
            vote.aligned = False
            continue
        flat = local.detach().reshape(-1)
        flat_cpu = flat.cpu()
        snap_key = (name, place_key)
        prev = snaps.get(snap_key)
        if prev is None or prev.shape != flat_cpu.shape or prev.dtype != flat_cpu.dtype:
            local_idx = torch.arange(flat.numel(), dtype=torch.int64)
        else:
            local_idx = torch.nonzero(flat_cpu != prev, as_tuple=False).reshape(-1)
        snaps[snap_key] = flat_cpu
        if local_idx.numel():
            if isinstance(place, BlockPlacement):
                global_idx = translate_flat_indices(local_idx, place)
            else:
                global_idx = local_idx + place
            dense_patches.append(
                DensePatch(
                    name=name,
                    full_shape=tuple(int(d) for d in spec.full_shape),
                    indices=global_idx,
                    values=flat[local_idx.to(device=flat.device)],
                    total_numel=int(flat.numel()),
                )
            )
    return vote, patches, dense_patches


def _changed_flat_indices(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Return 1-D int64 indices whose raw byte representation differs between ``current`` and ``previous``."""
    itemsize = current.element_size()
    cur_u8 = current.contiguous().view(torch.uint8)
    prev_u8 = previous.contiguous().view(torch.uint8)
    if itemsize == 1:
        changed = cur_u8 != prev_u8
    else:
        changed = (cur_u8.view(-1, itemsize) != prev_u8.view(-1, itemsize)).any(dim=-1)
    return torch.nonzero(changed, as_tuple=False).reshape(-1)


def diff_quant_elements(shards, snaps: dict) -> tuple[QuantVote, list[DensePatch]]:
    """Element-level byte-exact diff over quantized and unquantized shards.

    Avoids inflating 128x128 FP8_BLOCK tiles (16,384 elements/block) to 100% refresh when
    only a small fraction of elements change; suited for element-scatter receivers like
    ``vllm_sparse_nccl``.
    """
    vote = QuantVote()
    patches: list[DensePatch] = []
    for name, local, spec in shards:
        if not getattr(spec, "contributes", True) or local.numel() == 0:
            continue
        if name.endswith(".weight_global_scale"):
            key = name[: -len("weight_global_scale")]
            current_gs = local.detach().float().reshape(()).cpu()
            prev_gs = snaps.get(("global_scale", key))
            if prev_gs is not None and not torch.equal(prev_gs, current_gs):
                vote.refresh = True
            snaps[("global_scale", key)] = current_gs
        place = getattr(spec, "place", 0)
        if isinstance(place, BlockPlacement):
            place_key: tuple = ("block", place.global_offset, place.local_shape)
        elif isinstance(place, int):
            place_key = ("int", place)
        else:
            vote.aligned = False
            continue
        flat = local.detach().contiguous().reshape(-1)
        flat_cpu = flat.to(device="cpu", copy=True)
        snap_key = (name, place_key)
        prev = snaps.get(snap_key)
        if prev is None or prev.shape != flat_cpu.shape or prev.dtype != flat_cpu.dtype:
            local_idx = torch.arange(flat_cpu.numel(), dtype=torch.int64)
        else:
            local_idx = _changed_flat_indices(flat_cpu, prev)
        snaps[snap_key] = flat_cpu
        vote.changed += int(local_idx.numel())
        vote.total += int(flat_cpu.numel())
        if local_idx.numel():
            if isinstance(place, BlockPlacement):
                global_idx = translate_flat_indices(local_idx, place)
            else:
                global_idx = local_idx + place
            patches.append(
                DensePatch(
                    name=name,
                    full_shape=tuple(int(d) for d in spec.full_shape),
                    indices=global_idx,
                    values=flat[local_idx.to(device=flat.device)],
                    total_numel=int(flat_cpu.numel()),
                )
            )
    return vote, patches


def diff_quant_shards(shards, snaps: dict, *, layout: str) -> tuple[QuantVote, list[BlockPatch]]:
    """Diff paired packed/scale shards. ``snaps`` is updated to the current blocks."""
    vote, patches, _dense = diff_quant_export(shards, snaps, layout=layout)
    return vote, patches

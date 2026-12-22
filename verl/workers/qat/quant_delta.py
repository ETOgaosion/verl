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

from dataclasses import dataclass

import torch

from verl.workers.engine.spec import ShardSpec

_BLOCK_DELTA_PRESETS = {"MXFP4", "MXFP8", "NVFP4"}
_REFRESH_RATIO = 0.75


@dataclass(frozen=True)
class QuantPiece:
    """One quantized tensor owned by this rank, addressed as a flat row slice of ``full_shape``."""

    name: str
    local: torch.Tensor
    full_shape: tuple[int, ...]
    row_offset: int
    contributes: bool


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


@dataclass
class DensePatch:
    name: str
    full_shape: tuple[int, ...]
    indices: torch.Tensor
    values: torch.Tensor
    total_numel: int = 0


def shard_keeps_blocks(local_shape: tuple[int, ...], global_offset: tuple[int, ...], block: tuple[int, ...]) -> bool:
    """True when this shard's box starts and ends on block boundaries in every dim."""
    if len(local_shape) != len(block) or len(global_offset) != len(block):
        return False
    for size, offset, step in zip(local_shape, global_offset, block, strict=True):
        if step <= 0 or size < 0 or offset < 0:
            return False
        if size == 0:
            continue
        if offset % step or size % step:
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return changed ``(block_ids, qdata_blocks, scales)`` and update the snapshots in place.

    ``qdata`` is ``[rows, blocks, bytes_per_block]`` or ``[rows, packed_cols]`` with
    ``packed_cols`` divisible by ``scale.shape[-1]``. ``scale`` is ``[rows, blocks]``.
    A missing snapshot treats every block as changed.
    """
    if qdata.ndim == 2:
        blocks = int(scale.shape[-1])
        if blocks == 0 or qdata.shape[-1] % blocks:
            raise ValueError(f"packed cols {qdata.shape[-1]} are not divisible by {blocks} blocks")
        qdata = qdata.view(qdata.shape[0], blocks, qdata.shape[-1] // blocks)
        if snap_qdata is not None and snap_qdata.ndim == 2:
            snap_qdata = snap_qdata.view_as(qdata)
    rows, blocks, width = qdata.shape
    scale = scale.reshape(rows, blocks)
    if snap_qdata is None or snap_scale is None or snap_qdata.shape != qdata.shape or snap_scale.shape != scale.shape:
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
    return ShardSpec(
        full_shape=tuple(piece.full_shape),
        place=int(piece.row_offset) * trailing,
        contributes=piece.contributes and piece.local.numel() > 0,
        gather_group=gather_group,
    )


def _layout_pieces(name: str, full_shape: tuple[int, ...], preset: str, device, row_offset: int, local_rows: int):
    rows, cols = int(full_shape[0]), int(full_shape[1])
    prefix = name[: -len("weight")] if name.endswith(".weight") else name
    if preset == "MXFP4":
        specs = (
            (f"{prefix}weight_packed", (rows, cols // 2), torch.uint8, cols // 2),
            (f"{prefix}weight_scale", (rows, cols // 32), torch.uint8, cols // 32),
        )
    elif preset == "MXFP8":
        specs = (
            (f"{prefix}weight", (rows, cols), torch.float8_e4m3fn, cols),
            (f"{prefix}weight_scale", (rows, cols // 32), torch.uint8, cols // 32),
        )
    elif preset == "FP8_BLOCK":
        specs = (
            (f"{prefix}weight", (rows, cols), torch.float8_e4m3fn, cols),
            (f"{prefix}weight_scale", (rows // 128, cols // 128), torch.float32, cols // 128),
        )
    elif preset == "NVFP4":
        specs = (
            (f"{prefix}weight_packed", (rows, cols // 2), torch.uint8, cols // 2),
            (f"{prefix}weight_scale", (rows, cols // 16), torch.float8_e4m3fn, cols // 16),
            (f"{prefix}weight_global_scale", (1,), torch.float32, 1),
            (f"{prefix}input_global_scale", (1,), torch.float32, 1),
        )
    else:
        raise NotImplementedError(f"no quantized shard layout for preset {preset}")
    pieces = []
    for qname, shape, dtype, _width in specs:
        scalar = shape == (1,)
        scale_rows = preset == "FP8_BLOCK" and qname.endswith("weight_scale")
        if scalar:
            local_shape = (1,)
            piece_row = 0
        elif scale_rows:
            local_shape = (local_rows // 128, shape[1])
            piece_row = row_offset // 128
        else:
            local_shape = (local_rows, *shape[1:])
            piece_row = row_offset
        local = torch.empty(local_shape, dtype=dtype, device=device)
        contributes = (not scalar and local_rows > 0) or (scalar and row_offset == 0)
        pieces.append(
            QuantPiece(
                name=qname,
                local=local,
                full_shape=shape,
                row_offset=piece_row,
                contributes=contributes,
            )
        )
    return pieces


def _quantize_matrix(preset: str, matrix: torch.Tensor, global_scale: torch.Tensor | None) -> dict[str, torch.Tensor]:
    if matrix.shape[0] == 0:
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


def _row_view(local: torch.Tensor, full_shape: tuple[int, ...]) -> tuple[torch.Tensor, int, int]:
    if len(full_shape) != 2:
        raise NotImplementedError(f"quantized shard export supports 2D weights, got {full_shape}")
    cols = int(full_shape[1])
    if local.numel() % cols:
        raise NotImplementedError(f"local shard of {full_shape} is not a whole-row slice")
    rows = int(local.numel() // cols)
    return local.view(rows, cols), rows, cols


def _is_non_master_replicated(group) -> bool:
    import torch.distributed as dist

    return group is None and dist.is_available() and dist.is_initialized() and dist.get_rank() != 0


def iter_quantized_identity_shards(gen, quantizer):
    """Quantize flat-contiguous BF16 shards into the rollout's packed tensors."""
    for name, local, spec in gen:
        local = local.detach()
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
            continue
        cols = int(full_shape[1])
        if not getattr(spec, "contributes", True):
            matrix = local.new_empty((0, cols))
            local_rows = 0
        else:
            matrix, local_rows, cols = _row_view(local, full_shape)
        preset = _preset_of_weight(quantizer, name, matrix if matrix.numel() else matrix.to(dtype=local.dtype))
        if preset is None:
            yield name, local, spec
            continue
        place = spec.place
        if place is None:
            row_offset = 0
            offset = (0, 0)
            local_shape = (local_rows, cols)
        elif isinstance(place, int):
            row_offset = int(place) // cols
            offset = (row_offset, 0)
            local_shape = (local_rows, cols)
        else:
            row_offset = int(place.global_offset[0])
            offset = tuple(int(v) for v in place.global_offset)
            local_shape = tuple(int(v) for v in place.local_shape)
        block = {"MXFP4": (1, 32), "MXFP8": (1, 32), "NVFP4": (1, 16), "FP8_BLOCK": (128, 128)}[preset]
        aligned = shard_keeps_blocks(local_shape, offset, block) and cols % block[1] == 0
        if preset == "FP8_BLOCK":
            aligned = aligned and full_shape[0] % 128 == 0
        vote_aligned = aligned or local_rows == 0
        if not vote_aligned:
            raise NotImplementedError(
                f"{name}: local shard {local_shape} at {offset} does not cover whole {block} blocks; "
                "refusing to quantize a partial block"
            )
        global_scale = None
        if preset == "NVFP4":
            from verl.workers.qat.kernel.nvfp4 import nvfp4_global_scale

            amax = matrix.float().abs().amax() if matrix.numel() else matrix.new_zeros((), dtype=torch.float32)
            amax = _reduce_amax(amax.float().reshape(1)).clamp_min(1e-8)
            # Same reciprocal convention as nvfp4_global_scale, but from the reduced amax.
            global_scale = nvfp4_global_scale(amax.reshape(1))
        produced = _quantize_matrix(preset, matrix, global_scale) if local_rows else {}
        for piece in _layout_pieces(name, full_shape, preset, local.device, row_offset, local_rows):
            key = piece.name.split(".")[-1]
            # weight_packed / weight_scale / weight_global_scale / input_global_scale / weight
            if key == "weight" and preset == "MXFP8":
                key = "weight"
            value = produced.get(key)
            if value is not None and not (piece.full_shape == (1,)):
                piece = QuantPiece(
                    name=piece.name,
                    local=value,
                    full_shape=piece.full_shape,
                    row_offset=piece.row_offset,
                    contributes=piece.contributes,
                )
            elif value is not None:
                piece = QuantPiece(
                    name=piece.name,
                    local=value.reshape(1),
                    full_shape=piece.full_shape,
                    row_offset=0,
                    contributes=piece.contributes,
                )
            yield piece.name, piece.local, _piece_spec(piece, group)


def iter_quantized_hf_slots(records, quantizer):
    """Quantize HF-coordinate shards that are one contiguous row block. Multi-run slots raise."""
    from verl.checkpoint_engine.sharded_p2p_layout import index_runs

    for src_name, slots, _dtype_name, counts, indices, values, group in records:
        if indices is None:
            raise NotImplementedError(f"{src_name}: quantized HF export needs indices to find contiguous blocks")
        runs = index_runs(counts, indices)
        cursor_ok = True
        for (slot_name, slot_shape), slot_runs in zip(slots, runs, strict=True):
            if len(slot_runs) > 1:
                cursor_ok = False
                break
            if len(slot_runs) == 1:
                hf_elem, _value_elem, count = slot_runs[0]
                if hf_elem != 0 and count != int(torch.tensor(slot_shape).prod().item()):
                    # a partial run is usable only when it is a prefix of whole rows; checked below
                    pass
            del slot_name
        if not cursor_ok:
            raise NotImplementedError(
                f"{src_name}: quantized export requires one contiguous HF run per slot; "
                "scattered runs fall back to raw_dense, which is not wired for this shard"
            )
        for (slot_name, slot_shape), slot_runs in zip(slots, runs, strict=True):
            shape = tuple(int(dim) for dim in slot_shape)
            if not slot_runs or _is_non_master_replicated(group):
                local = values.new_empty(0)
                spec = ShardSpec(full_shape=shape, place=0, contributes=False, gather_group=group)
                if str(slot_name).endswith(".weight") and len(shape) == 2:
                    yield from iter_quantized_identity_shards([(slot_name, local, spec)], quantizer)
                else:
                    yield slot_name, local, spec
                continue
            hf_elem, value_elem, count = slot_runs[0]
            local = values[value_elem : value_elem + count]
            spec = ShardSpec(full_shape=shape, place=int(hf_elem), contributes=True, gather_group=group)
            if str(slot_name).endswith(".weight") and len(shape) == 2:
                yield from iter_quantized_identity_shards([(slot_name, local, spec)], quantizer)
            else:
                yield slot_name, local, spec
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
) -> tuple[dict[str, dict[str, tuple[torch.Tensor, ShardSpec]]], set[str], dict[str, str]]:
    grouped: dict[str, dict[str, tuple[torch.Tensor, ShardSpec]]] = {}
    q_suffixes: dict[str, str] = {}
    for name, local, spec in shards:
        if name.endswith(".weight_global_scale") or name.endswith(".input_global_scale"):
            continue
        if name.endswith(".weight_packed"):
            key, kind = name[: -len("weight_packed")], "qdata"
            q_suffixes[key] = "weight_packed"
        elif name.endswith(".weight_scale"):
            key, kind = name[: -len("weight_scale")], "scale"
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
        paired_names.add(f"{key}weight_scale")
    return paired, paired_names, q_suffixes


def gather_patches(patches: list[BlockPatch]) -> list[BlockPatch]:
    """Collect every rank's block patches. All ranks must call this."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return patches
    payload = [
        BlockPatch(
            name=patch.name,
            block_ids=patch.block_ids.detach().cpu(),
            qdata=patch.qdata.detach().cpu(),
            scales=patch.scales.detach().cpu(),
            rows=patch.rows,
            blocks_per_row=patch.blocks_per_row,
            bytes_per_block=patch.bytes_per_block,
            scale_dtype=patch.scale_dtype,
            layout=patch.layout,
            q_suffix=patch.q_suffix,
        )
        for patch in patches
    ]
    gathered: list[list[BlockPatch] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    merged: list[BlockPatch] = []
    for part in gathered:
        if part:
            merged.extend(part)
    return merged


def gather_dense_patches(patches: list[DensePatch]) -> list[DensePatch]:
    """Collect every rank's unquantized dense patches. All ranks must call this."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return patches
    payload = [
        DensePatch(
            name=patch.name,
            full_shape=patch.full_shape,
            indices=patch.indices.detach().cpu(),
            values=patch.values.detach().cpu(),
            total_numel=patch.total_numel,
        )
        for patch in patches
    ]
    gathered: list[list[DensePatch] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    merged: list[DensePatch] = []
    for part in gathered:
        if part:
            merged.extend(part)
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
    paired, paired_names, q_suffixes = _pair_quant_pieces(listed)
    for key, parts in paired.items():
        qdata, spec_q = parts["qdata"]
        scale, _spec_s = parts["scale"]
        if qdata.ndim != 2 or scale.ndim != 2 or qdata.shape[0] != scale.shape[0] or scale.shape[-1] == 0:
            vote.aligned = False
            continue
        if qdata.shape[-1] % scale.shape[-1]:
            vote.aligned = False
            continue
        blocks = int(scale.shape[-1])
        width = int(qdata.shape[-1] // blocks)
        snap = snaps.get(key) or {}
        snap_q = snap.get("qdata")
        snap_s = snap.get("scale")
        ids, picked_q, picked_s = diff_packed_blocks(qdata, scale, snap_q, snap_s)
        previous_scale = None if snaps.get(key) is None else snaps[key].get("global_scale")
        snaps[key] = {
            "qdata": qdata.detach().view(qdata.shape[0], blocks, width).cpu(),
            "scale": scale.detach().cpu(),
            "global_scale": previous_scale,
        }
        vote.changed += int(ids.numel())
        vote.total += int(qdata.shape[0] * blocks)
        if ids.numel():
            place = getattr(spec_q, "place", 0)
            row_offset = int(place) // int(qdata.shape[1]) if isinstance(place, int) and qdata.shape[1] else 0
            full_rows = int(spec_q.full_shape[0])
            patches.append(
                BlockPatch(
                    name=key,
                    block_ids=ids + row_offset * blocks,
                    qdata=picked_q,
                    scales=picked_s,
                    rows=full_rows,
                    blocks_per_row=blocks,
                    bytes_per_block=width,
                    scale_dtype=str(picked_s.dtype).replace("torch.", ""),
                    layout=layout,
                    q_suffix=q_suffixes[key],
                )
            )
    for name, local, spec in listed:
        if name in paired_names or name.endswith(".weight_global_scale") or name.endswith(".input_global_scale"):
            continue
        if not getattr(spec, "contributes", True) or local.numel() == 0 or not local.is_floating_point():
            continue
        place = getattr(spec, "place", 0)
        if not isinstance(place, int):
            vote.aligned = False
            continue
        flat = local.detach().reshape(-1)
        flat_cpu = flat.cpu()
        prev = snaps.get(name)
        if prev is None or prev.shape != flat_cpu.shape or prev.dtype != flat_cpu.dtype:
            local_idx = torch.arange(flat.numel(), dtype=torch.int64)
        else:
            local_idx = torch.nonzero(flat_cpu != prev, as_tuple=False).reshape(-1)
        snaps[name] = flat_cpu
        if local_idx.numel():
            dense_patches.append(
                DensePatch(
                    name=name,
                    full_shape=tuple(int(d) for d in spec.full_shape),
                    indices=local_idx + place,
                    values=flat[local_idx.to(device=flat.device)],
                    total_numel=int(flat.numel()),
                )
            )
    return vote, patches, dense_patches


def diff_quant_shards(shards, snaps: dict, *, layout: str) -> tuple[QuantVote, list[BlockPatch]]:
    """Diff paired packed/scale shards. ``snaps`` is updated to the current blocks."""
    vote, patches, _dense = diff_quant_export(shards, snaps, layout=layout)
    return vote, patches

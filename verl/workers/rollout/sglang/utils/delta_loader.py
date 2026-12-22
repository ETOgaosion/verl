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
"""In-process sparse delta apply for SGLang, loaded via ``--custom-weight-loader``.

SGLang's ``update_weights_from_tensor`` supports pluggable loaders: when the
request's ``load_format`` names an import path registered in
``--custom-weight-loader``, SGLang ``dynamic_import``s it **inside every TP
worker process** and calls ``loader(model, named_tensors)``. That is exactly
the hook a sparse delta needs: the delta payload is decoded and applied *in
place* onto SGLang's live weights (masked overwrite of only the changed
positions), so the receiver never stages a full-model mirror anywhere —
peak memory is one decode chunk, independent of model size — and no SGLang
fork or patch is required.

Wire contract (what the delta checkpoint engine sends per flush):

* ``__delta_spec__`` — uint8 tensor holding a JSON manifest
  ``{"encoding", "params": [DeltaParam-dict...], "checksum"}``.
* ``__positions__`` — uint8 blob of packed positions (per-param slices are
  byte offsets ``pos_start:pos_end``; ``pos_width`` selects int32 or int64
  absolute positions).
* ``__values__``  — the changed values in the flush's (uniform) dtype;
  per-param slices are element offsets ``val_start:val_end``.

Register at server launch (verl config)::

    +actor_rollout_ref.rollout.engine_kwargs.sglang.custom_weight_loader='["verl.workers.rollout.sglang.utils.delta_loader.apply_delta"]'
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)

# Cap on the densified tensors handed to one model.load_weights call, matching
# SGLang's own delta-apply chunking default.
CHUNK_BYTES = 512 << 20

# Import path callers pass as both --custom-weight-loader and load_format.
LOADER_FQN = "verl.workers.rollout.sglang.utils.delta_loader.apply_delta"


def apply_delta(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Decode one sparse delta flush and masked-apply it onto ``model`` in place."""
    from verl.checkpoint_engine.delta_sync.encode import checksum as _checksum

    tensors = dict(named_tensors)
    spec = json.loads(bytes(tensors["__delta_spec__"].cpu().numpy().tobytes()).decode())
    values = tensors["__values__"]
    positions = tensors.get("__positions__")
    if positions is None:  # values-only flush (the seed) carries no positions
        positions = torch.empty(0, dtype=torch.uint8, device=values.device)

    got = _checksum(positions, values)
    if got != int(spec["checksum"]):
        raise RuntimeError(
            f"delta checksum mismatch in sglang loader: got {got}, expected {spec['checksum']}; "
            "indicates corruption between sender encode and receiver apply"
        )

    if spec["encoding"] in {"dense", "raw_dense"}:
        if spec.get("verify"):
            _verify_dense(model, spec["params"], values, bool(spec.get("is_last")))
            return
        _apply_dense(model, spec["params"], values)
        _prime_origin_from_dense(model, spec["params"], values)
        return

    if spec["encoding"] == "quant_blocks":
        _apply_quant_blocks(model, spec, positions, values)
        return

    encoding = spec["encoding"]
    with _masked_copy():
        chunk: list[tuple[str, torch.Tensor]] = []
        chunk_bytes = 0
        for p in spec["params"]:
            t = _decode_one(encoding, positions, values, p)
            nbytes = t.numel() * t.element_size()
            if chunk and chunk_bytes + nbytes > CHUNK_BYTES:
                model.load_weights(chunk)
                chunk, chunk_bytes = [], 0
            chunk.append((p["name"], t))
            chunk_bytes += nbytes
        if chunk:
            model.load_weights(chunk)


def _apply_dense(model: torch.nn.Module, params: list[dict], values: torch.Tensor) -> None:
    """Apply a dense (full-coverage) flush: plain chunked load, no masking needed."""
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for p in params:
        dtype = getattr(torch, p["dtype"])
        t = values[p["val_start"] : p["val_end"]].to(dtype).view(p["shape"])
        nbytes = t.numel() * t.element_size()
        if chunk and chunk_bytes + nbytes > CHUNK_BYTES:
            model.load_weights(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((p["name"], t))
        chunk_bytes += nbytes
    if chunk:
        model.load_weights(chunk)


def _prime_origin_from_dense(model: torch.nn.Module, params: list[dict], values: torch.Tensor) -> None:
    """Keep a CPU copy of canonical packed weights so later block updates have a base."""
    from verl.workers.rollout.origin_store import origin_store_of

    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for param in params:
        name = param["name"]
        tensor = values[param["val_start"] : param["val_end"]].to(getattr(torch, param["dtype"])).view(param["shape"])
        if name.endswith(".weight_global_scale") or name.endswith(".input_global_scale"):
            continue
        if name.endswith(".weight_packed"):
            grouped.setdefault(name[: -len("weight_packed")], {})["qdata"] = tensor
        elif name.endswith(".weight_scale_inv"):
            grouped.setdefault(name[: -len("weight_scale_inv")], {})["scale"] = tensor
        elif name.endswith(".weight_scale"):
            grouped.setdefault(name[: -len("weight_scale")], {})["scale"] = tensor
        elif name.endswith(".weight") and (not tensor.is_floating_point() or tensor.element_size() == 1):
            grouped.setdefault(name[: -len("weight")], {})["qdata"] = tensor
    store = origin_store_of(model)
    for prefix, parts in grouped.items():
        if "qdata" in parts and "scale" in parts:
            store.prime(prefix, parts["qdata"], parts["scale"])


def _live_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    named: dict[str, torch.Tensor] = {}
    named.update(dict(model.named_parameters()))
    named.update(dict(model.named_buffers()))
    return named


def _apply_quant_blocks(model: torch.nn.Module, spec: dict, positions: torch.Tensor, values: torch.Tensor) -> None:
    """Apply changed quantized blocks either in place or via the CPU origin shard."""
    from verl.workers.qat.kernel.quant_scatter import scatter_quant_blocks_
    from verl.workers.rollout.origin_store import origin_store_of

    if positions.numel() % 4:
        raise ValueError("quant_blocks positions are not a whole number of uint32 block ids")
    block_ids = positions.view(torch.int32)
    store = origin_store_of(model)
    live = _live_tensors(model)
    origin_used = False
    for block in spec.get("blocks") or []:
        ids = block_ids[block["block_ids_start"] : block["block_ids_end"]].to(torch.int64)
        qdata = values[block["qdata_start"] : block["qdata_end"]].view(-1, block["bytes_per_block"])
        scales = values[block["scale_start"] : block["scale_end"]].view(getattr(torch, block["scale_dtype"]))
        prefix = block["name"]
        if block["layout"] == "canonical":
            q_suffix = block.get("q_suffix", "weight_packed")
            s_suffix = block.get("s_suffix", "weight_scale")
            packed_name = prefix if prefix.endswith("weight") else f"{prefix}{q_suffix}"
            scale_name = f"{prefix}{s_suffix}"
            if packed_name not in live or scale_name not in live:
                raise KeyError(f"canonical quant block update could not find {packed_name} and {scale_name}")
            scatter_quant_blocks_(
                live[packed_name],
                live[scale_name],
                ids,
                qdata,
                scales,
                blocks_per_row=block["blocks_per_row"],
                block_rows=block.get("block_rows", 1),
                cols=block.get("cols", 0),
            )
            continue
        origin_used = True
        if prefix not in store._params:
            raise KeyError(f"origin store is missing {prefix}; the dense seed did not prime it")
        store.apply_blocks(
            prefix,
            ids,
            qdata,
            scales,
            rows=block["rows"],
            blocks_per_row=block["blocks_per_row"],
            bytes_per_block=block["bytes_per_block"],
            block_rows=block.get("block_rows", 1),
            cols=block.get("cols", 0),
        )
    if origin_used:
        _refit_dirty_origin(model, store)


def _refit_dirty_origin(model: torch.nn.Module, store) -> None:
    """Reprocess only dirty MXFP4 modules when SGLang staged them; otherwise keep the CPU shard."""
    dirty = set(store.dirty_names())
    if not dirty:
        return
    from verl.workers.rollout.sglang.patch.fp4_refit_patch import (
        reprocess_mxfp4_moe_layers,
        restore_mxfp4_live,
        stage_mxfp4_moe_params,
    )

    try:
        staged = stage_mxfp4_moe_params(model)
    except NotImplementedError:
        return
    if not staged:
        return
    dirty_staged = []
    clean = []
    for item in staged:
        module_name = item[0]
        prefixes = [prefix.rstrip(".") for prefix in dirty]
        if any(module_name.startswith(prefix) or prefix.startswith(module_name) for prefix in prefixes):
            if _copy_origin_into_staged(item, store, prefixes):
                dirty_staged.append(item)
                continue
        clean.append(item)
    restore_mxfp4_live(clean)
    if dirty_staged:
        reprocess_mxfp4_moe_layers(dirty_staged)
        store.clear_dirty()


def _copy_origin_into_staged(item, store, prefixes: list[str]) -> bool:
    """Copy a dirty canonical shard into staged storage when the numel matches."""
    _name, module, params, _derived = item
    copied = False
    for prefix in prefixes:
        if prefix not in store._params:
            continue
        rec = store.get(prefix)
        for pname, (param, _live, staging) in params.items():
            if not pname.endswith("weight"):
                continue
            target = staging if isinstance(staging, torch.Tensor) else param.data
            if target.numel() != rec["qdata"].numel():
                continue
            target.view(rec["qdata"].shape).copy_(rec["qdata"].to(device=target.device, dtype=target.dtype))
            copied = True
            break
    return copied


_VERIFY_STATS: dict = {"params": 0, "pieces": []}


def _verify_dense(model: torch.nn.Module, params: list[dict], values: torch.Tensor, is_last: bool) -> None:
    """State-equivalence sweep, phrased as an IDEMPOTENCE check: replaying the
    trainer's FULL current weights onto an in-sync server must be a no-op. For
    each parameter we snapshot every ``copy_`` destination (the exact internal
    slices sglang's own ``load_weights`` name-mapping resolves) BEFORE the
    load, run the real load path -- including multi-stage loaders that first
    write raw values and then transform in place (e.g. mamba's
    ``A = -exp(A_log)`` composed loader) -- and bit-compare the post-load state
    against the snapshot. Any changed element means the server's
    delta-accumulated state disagreed with the trainer's; that fails loud.
    Comparing per copy_ call instead would false-positive on every
    transform-loaded param (raw-vs-transformed at each stage)."""
    orig_copy = torch.Tensor.copy_

    by_param = _VERIFY_STATS.setdefault("by_param", {})
    for p in params:
        touched: dict = {}

        def snap_then_copy_(self: torch.Tensor, src: torch.Tensor, *args, _touched=touched, **kwargs) -> torch.Tensor:
            key = (self.data_ptr(), self.numel(), self.dtype)
            if key not in _touched:
                _touched[key] = (self, self.detach().clone())
            return orig_copy(self, src, *args, **kwargs)

        torch.Tensor.copy_ = snap_then_copy_
        try:
            _apply_dense(model, [p], values)
        finally:
            torch.Tensor.copy_ = orig_copy
        bad = 0
        for dst, pre in touched.values():
            if dst.is_floating_point() and dst.element_size() == 2:
                bad += int((dst.view(torch.int16) != pre.view(torch.int16)).sum())
            else:
                bad += int((dst != pre).sum())
        if bad:
            by_param[p["name"]] = by_param.get(p["name"], 0) + bad
        _VERIFY_STATS["pieces"].append(bad)
    _VERIFY_STATS["params"] += len(params)
    if is_last:
        total = sum(_VERIFY_STATS["pieces"])
        n = _VERIFY_STATS["params"]
        _VERIFY_STATS["params"] = 0
        _VERIFY_STATS["pieces"] = []
        offenders = _VERIFY_STATS.pop("by_param", {})
        top = sorted(offenders.items(), key=lambda kv: -kv[1])[:12]
        logger.warning("DELTA-VERIFY sweep: params=%d mismatch_elems=%d offenders=%s", n, total, top)
        if total:
            raise RuntimeError(
                f"delta state verification FAILED: {total} elements differ between the "
                f"server's delta-accumulated weights and the trainer's full export; "
                f"top offenders: {top}"
            )


def _decode_indices(positions: torch.Tensor, p: dict) -> torch.Tensor:
    """Reinterpret the packed positions without narrowing a large HF slot."""
    width = p.get("pos_width", 4)
    if width not in (4, 8):
        raise ValueError(f"unsupported delta position width: {width}")
    pos_b = positions[p["pos_start"] : p["pos_end"]]
    # An odd count of int32 positions can precede an int64 piece. A contiguous
    # slice can still have a storage offset unsuitable for view(dtype).
    if pos_b.storage_offset() % width:
        pos_b = pos_b.clone()
    return pos_b.view(torch.int64 if width == 8 else torch.int32).long()


def _decode_one(encoding: str, positions: torch.Tensor, values: torch.Tensor, p: dict) -> torch.Tensor:
    """Densify one param's sparse delta into a full-shape NaN-masked tensor."""
    numel = math.prod(p["shape"])
    dtype = getattr(torch, p["dtype"])
    flat = torch.full((numel,), float("nan"), dtype=dtype, device=values.device)
    vals = values[p["val_start"] : p["val_end"]]
    if vals.numel() == 0:
        return flat.view(p["shape"])

    if encoding == "indices":
        idx = _decode_indices(positions, p)
    else:
        raise ValueError(f"unsupported delta encoding: {encoding!r}")

    flat.index_copy_(0, idx, vals.to(dtype))
    return flat.view(p["shape"])


@contextmanager
def _masked_copy() -> Iterator[None]:
    """Temporarily make ``Tensor.copy_`` skip NaN positions in the source.

    SGLang's per-model ``load_weights`` ultimately lands on ``param.copy_(loaded)``
    (possibly on a narrowed TP slice). Under this context a NaN-masked source
    overwrites only the changed positions; fully dense sources (e.g. the first
    full-seed flush) take the original fast path untouched.
    """
    orig_copy = torch.Tensor.copy_

    def masked_copy_(self: torch.Tensor, src: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Sync-free masked overwrite: boolean advanced indexing (and a
        # ``mask.all()`` early-out) would force a device->host sync per
        # parameter -- ruinous for MoE flushes carrying >10k per-expert
        # entries. ``torch.where`` keeps everything on-stream; a NaN-free
        # (dense) source degenerates to a plain copy.
        if isinstance(src, torch.Tensor) and src.is_floating_point() and self.shape == src.shape:
            cast = src.to(self.dtype)
            return orig_copy(self, torch.where(torch.isnan(cast), self, cast))
        return orig_copy(self, src, *args, **kwargs)

    torch.Tensor.copy_ = masked_copy_
    try:
        yield
    finally:
        torch.Tensor.copy_ = orig_copy

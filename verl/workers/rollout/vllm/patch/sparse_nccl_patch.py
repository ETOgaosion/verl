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
"""Workarounds for vLLM SparseNCCLWeightTransferEngine on FP8_BLOCK / quantized models."""

from __future__ import annotations

import functools
import math
from collections import defaultdict, deque
from collections.abc import Iterable
from typing import Any

import torch

_SPARSE_NCCL_PATCHED = False


def _layout(t: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int]:
    return tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset()


def _as_uint8_view(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy uint8 view for any 1-byte tensor, including non-contiguous strided slices."""
    if t.dtype == torch.uint8:
        return t
    out = torch.empty((), dtype=torch.uint8, device=t.device)
    return out.set_(t.untyped_storage(), t.storage_offset(), t.shape, t.stride())


def _supports_nan_mask(dtype: torch.dtype) -> bool:
    return dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    )


def _index_copy_safe(flat: torch.Tensor, indices: torch.Tensor, values: torch.Tensor) -> None:
    """Copy ``values`` into ``flat`` at ``indices``; works around missing CUDA float8 index_copy_."""
    idx = indices.to(device=flat.device, dtype=torch.long)
    vals = values.to(dtype=flat.dtype, device=flat.device)
    if flat.dtype.itemsize == 1:
        _as_uint8_view(flat).index_copy_(0, idx, _as_uint8_view(vals.contiguous()))
    else:
        flat.index_copy_(0, idx, vals)


def _is_quantized_method(method: Any) -> bool:
    """True for quant methods whose PWAL mutates or repacks weights away from checkpoint layout."""
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    while isinstance(inner := getattr(method, "quant_method", None), QuantizeMethodBase):
        method = inner
    return isinstance(method, QuantizeMethodBase) and not isinstance(
        method,
        UnquantizedLinearMethod | UnquantizedEmbeddingMethod | UnquantizedFusedMoEMethod | BaseKVCacheMethod,
    )


def _iter_owned_module_tensors(module: torch.nn.Module) -> Iterable[torch.Tensor]:
    seen: set[int] = set()
    persistent = ((n, b) for n, b in module._buffers.items() if n not in module._non_persistent_buffers_set)
    for _, t in [*module._parameters.items(), *persistent]:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        yield t


class _SparseQuantReloadState:
    """Per-round checkpoint-layout staging and CPU shadow state for quantized SparseNCCL updates.

    vLLM's DeepGEMM FP8_BLOCK PWAL requantizes weights to UE8M0 in-place and packs
    float32 scales into TMA-aligned int32 buffers, destroying the original checkpoint
    representation needed by partial (sparse) delta updates. This state stages quantized
    parameters back to their checkpoint layout during ``start_weight_update``, restores
    unchanged slices from rank-local CPU shadows on first write, and re-runs PWAL only on
    modules touched during the round (restoring untouched runtime views with zero copy).
    """

    def __init__(
        self,
        shadows: dict[int, torch.Tensor],
        runtime_layouts: dict[int, tuple[torch.Tensor, tuple, dict[str, Any]]],
        ptr_to_params: dict[int, list[tuple[torch.nn.Module, torch.Tensor]]],
        mod_params: dict[int, list[torch.Tensor]],
        param_to_mod: dict[int, torch.nn.Module],
    ) -> None:
        self.shadows = shadows
        self.runtime_layouts = runtime_layouts
        self.ptr_to_params = ptr_to_params
        self.mod_params = mod_params
        self.param_to_mod = param_to_mod
        self.touched_modules: dict[int, torch.nn.Module] = {}
        self.touched_params: dict[int, torch.Tensor] = {}
        self.restored_this_round: set[int] = set()

    @classmethod
    def begin(cls, model: torch.nn.Module) -> _SparseQuantReloadState | None:
        from vllm.model_executor.model_loader.reload.direct import _LOADER_ATTRS, reloads_directly
        from vllm.model_executor.utils import storage_view

        if not reloads_directly(model):
            return None

        prev_state: _SparseQuantReloadState | None = getattr(model, "_verl_sparse_state", None)
        shadows: dict[int, torch.Tensor] | None = getattr(model, "_verl_sparse_shadows", None)
        if shadows is None:
            shadows = {}
            model._verl_sparse_shadows = shadows

        owner = model._ckpt_owner
        runtime_layouts: dict[int, tuple[torch.Tensor, tuple, dict[str, Any]]] = {}
        ptr_to_params: dict[int, list[tuple[torch.nn.Module, torch.Tensor]]] = defaultdict(list)
        mod_params: dict[int, list[torch.Tensor]] = defaultdict(list)
        param_to_mod: dict[int, torch.nn.Module] = {}
        seen_pids: set[int] = set()

        modules = model.__dict__.get("_ckpt_modules") or model.named_modules()
        for _, mod in modules:
            if not _is_quantized_method(getattr(mod, "quant_method", None)):
                continue
            for t in _iter_owned_module_tensors(mod):
                ckpt = getattr(t, "_ckpt", None)
                if ckpt is None or ckpt[0] is not owner:
                    continue
                pid = id(t)
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)

                if prev_state is not None and pid in prev_state.runtime_layouts:
                    runtime_layouts[pid] = prev_state.runtime_layouts[pid]
                else:
                    attrs = {k: t.__dict__[k] for k in _LOADER_ATTRS if k in t.__dict__}
                    runtime_layouts[pid] = (t, _layout(t), attrs)

                shape, stride, dtype, offset = ckpt[1]
                storage = t.untyped_storage()
                if storage.data_ptr() != ckpt[3]:
                    offset = t.storage_offset()
                span = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, stride, strict=True))
                need = (offset + span) * dtype.itemsize
                if need > storage.nbytes():
                    raise RuntimeError(
                        f"sparse_nccl reload: tensor storage has {storage.nbytes()} bytes, "
                        f"checkpoint layout needs {need}"
                    )
                if _layout(t) != (tuple(shape), tuple(stride), dtype, offset):
                    t.data = storage_view(storage, offset, shape, stride, dtype)
                for k in _LOADER_ATTRS:
                    t.__dict__.pop(k, None)
                t.__dict__.update(ckpt[2])
                if getattr(t, "fill_on_reload", False) and pid not in shadows:
                    t.data.zero_()

                ptr_to_params[storage.data_ptr()].append((mod, t))
                mod_params[id(mod)].append(t)
                param_to_mod[pid] = mod

        if not runtime_layouts:
            return None

        return cls(
            shadows=shadows,
            runtime_layouts=runtime_layouts,
            ptr_to_params=ptr_to_params,
            mod_params=mod_params,
            param_to_mod=param_to_mod,
        )

    def on_copy_destination(self, destination: torch.Tensor, original_copy: Any) -> None:
        ptr = destination.untyped_storage().data_ptr()
        entries = self.ptr_to_params.get(ptr)
        if not entries:
            return
        for mod, param in entries:
            self.touched_modules[id(mod)] = mod
            pid = id(param)
            self.touched_params[pid] = param
            if pid not in self.restored_this_round:
                self.restored_this_round.add(pid)
                shadow = self.shadows.get(pid)
                if shadow is not None:
                    original_copy(param.data, shadow)

    def finish(self, device: torch.device) -> None:
        from vllm.model_executor.model_loader.reload.direct import _LOADER_ATTRS
        from vllm.model_executor.utils import storage_view

        if device.type != "cpu":
            torch.accelerator.synchronize()

        for pid, param in self.touched_params.items():
            shadow = self.shadows.get(pid)
            if shadow is None or shadow.shape != param.data.shape or shadow.dtype != param.data.dtype:
                self.shadows[pid] = param.data.detach().to(device="cpu").clone()
            else:
                shadow.copy_(param.data)

        for mid, mod in self.touched_modules.items():
            for p in self.mod_params.get(mid, ()):
                pid = id(p)
                if pid not in self.touched_params:
                    shadow = self.shadows.get(pid)
                    if shadow is not None:
                        p.data.copy_(shadow)
            mod.__dict__.pop("_already_called_process_weights_after_loading", None)
            mod.quant_method.process_weights_after_loading(mod)
            if hasattr(mod, "update_param_tp_status"):
                mod.update_param_tp_status()

        for pid, (param, runtime_layout, runtime_attrs) in self.runtime_layouts.items():
            if id(self.param_to_mod[pid]) in self.touched_modules:
                continue
            if _layout(param) != runtime_layout:
                shape, stride, dtype, offset = runtime_layout
                param.data = storage_view(param.untyped_storage(), offset, shape, stride, dtype)
            for k in _LOADER_ATTRS:
                param.__dict__.pop(k, None)
            param.__dict__.update(runtime_attrs)


def _load_weights_with_copy_hook(
    model: torch.nn.Module,
    weights: list[tuple[str, torch.Tensor]],
    *,
    sparse: bool,
) -> Iterable[str] | None:
    state: _SparseQuantReloadState | None = getattr(model, "_verl_sparse_state", None)
    if not sparse and state is None:
        return model.load_weights(weights)

    original_copy = torch.Tensor.copy_

    def hooked_copy_(
        destination: torch.Tensor,
        source: torch.Tensor,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if not sparse:
            if state is not None:
                state.on_copy_destination(destination, original_copy)
            return original_copy(destination, source, non_blocking=non_blocking)
        if not (destination.is_floating_point() and source.is_floating_point() and destination.shape == source.shape):
            raise NotImplementedError("Sparse checkpoint patches require a same-shaped floating-point final copy")
        source = source.to(dtype=destination.dtype, device=destination.device)
        nan_mask = torch.isnan(source)
        if nan_mask.all().item():
            return destination
        if state is not None:
            state.on_copy_destination(destination, original_copy)
        return torch.where(
            nan_mask,
            destination,
            source,
            out=destination,
        )

    torch.Tensor.copy_ = hooked_copy_  # type: ignore[method-assign]
    try:
        return model.load_weights(weights)
    finally:
        torch.Tensor.copy_ = original_copy  # type: ignore[method-assign]


def _load_weights_with_explicit_mask(
    model: torch.nn.Module,
    mask_weights: list[tuple[str, torch.Tensor]],
    val_weights: list[tuple[str, torch.Tensor]],
) -> Iterable[str] | None:
    """Apply sparse updates for non-NaN dtypes (e.g. uint8 packed FP4, e8m0 scales) via two-pass mask replay."""
    state: _SparseQuantReloadState | None = getattr(model, "_verl_sparse_state", None)
    model_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    model_ptrs.update(b.untyped_storage().data_ptr() for b in model.buffers())
    if state is not None:
        model_ptrs.update(state.ptr_to_params.keys())

    original_copy = torch.Tensor.copy_
    recorded_masks: deque[torch.Tensor] = deque()

    def record_copy_(
        destination: torch.Tensor,
        source: torch.Tensor,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if destination.untyped_storage().data_ptr() not in model_ptrs:
            return original_copy(destination, source, non_blocking=non_blocking)
        src_c = source.contiguous()
        mask = (_as_uint8_view(src_c) != 0) if src_c.dtype.itemsize == 1 else (src_c != 0)
        recorded_masks.append(mask)
        return destination

    def apply_copy_(
        destination: torch.Tensor,
        source: torch.Tensor,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if destination.untyped_storage().data_ptr() not in model_ptrs:
            return original_copy(destination, source, non_blocking=non_blocking)
        mask = recorded_masks.popleft().to(device=destination.device)
        if not mask.any().item():
            return destination
        if state is not None:
            state.on_copy_destination(destination, original_copy)
        if destination.dtype.itemsize == 1 and source.dtype.itemsize == 1:
            dst_u8 = _as_uint8_view(destination)
            src_u8 = _as_uint8_view(source.to(device=destination.device))
            torch.where(mask, src_u8, dst_u8, out=dst_u8)
        else:
            src = source.to(dtype=destination.dtype, device=destination.device)
            torch.where(mask, src, destination, out=destination)
        return destination

    torch.Tensor.copy_ = record_copy_  # type: ignore[method-assign]
    try:
        model.load_weights(mask_weights)
    finally:
        torch.Tensor.copy_ = original_copy  # type: ignore[method-assign]

    torch.Tensor.copy_ = apply_copy_  # type: ignore[method-assign]
    try:
        return model.load_weights(val_weights)
    finally:
        torch.Tensor.copy_ = original_copy  # type: ignore[method-assign]


def _validate_patch_structure_any_dtype(patch: Any) -> int:
    """Validate patch structure without vLLM's floating-point-only restriction.

    vLLM's stock ``_validate_patch_structure`` rejects non-floating dtypes
    (e.g. uint8 packed FP4 weights, int32 router tables like DeepSeek-V4's
    ``tid2eid``) because its stock path uses NaN as the unchanged sentinel.
    Our masked replay path handles all dtypes safely.
    """
    if not patch.name:
        raise ValueError("Checkpoint weight name must be non-empty")
    if not isinstance(patch.dtype, torch.dtype):
        raise TypeError(f"{patch.name}: dtype must be a torch.dtype")
    if any(dim < 0 for dim in patch.shape):
        raise ValueError(f"{patch.name}: shape dimensions must be non-negative")
    if patch.values.ndim != 1:
        raise ValueError(f"{patch.name}: patch values must be a 1D tensor")

    numel = math.prod(patch.shape)
    if patch.indices is None:
        if patch.values.numel() != numel:
            raise ValueError(
                f"{patch.name}: dense patch has {patch.values.numel()} values for a {numel}-element tensor"
            )
        return numel

    if patch.indices.ndim != 1:
        raise ValueError(f"{patch.name}: sparse patch indices must be a 1D tensor")
    if patch.indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{patch.name}: sparse patch indices must be int32 or int64")
    if patch.indices.numel() != patch.values.numel():
        raise ValueError(f"{patch.name}: sparse indices and values must have matching lengths")
    return numel


def _validate_sparse_patches_any_dtype(
    patches: list[Any],
    patch_numels: list[int],
    validate_unique_indices: bool,
) -> None:
    """Validate sparse patch shapes, bounds, and optional uniqueness for all dtypes including uint8/e8m0/int."""
    for patch, numel in zip(patches, patch_numels, strict=True):
        idx = patch.indices
        vals = patch.values
        if idx.ndim != 1 or vals.ndim != 1 or idx.numel() != vals.numel():
            raise ValueError(f"Sparse patch {patch.name!r} has mismatched 1D indices/values shapes")
        if idx.numel() == 0:
            continue
        if int(idx.min().item()) < 0 or int(idx.max().item()) >= numel:
            raise ValueError(f"Sparse patch {patch.name!r} indices out of bounds for numel={numel}")
        if validate_unique_indices and torch.unique(idx).numel() != idx.numel():
            raise ValueError(f"Sparse patch {patch.name!r} contains duplicate indices")


@torch.no_grad()
def _patched_load_checkpoint_weight_patches(
    model: torch.nn.Module,
    patches: Iterable[Any],
    *,
    max_chunk_bytes: int = 512 << 20,
    validate_unique_indices: bool = True,
) -> set[str]:
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")

    patch_list = list(patches)
    patch_numels = [_validate_patch_structure_any_dtype(patch) for patch in patch_list]
    sparse_flags = {patch.indices is not None for patch in patch_list}
    if len(sparse_flags) > 1:
        raise ValueError("Dense and sparse checkpoint patches cannot be mixed")
    sparse = sparse_flags == {True}

    if sparse:
        _validate_sparse_patches_any_dtype(patch_list, patch_numels, validate_unique_indices)

    def _flush_nan(chunk: list[tuple[str, torch.Tensor]]) -> set[str]:
        if not chunk:
            return set()
        loaded = _load_weights_with_copy_hook(model, chunk, sparse=sparse)
        return set() if loaded is None else set(loaded)

    def _flush_masked(
        mask_chunk: list[tuple[str, torch.Tensor]], val_chunk: list[tuple[str, torch.Tensor]]
    ) -> set[str]:
        if not val_chunk:
            return set()
        loaded = _load_weights_with_explicit_mask(model, mask_chunk, val_chunk)
        return set() if loaded is None else set(loaded)

    loaded_names: set[str] = set()
    weight_chunk: list[tuple[str, torch.Tensor]] = []
    mask_chunk: list[tuple[str, torch.Tensor]] = []
    chunk_is_masked: bool | None = None
    chunk_names: set[str] = set()
    chunk_bytes = 0

    def _flush_current() -> None:
        nonlocal chunk_bytes, chunk_is_masked
        if chunk_is_masked:
            loaded_names.update(_flush_masked(mask_chunk, weight_chunk))
            mask_chunk.clear()
        else:
            loaded_names.update(_flush_nan(weight_chunk))
        weight_chunk.clear()
        chunk_names.clear()
        chunk_bytes = 0
        chunk_is_masked = None

    for patch, numel in zip(patch_list, patch_numels, strict=True):
        checkpoint_tensor_bytes = numel * torch.empty((), dtype=patch.dtype).element_size()
        is_masked = sparse and not _supports_nan_mask(patch.dtype)
        if weight_chunk and (
            chunk_is_masked != is_masked
            or chunk_bytes + checkpoint_tensor_bytes > max_chunk_bytes
            or patch.name in chunk_names
        ):
            _flush_current()

        chunk_is_masked = is_masked
        if patch.indices is None:
            checkpoint_tensor = patch.values.to(dtype=patch.dtype).view(patch.shape)
            weight_chunk.append((patch.name, checkpoint_tensor))
        elif not is_masked:
            flat = torch.full((numel,), float("nan"), dtype=patch.dtype, device=patch.values.device)
            if patch.values.numel():
                _index_copy_safe(flat, patch.indices, patch.values)
            weight_chunk.append((patch.name, flat.view(patch.shape)))
        else:
            if patch.dtype.itemsize == 1:
                mask_flat = torch.zeros((numel,), dtype=torch.uint8, device=patch.values.device)
                if patch.indices.numel():
                    mask_flat.index_fill_(0, patch.indices.to(device=mask_flat.device, dtype=torch.long), 1)
                mask_tensor = mask_flat.view(patch.dtype).view(patch.shape)
            else:
                mask_flat = torch.zeros((numel,), dtype=patch.dtype, device=patch.values.device)
                if patch.indices.numel():
                    mask_flat.index_fill_(0, patch.indices.to(device=mask_flat.device, dtype=torch.long), 1)
                mask_tensor = mask_flat.view(patch.shape)
            val_flat = torch.zeros((numel,), dtype=patch.dtype, device=patch.values.device)
            if patch.values.numel():
                _index_copy_safe(val_flat, patch.indices, patch.values)
            mask_chunk.append((patch.name, mask_tensor))
            weight_chunk.append((patch.name, val_flat.view(patch.shape)))

        chunk_names.add(patch.name)
        chunk_bytes += checkpoint_tensor_bytes

    if weight_chunk:
        _flush_current()
    return loaded_names


def install_sparse_nccl_patches() -> None:
    """Patch vLLM's SparseNCCLWeightTransferEngine and checkpoint_weight_patch for FP8 / quantized updates."""
    global _SPARSE_NCCL_PATCHED
    from verl.utils.distributed.distributed import patch_vllm_pynccl_e8m0_dtype

    patch_vllm_pynccl_e8m0_dtype()
    if _SPARSE_NCCL_PATCHED:
        return

    try:
        from vllm.distributed.weight_transfer import sparse_nccl_engine
        from vllm.model_executor.model_loader import checkpoint_weight_patch
    except ImportError:
        return

    checkpoint_weight_patch._load_nan_masked_weights = functools.partial(_load_weights_with_copy_hook, sparse=True)
    checkpoint_weight_patch.load_checkpoint_weight_patches = _patched_load_checkpoint_weight_patches
    sparse_nccl_engine.load_checkpoint_weight_patches = _patched_load_checkpoint_weight_patches

    engine_cls = sparse_nccl_engine.SparseNCCLWeightTransferEngine
    if not getattr(engine_cls, "_verl_sparse_quant_patched", False):
        orig_start = engine_cls.start_weight_update
        orig_finish = engine_cls.finish_weight_update

        @functools.wraps(orig_start)
        def start_weight_update(self) -> None:
            orig_start(self)
            self.model._verl_sparse_state = _SparseQuantReloadState.begin(self.model)

        @functools.wraps(orig_finish)
        def finish_weight_update(self) -> None:
            state: _SparseQuantReloadState | None = self.model.__dict__.pop("_verl_sparse_state", None)
            touched = bool(state and state.touched_modules)
            if state is not None:
                state.finish(self.device)
            orig_finish(self)
            if touched and self.device.type != "cpu":
                torch.accelerator.empty_cache()

        engine_cls.start_weight_update = start_weight_update
        engine_cls.finish_weight_update = finish_weight_update
        engine_cls._verl_sparse_quant_patched = True

    _SPARSE_NCCL_PATCHED = True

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

from __future__ import annotations

import importlib.util
import math
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch

_PATCH_PATH = Path(__file__).resolve().parents[3] / "verl/workers/rollout/vllm/patch/sparse_nccl_patch.py"
_SPEC = importlib.util.spec_from_file_location("sparse_nccl_patch", _PATCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
sparse_nccl_patch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sparse_nccl_patch)


def _layout(t: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int]:
    return tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset()


def _storage_view(
    storage: torch.UntypedStorage,
    offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(0, dtype=dtype, device=storage.device).set_(storage, offset, shape, stride)


@dataclass
class _FakePatch:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    values: torch.Tensor
    indices: torch.Tensor | None = None


@contextmanager
def _fake_vllm_modules():
    class QuantizeMethodBase:
        pass

    class UnquantizedLinearMethod(QuantizeMethodBase):
        pass

    class UnquantizedEmbeddingMethod(QuantizeMethodBase):
        pass

    class UnquantizedFusedMoEMethod(QuantizeMethodBase):
        pass

    class BaseKVCacheMethod(QuantizeMethodBase):
        pass

    _LOADER_ATTRS = ("weight_loader", "_weight_loader")

    def reloads_directly(model: torch.nn.Module) -> bool:
        return hasattr(model, "_ckpt_owner")

    def _validate_patch_structure(patch_obj: _FakePatch) -> int:
        # Mirror vLLM's stock check that rejects non-floating sparse patches.
        if patch_obj.indices is not None and not patch_obj.dtype.is_floating_point:
            raise TypeError(
                f"{patch_obj.name}: sparse checkpoint patches require a floating dtype "
                "because NaN is the unchanged-value sentinel"
            )
        return math.prod(patch_obj.shape)

    def _validate_sparse_patches(patches, max_chunk_bytes, validate_unique_indices):
        return None

    class FakeSparseNCCLWeightTransferEngine:
        def __init__(self, model: torch.nn.Module) -> None:
            self.model = model
            self.device = torch.device("cpu")

        def start_weight_update(self) -> None:
            pass

        def finish_weight_update(self) -> None:
            pass

    cwp_mod = types.ModuleType("vllm.model_executor.model_loader.checkpoint_weight_patch")
    cwp_mod._validate_patch_structure = _validate_patch_structure
    cwp_mod._validate_sparse_patches = _validate_sparse_patches
    cwp_mod._load_nan_masked_weights = lambda model, weights: None
    cwp_mod.load_checkpoint_weight_patches = lambda *args, **kwargs: set()

    snc_mod = types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine")
    snc_mod.SparseNCCLWeightTransferEngine = FakeSparseNCCLWeightTransferEngine
    snc_mod.load_checkpoint_weight_patches = cwp_mod.load_checkpoint_weight_patches

    direct_mod = types.ModuleType("vllm.model_executor.model_loader.reload.direct")
    direct_mod._LOADER_ATTRS = _LOADER_ATTRS
    direct_mod.reloads_directly = reloads_directly

    utils_mod = types.ModuleType("vllm.model_executor.utils")
    utils_mod.storage_view = _storage_view

    base_cfg_mod = types.ModuleType("vllm.model_executor.layers.quantization.base_config")
    base_cfg_mod.QuantizeMethodBase = QuantizeMethodBase

    linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    linear_mod.UnquantizedLinearMethod = UnquantizedLinearMethod

    embed_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    embed_mod.UnquantizedEmbeddingMethod = UnquantizedEmbeddingMethod

    moe_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method")
    moe_mod.UnquantizedFusedMoEMethod = UnquantizedFusedMoEMethod

    kv_mod = types.ModuleType("vllm.model_executor.layers.quantization.kv_cache")
    kv_mod.BaseKVCacheMethod = BaseKVCacheMethod

    stubs = {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.weight_transfer": types.ModuleType("vllm.distributed.weight_transfer"),
        "vllm.distributed.weight_transfer.sparse_nccl_engine": snc_mod,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.utils": utils_mod,
        "vllm.model_executor.model_loader": types.ModuleType("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.checkpoint_weight_patch": cwp_mod,
        "vllm.model_executor.model_loader.reload": types.ModuleType("vllm.model_executor.model_loader.reload"),
        "vllm.model_executor.model_loader.reload.direct": direct_mod,
        "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.quantization": types.ModuleType("vllm.model_executor.layers.quantization"),
        "vllm.model_executor.layers.quantization.base_config": base_cfg_mod,
        "vllm.model_executor.layers.quantization.kv_cache": kv_mod,
        "vllm.model_executor.layers.linear": linear_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": embed_mod,
        "vllm.model_executor.layers.fused_moe": types.ModuleType("vllm.model_executor.layers.fused_moe"),
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method": moe_mod,
    }

    with patch.dict(sys.modules, stubs), patch.object(sparse_nccl_patch, "_SPARSE_NCCL_PATCHED", False):
        sparse_nccl_patch.install_sparse_nccl_patches()
        yield types.SimpleNamespace(
            cwp=cwp_mod,
            snc=snc_mod,
            QuantizeMethodBase=QuantizeMethodBase,
            UnquantizedLinearMethod=UnquantizedLinearMethod,
            BaseKVCacheMethod=BaseKVCacheMethod,
        )


def test_sparse_patch_float8_e4m3fn_non_contiguous_values():
    class SimpleFP8Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )

        def load_weights(self, weights):
            for _, w in weights:
                self.weight.data.copy_(w)
            return ["weight"]

    with _fake_vllm_modules() as env:
        model = SimpleFP8Model()
        non_contig = torch.tensor([[8.0, 99.0], [10.0, 99.0]], dtype=torch.float8_e4m3fn)[:, 0]
        assert not non_contig.is_contiguous()
        loaded = env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch(
                    name="weight",
                    dtype=torch.float8_e4m3fn,
                    shape=(2, 2),
                    values=non_contig,
                    indices=torch.tensor([0, 3], dtype=torch.int64),
                )
            ],
        )
        assert loaded == {"weight"}
        expected = torch.tensor([[8.0, 2.0], [3.0, 10.0]], dtype=torch.float8_e4m3fn)
        assert torch.equal(model.weight.data, expected)


def test_sparse_nccl_quantized_step0_and_partial_sparse_updates():
    with _fake_vllm_modules() as env:

        class FakeFp8LinearMethod(env.QuantizeMethodBase):
            def __init__(self) -> None:
                self.pwal_calls = 0

            def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
                self.pwal_calls += 1
                # In-place mutation of FP8 weights (simulating UE8M0 requantization).
                w_u8 = layer.weight.data.view(torch.uint8)
                w_u8.bitwise_xor_(0x01)
                # Repack float32 (1, 1) scale into larger TMA int32 (2, 4) inside a persistent storage.
                packed = (
                    (layer.weight_scale_inv.data.sum().to(torch.int32).view(1, 1) + 7)
                    .to(torch.int32)
                    .expand(2, 4)
                    .contiguous()
                )
                old = layer.weight_scale_inv
                storage = old.untyped_storage()
                if storage.nbytes() < packed.nbytes:
                    storage = torch.UntypedStorage(packed.nbytes)
                view = _storage_view(storage, 0, packed.shape, packed.stride(), packed.dtype)
                view.copy_(packed)
                old.data = view

        class FakeQuantLayer(torch.nn.Module):
            def __init__(self, rows: int, cols: int) -> None:
                super().__init__()
                self.quant_method = FakeFp8LinearMethod()
                self.weight = torch.nn.Parameter(
                    torch.zeros(rows, cols, dtype=torch.float8_e4m3fn), requires_grad=False
                )
                self.weight_scale_inv = torch.nn.Parameter(torch.ones(1, 1, dtype=torch.float32), requires_grad=False)
                self.tp_updates = 0

            def update_param_tp_status(self) -> None:
                self.tp_updates += 1

        class FakeUnquantLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.quant_method = env.UnquantizedLinearMethod()
                self.weight = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float32), requires_grad=False)

        class FakeKVLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.quant_method = env.BaseKVCacheMethod()
                self.k_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)

        class FakeQwenModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv_proj = FakeQuantLayer(rows=6, cols=2)
                self.clean_proj = FakeQuantLayer(rows=2, cols=2)
                self.norm = FakeUnquantLayer()
                self.attn = FakeKVLayer()

                # Record cold-start checkpoint layouts (before cold-start PWAL).
                self._ckpt_owner = object()
                for p in (
                    self.qkv_proj.weight,
                    self.qkv_proj.weight_scale_inv,
                    self.clean_proj.weight,
                    self.clean_proj.weight_scale_inv,
                    self.norm.weight,
                    self.attn.k_scale,
                ):
                    p._ckpt = (self._ckpt_owner, _layout(p), {}, p.untyped_storage().data_ptr())
                self._ckpt_modules = list(self.named_modules())

                # Cold-start PWAL runs before any update.
                self.qkv_proj.quant_method.process_weights_after_loading(self.qkv_proj)
                self.clean_proj.quant_method.process_weights_after_loading(self.clean_proj)
                self.qkv_proj.quant_method.pwal_calls = 0
                self.clean_proj.quant_method.pwal_calls = 0

            def load_weights(self, weights):
                loaded = []
                for name, tensor in weights:
                    if name == "qkv_proj.q_proj.weight":
                        self.qkv_proj.weight.data[:2].copy_(tensor)
                    elif name == "qkv_proj.k_proj.weight":
                        self.qkv_proj.weight.data[2:4].copy_(tensor)
                    elif name == "qkv_proj.v_proj.weight":
                        self.qkv_proj.weight.data[4:6].copy_(tensor)
                    elif name == "qkv_proj.weight_scale_inv":
                        self.qkv_proj.weight_scale_inv.data.copy_(tensor)
                    elif name == "clean_proj.weight":
                        self.clean_proj.weight.data.copy_(tensor)
                    elif name == "clean_proj.weight_scale_inv":
                        self.clean_proj.weight_scale_inv.data.copy_(tensor)
                    elif name == "norm.weight":
                        self.norm.weight.data.copy_(tensor)
                    loaded.append(name)
                return loaded

        model = FakeQwenModel()
        engine = env.snc.SparseNCCLWeightTransferEngine(model)
        qkv_scale_ptr = model.qkv_proj.weight_scale_inv.untyped_storage().data_ptr()
        clean_scale_ptr = model.clean_proj.weight_scale_inv.untyped_storage().data_ptr()

        # Step 0: Dense seed of all weights and scales.
        q0 = torch.full((2, 2), 1.0, dtype=torch.float8_e4m3fn)
        k0 = torch.full((2, 2), 2.0, dtype=torch.float8_e4m3fn)
        v0 = torch.full((2, 2), 4.0, dtype=torch.float8_e4m3fn)
        c0 = torch.full((2, 2), 3.0, dtype=torch.float8_e4m3fn)
        engine.start_weight_update()
        env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch("qkv_proj.q_proj.weight", torch.float8_e4m3fn, (2, 2), q0.reshape(-1)),
                _FakePatch("qkv_proj.k_proj.weight", torch.float8_e4m3fn, (2, 2), k0.reshape(-1)),
                _FakePatch("qkv_proj.v_proj.weight", torch.float8_e4m3fn, (2, 2), v0.reshape(-1)),
                _FakePatch("qkv_proj.weight_scale_inv", torch.float32, (1, 1), torch.tensor([5.0])),
                _FakePatch("clean_proj.weight", torch.float8_e4m3fn, (2, 2), c0.reshape(-1)),
                _FakePatch("clean_proj.weight_scale_inv", torch.float32, (1, 1), torch.tensor([9.0])),
                _FakePatch("norm.weight", torch.float32, (2, 2), torch.full((4,), 2.0)),
            ],
        )
        engine.finish_weight_update()

        assert model.qkv_proj.quant_method.pwal_calls == 1
        assert model.clean_proj.quant_method.pwal_calls == 1
        assert model.qkv_proj.weight_scale_inv.dtype == torch.int32
        assert model.qkv_proj.weight_scale_inv.shape == (2, 4)
        assert model.qkv_proj.weight_scale_inv.untyped_storage().data_ptr() == qkv_scale_ptr
        assert model.clean_proj.weight_scale_inv.untyped_storage().data_ptr() == clean_scale_ptr
        # Unquantized and KV-cache tensors must not enter CPU shadow map.
        assert id(model.norm.weight) not in model._verl_sparse_shadows
        assert id(model.attn.k_scale) not in model._verl_sparse_shadows

        # Step 1: Sparse patch ONLY to q_proj.weight[0] and norm.weight[0].
        # k_proj, v_proj, qkv_proj.weight_scale_inv, and clean_proj are untouched.
        engine.start_weight_update()
        env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch(
                    "qkv_proj.q_proj.weight",
                    torch.float8_e4m3fn,
                    (2, 2),
                    torch.tensor([6.0], dtype=torch.float8_e4m3fn),
                    torch.tensor([0], dtype=torch.int64),
                ),
                _FakePatch(
                    "norm.weight",
                    torch.float32,
                    (2, 2),
                    torch.tensor([11.0], dtype=torch.float32),
                    torch.tensor([1], dtype=torch.int64),
                ),
            ],
        )
        engine.finish_weight_update()

        # clean_proj must NOT re-run PWAL and must keep its runtime int32 scale view.
        assert model.clean_proj.quant_method.pwal_calls == 1
        assert model.clean_proj.weight_scale_inv.dtype == torch.int32
        assert model.clean_proj.weight_scale_inv.shape == (2, 4)
        assert torch.equal(model.clean_proj.weight_scale_inv.data, torch.full((2, 4), 16, dtype=torch.int32))
        expected_c0_runtime = c0.view(torch.uint8).bitwise_xor(0x01).view(torch.float8_e4m3fn)
        assert torch.equal(model.clean_proj.weight.data, expected_c0_runtime)

        # qkv_proj re-ran PWAL with preserved k0/v0 and preserved scale=5.0 -> packed 5+7=12.
        assert model.qkv_proj.quant_method.pwal_calls == 2
        assert model.qkv_proj.tp_updates == 2
        assert torch.equal(model.qkv_proj.weight_scale_inv.data, torch.full((2, 4), 12, dtype=torch.int32))
        expected_qkv_ckpt = torch.cat(
            [
                torch.tensor([[6.0, 1.0], [1.0, 1.0]], dtype=torch.float8_e4m3fn),
                k0,
                v0,
            ],
            dim=0,
        )
        expected_qkv_runtime = expected_qkv_ckpt.view(torch.uint8).bitwise_xor(0x01).view(torch.float8_e4m3fn)
        assert torch.equal(model.qkv_proj.weight.data, expected_qkv_runtime)
        assert torch.equal(model.norm.weight.data, torch.tensor([[2.0, 11.0], [2.0, 2.0]], dtype=torch.float32))

        # Step 2: Sparse patch ONLY to qkv_proj.weight_scale_inv (weight untouched).
        engine.start_weight_update()
        env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch(
                    "qkv_proj.weight_scale_inv",
                    torch.float32,
                    (1, 1),
                    torch.tensor([10.0], dtype=torch.float32),
                    torch.tensor([0], dtype=torch.int64),
                ),
            ],
        )
        engine.finish_weight_update()

        assert model.qkv_proj.quant_method.pwal_calls == 3
        assert torch.equal(model.qkv_proj.weight_scale_inv.data, torch.full((2, 4), 17, dtype=torch.int32))
        # Untouched qkv_proj.weight must retain Step 1 checkpoint values after PWAL (no double XOR!).
        assert torch.equal(model.qkv_proj.weight.data, expected_qkv_runtime)


def test_sparse_nccl_uint8_and_e8m0_masked_sparse_updates():
    """Verify two-pass explicit-mask sparse updates for non-NaN dtypes (uint8 packed FP4, e8m0 scales)."""
    with _fake_vllm_modules() as env:

        class _FakePackedFP4Method(env.QuantizeMethodBase):
            def __init__(self):
                self.pwal_calls = 0

            def process_weights_after_loading(self, layer):
                self.pwal_calls += 1
                # Repack uint8 bytes in-place (bitwise XOR 0x0F) to simulate MXFP4/Marlin PWAL.
                layer.w13.data.bitwise_xor_(0x0F)

        class _FakeMoELayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.quant_method = _FakePackedFP4Method()
                self.w13 = torch.nn.Parameter(torch.zeros((4, 2), dtype=torch.uint8), requires_grad=False)
                self.w13_scale = torch.nn.Parameter(
                    torch.full((4, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu), requires_grad=False
                )
                self.w13.weight_loader = self._load_w13
                self.w13_scale.weight_loader = self._load_scale

            def _load_w13(self, param, loaded, shard_id):
                offset = 0 if shard_id == "w1" else 2
                param.data[offset : offset + 2].copy_(loaded)

            def _load_scale(self, param, loaded, shard_id):
                offset = 0 if shard_id == "w1" else 2
                param.data[offset : offset + 2].copy_(loaded)

        class _FakeDsv4Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.touched_moe = _FakeMoELayer()
                self.clean_moe = _FakeMoELayer()
                self._ckpt_owner = object()
                for p in (
                    self.touched_moe.w13,
                    self.touched_moe.w13_scale,
                    self.clean_moe.w13,
                    self.clean_moe.w13_scale,
                ):
                    p._ckpt = (
                        self._ckpt_owner,
                        (tuple(p.shape), tuple(p.stride()), p.dtype, p.storage_offset()),
                        {"weight_loader": p.weight_loader},
                        p.untyped_storage().data_ptr(),
                    )
                self.touched_moe.quant_method.process_weights_after_loading(self.touched_moe)
                self.clean_moe.quant_method.process_weights_after_loading(self.clean_moe)

            def load_weights(self, weights):
                loaded = set()
                for name, tensor in weights:
                    mod_name, shard_id, param_name = name.split(".")
                    mod = getattr(self, mod_name)
                    param = getattr(mod, param_name)
                    param.weight_loader(param, tensor, shard_id)
                    loaded.add(name)
                return loaded

        model = _FakeDsv4Model()
        engine = env.snc.SparseNCCLWeightTransferEngine(model)

        # Step 0: dense seed for both MoE layers
        w1_0 = torch.tensor([[0x10, 0x20], [0x30, 0x40]], dtype=torch.uint8)
        w3_0 = torch.tensor([[0x50, 0x60], [0x70, 0x80]], dtype=torch.uint8)
        s1_0 = torch.tensor([[120], [121]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        s3_0 = torch.tensor([[122], [123]], dtype=torch.uint8).view(torch.float8_e8m0fnu)

        engine.start_weight_update()
        env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch("touched_moe.w1.w13", torch.uint8, (2, 2), w1_0.reshape(-1)),
                _FakePatch("touched_moe.w3.w13", torch.uint8, (2, 2), w3_0.reshape(-1)),
                _FakePatch("touched_moe.w1.w13_scale", torch.float8_e8m0fnu, (2, 1), s1_0.reshape(-1)),
                _FakePatch("touched_moe.w3.w13_scale", torch.float8_e8m0fnu, (2, 1), s3_0.reshape(-1)),
                _FakePatch("clean_moe.w1.w13", torch.uint8, (2, 2), w1_0.reshape(-1)),
                _FakePatch("clean_moe.w3.w13", torch.uint8, (2, 2), w3_0.reshape(-1)),
            ],
        )
        engine.finish_weight_update()

        assert model.touched_moe.quant_method.pwal_calls == 2
        assert model.clean_moe.quant_method.pwal_calls == 2
        assert torch.equal(model.touched_moe.w13.data, torch.cat([w1_0, w3_0], dim=0).bitwise_xor(0x0F))

        # Step 1: sparse patch ONLY 1 uint8 byte of touched_moe.w1 and 1 e8m0 scale of touched_moe.w3
        engine.start_weight_update()
        env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch(
                    "touched_moe.w1.w13",
                    torch.uint8,
                    (2, 2),
                    torch.tensor([0xAA], dtype=torch.uint8),
                    torch.tensor([2], dtype=torch.int64),  # row 1, col 0
                ),
                _FakePatch(
                    "touched_moe.w3.w13_scale",
                    torch.float8_e8m0fnu,
                    (2, 1),
                    torch.tensor([129], dtype=torch.uint8).view(torch.float8_e8m0fnu),
                    torch.tensor([1], dtype=torch.int64),
                ),
            ],
        )
        engine.finish_weight_update()

        # clean_moe must NOT re-run PWAL; touched_moe re-ran PWAL with preserved w3 and updated w1[1, 0].
        assert model.clean_moe.quant_method.pwal_calls == 2
        assert model.touched_moe.quant_method.pwal_calls == 3
        expected_w1 = torch.tensor([[0x10, 0x20], [0xAA, 0x40]], dtype=torch.uint8)
        assert torch.equal(model.touched_moe.w13.data, torch.cat([expected_w1, w3_0], dim=0).bitwise_xor(0x0F))
        assert model.touched_moe.w13_scale.data.view(torch.uint8).reshape(-1).tolist() == [120, 121, 122, 129]


def test_sparse_nccl_int32_router_param_patch():
    """Verify sparse updates for integer params (e.g. DeepSeek-V4 layers.*.ffn.gate.tid2eid)."""
    with _fake_vllm_modules() as env:

        class _RouterModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tid2eid = torch.nn.Parameter(torch.tensor([0, 1, 2, 3], dtype=torch.int32), requires_grad=False)

            def load_weights(self, weights):
                loaded = set()
                for name, tensor in weights:
                    if name == "layers.0.ffn.gate.tid2eid":
                        self.tid2eid.data.copy_(tensor)
                        loaded.add(name)
                return loaded

        model = _RouterModel()
        loaded = env.snc.load_checkpoint_weight_patches(
            model,
            [
                _FakePatch(
                    name="layers.0.ffn.gate.tid2eid",
                    dtype=torch.int32,
                    shape=(4,),
                    values=torch.tensor([7, 9], dtype=torch.int32),
                    indices=torch.tensor([1, 3], dtype=torch.int32),
                )
            ],
        )
        assert loaded == {"layers.0.ffn.gate.tid2eid"}
        assert model.tid2eid.data.tolist() == [0, 7, 2, 9]


def test_patch_vllm_pynccl_e8m0_dtype():
    import functools

    from verl.utils.distributed.distributed import patch_vllm_pynccl_e8m0_dtype

    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is None:
        return

    class _FakeNcclDataTypeEnum:
        ncclUint8 = 1
        ncclFloat32 = 7

        @classmethod
        @functools.lru_cache(maxsize=1)
        def _torch_to_nccl_map(cls):
            return {torch.uint8: cls.ncclUint8, torch.float32: cls.ncclFloat32}

        @classmethod
        def from_torch(cls, dtype):
            val = cls._torch_to_nccl_map().get(dtype)
            if val is None:
                raise ValueError(f"Unsupported dtype {dtype}")
            return val

    fake_wrapper = types.ModuleType("vllm.distributed.device_communicators.pynccl_wrapper")
    fake_wrapper.ncclDataTypeEnum = _FakeNcclDataTypeEnum
    fake_mods = {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.device_communicators": types.ModuleType("vllm.distributed.device_communicators"),
        "vllm.distributed.device_communicators.pynccl_wrapper": fake_wrapper,
    }
    with patch.dict(sys.modules, fake_mods):
        patch_vllm_pynccl_e8m0_dtype()
        assert _FakeNcclDataTypeEnum.from_torch(e8m0) == _FakeNcclDataTypeEnum.ncclUint8
        assert _FakeNcclDataTypeEnum.from_torch(torch.float32) == _FakeNcclDataTypeEnum.ncclFloat32

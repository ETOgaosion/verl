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

import torch

from verl.checkpoint_engine.delta_sync.encode import checksum
from verl.workers.engine.spec import ShardSpec
from verl.workers.qat.kernel.nvfp4_scale import sticky_nvfp4_global_scale
from verl.workers.qat.kernel.quant_scatter import scatter_quant_blocks_
from verl.workers.qat.quant_delta import (
    BlockIndexMap,
    QuantVote,
    assemble_dense_flush,
    assemble_quant_flush,
    combine_votes,
    diff_packed_blocks,
    diff_quant_export,
    diff_quant_shards,
    probe_block_ids,
    shard_keeps_blocks,
)
from verl.workers.rollout.origin_store import RolloutOriginStore


def test_shard_keeps_blocks_and_refresh_vote():
    assert shard_keeps_blocks((4, 32), (0, 0), (1, 32))
    assert not shard_keeps_blocks((4, 16), (0, 0), (1, 32))
    assert not shard_keeps_blocks((4, 32), (0, 16), (1, 32))
    assert combine_votes([QuantVote(changed=1, total=10)]) is False
    assert combine_votes([QuantVote(changed=8, total=10)]) is True
    assert combine_votes([QuantVote(changed=0, total=10, refresh=True)]) is True
    assert combine_votes([QuantVote(changed=0, total=10, aligned=False)]) is True
    assert combine_votes([QuantVote(changed=0, total=0)]) is False


def test_diff_packed_blocks_updates_snapshot_and_reports_one_block():
    qdata = torch.zeros(2, 4, dtype=torch.uint8)
    scale = torch.zeros(2, 2, dtype=torch.uint8)
    ids, picked_q, picked_s = diff_packed_blocks(qdata, scale, None, None)
    assert ids.tolist() == [0, 1, 2, 3]
    assert picked_q.shape == (4, 2)
    snap_q = qdata.view(2, 2, 2).clone()
    snap_s = scale.clone()
    changed = qdata.clone()
    changed[0, 0] = 7
    ids, picked_q, picked_s = diff_packed_blocks(changed, scale, snap_q, snap_s)
    assert ids.tolist() == [0]
    assert picked_q[0].view(torch.uint8).tolist() == [7, 0]
    assert torch.equal(snap_q.view(torch.uint8), changed.view(2, 2, 2))
    ids, _, _ = diff_packed_blocks(changed, scale, snap_q, snap_s)
    assert ids.numel() == 0
    assert picked_s.dtype == torch.uint8


def test_block_index_map_rejects_split_blocks():
    src = probe_block_ids(2, 8, 4)
    mapped = BlockIndexMap.from_probe(src, src.clone(), 4)
    assert mapped is not None
    assert mapped.map_ids(torch.tensor([0, 3], dtype=torch.int32)).tolist() == [0, 3]
    split = src.clone()
    split[0, 1] = 99
    assert BlockIndexMap.from_probe(src, split, 4) is None


def test_sticky_global_scale_holds_until_the_band_is_crossed():
    initial = torch.tensor([4.0])
    held, refresh = sticky_nvfp4_global_scale(initial, None, headroom=0.0)
    assert refresh and torch.equal(held, initial)
    again, refresh = sticky_nvfp4_global_scale(initial.clone(), held, upper_tol=0.1, lower_tol=0.1)
    assert not refresh and torch.equal(again, held)
    dropped, refresh = sticky_nvfp4_global_scale(torch.tensor([3.0]), held, upper_tol=0.1, lower_tol=0.5)
    assert refresh and torch.equal(dropped, torch.tensor([3.0]))
    raised, refresh = sticky_nvfp4_global_scale(torch.tensor([3.2]), dropped, upper_tol=0.0, lower_tol=0.5)
    assert not refresh and torch.equal(raised, dropped)


def test_origin_store_skips_clean_shards_and_patches_one_block():
    store = RolloutOriginStore()
    store.prime("layer.", torch.zeros(2, 4, dtype=torch.uint8), torch.zeros(2, 2, dtype=torch.uint8))
    assert store.dirty_names() == []
    store.apply_blocks(
        "layer.",
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([[9, 8]], dtype=torch.uint8),
        torch.tensor([4], dtype=torch.uint8),
        rows=2,
        blocks_per_row=2,
        bytes_per_block=2,
    )
    assert store.dirty_names() == ["layer."]
    packed = store.get("layer.")["qdata"].view(2, 2, 2)
    assert packed[0, 1].tolist() == [9, 8]
    assert store.get("layer.")["scale"][0, 1].item() == 4
    assert packed[1, 0].tolist() == [0, 0]
    store.clear_dirty()
    assert store.dirty_names() == []


def test_quant_flush_roundtrip_and_canonical_scatter():
    from verl.workers.qat.quant_delta import BlockPatch

    patch = BlockPatch(
        name="layer.",
        block_ids=torch.tensor([1], dtype=torch.int32),
        qdata=torch.tensor([[3, 4]], dtype=torch.uint8),
        scales=torch.tensor([6], dtype=torch.uint8),
        rows=1,
        blocks_per_row=2,
        bytes_per_block=2,
        scale_dtype="uint8",
        layout="canonical",
    )
    flush = assemble_quant_flush([patch])
    assert flush.encoding == "quant_blocks"
    assert checksum(flush.positions_cpu, flush.values_gpu) == flush.checksum
    meta = flush.blocks[0]
    ids = flush.positions_cpu.view(torch.int32)[meta.block_ids_start : meta.block_ids_end]
    qdata = flush.values_gpu[meta.qdata_start : meta.qdata_end].view(1, 2)
    scales = flush.values_gpu[meta.scale_start : meta.scale_end]
    live_q = torch.zeros(1, 4, dtype=torch.uint8)
    live_s = torch.zeros(1, 2, dtype=torch.uint8)
    scatter_quant_blocks_(live_q, live_s, ids, qdata, scales, blocks_per_row=2)
    assert live_q.view(1, 2, 2)[0, 1].tolist() == [3, 4]
    assert live_s[0, 1].item() == 6


def test_diff_quant_shards_marks_global_scale_refresh():
    qdata = torch.zeros(1, 4, dtype=torch.uint8)
    scale = torch.zeros(1, 2, dtype=torch.uint8)
    gscale = torch.tensor([1.0])
    spec = ShardSpec(full_shape=(1,), place=0, contributes=True)
    shards = [
        ("layer.weight_packed", qdata, ShardSpec(full_shape=(1, 4), place=0)),
        ("layer.weight_scale", scale, ShardSpec(full_shape=(1, 2), place=0)),
        ("layer.weight_global_scale", gscale, spec),
    ]
    snaps = {"layer.": {"global_scale": torch.tensor(2.0)}}
    vote, _patches = diff_quant_shards(shards, snaps, layout="origin")
    assert vote.refresh
    assert torch.equal(snaps["layer."]["global_scale"], torch.tensor(1.0))


def test_diff_quant_export_handles_mxfp8_row_offset_and_bf16_layers():
    w0 = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
    s0 = torch.full((2, 2), 127, dtype=torch.uint8)
    norm0 = torch.ones(4, dtype=torch.bfloat16)
    snaps = {}
    shards0 = [
        ("q.weight", w0, ShardSpec(full_shape=(4, 64), place=2 * 64)),
        ("q.weight_scale", s0, ShardSpec(full_shape=(4, 2), place=2 * 2)),
        ("norm.weight", norm0, ShardSpec(full_shape=(8,), place=4)),
    ]
    diff_quant_export(shards0, snaps, layout="canonical")

    w1 = w0.clone()
    w1[1, 32] = 1.0
    s1 = s0.clone()
    norm1 = norm0.clone()
    norm1[2] = 2.0
    shards1 = [
        ("q.weight", w1, ShardSpec(full_shape=(4, 64), place=2 * 64)),
        ("q.weight_scale", s1, ShardSpec(full_shape=(4, 2), place=2 * 2)),
        ("norm.weight", norm1, ShardSpec(full_shape=(8,), place=4)),
    ]
    vote, qpatches, dpatches = diff_quant_export(shards1, snaps, layout="canonical")
    assert not vote.refresh
    assert len(qpatches) == 1
    assert qpatches[0].q_suffix == "weight"
    assert qpatches[0].rows == 4
    # Row 1 of rank-local shard starting at row 2 -> global row 3, block col 1 -> block id 3*2 + 1 = 7
    assert qpatches[0].block_ids.tolist() == [7]
    assert len(dpatches) == 1
    assert dpatches[0].name == "norm.weight"
    assert dpatches[0].indices.tolist() == [6]
    assert dpatches[0].values.tolist() == [2.0]
    dense_flush = assemble_dense_flush(dpatches)
    assert dense_flush.encoding == "indices"
    assert dense_flush.params[0]["name"] == "norm.weight"


def test_delta_loader_origin_prime_and_quant_blocks_key_match():
    from verl.workers.rollout.origin_store import origin_store_of
    from verl.workers.rollout.sglang.utils.delta_loader import _apply_quant_blocks, _prime_origin_from_dense

    class _DummyModel(torch.nn.Module):
        pass

    model = _DummyModel()
    q = torch.zeros(2, 4, dtype=torch.uint8)
    s = torch.full((2, 2), 3, dtype=torch.uint8)
    g = torch.tensor([1.0], dtype=torch.float32)
    values = torch.cat([q.view(-1).float(), s.view(-1).float(), g.view(-1)])
    params = [
        {"name": "layer.weight_packed", "shape": [2, 4], "dtype": "uint8", "val_start": 0, "val_end": 8},
        {"name": "layer.weight_scale", "shape": [2, 2], "dtype": "uint8", "val_start": 8, "val_end": 12},
        {"name": "layer.weight_global_scale", "shape": [1], "dtype": "float32", "val_start": 12, "val_end": 13},
    ]
    _prime_origin_from_dense(model, params, values)
    store = origin_store_of(model)
    assert "layer." in store._params
    assert store.get("layer.")["scale"].tolist() == [[3, 3], [3, 3]]

    q2 = q.clone()
    q2[1, 2:4] = torch.tensor([9, 8], dtype=torch.uint8)
    s2 = torch.tensor([[3, 3], [3, 5]], dtype=torch.uint8)
    snaps = {}
    diff_quant_export(
        [("layer.weight_packed", q, ShardSpec((2, 4), 0)), ("layer.weight_scale", s, ShardSpec((2, 2), 0))],
        snaps,
        layout="origin",
    )
    _v, patches, _d = diff_quant_export(
        [("layer.weight_packed", q2, ShardSpec((2, 4), 0)), ("layer.weight_scale", s2, ShardSpec((2, 2), 0))],
        snaps,
        layout="origin",
    )
    flush = assemble_quant_flush(patches)
    _apply_quant_blocks(
        model,
        {"blocks": [vars(b) for b in flush.blocks]},
        flush.positions_cpu,
        flush.values_gpu,
    )
    rec = store.get("layer.")
    assert rec["qdata"].view(2, 4)[1, 2:4].tolist() == [9, 8]
    assert rec["scale"][1, 1].item() == 5


def test_vllm_sparse_nccl_preserves_mxfp8_dtypes_and_names(monkeypatch):
    import asyncio
    import sys
    import types
    from dataclasses import dataclass

    @dataclass
    class _SparseWeightPatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]

    @dataclass
    class _SparseNCCLTrainerInitInfo:
        master_address: str
        master_port: int
        world_size: int
        rank: int

    chunks = []

    class _FakeTrainerEngine:
        def send_weight_chunk(self, patches):
            chunks.append(list(patches))

        def shutdown(self):
            pass

    class _FakeFactory:
        @classmethod
        def trainer_init(cls, init_info, *, client, source=None):
            return _FakeTrainerEngine()

    mod_wt = types.ModuleType("vllm.distributed.weight_transfer")
    mod_wt.WeightTransferTrainerFactory = _FakeFactory
    mod_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    mod_base.WeightSource = object
    mod_base._dtensor_layout = None
    mod_sparse = types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine")
    mod_sparse.SparseNCCLTrainerInitInfo = _SparseNCCLTrainerInitInfo
    mod_sparse.SparseWeightPatch = _SparseWeightPatch
    for n, m in [
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", types.ModuleType("vllm.distributed")),
        ("vllm.distributed.weight_transfer", mod_wt),
        ("vllm.distributed.weight_transfer.base", mod_base),
        ("vllm.distributed.weight_transfer.sparse_nccl_engine", mod_sparse),
    ]:
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))
    monkeypatch.setitem(sys.modules, "verl.utils.ray_utils", types.ModuleType("verl.utils.ray_utils"))
    sys.modules["verl.utils.ray_utils"].get_free_port = lambda ip: (29500, None)
    monkeypatch.setitem(sys.modules, "verl.checkpoint_engine.base", types.ModuleType("verl.checkpoint_engine.base"))

    class _CE:
        pass

    class _Reg:
        @staticmethod
        def register(_name):
            return lambda cls: cls

    sys.modules["verl.checkpoint_engine.base"].CheckpointEngine = _CE
    sys.modules["verl.checkpoint_engine.base"].CheckpointEngineRegistry = _Reg
    mod_dce = types.ModuleType("verl.checkpoint_engine.delta_checkpoint_engine")
    mod_dce._GatherQueue = object
    monkeypatch.setitem(sys.modules, "verl.checkpoint_engine.delta_checkpoint_engine", mod_dce)

    import verl.checkpoint_engine.vllm_weight_transfer as vwt

    class _FakeClient:
        total_workers = 1
        replica_world_sizes = [1]

        def start_weight_update(self):
            pass

        def finish_weight_update(self):
            pass

    class _Quantizer:
        block_delta = True
        live_layout = "canonical"

        def _scheme_for(self, name, tensor):
            return None

    class _FakeEngine:
        _rollout_weight_quantizer = _Quantizer()

        def __init__(self):
            self.w = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
            self.s = torch.full((2, 2), 127, dtype=torch.uint8)
            self.norm = torch.ones(4, dtype=torch.bfloat16)

        def get_per_tensor_param(self, **kwargs):
            return iter([("q.weight", self.w), ("q.weight_scale", self.s), ("norm.weight", self.norm)]), None

        def get_per_tensor_param_shard(self, **kwargs):
            return iter(
                [
                    ("q.weight", self.w, ShardSpec((2, 64), 0)),
                    ("q.weight_scale", self.s, ShardSpec((2, 2), 0)),
                    ("norm.weight", self.norm, ShardSpec((4,), 0)),
                ]
            ), None

    monkeypatch.setattr(vwt, "_broadcast_rendezvous_endpoint", lambda rank: ("127.0.0.1", 29500))
    ce = vwt.VLLMWeightTransferCheckpointEngine(bucket_size=64 << 20, is_master=True, rollout_dtype=torch.bfloat16)
    ce.vllm_backend = "sparse_nccl"
    ce._client = _FakeClient()
    eng = _FakeEngine()

    # Step 0: seed keeps float8_e4m3fn and uint8 untouched (no bfloat16 cast)
    asyncio.run(ce.send_weights(eng, global_steps=0))
    seed_patches = {p.name: p for p in chunks[0]}
    assert seed_patches["q.weight"].values.dtype == torch.float8_e4m3fn
    assert seed_patches["q.weight_scale"].values.dtype == torch.uint8
    assert seed_patches["norm.weight"].values.dtype == torch.bfloat16

    # Step 1: steady delta emits q.weight (float8_e4m3fn), q.weight_scale (uint8), norm.weight (bfloat16)
    chunks.clear()
    eng.w = eng.w.clone()
    eng.w[0, 32] = 1.0
    eng.norm = eng.norm.clone()
    eng.norm[1] = 2.0
    asyncio.run(ce.send_weights(eng, global_steps=1))
    steady = {p.name: p for p in chunks[0]}
    assert set(steady) == {"q.weight", "q.weight_scale", "norm.weight"}
    assert steady["q.weight"].values.dtype == torch.float8_e4m3fn
    assert steady["q.weight_scale"].values.dtype == torch.uint8
    assert steady["norm.weight"].values.dtype == torch.bfloat16

# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Utilities for distributed training."""

import ctypes
import os
import socket
from datetime import timedelta
from typing import Any

import ray
import torch.distributed
from torch.distributed import TCPStore

from verl.utils.distributed.device import (
    get_device_name,
    get_nccl_backend,
    get_resource_name,
    get_torch_device,
    is_npu_available,
)
from verl.utils.distributed.net_utils import is_ipv6, is_valid_ipv6_address


def set_numa_affinity():
    if is_npu_available:
        # TODO (FightingZhen) libnuma.so is not available in e2e_ascend CI image, remove this code after image update.
        return

    initialized = False
    try:
        libnuma = ctypes.CDLL("libnuma.so")
        if libnuma.numa_available() < 0:
            return

        import pynvml

        pynvml.nvmlInit()
        initialized = True
        device_name = get_resource_name()
        # Avoid ray.init in SFT trainer.
        if ray.is_initialized():
            local_rank = int(ray.get_runtime_context().get_accelerator_ids()[device_name][0])
        else:
            local_rank = int(os.environ["LOCAL_RANK"])
        handle = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
        pynvml.nvmlDeviceSetCpuAffinity(handle)
    except ImportError:
        print("Warning: pynvml not available, skipping NUMA affinity setup")
    except Exception as e:
        print(f"Warning: Failed to set NUMA affinity: {e}")
    finally:
        if initialized:
            pynvml.nvmlShutdown()


def initialize_global_process_group(timeout_second=36000):
    backend = f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}"
    torch.distributed.init_process_group(
        backend=backend,
        timeout=timedelta(seconds=timeout_second),
        init_method=os.environ.get("DIST_INIT_METHOD", None),
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if torch.distributed.is_initialized():
        get_torch_device().set_device(local_rank)
    return local_rank, rank, world_size


def destroy_global_process_group():
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def initialize_global_process_group_ray(timeout_second=None, backend=None):
    # in current ray environment, LOCAL_RANK is always zero.

    import torch.distributed

    timeout = timedelta(seconds=timeout_second) if timeout_second is not None else None
    backend = backend or f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}"
    if not torch.distributed.is_initialized():
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        torch.distributed.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            timeout=timeout,
            init_method=os.environ.get("DIST_INIT_METHOD", None),
        )


def create_tcp_store(
    host: str,
    port: int,
    listen_socket: socket.socket | None = None,
    **kwargs: Any,
) -> TCPStore:
    """Create a TCPStore, optionally taking ownership of ``listen_socket``."""
    if listen_socket is None:
        return TCPStore(host_name=host, port=port, **kwargs)

    listen_fd = listen_socket.detach()
    try:
        return TCPStore(
            host_name=host,
            port=port,
            master_listen_fd=listen_fd,
            **kwargs,
        )
    except Exception:
        socket.close(listen_fd)
        raise


def stateless_init_process_group(master_address, master_port, rank, world_size, device):
    """
    vLLM provides `StatelessProcessGroup` to create a process group
    without considering the global process group in torch.distributed.
    It is recommended to create `StatelessProcessGroup`, and then initialize
    the data-plane communication (NCCL) between external (train processes)
    and vLLM workers.
    """
    # NOTE: If it is necessary to support weight synchronization with the sglang backend in the future,
    # the following can be used:
    # from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    # from sglang.srt.distributed.utils import statelessprocessgroup

    from torch.distributed import TCPStore
    from vllm.distributed.utils import StatelessProcessGroup

    from verl.utils.distributed.device import is_npu_available

    if is_npu_available:
        from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator as PyNcclCommunicator
    else:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    def create_process_group(
        host: str,
        port: int,
        rank: int,
        world_size: int,
        data_expiration_seconds: int = 3600,
        store_timeout: int = 300,
        listen_socket: socket.socket | None = None,
    ) -> "StatelessProcessGroup":
        """
        This is copied from vllm/distributed/utils.py:StatelessProcessGroup.create
        Modified to support ipv6 stateless communication groups."""
        launch_server = rank == 0
        if launch_server and listen_socket is None:
            if is_ipv6(master_address):
                listen_socket = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            else:
                listen_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listen_socket.bind((host, port))
            listen_socket.listen()
            listen_fd = listen_socket.fileno()
        else:
            listen_socket = None
            listen_fd = None

        import vllm
        from packaging import version

        _VLLM_VERSION = version.parse(vllm.__version__)
        if _VLLM_VERSION >= version.parse("0.19.0"):
            store = create_tcp_store(
                host=host,
                port=port,
                listen_socket=listen_socket,
                world_size=world_size,
                is_master=launch_server,
                timeout=timedelta(seconds=store_timeout),
                use_libuv=False,
            )
            pg = StatelessProcessGroup(
                rank=rank,
                world_size=world_size,
                store=store,
                data_expiration_seconds=data_expiration_seconds,
            )
        else:
            store = TCPStore(
                host_name=host,
                port=port,
                world_size=world_size,
                is_master=launch_server,
                timeout=timedelta(seconds=store_timeout),
                use_libuv=False,  # for now: github.com/pytorch/pytorch/pull/150215
                master_listen_fd=listen_fd,
            )

            pg = StatelessProcessGroup(
                rank=rank,
                world_size=world_size,
                store=store,
                socket=listen_socket,
                data_expiration_seconds=data_expiration_seconds,
            )
        return pg

    pg = create_process_group(host=master_address, port=master_port, rank=rank, world_size=world_size)

    pynccl = PyNcclCommunicator(pg, device=device)
    return pynccl


def patch_vllm_stateless_process_group_ipv6() -> None:
    """Patch vLLM's ``StatelessProcessGroup.create`` to bind ``AF_INET6`` sockets for IPv6 hosts."""
    try:
        from vllm.distributed.utils import StatelessProcessGroup
    except ImportError:
        return

    orig_create = getattr(StatelessProcessGroup, "create", None)
    if orig_create is None or getattr(orig_create, "_verl_ipv6_patched", False):
        return

    import inspect
    from functools import wraps

    sig = inspect.signature(orig_create)
    has_listen_socket = "listen_socket" in sig.parameters

    @wraps(orig_create)
    def _create_with_ipv6(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        host = bound.arguments.get("host")
        port = bound.arguments.get("port")
        rank = bound.arguments.get("rank")
        listen_socket = bound.arguments.get("listen_socket") if has_listen_socket else None

        clean_host = host.strip("[]") if isinstance(host, str) else host
        if isinstance(clean_host, str) and is_valid_ipv6_address(clean_host):
            bound.arguments["host"] = clean_host
            if rank == 0 and listen_socket is None:
                sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind((clean_host, port))
                    sock.listen()
                    if has_listen_socket:
                        bound.arguments["listen_socket"] = sock
                        return orig_create(*bound.args, **bound.kwargs)
                    store = create_tcp_store(
                        host=clean_host,
                        port=port,
                        listen_socket=sock,
                        world_size=bound.arguments["world_size"],
                        is_master=True,
                        timeout=timedelta(seconds=bound.arguments.get("store_timeout", 300)),
                        use_libuv=False,
                    )
                    return StatelessProcessGroup(
                        rank=rank,
                        world_size=bound.arguments["world_size"],
                        store=store,
                        data_expiration_seconds=bound.arguments.get("data_expiration_seconds", 3600),
                    )
                except Exception:
                    if sock.fileno() != -1:
                        sock.close()
                    raise

        return orig_create(*bound.args, **bound.kwargs)

    _create_with_ipv6._verl_ipv6_patched = True
    StatelessProcessGroup.create = staticmethod(_create_with_ipv6)


def patch_vllm_pynccl_e8m0_dtype() -> None:
    """Map ``torch.float8_e8m0fnu`` to ``ncclUint8`` in vLLM's pynccl wrapper.

    vLLM's ``ncclDataTypeEnum._torch_to_nccl_map`` omits ``float8_e8m0fnu``
    (UE8M0 scales in DeepSeek-V4 MXFP4/FP8), even though raw NCCL broadcast
    transfers opaque bytes identically to ``ncclUint8``.
    """
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is None:
        return
    try:
        from vllm.distributed.device_communicators.pynccl_wrapper import ncclDataTypeEnum
    except ImportError:
        return

    if e8m0 in ncclDataTypeEnum._torch_to_nccl_map():
        return

    import functools

    orig_map = ncclDataTypeEnum._torch_to_nccl_map

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _patched_torch_to_nccl_map(cls) -> dict[torch.dtype, int]:
        mapping = dict(orig_map())
        mapping.setdefault(e8m0, cls.ncclUint8)
        return mapping

    ncclDataTypeEnum._torch_to_nccl_map = _patched_torch_to_nccl_map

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
"""Sticky NVFP4 global scale shared by QAT fake-quant and weight export.

Kept separate from the Triton quant kernels so the scale decision can run
where Triton is not installed.
"""

from __future__ import annotations

import torch

__all__ = ["StickyNVFP4Scales", "shared_sticky_nvfp4", "sticky_nvfp4_global_scale"]


def sticky_nvfp4_global_scale(
    new_gscale: torch.Tensor,
    sticky_gscale: torch.Tensor | None,
    *,
    upper_tol: float = 0.0,
    lower_tol: float = 0.0,
    headroom: float = 0.0,
) -> tuple[torch.Tensor, bool]:
    """Hold the NVFP4 grid until amax leaves the tolerance band.

    ``global_scale = (6 * 448) / amax``. A larger amax lowers the scale and
    clips, so any drop past ``upper_tol`` refreshes immediately. A smaller amax
    raises the scale and only refreshes past ``lower_tol``. Refresh divides by
    ``1 + headroom`` so the next amax increase has room before the next drop.
    ``headroom == 0`` returns ``new_gscale`` unchanged on refresh.
    """
    new_gscale = new_gscale.detach().reshape(1)
    if sticky_gscale is None:
        if headroom == 0:
            return new_gscale, True
        return new_gscale / (1.0 + headroom), True
    sticky = sticky_gscale.detach().reshape(1).to(dtype=new_gscale.dtype, device=new_gscale.device)
    refresh = bool(((new_gscale < sticky * (1.0 - upper_tol)) | (new_gscale > sticky * (1.0 + lower_tol))).any().item())
    if not refresh:
        return sticky, False
    if headroom == 0:
        return new_gscale, True
    return new_gscale / (1.0 + headroom), True


class StickyNVFP4Scales:
    """Process-local sticky scales. Train and export share a scale when they use the same key."""

    def __init__(self, upper_tol: float = 0.0, lower_tol: float = 0.0, headroom: float = 0.0):
        self.upper_tol = upper_tol
        self.lower_tol = lower_tol
        self.headroom = headroom
        self._scales: dict[str, torch.Tensor] = {}
        self.refresh: dict[str, bool] = {}

    def __call__(self, key: str, *tensors: torch.Tensor) -> tuple[torch.Tensor, bool]:
        from verl.workers.qat.kernel.nvfp4 import nvfp4_global_scale

        chosen, refresh = sticky_nvfp4_global_scale(
            nvfp4_global_scale(*tensors),
            self._scales.get(key),
            upper_tol=self.upper_tol,
            lower_tol=self.lower_tol,
            headroom=self.headroom,
        )
        self._scales[key] = chosen.detach().cpu()
        self.refresh[key] = refresh
        return chosen, refresh


_SHARED_STICKY = StickyNVFP4Scales()


def shared_sticky_nvfp4() -> StickyNVFP4Scales:
    return _SHARED_STICKY

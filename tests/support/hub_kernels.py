"""Transformers' Hub activation kernels, simulated on any device.

Transformers 5.27 depends on ``kernels`` and kernelizes every
``from_pretrained`` load by default.  On CUDA that replaces each activation
module's forward with a Hub kernel that runs on CUDA alone (gemma's
``gelu_tanh_forward``, llama and qwen's SiLU), set on the instance as
``kernels``' own ``_replace_forward`` does.  :func:`swap_in_device_kernels`
makes the same swap with ``torch.library`` ops registered for one device
type, so a call on any other device fails in the dispatcher with the real
kernel's ``NotImplementedError``.  Bound to ``"cpu"``, a CPU test stands in
for a CUDA load; bound to ``"cuda"``, a CPU model holds a kernel it cannot
run.
"""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Literal

import torch
import torch.nn as nn
from transformers.activations import GELUTanh, SiLUActivation

_Op = Callable[[torch.Tensor], torch.Tensor]
DeviceType = Literal["cpu", "cuda"]

__all__ = ["swap_in_device_kernels"]


def _device_only(name: str, fn: _Op, device_type: DeviceType) -> _Op:
    return torch.library.custom_op(
        f"drowse_tests::{name}_{device_type}_only", mutates_args=(),
        device_types=device_type,
    )(fn)


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return nn.functional.gelu(x, approximate="tanh")


def _silu(x: torch.Tensor) -> torch.Tensor:
    return nn.functional.silu(x)


_KERNELS: dict[DeviceType, dict[type[nn.Module], _Op]] = {
    device_type: {
        GELUTanh: _device_only("gelu_tanh", _gelu_tanh, device_type),
        SiLUActivation: _device_only("silu", _silu, device_type),
    }
    for device_type in ("cpu", "cuda")
}


def swap_in_device_kernels(model: nn.Module, device_type: DeviceType) -> int:
    """Swap each GELU-tanh and SiLU activation's forward for an op that runs
    on ``device_type`` alone; return how many were swapped."""
    swapped = 0
    for module in model.modules():
        op = _KERNELS[device_type].get(type(module))
        if op is None:
            continue

        def forward(_self: nn.Module, x: torch.Tensor, op: _Op = op) -> torch.Tensor:
            return op(x)

        module.forward = MethodType(forward, module)
        swapped += 1
    return swapped

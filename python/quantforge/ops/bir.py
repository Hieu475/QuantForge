"""W4A16 / W3A16 GEMM of group size 128 by the register-B kernel of `runtime/bir_decode.cu`; on by default in the vLLM plugin
(`QUANTFORGE_BIR=0` turns it off), within a memory budget when the standard weights are kept too (`QUANTFORGE_BIR_BUDGET_MB`, default 20 % of the GPU).

The weights of a layer are repacked once into the order of the mma fragments (4.5 bits per weight with group size 128) and the kernel takes any number of
rows. Measurements: CHANGELOG.md, `benchmarks/ops/bir_vs_marlin.py`."""
import os
from typing import Optional

import torch


def enabled() -> bool:
    return os.environ.get("QUANTFORGE_BIR", "1") != "0" and hasattr(torch.ops.quantforge, "bir_decode")


def one_copy() -> bool:
    """On unless QUANTFORGE_BIR_ONE_COPY=0: layers with repacked weights drop the original layout, so the kernel costs no memory and takes every row count."""
    return os.environ.get("QUANTFORGE_BIR_ONE_COPY", "1") != "0"


DEFAULT_BUDGET = 0.20    # of the GPU's memory, for the repacked copies when QUANTFORGE_BIR_BUDGET_MB is not set (Qwen2.5-7B: 4.2 GiB of 24)


def budget_bytes(device=None) -> float:
    """Most bytes of repacked weight copies one process makes: QUANTFORGE_BIR_BUDGET_MB, else DEFAULT_BUDGET of the device's memory."""
    env = os.environ.get("QUANTFORGE_BIR_BUDGET_MB")
    if env:
        return float(env) * 2 ** 20
    return DEFAULT_BUDGET * torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device()).total_memory


def applicable(K: int, N: int, group_size: int, device=None) -> bool:
    if not enabled() or group_size != 128 or K % 128 or N % 128 or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8        # cp.async, mma.m16n8k16


def repack(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """The flat tensor of the kernel's weight layout, from the standard layout (packed [K, N/2] int8, scale [K/128, N], zero [K/128, N]). ``bits`` 3: the
    values are 0..7 (in the 4-bit container of ``packed``) and the tensor is int8 instead of uint8 (the op reads the bit width off the dtype)."""
    return torch.ops.quantforge.bir_repack(packed.contiguous(), scale.half().contiguous(), zero.to(torch.int8).contiguous(), bits)


def for_op(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """The repacked weights as the ``bir`` argument of ``quantforge::w4a16_gemm_dec``: [1, L] (the op tells "repacked" from "not repacked" by it)."""
    # The copy is deliberate. It moves the weights to a block allocated after the repacking's temporaries; without it the allocator's free blocks end up laid
    # out so that vLLM runs out of memory on a full card (Llama-3.2-3B on 6 GB, gpu_memory_utilization 0.66: 7 of 12 sweeps failed, 8 of 8 passed with it).
    return repack(packed, scale, zero, bits).view(1, -1).clone()


def none(device) -> torch.Tensor:
    """The ``bir`` argument of a layer without repacked weights (the op then runs ``w4a16_gemm_kfold``)."""
    return torch.empty(0, 0, dtype=torch.uint8, device=device)


def decode(x: torch.Tensor, weights: torch.Tensor, K: int, N: int, S: int = 0, bias: Optional[torch.Tensor] = None, tiles: int = 0) -> torch.Tensor:
    """f16 ``x`` [..., K] @ the repacked weights (+ f16 bias): f16 [..., N]. ``S``: the K split; ``tiles``: 16-row tiles per row block (1..4); 0 = the planned
    value of the shape and row count."""
    lead = x.shape[:-1]
    y = torch.ops.quantforge.bir_decode(x.reshape(-1, K).contiguous(), weights, K, N, S, bias, tiles)
    return y.reshape(*lead, N)

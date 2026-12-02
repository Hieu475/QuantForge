"""Decode (1..16 rows) of INT4 weights with group size 128 by the register-B kernel of `runtime/bir_decode.cu`, EXPERIMENTAL and off unless `QUANTFORGE_BIR=1`.

The weights of a layer are repacked once (a second copy of the INT4 weights, scales and zero points, 4.5 bits per weight with group size 128) into the order of the
mma fragments; `decode` runs the kernel for calls of up to 16 rows, the other row counts keep the compiled kernels (which need the standard layout). Measurements:
CHANGELOG.md, `benchmarks/bir_ab.py`."""
import os
from typing import Optional

import torch

TARGET_BLOCKS_PER_SM = 4          # grid blocks (64 columns x 2 warps x one K slice each) per SM that the K split aims at


def enabled() -> bool:
    return os.environ.get("QUANTFORGE_BIR") == "1" and hasattr(torch.ops.quantforge, "bir_decode")


def applicable(K: int, N: int, group_size: int, device=None) -> bool:
    if not enabled() or group_size != 128 or K % 128 or N % 128 or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8        # cp.async, mma.m16n8k16


def splits(K: int, N: int, device=None) -> int:
    """K slices: the divisor of K / 128 whose grid (N / 128 blocks per slice) is nearest, in ratio, to `TARGET_BLOCKS_PER_SM` blocks per SM."""
    device = torch.cuda.current_device() if device is None else device
    want = TARGET_BLOCKS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count
    per_slice, chunks = N // 128, K // 128
    best, best_d = 1, float("inf")
    for s in range(1, chunks + 1):
        if chunks % s:
            continue
        d = max(per_slice * s / want, want / (per_slice * s))
        if d < best_d:
            best, best_d = s, d
    return best


def repack(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    """The flat uint8 tensor of the kernel's weight layout, from the standard layout (packed [K, N/2] int8, scale [K/128, N], zero [K/128, N])."""
    return torch.ops.quantforge.bir_repack(packed.contiguous(), scale.half().contiguous(), zero.to(torch.int8).contiguous())


def decode(x: torch.Tensor, weights: torch.Tensor, K: int, N: int, S: int, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """f16 ``x`` [..., K] with at most 16 rows in all, @ the repacked weights (+ f16 bias): f16 [..., N]."""
    lead = x.shape[:-1]
    y = torch.ops.quantforge.bir_decode(x.reshape(-1, K).contiguous(), weights, K, N, S, bias)
    return y.reshape(*lead, N)

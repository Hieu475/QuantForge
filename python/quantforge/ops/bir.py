"""Decode (1..64 rows) of INT4 weights with group size 128 by the register-B kernels of `runtime/bir_decode.cu`; on by default in the vLLM plugin
(`QUANTFORGE_BIR=0` turns it off), within a memory budget for the second copy of the weights (`QUANTFORGE_BIR_BUDGET_MB`, default 20 % of the GPU).

The weights of a layer are repacked once (a second copy of the INT4 weights, scales and zero points, 4.5 bits per weight with group size 128) into the order of the
mma fragments; `decode` runs the kernel for calls of up to 16 rows, the other row counts keep the compiled kernels (which need the standard layout). Measurements:
CHANGELOG.md, `benchmarks/ops/bir_ab.py`."""
import os
from typing import Optional

import torch

TARGET_BLOCKS_PER_SM = 2          # grid blocks (128 columns, one K slice each) per SM that the K split aims at. RTX 4050, kernel variant 2: weights
                                  # from DRAM (what decode of a model larger than L2 sees), 1-8 rows: best at 2; weights in L2: 5-7


def enabled() -> bool:
    return os.environ.get("QUANTFORGE_BIR", "1") != "0" and hasattr(torch.ops.quantforge, "bir_decode")


def one_copy() -> bool:
    """On unless QUANTFORGE_BIR_ONE_COPY=0: layers with repacked weights drop the original layout; their calls past QUANTFORGE_BIR_MAX_ROWS rows run the
    prefill kernel (variant 4) on the repacked weights, so the register-B decode costs no memory."""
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


def repack(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, variant: int = 0) -> torch.Tensor:
    """The flat uint8 tensor of the kernel's weight layout, from the standard layout (packed [K, N/2] int8, scale [K/128, N], zero [K/128, N])."""
    return torch.ops.quantforge.bir_repack(packed.contiguous(), scale.half().contiguous(), zero.to(torch.int8).contiguous(), variant)


def for_op(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, S: int, bits: int = 4) -> torch.Tensor:
    """The repacked weights as the ``bir`` argument of ``quantforge::w4a16_gemm_dec``: uint8 [S, L], the K split carried by the shape (a graph
    compiled once and cached by vLLM stays right for weights split differently), padded at the end to S * L bytes. ``bits`` 3: the values are 0..7 (in the
    4-bit container of `packed`), the layout is that of repack variant 2 and the tensor is int8 instead of uint8 (the op reads the bit width off the dtype)."""
    flat = repack(packed, scale, zero, 1 if bits == 4 else 2)    # the op runs kernel variant 2, which reads the K-permuted layout of variant 1
    L = -(-flat.numel() // (16 * S)) * 16
    out = torch.zeros(S * L, dtype=flat.dtype, device=flat.device)
    out[:flat.numel()] = flat
    return out.view(S, L)


def none(device) -> torch.Tensor:
    """The ``bir`` argument of a layer without repacked weights (the op then runs ``w4a16_gemm_kfold``)."""
    return torch.empty(0, 0, dtype=torch.uint8, device=device)


def decode(x: torch.Tensor, weights: torch.Tensor, K: int, N: int, S: int, bias: Optional[torch.Tensor] = None, variant: int = 0) -> torch.Tensor:
    """f16 ``x`` [..., K] with at most 16 rows in all (64 for variants 2 and 3), @ the repacked weights (+ f16 bias): f16 [..., N]. ``variant``: the
    kernel (0: activations through shared memory; 1: in registers; 2: in registers with the mma operands swapped, past 8 rows the medium-batch
    kernel with its own K split; 3: the medium-batch kernel, in-block K split over 4 warps, with these S slices); 1, 2 and 3 need the weights of
    ``repack(..., 1)``."""
    lead = x.shape[:-1]
    y = torch.ops.quantforge.bir_decode(x.reshape(-1, K).contiguous(), weights, K, N, S, bias, variant)
    return y.reshape(*lead, N)

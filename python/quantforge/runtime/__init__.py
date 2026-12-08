

import hashlib
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_UNITS = ("torch_runtime.cpp", "kfold_reduce.cu", "moe_kernels.cu", "act_quant.cu", "bir_decode.cu")


def ext_sources() -> list:
    """The translation units of the ``quantforge_rt`` extension."""
    return [str(_DIR / n) for n in _UNITS]


def ext_cflags() -> dict:
    """Keyword arguments for ``cpp_extension.load``. torch rebuilds when the units or the flags change, not when an included header does:
    the hash of the ``.cuh`` files goes into the flags so that editing one rebuilds."""
    h = hashlib.sha1()
    for p in sorted(_DIR.rglob("*.cuh")):
        h.update(p.name.encode() + p.read_bytes())
    flag = f"-DQF_HEADERS=0x{h.hexdigest()[:8]}"
    return {"extra_cflags": [flag], "extra_cuda_cflags": [flag]}

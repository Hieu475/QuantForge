

import hashlib
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_UNITS = ("torch_runtime.cpp", "kfold_reduce.cu", "moe_kernels.cu", "act_quant.cu", "bir_decode.cu")


def ext_sources() -> list:
    """The translation units of the ``quantforge_rt`` extension."""
    return [str(_DIR / n) for n in _UNITS]


def path_maps() -> list[str]:
    """Compiler flags that keep this machine's directories (and so the user name) out of the binaries a kernel pack ships: ``__FILE__`` and
    debug paths are rewritten. The last matching map wins, so the general one comes first."""
    maps = [(str(Path.home()), "~"), (sys.prefix, "python"), (str(_DIR.parent), "quantforge")]
    return [f"-ffile-prefix-map={old}={new}" for old, new in maps]


def ext_cflags() -> dict:
    """Keyword arguments for ``cpp_extension.load``. torch rebuilds when the units or the flags change, not when an included header does:
    the hash of the ``.cuh`` files goes into the flags so that editing one rebuilds."""
    h = hashlib.sha1()
    for p in sorted(_DIR.rglob("*.cuh")):
        h.update(p.name.encode() + p.read_bytes())
    flag = f"-DQF_HEADERS=0x{h.hexdigest()[:8]}"
    maps = path_maps()
    return {"extra_cflags": [flag, *maps], "extra_cuda_cflags": [flag, *(a for m in maps for a in ("-Xcompiler", m))]}

"""`e2e.prebuild`: the planners compile their candidates in parallel and then build them as before. Each kernel is compiled once, the abandoned calls do
nothing after the compile step (not even inside an `except Exception`), a failed compile is raised by the real call, and nothing reaches a kernel pack
from the worker threads."""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402
from quantforge.compiler import e2e  # noqa: E402
from quantforge.compiler.e2e import W4A16GemmF16, dequant_reference, pack_int4  # noqa: E402

K, N, G = 256, 256, 128
OPTS = [f"block-tile-m=32 warp-tile-m=32 warp-tile-n=32 block-tile-n=64 block-tile-k={bk} smem-stages={s} prefetch-distance=1" for bk, s in
        ((32, 1), (64, 1), (64, 2))]


@pytest.fixture
def compiles(monkeypatch):
    """The (options, thread) of every real compilation; the persistent kernel cache is off, so nothing is found on disk."""
    _require_gpu()
    monkeypatch.setenv("QUANTFORGE_NO_KERNEL_CACHE", "1")
    monkeypatch.setenv("QUANTFORGE_COMPILE_JOBS", "3")
    monkeypatch.delenv("QUANTFORGE_PACK_RECORD", raising=False)
    monkeypatch.setattr(e2e, "_prefetched", {})
    seen = []
    real = e2e._compile_ir_uncached

    def spy(ir, workdir, chip, pipeline_opts):
        seen.append((pipeline_opts, threading.get_ident()))
        return real(ir, workdir, chip, pipeline_opts)

    monkeypatch.setattr(e2e, "_compile_ir_uncached", spy)
    return seen


def _build(opts):
    return W4A16GemmF16.build(32, K, N, G, bias=False, pipeline_opts=opts)


def test_candidates_are_compiled_once_off_the_main_thread_and_then_work(compiles):
    after = []

    def call(opts):
        try:
            _build(opts)
            after.append(opts)                      # must not be reached on a prebuild thread
        except Exception:  # noqa: BLE001 - as in the planners: it must not swallow the end of an abandoned call
            after.append("swallowed")

    e2e.prebuild([lambda o=o: call(o) for o in OPTS])
    assert after == [] and len(compiles) == len(OPTS)
    assert all(t != threading.get_ident() for _, t in compiles)
    kernels = [_build(o) for o in OPTS]
    assert len(compiles) == len(OPTS)               # handed over: the real calls compiled nothing
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // G, N, device="cuda", generator=g) * 0.02 + 0.002).half()
    zero = torch.randint(6, 10, (K // G, N), device="cuda", dtype=torch.int8, generator=g)
    x = torch.randn(32, K, device="cuda", generator=g).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    for k in kernels:
        y = torch.empty(32, N, device="cuda", dtype=torch.half)
        k.launch(x, pack_int4(q), scale, zero, None, y)
        torch.cuda.synchronize()
        assert (y.float() - ref).abs().max() < 2e-3 * ref.abs().max() + 1e-2
    _build(OPTS[0])
    assert len(compiles) == len(OPTS) + 1           # the hand-over is used once; this later build is an ordinary one


def test_the_same_kernel_asked_for_twice_is_compiled_once(compiles):
    e2e.prebuild([lambda: _build(OPTS[0]) for _ in range(6)])
    assert len(compiles) == 1


def test_a_failed_compile_is_raised_by_the_real_call(compiles):
    bad = "block-tile-m=32 warp-tile-m=32 warp-tile-n=32 block-tile-n=64 block-tile-k=32 smem-stages=1 register-tile=false"      # rejected by the compiler
    e2e.prebuild([lambda: _build(bad), lambda: _build(OPTS[0])])
    assert len(compiles) == 2
    with pytest.raises(RuntimeError, match="accumulator in registers"):
        _build(bad)
    _build(OPTS[0])
    assert len(compiles) == 2


def test_nothing_is_recorded_into_a_pack_from_a_prebuild(compiles, monkeypatch, tmp_path):
    monkeypatch.setenv("QUANTFORGE_PACK_RECORD", str(tmp_path))
    with e2e.pause_recording():                     # a planner: its pause is per thread, so the workers do not see it
        e2e.prebuild([lambda o=o: _build(o) for o in OPTS])
        for o in OPTS:
            _build(o)
    assert not list(tmp_path.rglob("*.so"))
    e2e.prebuild([lambda o=o: _build(o) for o in OPTS[:2]])
    assert not list(tmp_path.rglob("*.so"))         # compiled, but not used yet
    _build(OPTS[0])
    assert len(list(tmp_path.rglob("*.so"))) == 1


def test_one_job_means_no_prebuild(compiles, monkeypatch):
    monkeypatch.setenv("QUANTFORGE_COMPILE_JOBS", "1")
    called = []
    e2e.prebuild([lambda: called.append(1), lambda: called.append(2)])
    assert called == [] and compiles == []

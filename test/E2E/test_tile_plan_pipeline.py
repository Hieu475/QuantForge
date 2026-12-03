"""The planner's second stage, `tile_plan.plan_pipeline`: other depths of the load pipeline for the planned 16..256-row tiles. Its candidates, when it
takes one, that caches and packs without it stay valid, and that deeper pipelines are exact in the kernels the op builds."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402
from test_tile_plan_narrow import _check_through_the_op  # noqa: E402
from quantforge.compiler.e2e import W4A16Gemm, W4A16GemmF16, dequant_reference, pack_int4  # noqa: E402

G = 128
DECODE = "decode=true block-tile-n=128 warp-tile-n=16 block-tile-k=64 smem-stages=1 prefetch-distance=1"
SKINNY = "block-tile-m=32 warp-tile-m=16 warp-tile-n=32 block-tile-n=128 block-tile-k=64 smem-stages=1 prefetch-distance=1"


def test_pipeline_candidates_keep_the_tile_and_vary_depth_and_k():
    from quantforge.planners import tile_plan

    cands = tile_plan.pipeline_candidates(SKINNY, 3584)
    assert cands[0] == SKINNY and len(cands) == len(set(cands)) == 3 * len(tile_plan._PIPES)
    strip = lambda o: sorted(w for w in o.split() if not w.startswith(("smem-stages=", "prefetch-distance=", "block-tile-k=")))  # noqa: E731
    for o in cands:
        assert strip(o) == strip(SKINNY)
        assert len(re.findall(r"smem-stages=", o)) == 1 and len(re.findall(r"prefetch-distance=", o)) == 1
    assert {int(re.search(r"block-tile-k=(\d+)", o).group(1)) for o in cands} == {32, 64, 128}
    # K = 1536 + 64: not a multiple of 128, so no 128-deep sibling
    assert {int(re.search(r"block-tile-k=(\d+)", o).group(1)) for o in tile_plan.pipeline_candidates(SKINNY, 1600)} == {32, 64}


def test_lookup_takes_the_pipeline_plan_and_the_switch_ignores_it(monkeypatch, tmp_path):
    _require_gpu()
    from quantforge.planners import tile_plan

    cache = tmp_path / "tune.json"
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(cache))
    monkeypatch.delenv("QUANTFORGE_NO_PIPE_PLAN", raising=False)
    gpu = tile_plan._gpu()
    first, second = SKINNY, tile_plan.with_pipe(SKINNY, 3, 2)
    cache.write_text(json.dumps({tile_plan._key(32, 3584, 4608, gpu): first}))
    assert tile_plan.lookup(32, 3584, 4608) == first                       # a cache without the second stage
    cache.write_text(json.dumps({tile_plan._key(32, 3584, 4608, gpu): first, tile_plan._pipe_key(32, 3584, 4608, gpu): second}))
    assert tile_plan.lookup(32, 3584, 4608) == second
    cache.write_text(json.dumps({tile_plan._key(32, 3584, 4608, gpu): first, tile_plan._pipe_key(32, 3584, 4608, gpu): ""}))
    assert tile_plan.lookup(32, 3584, 4608) == first                       # "": the stage kept the planned schedule
    cache.write_text(json.dumps({tile_plan._key(32, 3584, 4608, gpu): first, tile_plan._pipe_key(32, 3584, 4608, gpu): second}))
    monkeypatch.setenv("QUANTFORGE_NO_PIPE_PLAN", "1")
    assert tile_plan.lookup(32, 3584, 4608) == first
    assert tile_plan.plan_pipeline(32, 3584, 4608) is None


@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("confirmed", [True, False])
def test_a_deeper_pipeline_must_win_twice(rows, confirmed, monkeypatch, tmp_path):
    _require_gpu()
    from quantforge.planners import tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_PIPE_PLAN", raising=False)
    calls = []

    def timer(runs, hot=()):
        calls.append(len(runs))
        if len(calls) == 1:                                   # the screening: candidate 3 looks 20 % faster
            return [0.8 if i == 3 else 1.0 for i in range(len(runs))]
        return [1.0, 0.8 if confirmed else 0.99]              # the two alone

    monkeypatch.setattr(tile_plan, "_time_two_passes", timer)
    got = tile_plan.plan_pipeline(rows, 1536, 2176)           # (N > 2048: the 16-row planner takes it)
    assert len(calls) == 2 and calls[0] > 8 and calls[1] == 2
    key = tile_plan._pipe_key(rows, 1536, 2176, tile_plan._gpu())
    stored = json.loads((tmp_path / "tune.json").read_text())[key]
    if confirmed:
        assert got and stored == got and tile_plan.lookup(rows, 1536, 2176) == got
    else:
        assert got is None and stored == ""
    assert tile_plan.plan_pipeline(rows, 1536, 2176) == got and len(calls) == 2      # cached: nothing measured again


def test_a_small_gain_is_not_taken(monkeypatch, tmp_path):
    _require_gpu()
    from quantforge.planners import tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_PIPE_PLAN", raising=False)
    calls = []
    monkeypatch.setattr(tile_plan, "_time_two_passes", lambda runs, hot=(): calls.append(1) or [0.98 if i == 2 else 1.0 for i in range(len(runs))])
    assert tile_plan.plan_pipeline(32, 1536, 2176) is None and len(calls) == 1       # 2 %: no second measurement, nothing taken


@pytest.mark.parametrize("stages,distance", [(2, 1), (3, 2), (3, 1), (1, 0)])
def test_deeper_pipelines_of_32_rows_through_the_op(stages, distance, monkeypatch):
    from quantforge.planners import tile_plan

    _check_through_the_op(32, 3584, 4608, tile_plan.with_pipe(SKINNY, stages, distance), monkeypatch)


@pytest.mark.parametrize("stages,distance", [(2, 1), (3, 2), (3, 1), (1, 0)])
@pytest.mark.parametrize("m", [1, 7, 8, 16])
def test_deeper_pipelines_of_the_decode_tile_through_the_op(m, stages, distance, monkeypatch):
    """1..16 rows with the exact-row kernels (`valid-rows`, no padded copy) and the padded ones, with and without bias."""
    _require_gpu()
    import quantforge.ops.torch_ops as qt
    from quantforge.planners import tile_plan

    K, N = 3584, 4608
    opts = tile_plan.with_pipe(DECODE, stages, distance)
    built = []
    for cls in (W4A16Gemm, W4A16GemmF16):
        real = cls.build.__func__

        def spy(c, *a, _real=real, **kw):
            built.append(kw.get("pipeline_opts", ""))
            return _real(c, *a, **kw)

        monkeypatch.setattr(cls, "build", classmethod(spy))
    monkeypatch.setattr(tile_plan, "lookup", lambda r, k, n: opts if r == 16 else None)
    g = torch.Generator(device="cuda").manual_seed(100 * m + 10 * stages + distance)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // G, N, device="cuda", generator=g) * 0.02 + 0.002).half()
    zero = torch.randint(6, 10, (K // G, N), device="cuda", dtype=torch.int8, generator=g)
    x = torch.randn(m, K, device="cuda", generator=g).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    qt.clear_cache()
    try:
        before = qt.DENSE_FALLBACKS
        for b in (None, bias):
            want = ref if b is None else ref + b.float()
            for _ in range(2):
                y = torch.ops.quantforge.w4a16_gemm(x, pack_int4(q), scale, zero, G, b, "none").float()
                assert y.shape == want.shape
                assert (y - want).abs().max() < 2e-3 * want.abs().max() + 1e-2, (opts, m, b is not None)
        assert qt.DENSE_FALLBACKS == before
        assert built and all(o.startswith(opts) for o in built), built
    finally:
        qt.clear_cache()

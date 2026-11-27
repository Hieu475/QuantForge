"""96..256 rows on an underfilled grid (fewer blocks than SMs: narrow N on a large GPU): the narrow-column-block candidates of `tile_plan` are
correct in every kernel the op builds from `default_opts`, the planner adds them only there, and plans without them (older packs) stay usable."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402
from quantforge.e2e import W4A16Gemm, W4A16GemmF16, dequant_reference, pack_int4  # noqa: E402

K, N, G = 1536, 1536, 128


def _narrow(rows):
    from quantforge import tile_plan

    return [tile_plan._opts_narrow(*c) for c in tile_plan._narrow_candidates(rows)]


@pytest.mark.parametrize("rows,index", [(r, i) for r, n in ((96, 3), (128, 5), (256, 5)) for i in range(n)])
def test_narrow_candidate_through_the_op(rows, index, monkeypatch):
    """f16-store kernel (with and without bias), the f32 overwrite path with SiLU and SwiGLU, through the registered torch op."""
    _require_gpu()
    import quantforge.torch_ops as qt
    from quantforge import tile_plan

    opts = _narrow(rows)[index]
    built = []                                       # the options of every kernel the op builds (the C++ runtime asks Python for them)
    for cls in (W4A16Gemm, W4A16GemmF16):
        real = cls.build.__func__

        def spy(c, *a, _real=real, **kw):
            built.append(kw.get("pipeline_opts", ""))
            return _real(c, *a, **kw)

        monkeypatch.setattr(cls, "build", classmethod(spy))
    monkeypatch.setattr(tile_plan, "lookup", lambda r, k, n: opts if r == rows else None)
    g = torch.Generator(device="cuda").manual_seed(rows + index)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // G, N, device="cuda", generator=g) * 0.02 + 0.002).half()
    zero = torch.randint(6, 10, (K // G, N), device="cuda", dtype=torch.int8, generator=g)
    x = torch.randn(rows, K, device="cuda", generator=g).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    qt.clear_cache()
    try:
        assert qt.default_opts(rows, K, N) == opts
        before = qt.DENSE_FALLBACKS
        for b, act in ((None, "none"), (bias, "none"), (None, "silu"), (None, "swiglu")):
            y = torch.ops.quantforge.w4a16_gemm(x, pack_int4(q), scale, zero, G, b, act).float()
            want = ref if b is None else ref + b.float()
            if act == "silu":
                want = torch.nn.functional.silu(ref)
            elif act == "swiglu":
                want = torch.nn.functional.silu(ref[:, 0::2]) * ref[:, 1::2]
            assert y.shape == want.shape
            assert (y - want).abs().max() < 2e-3 * want.abs().max() + 1e-2, (opts, b is not None, act)
        assert qt.DENSE_FALLBACKS == before
        assert len(built) >= 3 and all(b.startswith(opts) for b in built), built     # f16 (+bias), SiLU, SwiGLU: all with the candidate
    finally:
        qt.clear_cache()      # no kernel built with the forced options may stay for later tests


def test_underfilled_depends_on_the_sm_count(monkeypatch):
    _require_gpu()
    from quantforge import tile_plan

    class Props:
        multi_processor_count = 82

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: Props)
    assert tile_plan.underfilled(128, 8960, 1536) and tile_plan.underfilled(256, 1536, 2048)
    assert not tile_plan.underfilled(128, 1536, 17920)      # 280 blocks
    assert not tile_plan.underfilled(64, 1536, 1536)        # the 17..64-row kernels have their own planners
    Props.multi_processor_count = 20
    assert not tile_plan.underfilled(128, 8960, 1536)       # 24 blocks fill 20 SMs


def test_lookup_prefers_the_narrow_plan_and_keeps_older_plans(monkeypatch, tmp_path):
    _require_gpu()
    from quantforge import autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_TILE_PLAN", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    monkeypatch.setattr(tile_plan, "underfilled", lambda *a, **k: True)
    gpu = tile_plan._gpu()
    old, new = tile_plan._key(128, K, N, gpu), tile_plan._key(128, K, N, gpu, True)
    assert old != new and old.startswith("tile") and new.startswith("tile") and new.endswith(f"|K{K}|N{N}")   # `pack` copies plans by these
    autotune._store({old: "old-plan"})
    assert tile_plan.lookup(128, K, N) == "old-plan"
    autotune._store({old: "old-plan", new: "narrow-plan"})
    assert tile_plan.lookup(128, K, N) == "narrow-plan"
    autotune._store({old: "old-plan", new: ""})                # measured with the narrow candidates: keep the rule
    assert tile_plan.lookup(128, K, N) is None

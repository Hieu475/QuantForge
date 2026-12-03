"""32..256 rows on an underfilled grid (few blocks per SM: narrow N on a large GPU): the narrow-column-block candidates of `tile_plan` are
correct in every kernel the op builds from `default_opts`, the planner adds them only there, and plans without them (older packs) stay usable."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402
from quantforge.compiler.e2e import W4A16Gemm, W4A16GemmF16, dequant_reference, pack_int4  # noqa: E402

K, N, G = 1536, 1536, 128


def _narrow(rows):
    from quantforge.planners import tile_plan

    return [tile_plan._opts_narrow(*c) for c in tile_plan._narrow_candidates(rows)]


@pytest.mark.parametrize("rows,index", [(r, i) for r, n in ((32, 3), (64, 5), (96, 3), (128, 5), (256, 5)) for i in range(n)])
def test_narrow_candidate_through_the_op(rows, index, monkeypatch):
    _check_through_the_op(rows, K, N, _narrow(rows)[index], monkeypatch)


def _check_through_the_op(rows, K, N, opts, monkeypatch):
    """f16-store kernel (with and without bias), the f32 overwrite path with SiLU and SwiGLU, through the registered torch op."""
    _require_gpu()
    import quantforge.ops.torch_ops as qt
    from quantforge.planners import tile_plan

    built = []                                       # the options of every kernel the op builds (the C++ runtime asks Python for them)
    for cls in (W4A16Gemm, W4A16GemmF16):
        real = cls.build.__func__

        def spy(c, *a, _real=real, **kw):
            built.append(kw.get("pipeline_opts", ""))
            return _real(c, *a, **kw)

        monkeypatch.setattr(cls, "build", classmethod(spy))
    monkeypatch.setattr(tile_plan, "lookup", lambda r, k, n: opts if r == rows else None)
    g = torch.Generator(device="cuda").manual_seed(rows + len(opts))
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
    from quantforge.planners import tile_plan

    class Props:
        multi_processor_count = 82

    torch.cuda.init()                                       # CUDA's lazy init reads the real device properties: before they are faked
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: Props)
    assert tile_plan.underfilled(128, 8960, 1536) and tile_plan.underfilled(256, 1536, 2048)
    assert not tile_plan.underfilled(128, 1536, 17920)      # 280 blocks
    assert tile_plan.underfilled(32, 3584, 3584) and tile_plan.underfilled(64, 18944, 3584)   # 28 blocks
    assert tile_plan.underfilled(192, 3584, 3584)           # 84 blocks: just over one per SM, and slow on the RTX 3090
    assert not tile_plan.underfilled(32, 3584, 37888)       # 296 blocks
    assert not tile_plan.underfilled(16, 3584, 3584)        # the decode tile has its own planner
    Props.multi_processor_count = 20
    assert not tile_plan.underfilled(192, 3584, 3584)       # 84 blocks are plenty for 20 SMs


@pytest.mark.parametrize("rows", [160, 224])
def test_the_rule_is_timed_with_its_padded_rows(rows, monkeypatch, tmp_path):
    """N >= 20000: the rule is the 128-row tile, which the op pads to 256 rows here. The planner used to build it without padding, got no time for it
    and took any candidate, also a slower one. With every kernel "equally fast" it must keep the rule."""
    _require_gpu()
    from quantforge.planners import autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_TILE_PLAN", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    kk, nn = 256, 20480
    timed = []
    monkeypatch.setattr(autotune, "event_time", lambda fn, *a, **k: (fn(), timed.append(1), 1.0)[2])
    real = W4A16Gemm.build.__func__
    padded = []

    def spy(c, *a, **kw):
        k = real(c, *a, **kw)
        if kw.get("pad"):
            padded.append(k.Mp)
        return k

    monkeypatch.setattr(W4A16Gemm, "build", classmethod(spy))
    assert tile_plan.plan_tile(rows, kk, nn) is None
    assert padded == [256] and len(timed) >= 2          # the rule and at least one candidate were run


def test_slow_first_timings_do_not_decide_the_plan(monkeypatch, tmp_path):
    """RTX 3090: the first two timings of a process read ~10 % slow. Here the rule and the first candidate, the really fastest one, get such readings."""
    _require_gpu()
    from quantforge.planners import autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_TILE_PLAN", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    real_build, real_launch = W4A16Gemm.build.__func__, W4A16Gemm.launch
    launched, order, calls = [None], [], []

    def build(c, *a, **kw):
        k = real_build(c, *a, **kw)
        k.test_opts = kw.get("pipeline_opts", "")
        return k

    def launch(self, *a):
        launched[0] = self.test_opts
        return real_launch(self, *a)

    def fake_time(fn, *a, **k):
        fn()
        opts = launched[0]
        if opts not in order:
            order.append(opts)                     # order[0] is the rule, order[1] the first candidate
        calls.append(opts)
        true = {0: 1.00, 1: 0.90, 2: 0.94}.get(order.index(opts), 1.2)
        return true * (1.10 if len(calls) <= 2 else 1.0)

    monkeypatch.setattr(W4A16Gemm, "build", classmethod(build))
    monkeypatch.setattr(W4A16Gemm, "launch", launch)
    monkeypatch.setattr(autotune, "event_time", fake_time)
    choice = tile_plan.plan_tile(160, 256, 20480)
    assert len(order) >= 3 and choice == order[1], (choice, order[:3])


def test_atomic_limits_grow_with_the_sm_count(monkeypatch):
    _require_gpu()
    from quantforge.planners import atomic_plan

    class Props:
        multi_processor_count = 20

    torch.cuda.init()                                       # CUDA's lazy init reads the real device properties: before they are faked
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: Props)
    assert atomic_plan.sm_scale() == 1.0
    Props.multi_processor_count = 8
    assert atomic_plan.sm_scale() == 1.0                    # a small GPU keeps the measured limits
    Props.multi_processor_count = 82
    assert atomic_plan.sm_scale() == pytest.approx(4.1)
    assert 4608 <= atomic_plan.MAX_N * atomic_plan.sm_scale()


@pytest.mark.parametrize("rows,kk,split,tile", [(32, 3584, 4, (32, 16, 64)), (64, 3584, 4, (32, 16, 64)), (32, 3584, 7, (64, 32, 64)),
                                                (16, 18944, 4, (64, 16, 128))])          # 16 rows: only K >= 2.5 N
def test_atomic_plan_of_a_wide_layer_through_the_op(rows, kk, split, tile, monkeypatch, tmp_path):
    """N = 3584 (beyond the 20-SM limits) with the many-block grids of a large GPU: the op takes the cached split-K plan and is correct."""
    _require_gpu()
    import quantforge.ops.torch_ops as qt
    from quantforge.planners import atomic_plan, autotune, tile_plan
    from quantforge.compiler.e2e import W4A16GemmAtomic

    if not qt.CPP_RUNTIME:
        pytest.skip("the split-K path is in the C++ runtime")
    nn = 3584
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_ATOMIC", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    opts = atomic_plan.tile_opts(*tile, rows)
    gpu = tile_plan._gpu()
    key = f"atomic{atomic_plan._KEY_VERSION}|{gpu}|g{G}|" + (f"r{rows}|" if rows > 16 else "") + f"K{kk}|N{nn}"
    autotune._store({key: f"{split}|{opts}"})
    monkeypatch.setattr(atomic_plan, "sm_scale", lambda *_: 4.1)
    built = []
    real = W4A16GemmAtomic.build.__func__

    def spy(c, *a, **kw):
        built.append(kw.get("pipeline_opts", ""))
        return real(c, *a, **kw)

    monkeypatch.setattr(W4A16GemmAtomic, "build", classmethod(spy))
    g = torch.Generator(device="cuda").manual_seed(rows + split)
    q = torch.randint(0, 16, (kk, nn), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(kk // G, nn, device="cuda", generator=g) * 0.02 + 0.002).half()
    zero = torch.randint(6, 10, (kk // G, nn), device="cuda", dtype=torch.int8, generator=g)
    x = torch.randn(rows, kk, device="cuda", generator=g).half()
    bias = torch.randn(nn, device="cuda", generator=g).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    qt.clear_cache()
    try:
        before = qt.DENSE_FALLBACKS
        for b in (None, bias):
            y = torch.ops.quantforge.w4a16_gemm(x, pack_int4(q), scale, zero, G, b, "none").float()
            want = ref if b is None else ref + b.float()
            assert (y - want).abs().max() < 2e-3 * want.abs().max() + 1e-2
        assert built == [opts] and qt.DENSE_FALLBACKS == before
    finally:
        qt.clear_cache()


# the candidates that won for 3584 x 37888 on an RTX 3090: (rows, block-tile-m, warp-tile-m, warp-tile-n, block-tile-k)
@pytest.mark.parametrize("rows,tile", [(96, (32, 16, 32, 64)), (160, (32, 32, 64, 32)), (192, (64, 32, 64, 64)), (224, (32, 16, 32, 64)),
                                       (256, (64, 32, 64, 64))])
def test_wide_candidate_through_the_op(rows, tile, monkeypatch):
    """N >= 20000 with a 32- / 64-row tile instead of the 128-row rule: correct in the kernels the op builds."""
    from quantforge.planners import tile_plan

    bm, wm, wn, bk = tile
    assert tile in (tile_plan._MID_BM32 + tile_plan._MID_BM64)
    _check_through_the_op(rows, 256, 20480, tile_plan._opts_mid(bm, wm, wn, bk), monkeypatch)


# split-K above 64 rows: (rows of the call, row bucket, split, (block-tile-m, block-tile-n, warp-tile-m, warp-tile-n, block-tile-k))
@pytest.mark.parametrize("m,bucket,split,tile", [(96, 96, 4, (32, 64, 16, 32, 64)), (100, 128, 4, (64, 128, 32, 64, 64)),
                                                 (160, 160, 2, (32, 64, 32, 16, 64)), (192, 192, 4, (64, 64, 32, 32, 64)),
                                                 (256, 256, 4, (64, 64, 32, 32, 64))])
def test_split_k_above_64_rows_through_the_op(m, bucket, split, tile, monkeypatch, tmp_path):
    """The C++ op takes the cached split-K plan of the row bucket (zeroed buffer, atomic kernel, conversion + bias) and is correct, also when the rows
    are padded to the bucket."""
    _require_gpu()
    import quantforge.ops.torch_ops as qt
    from quantforge.planners import atomic_plan, autotune, tile_plan
    from quantforge.compiler.e2e import W4A16GemmAtomic

    if not qt.CPP_RUNTIME:
        pytest.skip("the split-K path is in the C++ runtime")
    assert tile in atomic_plan._TILES_MID
    kk, nn = 18944, 3584
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_ATOMIC", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    monkeypatch.setattr(atomic_plan, "sm_scale", lambda *_: 4.1)
    opts = atomic_plan.mid_opts(*tile)
    autotune._store({f"atomic{atomic_plan._KEY_VERSION}|{tile_plan._gpu()}|g{G}|r{bucket}|K{kk}|N{nn}": f"{split}|{opts}"})
    built = []
    real = W4A16GemmAtomic.build.__func__

    def spy(c, *a, **kw):
        built.append((a[0], kw.get("pipeline_opts", "")))
        return real(c, *a, **kw)

    monkeypatch.setattr(W4A16GemmAtomic, "build", classmethod(spy))
    g = torch.Generator(device="cuda").manual_seed(m + split)
    q = torch.randint(0, 16, (kk, nn), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(kk // G, nn, device="cuda", generator=g) * 0.02 + 0.002).half()
    zero = torch.randint(6, 10, (kk // G, nn), device="cuda", dtype=torch.int8, generator=g)
    x = torch.randn(m, kk, device="cuda", generator=g).half()
    bias = torch.randn(nn, device="cuda", generator=g).half()
    packed = pack_int4(q)
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    qt.clear_cache()
    try:
        before = qt.DENSE_FALLBACKS
        for b in (None, bias, None):                       # a second call must not add onto the first one's sums
            y = torch.ops.quantforge.w4a16_gemm(x, packed, scale, zero, G, b, "none")
            want = ref if b is None else ref + b.float()
            assert y.shape == (m, nn) and y.dtype == torch.float16
            assert (y.float() - want).abs().max() < 2e-3 * want.abs().max() + 1e-2, b is not None
        assert built == [(bucket, opts)] and qt.DENSE_FALLBACKS == before, built
    finally:
        qt.clear_cache()


def test_split_k_of_mid_rows_is_for_long_k_only(monkeypatch, tmp_path):
    _require_gpu()
    from quantforge.planners import atomic_plan, autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_ATOMIC", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    monkeypatch.setattr(atomic_plan, "sm_scale", lambda *_: 4.1)
    gpu = tile_plan._gpu()
    entry = {f"atomic{atomic_plan._KEY_VERSION}|{gpu}|g{G}|r{r}|K{k}|N{n}": "4|some-opts" for r in (128, 64) for k, n in ((18944, 3584), (3584, 3584))}
    autotune._store(entry)
    assert atomic_plan.plan_atomic(18944, 3584, G, rows=128, measure=False) == (4, "some-opts")
    assert atomic_plan.plan_atomic(3584, 3584, G, rows=128, measure=False) is None          # K < 2.5 N: never above 64 rows
    assert atomic_plan.plan_atomic(3584, 3584, G, rows=64, measure=False) == (4, "some-opts")
    assert atomic_plan.plan_atomic(18944, 3584, G, rows=384, measure=False) is None


@pytest.mark.parametrize("sms,N,eligible", [(82, 3584, True), (82, 4608, True), (82, 5248, False), (82, 37888, False), (20, 1536, False), (20, 3584, False)])
def test_split_k_of_16_rows_beyond_long_k_needs_idle_sms_on_a_large_gpu(sms, N, eligible, monkeypatch, tmp_path):
    _require_gpu()
    from types import SimpleNamespace

    from quantforge.planners import atomic_plan, autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_ATOMIC", raising=False)
    monkeypatch.delenv("QUANTFORGE_NO_NARROW_SPLIT", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    gpu = tile_plan._gpu()
    K = 3584                                                                      # K < 2.5 N for every N above 1433
    autotune._store({f"atomic{atomic_plan._KEY_VERSION}|{gpu}|g{G}|K{K}|N{N}": "4|some-opts"})
    fake = SimpleNamespace(multi_processor_count=sms, name=torch.cuda.get_device_properties(0).name)      # the cache key carries the GPU name
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: fake)
    assert atomic_plan.plan_atomic(K, N, G, rows=16, measure=False) == ((4, "some-opts") if eligible else None)
    monkeypatch.setenv("QUANTFORGE_NO_NARROW_SPLIT", "1")                         # the off switch also hides a cached plan: the A side of an A/B
    assert atomic_plan.plan_atomic(K, N, G, rows=16, measure=False) is None


@pytest.mark.parametrize("sms,planned", [(82, True), (20, False)])
def test_preplan_covers_the_padded_rule_on_a_large_gpu(sms, planned, monkeypatch):
    _require_gpu()
    from quantforge.planners import atomic_plan, tile_plan

    class Props:
        multi_processor_count = sms

    torch.cuda.init()                                       # CUDA's lazy init reads the real device properties: before they are faked
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: Props)
    monkeypatch.delenv("QUANTFORGE_PLAN_MID", raising=False)
    monkeypatch.delenv("QUANTFORGE_NO_ATOMIC", raising=False)
    rows, split_rows = [], []
    monkeypatch.setattr(tile_plan, "plan_tile", lambda r, *a, **k: rows.append(r))
    monkeypatch.setattr(atomic_plan, "plan_atomic", lambda *a, **k: split_rows.append(k["rows"]))
    atomic_plan.preplan(3584, 37888, G)
    assert rows == [16, 32, 64] + (list(tile_plan._MID_ROWS) if planned else [])
    assert split_rows == [16, 32, 64] + (list(tile_plan._MID_ROWS) if planned else [])


def test_plans_of_a_padded_rule_do_not_come_from_the_old_keys(monkeypatch, tmp_path):
    """Plans of N >= 20000 cached before the rule was timed with its padded rows can be slower than the rule."""
    _require_gpu()
    from quantforge.planners import autotune, tile_plan

    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    monkeypatch.delenv("QUANTFORGE_NO_TILE_PLAN", raising=False)
    monkeypatch.setattr(autotune, "_pack_plans", dict)
    monkeypatch.setattr(tile_plan, "underfilled", lambda *a, **k: False)
    gpu = tile_plan._gpu()
    key = tile_plan._key(160, 3584, 37888, gpu)
    assert key.startswith("tile1p|") and key.endswith("|K3584|N37888")                    # `pack` copies plans by these
    assert tile_plan._key(64, 3584, 37888, gpu).startswith("tile1|") and tile_plan._key(160, K, N, gpu).startswith("tile1|")
    autotune._store({f"tile1|{gpu}|r160|K3584|N37888": "old-plan"})
    assert tile_plan.lookup(160, 3584, 37888) is None
    autotune._store({key: "new-plan"})
    assert tile_plan.lookup(160, 3584, 37888) == "new-plan"


def test_lookup_prefers_the_narrow_plan_and_keeps_older_plans(monkeypatch, tmp_path):
    _require_gpu()
    from quantforge.planners import autotune, tile_plan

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

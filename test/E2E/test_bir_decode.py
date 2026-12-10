"""The experimental register-B decode kernels (runtime/bir_decode.cu) against the reference of their weights: 1..16 rows, and 1..64 for the medium-batch kernel."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _ops():
    from quantforge.ops import torch_ops

    if torch_ops._load_cpp_runtime() is None or not hasattr(torch.ops.quantforge, "bir_decode"):
        pytest.skip("the C++ runtime with bir_decode is not available (a prebuilt pack without it?)")
    return torch.ops.quantforge


@pytest.mark.parametrize("variant", [0, 1, 2])
@pytest.mark.parametrize("rows", [1, 5, 8, 9, 16])
@pytest.mark.parametrize("K,N,S", [(256, 128, 1), (1024, 256, 2), (3584, 384, 7), (512, 128, 4)])
def test_matches_the_dequantised_reference(rows, K, N, S, variant):
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + K)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    w = ops.bir_repack(pack_int4(q), scale, zero, min(variant, 1))
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    for b in (None, bias):
        for _ in range(2):                                                    # the split-K counters must be back to 0 after a call
            y = ops.bir_decode(x, w, K, N, S, b, variant)
        r = ref if b is not None else ref - bias.float()
        assert y.shape == (rows, N) and y.dtype == torch.half
        assert (y.float() - r).abs().max() <= 2e-3 * r.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [1, 7, 16, 17, 31, 32, 33, 48, 49, 64])
@pytest.mark.parametrize("K,N,S", [(256, 128, 1), (1024, 640, 2), (3584, 384, 7), (2048, 128, 8)])
def test_medium_kernel_matches_the_reference(rows, K, N, S):
    """bir_gemm_mk (variant 3, K split given; variant 2 takes it past 8 rows with its own split): 1..64 rows on the weights of repack variant 1."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + K + S)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    w = ops.bir_repack(pack_int4(q), scale, zero, 1)
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    variants = [3] + ([2] if rows > 8 else [])
    for v in variants:
        for b in (None, bias):
            for _ in range(2):
                y = ops.bir_decode(x, w, K, N, S, b, v)
            r = ref if b is not None else ref - bias.float()
            assert y.shape == (rows, N) and y.dtype == torch.half
            assert (y.float() - r).abs().max() <= 2e-3 * r.abs().max() + 1e-2, (v, b is not None)


@pytest.mark.parametrize("rows", [0, 1, 3, 16, 17, 40, 64, 65, 300])
@pytest.mark.parametrize("S", [1, 4])
def test_dispatch_op_picks_the_kernel_from_the_row_count(rows, S):
    """quantforge::w4a16_gemm_dec (what the vLLM plugin calls): the register-B kernel up to 16 rows when given repacked weights, the plain
    kernel otherwise; same result either way, also for 3-D inputs and an input that is not 16-byte aligned."""
    from quantforge.ops import bir, kfold
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    if not hasattr(ops, "w4a16_gemm_dec"):
        pytest.skip("runtime without w4a16_gemm_dec")
    K, N = 1024, 256
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + S)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    packed = pack_int4(q)
    bias = torch.randn(N, device="cuda", generator=g).half()
    buf = (torch.rand(rows * K + 1, device="cuda", generator=g) * 2 - 1).half()
    x = buf[1:].view(1, rows, K)                                              # 2-byte offset: not 16-byte aligned
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    folded = kfold.no_fold(x.device)
    rb = bir.for_op(packed, scale, zero, S)
    assert rb.shape[0] == S
    one = (packed.new_empty(0, N // 2), torch.empty(0, N, dtype=torch.half, device=x.device), zero.new_empty(0, N))   # one copy: repacked only
    for w, (p_, s_, z_) in ((rb, (packed, scale, zero)), (bir.none(x.device), (packed, scale, zero)), (rb, one)):
        y = ops.w4a16_gemm_dec(x, p_, s_, z_, *folded, w, 128, bias)
        assert y.shape == (1, rows, N) and y.dtype == torch.half
        if rows:
            assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows,variant", [(4, 2), (40, 3)])
@pytest.mark.parametrize("K,N,S", [(1536, 256, 12), (4096, 128, 32)])
def test_split_k_is_safe_on_concurrent_streams(K, N, S, rows, variant):
    """Split-K decode GEMMs on four streams at the same time: each stream has its own arrival counters, so no call sees the blocks of
    another. With one shared buffer this went wrong in about 1 call in 1000 on an RTX 4050 (narrow N and many slices make it likelier)."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(K + S)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    w = ops.bir_repack(pack_int4(q), scale, zero, 1)
    streams = [torch.cuda.Stream() for _ in range(4)]
    xs = [(torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half() for _ in streams]
    refs = [x.float() @ dequant_reference(q, scale, zero).float() for x in xs]
    torch.cuda.synchronize()
    gate = torch.cuda.Event()
    torch.cuda._sleep(200_000_000)                                            # the streams wait here while the launches queue up,
    gate.record()                                                             # then run them back to back, overlapping each other
    for s in streams:
        s.wait_event(gate)
    outs = [[] for _ in streams]
    for _ in range(300):
        for i, s in enumerate(streams):
            with torch.cuda.stream(s):
                outs[i].append(ops.bir_decode(xs[i], w, K, N, S, None, variant))
    torch.cuda.synchronize()
    for i in range(len(streams)):
        for y in outs[i]:
            assert (y.float() - refs[i]).abs().max() <= 2e-3 * refs[i].abs().max() + 1e-2


def test_mk_plan_is_measured_cached_and_used(tmp_path, monkeypatch):
    """planners/bir_plan.py: the K split of the medium kernel per row bucket, measured once, cached, handed to the op; the op's result does not depend on it."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir
    from quantforge.planners import bir_plan

    ops = _ops()
    if not hasattr(ops, "bir_mk_plan"):
        pytest.skip("runtime without bir_mk_plan")
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    K, N = 1024, 256
    g = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, 2)
    assert bir_plan.plan(K, N, rb, measure=False) is None
    splits = bir_plan.plan(K, N, rb)
    assert len(splits) == 4 and all((K // 128) % s == 0 for s in splits)
    assert "birmk1|" in (tmp_path / "tune.json").read_text()
    assert bir_plan.plan(K, N, rb, measure=False) == splits
    ops.bir_mk_plan(torch.cuda.current_device(), K, N, [8, 4, 2, 1])               # any valid split gives the same result
    for rows in (12, 30, 40, 64):
        x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
        ref = x.float() @ dequant_reference(q, scale, zero).float()
        y = ops.bir_decode(x, rb, K, N, 1, None, 2)
        assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


def test_split_counters_of_a_stream_first_seen_in_capture():
    """A stream whose first split-K call is captured takes counters zeroed beforehand: had they come from the graph pool (zeroing recorded
    only in that graph), a second graph of the pool replayed alone read the pool's old contents (vLLM: wrong tokens)."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    K, N = 1024, 256
    g = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, 2)
    x = (torch.rand(32, K, device="cuda", generator=g) * 2 - 1).half()
    pool, st = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    g0, g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        with torch.cuda.graph(g0, pool=pool, stream=st):              # leaves dirty blocks of the counters' size in the pool
            dirty = [torch.full((65536,), 7, device="cuda", dtype=torch.int32) for _ in range(8)]
            del dirty
        g0.replay()
        torch.cuda.synchronize()
        with torch.cuda.graph(g1, pool=pool, stream=st):
            ops.bir_decode(x, rb, K, N, 4, None, 3)
        with torch.cuda.graph(g2, pool=pool, stream=st):
            y = ops.bir_decode(x[:20], rb, K, N, 4, None, 3)
    g2.replay()
    torch.cuda.synchronize()
    ref = x[:20].float() @ dequant_reference(q, scale, zero).float()
    assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 200, 2048, 2051])
@pytest.mark.parametrize("cfg", [0, 1, 2, 3])
def test_prefill_kernel_matches_the_reference(rows, cfg):
    """bir_gemm_pf (variant 4): any number of rows from the decode op's weights (bir_repack variant 1), bias, both tiles."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    K, N = 1024, 768
    g = torch.Generator(device="cuda").manual_seed(rows + 7 * cfg)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, 2)
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = (torch.rand(N, device="cuda", generator=g) - 0.5).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    y = ops.bir_decode(x, rb, K, N, cfg, bias, 4)
    assert y.shape == (rows, N)
    assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [1, 8, 32, 128])
def test_error_stays_at_the_f16_weight_floor(rows):
    """Tighter than a max-error bound: the RMS error against an f64 reference must be that of f16 weights with one f16 rounding of the result
    (what any W4A16 kernel does), with and without activation outliers. Catches truncation or a lost term that a loose bound lets through."""
    from quantforge.compiler.e2e import pack_int4
    from quantforge.ops import bir, kfold

    ops = _ops()
    K = N = 1536
    g = torch.Generator(device="cuda").manual_seed(rows)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.004 + 0.001).half()
    zero = torch.randint(5, 11, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    w = (q.double() - zero.repeat_interleave(128, 0)) * scale.repeat_interleave(128, 0).double()
    x = torch.randn(rows, K, device="cuda", generator=g)
    x[:, ::97] *= 60
    x = x.half()
    ref = x.double() @ w
    floor = ((x.double() @ w.float().half().double()).float().half().double() - ref).pow(2).mean().sqrt()
    y = ops.w4a16_gemm_dec(x, pack_int4(q), scale, zero, *kfold.no_fold(x.device), bir.for_op(pack_int4(q), scale, zero, 2), 128)
    assert (y.double() - ref).pow(2).mean().sqrt() <= 1.1 * floor


def test_pf_plan_is_measured_cached_and_used(tmp_path, monkeypatch):
    """planners/bir_plan.py: the prefill tile per row bucket, measured once, cached, handed to the op; the op (cfg 0) gives the same result for every plan,
    and a plan asking for the 128 x 256 tile on a layer that cannot take it falls back to 64 x 128."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir
    from quantforge.planners import bir_plan

    ops = _ops()
    if not hasattr(ops, "bir_pf_plan"):
        pytest.skip("runtime without bir_pf_plan")
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    g = torch.Generator(device="cuda").manual_seed(6)
    for K, N in ((512, 512), (512, 384)):
        q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
        scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
        zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
        rb = bir.for_op(pack_int4(q), scale, zero, 1)
        assert bir_plan.plan_prefill(K, N, rb, measure=False) is None
        cfgs = bir_plan.plan_prefill(K, N, rb)
        assert len(cfgs) == 8 and all(c % 8 in ((1, 2, 3, 4, 5, 6) if N % 256 == 0 else (1, 3, 5, 6)) and c // 8 <= 8 for c in cfgs)
        assert bir_plan.plan_prefill(K, N, rb, measure=False) == cfgs
        for plan in ([1] * 8, [2] * 8, [3] * 8, [1 + 8 * 3] * 8):                      # even an impossible tile is replaced, never launched
            ops.bir_pf_plan(torch.cuda.current_device(), K, N, plan)
            for rows in (100, 128, 129, 600, 2100):
                x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
                ref = x.float() @ dequant_reference(q, scale, zero).float()
                y = ops.bir_decode(x, rb, K, N, 0, None, 4)
                assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [1, 4, 8, 9, 16, 33, 64])
@pytest.mark.parametrize("K,N,S", [(512, 256, 1), (1024, 384, 2), (2048, 512, 4)])
def test_3bit_decode_matches_the_reference(rows, K, N, S):
    """3-bit weights (values 0..7 in the 4-bit container, bir.for_op(..., bits=3)): the swapped kernel (<= 8 rows) and the medium kernel (9..64) against
    the dequantised reference."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + K)
    q = torch.randint(0, 8, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 8, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, S, bits=3)
    assert rb.dtype == torch.int8
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    y = ops.bir_decode(x, rb, K, N, S, None, 2)
    assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2
    y3 = ops.bir_decode(x, rb, K, N, S, None, 3)
    assert (y3.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [65, 200, 700])
def test_3bit_prefill_matches_the_reference(rows):
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    K, N = 1024, 384
    g = torch.Generator(device="cuda").manual_seed(rows)
    q = torch.randint(0, 8, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 8, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, 1, bits=3)
    bias = torch.randn(N, device="cuda", generator=g).half()
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    y = ops.bir_decode(x, rb, K, N, 0, bias, 4)
    assert (y.float() - ref).abs().max() <= 3e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("tile", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("splits", [2, 3, 5, 8])
@pytest.mark.parametrize("rows", [1, 65, 130, 300])
def test_prefill_k_split_matches_unsplit(tile, splits, rows):
    """bir_gemm_pf with the K split (cfg = tile + 8 * S): uneven slices (10 groups in 3 or 8), several row tiles, bias; against the reference, and repeated calls
    (the arrival counters must be back at zero)."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    K, N = 1280, 512
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + splits)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, 1)
    bias = torch.randn(N, device="cuda", generator=g).half()
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    for _ in range(3):
        y = ops.bir_decode(x, rb, K, N, tile + 8 * splits, bias, 4)
        assert (y.float() - ref).abs().max() <= 3e-3 * ref.abs().max() + 1e-2

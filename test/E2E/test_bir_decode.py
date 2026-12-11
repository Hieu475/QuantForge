"""The register-B GEMM kernel (runtime/bir_decode.cu, bir/gemm.cuh) against the reference of its weights: any number of rows, K splits, 4 and 3 bit."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _ops():
    from quantforge.ops import torch_ops

    if torch_ops._load_cpp_runtime() is None or not hasattr(torch.ops.quantforge, "bir_decode"):
        pytest.skip("the C++ runtime with bir_decode is not available (a prebuilt pack without it?)")
    return torch.ops.quantforge


@pytest.mark.parametrize("rows", [1, 5, 8, 9, 16, 17, 31, 33, 49, 64, 65, 128, 129, 200, 2051])
@pytest.mark.parametrize("K,N,S", [(256, 128, 1), (1024, 640, 3), (3584, 384, 5), (11008, 128, 7)])
def test_matches_the_dequantised_reference(rows, K, N, S):
    """Also with every block height (16 * tiles rows per block)."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + K + S)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    w = bir.for_op(pack_int4(q), scale, zero)
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    for b in (None, bias):
        for _ in range(2):                                                    # the split-K counters must be back to 0 after a call
            y = ops.bir_decode(x, w, K, N, S, b)
        r = ref if b is not None else ref - bias.float()
        assert y.shape == (rows, N) and y.dtype == torch.half
        assert (y.float() - r).abs().max() <= 2e-3 * r.abs().max() + 1e-2, b is not None
    for tiles in (1, 2, 3, 4):
        y = ops.bir_decode(x, w, K, N, S, bias, tiles)
        assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2, tiles


@pytest.mark.parametrize("rows", [0, 1, 3, 16, 17, 40, 64, 65, 300])
@pytest.mark.parametrize("seed", [1, 4])
def test_dispatch_op_picks_the_kernel_from_the_row_count(rows, seed):
    """quantforge::w4a16_gemm_dec (what the vLLM plugin calls): the register-B kernel up to 64 rows when given repacked weights (any number of
    rows with one weight copy), the compiled kernels otherwise; same result either way, also for 3-D inputs and an input that is not 16-byte aligned."""
    from quantforge.ops import bir, kfold
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    if not hasattr(ops, "w4a16_gemm_dec"):
        pytest.skip("runtime without w4a16_gemm_dec")
    K, N = 1024, 256
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + seed)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    packed = pack_int4(q)
    bias = torch.randn(N, device="cuda", generator=g).half()
    buf = (torch.rand(rows * K + 1, device="cuda", generator=g) * 2 - 1).half()
    x = buf[1:].view(1, rows, K)                                              # 2-byte offset: not 16-byte aligned
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    folded = kfold.no_fold(x.device)
    rb = bir.for_op(packed, scale, zero)
    one = (packed.new_empty(0, N // 2), torch.empty(0, N, dtype=torch.half, device=x.device), zero.new_empty(0, N))   # one copy: repacked only
    for w, (p_, s_, z_) in ((rb, (packed, scale, zero)), (bir.none(x.device), (packed, scale, zero)), (rb, one)):
        y = ops.w4a16_gemm_dec(x, p_, s_, z_, *folded, w, 128, bias)
        assert y.shape == (1, rows, N) and y.dtype == torch.half
        if rows:
            assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rows", [4, 40, 200])
@pytest.mark.parametrize("K,N,S", [(1536, 256, 12), (4096, 128, 32)])
def test_split_k_is_safe_on_concurrent_streams(K, N, S, rows):
    """Split-K decode GEMMs on four streams at the same time: each stream has its own arrival counters, so no call sees the blocks of
    another. With one shared buffer this went wrong in about 1 call in 1000 on an RTX 4050 (narrow N and many slices make it likelier)."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(K + S)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    w = ops.bir_repack(pack_int4(q), scale, zero, 4)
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
                outs[i].append(ops.bir_decode(xs[i], w, K, N, S, None))
    torch.cuda.synchronize()
    for i in range(len(streams)):
        for y in outs[i]:
            assert (y.float() - refs[i]).abs().max() <= 2e-3 * refs[i].abs().max() + 1e-2


def test_plan_is_measured_cached_and_used(tmp_path, monkeypatch):
    """planners/bir_plan.py: the K split per row bucket, measured once, cached, handed to the op; the op's result does not depend on it."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir
    from quantforge.planners import bir_plan

    ops = _ops()
    if not hasattr(ops, "bir_plan"):
        pytest.skip("runtime without bir_plan")
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(tmp_path / "tune.json"))
    K, N = 1024, 256
    g = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero)
    assert bir_plan.plan(K, N, rb, measure=False) is None
    splits = bir_plan.plan(K, N, rb)
    assert len(splits) == len(bir_plan.ROWS) and all(1 <= v % 64 <= K // 128 and 1 <= v // 64 <= 4 for v in splits)
    assert "birgemm5|" in (tmp_path / "tune.json").read_text()
    assert bir_plan.plan(K, N, rb, measure=False) == splits
    for plan in ([8 + 64] * 14, [3 + 64 * 2, 5 + 64 * 3, 7 + 64 * 4, 8, 4 + 64, 2 + 64 * 2, 64 * 3, 3, 5 + 64, 7 + 64 * 2, 2 + 64 * 3, 4, 1 + 64, 6 + 64 * 4], [50 + 64 * 9] * 14):             # uneven slices, every block height, a split past K / 128 (not used)
        ops.bir_plan(torch.cuda.current_device(), K, N, plan)
        for rows in (5, 30, 64, 100, 300, 520):
            x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
            ref = x.float() @ dequant_reference(q, scale, zero).float()
            y = ops.bir_decode(x, rb, K, N, 0, None)
            assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2, (rows, plan)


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
    rb = bir.for_op(pack_int4(q), scale, zero)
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
            ops.bir_decode(x, rb, K, N, 4, None)
        with torch.cuda.graph(g2, pool=pool, stream=st):
            y = ops.bir_decode(x[:20], rb, K, N, 4, None)
    g2.replay()
    torch.cuda.synchronize()
    ref = x[:20].float() @ dequant_reference(q, scale, zero).float()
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
    y = ops.w4a16_gemm_dec(x, pack_int4(q), scale, zero, *kfold.no_fold(x.device), bir.for_op(pack_int4(q), scale, zero), 128)
    assert (y.double() - ref).pow(2).mean().sqrt() <= 1.1 * floor


@pytest.mark.parametrize("rows", [1, 4, 8, 9, 16, 33, 64, 65, 200, 700])
@pytest.mark.parametrize("K,N,S", [(512, 256, 1), (1024, 384, 2), (2048, 512, 4)])
def test_3bit_matches_the_reference(rows, K, N, S):
    """3-bit weights (values 0..7 in the 4-bit container, bir.for_op(..., bits=3)) against the dequantised reference."""
    from quantforge.compiler.e2e import dequant_reference, pack_int4
    from quantforge.ops import bir

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + K)
    q = torch.randint(0, 8, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 8, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    rb = bir.for_op(pack_int4(q), scale, zero, bits=3)
    assert rb.dtype == torch.int8
    bias = torch.randn(N, device="cuda", generator=g).half()
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    y = ops.bir_decode(x, rb, K, N, S, bias)
    assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("rows", [1, 8, 16, 33, 64, 128])
def test_w4a8_op_with_a_register_b_copy(rows, rotate):
    """quantforge::w4a8_hybrid with the optional register-B copy of its weights: up to 16 rows the same linear layer ((q - zp) gs sw, activations in f16,
    rotated first when asked) as the compact decode; past them the copy is not used."""
    from quantforge.ops import bir, w4a8_op
    from quantforge.quantize import quant

    ops = _ops()
    K, N = 1024, 384
    g = torch.Generator(device="cuda").manual_seed(rows + rotate)
    w = torch.randn(N, K, device="cuda", generator=g) / 4
    p8, gs, zp, sw = quant.w4a8_quantize(w, 128)
    rb = bir.for_op(*w4a8_op.from_w4a8(p8, gs, zp, sw.float()))
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    empty = torch.empty(0, 0, device="cuda")
    scale_nk = (gs.float() * sw.float()[:, None]).half()
    args = (p8, gs, zp, sw.float(), bias, empty.to(torch.int8), quant.kmajor_scales(gs), quant.kmajor_scales(zp), empty.to(torch.int8),
            empty.half(), empty.to(torch.int8), 128, scale_nk, rotate)
    y = ops.w4a8_hybrid(x, *args, rb)
    wd = quant.w4a8_dequantize(p8, gs, zp, sw.float(), 128)
    xx = x.float()
    if rotate:
        xx = (xx.reshape(rows, K // 128, 128) @ w4a8_op.hadamard_matrix(128)).reshape(rows, K)
    ref = xx @ wd.t() + bias.float()
    # up to 16 rows exact weights and f16 activations; past them the INT8 kernel quantises the activations too
    tol = 3e-3 if rows <= 16 else 5e-2
    assert (y.float() - ref).abs().max() <= tol * ref.abs().max() + 1e-2
    if rows > 16:
        assert torch.equal(y, ops.w4a8_hybrid(x, *args, None))

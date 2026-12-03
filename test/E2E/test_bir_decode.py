"""The experimental register-B decode kernel (runtime/bir_decode.cu) against the reference of its weights, for 1..16 rows."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _ops():
    from quantforge import torch_ops

    if torch_ops._load_cpp_runtime() is None or not hasattr(torch.ops.quantforge, "bir_decode"):
        pytest.skip("the C++ runtime with bir_decode is not available (a prebuilt pack without it?)")
    return torch.ops.quantforge


@pytest.mark.parametrize("variant", [0, 1, 2])
@pytest.mark.parametrize("rows", [1, 5, 8, 9, 16])
@pytest.mark.parametrize("K,N,S", [(256, 128, 1), (1024, 256, 2), (3584, 384, 7), (512, 128, 4)])
def test_matches_the_dequantised_reference(rows, K, N, S, variant):
    from quantforge.e2e import dequant_reference, pack_int4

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


@pytest.mark.parametrize("rows", [1, 3, 16, 17, 40])
@pytest.mark.parametrize("S", [1, 4])
def test_dispatch_op_picks_the_kernel_from_the_row_count(rows, S):
    """quantforge::w4a16_gemm_dec (what the vLLM plugin calls): the register-B kernel up to 16 rows when given repacked weights, the plain
    kernel otherwise; same result either way, also for 3-D inputs (and, on the register-B path, an input that is not 16-byte aligned)."""
    from quantforge import bir, kfold
    from quantforge.e2e import dequant_reference, pack_int4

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
    for w, xin in ((rb, x), (bir.none(x.device), x.clone())):
        y = ops.w4a16_gemm_dec(xin, packed, scale, zero, *folded, w, 128, bias)
        assert y.shape == (1, rows, N) and y.dtype == torch.half
        assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max() + 1e-2

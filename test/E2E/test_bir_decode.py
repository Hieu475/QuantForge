"""The experimental register-B decode kernel (runtime/bir_decode.cu) against the reference of its weights, for 1..16 rows."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _ops():
    from quantforge import torch_ops

    if torch_ops._load_cpp_runtime() is None or not hasattr(torch.ops.quantforge, "bir_decode"):
        pytest.skip("the C++ runtime with bir_decode is not available (a prebuilt pack without it?)")
    return torch.ops.quantforge


@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("K,N,S", [(256, 128, 1), (1024, 256, 2), (3584, 384, 7), (512, 128, 4)])
def test_matches_the_dequantised_reference(rows, K, N, S):
    from quantforge.e2e import dequant_reference, pack_int4

    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + K)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    bias = torch.randn(N, device="cuda", generator=g).half()
    w = ops.bir_repack(pack_int4(q), scale, zero)
    ref = x.float() @ dequant_reference(q, scale, zero).float() + bias.float()
    for b in (None, bias):
        y = ops.bir_decode(x, w, K, N, S, b)
        r = ref if b is not None else ref - bias.float()
        assert y.shape == (rows, N) and y.dtype == torch.half
        assert (y.float() - r).abs().max() <= 2e-3 * r.abs().max() + 1e-2

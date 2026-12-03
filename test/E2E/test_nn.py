"""quantforge.integrations.nn: quantise the Linear layers of a (tiny, random) Hugging Face Llama / Qwen2 model."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402


def _tiny(kind="llama"):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    common = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    if kind == "llama":
        cfg = transformers.LlamaConfig(**common)
        return transformers.LlamaForCausalLM(cfg).half().eval()
    cfg = transformers.Qwen2Config(**common)                    # q / k / v have biases
    return transformers.Qwen2ForCausalLM(cfg).half().eval()


def _dense_reference(dense, quantised):
    """A copy of the dense model whose Linear weights are the dequantised ones of the quantised model."""
    ref = copy.deepcopy(dense)
    for name, mod in quantised.named_modules():
        if hasattr(mod, "dequantized_weight"):
            lin = ref.get_submodule(name)
            lin.weight.data = mod.dequantized_weight().to(lin.weight.device)
    return ref


@pytest.mark.parametrize("kind", ["llama", "qwen2"])
@pytest.mark.parametrize("fmt", ["int4", "int8", "fp8"])
def test_quantize_model_matches_dequantised_reference(kind, fmt):
    _require_gpu()
    import quantforge.integrations.nn as qnn

    model = _tiny(kind)
    ids = torch.randint(0, 512, (2, 24), device="cuda")
    unfused = copy.deepcopy(model)
    st = qnn.quantize_model(unfused, fmt, group_size=64, fuse=False)
    assert st["quantized"] == 2 * 7 and st["fused_qkv"] == 0 and "lm_head" not in str(st["skipped"])
    assert isinstance(unfused.lm_head, nn.Linear)                       # the head stays dense by default
    ref = _dense_reference(model, unfused).cuda()
    fused = copy.deepcopy(model)
    st = qnn.quantize_model(fused, fmt, group_size=64, fuse=True)
    assert st["fused_qkv"] == 2 and st["fused_mlp"] == 2
    assert st["bytes_after"] < st["bytes_before"] * (0.6 if fmt != "int4" else 0.35)
    with torch.no_grad():
        r, u, f = (m(ids).logits.float() for m in (ref, unfused, fused))
    scale = r.abs().max().item()
    assert (u - r).abs().max().item() < 5e-3 * scale + 5e-3, "quantised model must match its dense twin"
    assert (f - u).abs().max().item() < 5e-3 * scale + 5e-3, "fusion must not change the result"
    assert (f.argmax(-1) == r.argmax(-1)).float().mean() > 0.95
    # a second call (new input tensor) must not reuse the fused QKV result of the first
    ids2 = torch.randint(0, 512, (2, 24), device="cuda")
    with torch.no_grad():
        f2, r2 = fused(ids2).logits.float(), ref(ids2).logits.float()
    assert (f2 - r2).abs().max().item() < 5e-3 * r2.abs().max().item() + 5e-3


def test_quantize_head_only_and_group_fallback_and_generate():
    _require_gpu()
    import quantforge.integrations.nn as qnn

    model = _tiny("llama")
    ids = torch.randint(0, 512, (1, 16), device="cuda")
    model = model.cuda()
    with torch.no_grad():
        base = model(ids).logits.float()
    st = qnn.quantize_model(model, "int8", group_size=128, only=("lm_head",))
    assert st["quantized"] == 1 and isinstance(model.lm_head, qnn.QuantLinear)
    assert model.lm_head.group_size == 128 and model.lm_head.fmt == "int8"
    with torch.no_grad():
        q = model(ids).logits.float()
    assert (q - base).abs().max().item() < 0.02 * base.abs().max().item()        # INT8 head: near lossless
    out = model.generate(ids, max_new_tokens=4, do_sample=False)
    assert out.shape == (1, 20)
    # in_features 96 is not a multiple of 128: the group size falls back to 32
    lin = nn.Linear(96, 64).half()
    assert qnn.QuantLinear.from_linear(lin, "int4", 128).group_size == 32
    with pytest.raises(ValueError):
        qnn.QuantLinear.from_linear(nn.Linear(97, 64).half(), "int4", 128)


def test_quantized_model_under_torch_compile_and_chunked_quantisation():
    _require_gpu()
    import quantforge.integrations.nn as qnn

    model = _tiny("llama")
    qnn.quantize_model(model, "int4", 64)
    cm = torch.compile(model)
    with torch.no_grad():
        for _ in range(2):                                   # fresh inputs: the fused QKV must not be stale
            x = torch.randint(0, 512, (2, 24), device="cuda")
            assert (cm(x).logits.float() - model(x).logits.float()).abs().max().item() < 5e-3
    # a layer with many rows is quantised in chunks: identical to the one-shot quantisation
    lin = nn.Linear(2048, 4096, bias=False).half()
    a = qnn.QuantLinear.from_linear(lin, "int4", 128)
    from quantforge.quantize import quant
    q, s, z = quant.quantize_groupwise(lin.weight.data.t().float().cuda().contiguous(), 128)
    assert torch.equal(a.packed, quant.pack_int4(q)) and torch.equal(a.scale, s) and torch.equal(a.zero, z)


def _fake_checkpoint(model, method, act_order, G=64, seed=1):
    """Quantise every decoder Linear with RTN, write the result in GPTQ / AWQ checkpoint layout (with a
    scattered g_idx for the layers selected by act_order) and return (tensors, dense reference model)."""
    from quantforge.quantize import quant

    g = torch.Generator().manual_seed(seed)
    tensors, ref = {}, copy.deepcopy(model)
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name == "lm_head":
            continue
        w = mod.weight.data.t().float().contiguous()                 # [K, N]
        K, N = w.shape
        q, scale, zero = quant.quantize_groupwise(w, G)
        deq = (q.float() - zero.float().repeat_interleave(G, 0)) * scale.float().repeat_interleave(G, 0)
        if method == "awq":
            qw, qz, sc = quant.to_awq(q, scale, zero)
        else:
            if act_order(name):
                perm = torch.randperm(K, generator=g)                # row perm[i] of the file holds row i
                q_file, deq_file = torch.empty_like(q), torch.empty_like(deq)
                q_file[perm], deq_file[perm] = q, deq
                gi = torch.empty(K, dtype=torch.int32)
                gi[perm] = (torch.arange(K) // G).to(torch.int32)
                tensors[f"{name}.g_idx"] = gi
                q, deq = q_file, deq_file
            else:
                tensors[f"{name}.g_idx"] = (torch.arange(K) // G).to(torch.int32)
            qw, qz, sc = quant.to_gptq(q, scale, zero)
        tensors.update({f"{name}.qweight": qw, f"{name}.qzeros": qz, f"{name}.scales": sc})
        if mod.bias is not None:
            tensors[f"{name}.bias"] = mod.bias.data.clone()
        ref.get_submodule(name).weight.data = deq.half().t().contiguous()
    return tensors, ref


@pytest.mark.parametrize("method,act_order", [("gptq", False), ("gptq", True), ("awq", False)])
def test_load_gptq_awq_checkpoint(method, act_order):
    _require_gpu()
    import quantforge.integrations.nn as qnn

    model = _tiny("qwen2")                                           # with q / k / v biases
    tensors, ref = _fake_checkpoint(model, method, lambda n: act_order and "down_proj" in n or
                                    act_order and "q_proj" in n)
    st = qnn.load_quantized_checkpoint(model, tensors, method)
    assert st["quantized"] == 2 * 7
    assert st["act_order"] == (4 if act_order else 0)               # q_proj and down_proj of 2 layers
    # the q / k / v of a block with an act-order q_proj stay unfused (different input permutations)
    assert st["fused_qkv"] == (0 if act_order else 2)
    ids = torch.randint(0, 512, (2, 24), device="cuda")
    with torch.no_grad():
        r, f = ref.cuda()(ids).logits.float(), model(ids).logits.float()
    assert (f - r).abs().max().item() < 5e-3 * r.abs().max().item() + 5e-3
    if act_order:
        lin = model.model.layers[0].mlp
        assert any(isinstance(m, qnn.QuantLinear) and m.perm is not None for m in model.modules())
    with pytest.raises(ValueError):
        qnn.load_quantized_checkpoint(_tiny("qwen2"), {"nothing": torch.zeros(1)}, method)


@pytest.mark.parametrize("fmt", ["int4", "fp8"])
def test_phi3_style_stacked_gate_up_is_fused(fmt):
    transformers = pytest.importorskip("transformers")
    _require_gpu()
    import quantforge.integrations.nn as qnn

    torch.manual_seed(0)
    cfg = transformers.Phi3Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                                  original_max_position_embeddings=128, pad_token_id=0)
    model = transformers.Phi3ForCausalLM(cfg).half().eval()
    ids = torch.randint(0, 512, (2, 24), device="cuda")
    unfused = copy.deepcopy(model)
    qnn.quantize_model(unfused, fmt, 64, fuse=False)
    fused = copy.deepcopy(model)
    st = qnn.quantize_model(fused, fmt, 64, fuse=True)
    assert st["fused_mlp"] == 2 and not hasattr(fused.model.layers[0].mlp, "gate_up_proj")
    with torch.no_grad():
        u, f = unfused(ids).logits.float(), fused(ids).logits.float()
    assert (f - u).abs().max().item() < 5e-3 * u.abs().max().item() + 5e-3


def test_load_fp8_per_channel_checkpoint():
    """compressed-tensors style FP8 file: `<layer>.weight` float8_e4m3fn [out, in] + `<layer>.weight_scale` [out, 1]."""
    _require_gpu()
    import quantforge.integrations.nn as qnn

    model = _tiny("qwen2")
    tensors, ref = {}, copy.deepcopy(model)
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name == "lm_head":
            continue
        w = mod.weight.data.float()                                           # [out, in]
        scale = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-8)   # per output channel
        w8 = (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"] = w8, scale.to(torch.bfloat16)
        if mod.bias is not None:
            tensors[f"{name}.bias"] = mod.bias.data.clone()
        ref.get_submodule(name).weight.data = (w8.float() * scale.to(torch.bfloat16).float()).half()
    st = qnn.load_quantized_checkpoint(model, tensors, "fp8")
    assert st["quantized"] == 2 * 7 and st["fused_qkv"] == 2
    ids = torch.randint(0, 512, (2, 24), device="cuda")
    with torch.no_grad():
        r, f = ref.cuda()(ids).logits.float(), model(ids).logits.float()
    assert (f - r).abs().max().item() < 5e-3 * r.abs().max().item() + 5e-3


def test_fp8_w8a8_linear_matches_the_quantised_reference_and_a_tiny_model_runs():
    _require_gpu()
    if torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("FP8 tensor cores need sm_89+")
    import quantforge.integrations.nn as qnn

    torch.manual_seed(0)
    lin = nn.Linear(512, 384).half().cuda()
    q = qnn.FP8W8A8Linear.from_linear(lin)
    x = torch.randn(64, 512, device="cuda", dtype=torch.float16)
    ref = x.float() @ q.dequantized_weight().float().t() + lin.bias.float()          # weights quantised, activations exact
    out = q(x)
    assert out.shape == (64, 384) and out.dtype == torch.float16
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < 0.04, rel                                                        # + the per-token FP8 rounding of x (~3 %)
    model = _tiny("llama")
    st = qnn.quantize_model(model, "fp8_w8a8", fuse=False)
    assert st["quantized"] == 2 * 7
    ids = torch.randint(0, 512, (2, 24), device="cuda")
    with torch.no_grad():
        assert torch.isfinite(model(ids).logits).all()


def test_kfold_matches_the_plain_layer_for_every_row_count_and_under_torch_compile():
    """Folding K (kfold.py) is a pure re-layout: same result as the plain kernel for 1 row (folded), more rows than
    16 // S (plain fallback) and inside torch.compile."""
    _require_gpu()
    import quantforge.ops.kfold as kf
    import quantforge.integrations.nn as qnn

    g = torch.Generator(device="cuda").manual_seed(3)
    lin = torch.nn.Linear(1536, 896).half().cuda()                          # narrow N, K a multiple of 3 groups
    ql = qnn.QuantLinear.from_linear(lin, "int4", 128)
    ql_f = qnn.QuantLinear.from_linear(lin, "int4", 128)
    assert ql_f.enable_kfold(3) == 3 and ql_f.packed_f.shape == (512, 3 * 896 // 2) and ql_f.scale_f.shape[1] == 3 * 896
    for M in (1, 3, 5, 6, 40):
        x = torch.randn(M, 1536, device="cuda", dtype=torch.float16, generator=g)
        assert (ql_f(x).float() - ql(x).float()).abs().max().item() < 0.08
    assert ql_f(torch.randn(2, 3, 1536, device="cuda", dtype=torch.float16)).shape == (2, 3, 896)
    f = torch.compile(ql_f)
    x = torch.randn(1, 1536, device="cuda", dtype=torch.float16, generator=g)
    assert (f(x).float() - ql(x).float()).abs().max().item() < 0.08
    # a shape that does not need folding is left alone
    wide = qnn.QuantLinear.from_linear(torch.nn.Linear(1024, 4096).half().cuda(), "int4", 128)
    assert wide.enable_kfold() == 1 and not hasattr(wide, "packed_f")
    with pytest.raises(ValueError):
        kf.fold_k(ql.packed, ql.scale, ql.zero, 5)


def test_kfold_op_with_bias_matches_the_plain_op_and_uses_the_fused_epilogue():
    """quantforge::w4a16_gemm_kfold = plain op for every row count, with and without a bias (C++ runtime: one epilogue kernel)."""
    _require_gpu()
    import quantforge.ops.kfold as kf
    import quantforge.integrations.nn as qnn
    import quantforge.ops.torch_ops as ops

    g = torch.Generator(device="cuda").manual_seed(5)
    lin = torch.nn.Linear(1536, 1152, bias=True).half().cuda()
    ql = qnn.QuantLinear.from_linear(lin, "int4", 128)
    S = 3
    folded = kf.fold_k(ql.packed, ql.scale, ql.zero, S)
    for M in (1, 4, 5, 6, 17):
        x = torch.randn(M, 1536, device="cuda", dtype=torch.float16, generator=g)
        for bias in (ql.bias, None):
            y = kf.linear(x, ql.packed, ql.scale, ql.zero, folded, 128, bias)
            ref = ops.w4a16_linear(x, ql.packed, ql.scale, ql.zero, 128, bias)
            assert y.shape == ref.shape and (y.float() - ref.float()).abs().max().item() < 0.05, (M, bias is None)
    if getattr(ops._cpp, "HAS_KFOLD", False):                  # the placeholder (no fold) goes through the plain kernel
        x = torch.randn(2, 1536, device="cuda", dtype=torch.float16, generator=g)
        y = kf.linear(x, ql.packed, ql.scale, ql.zero, kf.no_fold(x.device), 128, ql.bias)
        assert (y.float() - ops.w4a16_linear(x, ql.packed, ql.scale, ql.zero, 128, ql.bias).float()).abs().max().item() < 1e-3


def test_int8_w8a8_linear_matches_the_quantised_reference_and_handles_few_rows():
    """INT8 weights + per-token INT8 activations through torch._int_mm (column-major B); fewer than 17 rows use the dequantised path."""
    _require_gpu()
    import quantforge.integrations.nn as qnn

    g = torch.Generator(device="cuda").manual_seed(7)
    lin = torch.nn.Linear(512, 384, bias=True).half().cuda()
    q = qnn.INT8W8A8Linear.from_linear(lin)
    assert q.weight.dtype == torch.int8 and q.weight.shape == (384, 512)
    for M in (4, 17, 200):
        x = torch.randn(M, 512, device="cuda", dtype=torch.float16, generator=g)
        ref = (x.float() @ q.dequantized_weight().float().t() + lin.bias.float())
        y = q(x)
        assert y.dtype == torch.float16 and y.shape == (M, 384)
        assert (y.float() - ref).norm() / ref.norm() < 0.03, M          # the activation rounding, nothing else
        dense = lin(x).float()
        assert (y.float() - dense).norm() / dense.norm() < 0.05, M
    assert q(torch.randn(2, 3, 512, device="cuda", dtype=torch.float16)).shape == (2, 3, 384)
    with pytest.raises(ValueError):
        qnn.INT8W8A8Linear.from_linear(torch.nn.Linear(500, 384).half().cuda())


def test_int8_w8a8_shared_input_fusion_gives_the_same_model_output():
    """q/k/v and gate/up of a block share one activation quantisation and one GEMM: the output equals the unfused model's."""
    _require_gpu()
    transformers = pytest.importorskip("transformers")
    import quantforge.integrations.nn as qnn

    cfg = transformers.LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, vocab_size=512, max_position_embeddings=64)
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(cfg).half().eval()
    ids = torch.randint(0, 512, (1, 64), device="cuda")
    outs = {}
    for fuse in (False, True):
        m = copy.deepcopy(base)
        st = qnn.quantize_model(m, "int8_w8a8", fuse=fuse)
        assert (st["fused_qkv"], st["fused_mlp"]) == ((2, 2) if fuse else (0, 0))
        with torch.no_grad():
            outs[fuse] = m(ids).logits.float()
    assert torch.isfinite(outs[True]).all()
    assert (outs[True] - outs[False]).abs().max() < 3e-2 * outs[False].abs().max()      # the fused silu * up rounds once, not twice


def _int4_group_rtn(w, group):
    """Plain symmetric group-wise INT4 round-to-nearest with a float scale (the reference for how good INT4 can be)."""
    g = w.reshape(w.shape[0], -1, group)
    s = (g.abs().amax(2, keepdim=True) / 7).clamp(min=1e-8)
    return ((g / s).round().clamp(-8, 7) * s).reshape(w.shape)


def test_w4a8_quantisation_never_overflows_int8_and_the_linear_matches_its_reference():
    """Progressive INT4 quantisation: the int8 weight the tensor cores see stays within int8 for any weight (so the in-kernel
    (nibble - 8) * group_scale cannot wrap), and the compiled W4A8 layer equals the float reference of the SAME quantised weight."""
    _require_gpu()
    import quantforge.integrations.nn as qnn
    from quantforge.quantize.quant import w4a8_dequantize, w4a8_quantize

    g = torch.Generator(device="cuda").manual_seed(3)
    w = torch.randn(256, 512, device="cuda", generator=g) * torch.rand(256, 1, device="cuda", generator=g) * 3
    w[::7, ::5] *= 25                                                  # outliers: some groups much larger than the rest of their row
    packed, gs, zp, sw = w4a8_quantize(w)
    assert packed.shape == (256, 256) and gs.shape == (256, 4) and zp.shape == (256, 4) and 0 <= zp.min() and zp.max() <= 15 and 1 <= gs.min() and gs.max() <= 16
    wd = w4a8_dequantize(packed, gs, zp, sw)
    steps = wd / sw[:, None]                                           # the integer weight the kernel computes
    assert steps.min() >= -128 - 1e-3 and steps.max() <= 127 + 1e-3
    # INT4 resolution (a group of 128 Gaussians gives ~0.14 relative error); the integer group scale must not cost much more than the
    # float one of plain group-wise INT4
    err_plain = (w - _int4_group_rtn(w, 128)).norm() / w.norm()      # symmetric, float scale: no better than an asymmetric one
    err = (wd - w).norm() / w.norm()
    assert err < 1.25 * err_plain + 0.01, (err.item(), err_plain.item())

    lin = torch.nn.Linear(512, 384, bias=True).half().cuda()
    q = qnn.W4A8Linear.from_linear(lin)
    for M in (4, 17, 200):
        x = torch.randn(M, 512, device="cuda", dtype=torch.float16, generator=g)
        y = q(x)
        assert y.dtype == torch.float16 and y.shape == (M, 384)
        dense = x.float() @ q.dequantized_weight().float().t() + lin.bias.float()
        assert (y.float() - dense).norm() / dense.norm() < 0.03, M      # the activation rounding, nothing else
        if M > 16:                                                      # compiled kernel: the same integers, exact up to the f16 store
            xq, s_x = qnn._int8_quantize_tokens(x)
            wi = (q.dequantized_weight().float() / q.w_scale[:, None]).round()      # the int8 weight (|.| <= 128, exact in fp32)
            ref = (xq.float() @ wi.t()) * s_x * q.w_scale[None, :] + lin.bias.float()
            assert (y.float() - ref).norm() / ref.norm() < 2e-3, M
    with pytest.raises(ValueError):
        qnn.W4A8Linear.from_linear(torch.nn.Linear(500, 384).half().cuda())


def test_w4a8_shared_input_fusion_gives_the_same_model_output():
    _require_gpu()
    transformers = pytest.importorskip("transformers")
    import quantforge.integrations.nn as qnn

    cfg = transformers.LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, vocab_size=512, max_position_embeddings=64)
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(cfg).half().eval()
    ids = torch.randint(0, 512, (1, 64), device="cuda")
    outs = {}
    for fuse in (False, True):
        m = copy.deepcopy(base)
        st = qnn.quantize_model(m, "w4a8", fuse=fuse)
        assert (st["fused_qkv"], st["fused_mlp"]) == ((2, 2) if fuse else (0, 0))
        with torch.no_grad():
            outs[fuse] = m(ids).logits.float()
    assert torch.isfinite(outs[True]).all()
    assert (outs[True] - outs[False]).abs().max() < 3e-2 * outs[False].abs().max()      # the fused silu * up rounds once, not twice


@pytest.mark.parametrize("fmt", ["int8_w8a8", "w4a8"])
def test_silu_up_quantisation_fusion_gives_the_same_model_output(fmt):
    """The gated MLP of an INT8 / W4A8 block computes silu(gate) * up and quantises it for down_proj in one compiled function; the model
    output stays that of the generic path (activation + quantisation as separate ops), also for 16 rows or fewer."""
    _require_gpu()
    transformers = pytest.importorskip("transformers")
    import quantforge.integrations.nn as qnn

    cfg = transformers.LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, vocab_size=512, max_position_embeddings=64)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg).half().eval()
    qnn.quantize_model(m, fmt)
    mlps = [mod for mod in m.modules() if "forward" in vars(mod) and hasattr(mod, "down_proj")]
    assert len(mlps) == 2                                              # the fused forward is installed on both blocks
    for rows in (64, 8):
        ids = torch.randint(0, 512, (1, rows), device="cuda")
        with torch.no_grad():
            fused = m(ids).logits.float()
            saved = [mod.forward for mod in mlps]
            for mod in mlps:
                del mod.forward                                        # back to the class forward: separate ops
            plain = m(ids).logits.float()
            for mod, f in zip(mlps, saved):
                mod.forward = f
        assert torch.isfinite(fused).all()
        assert (fused - plain).abs().max() < 3e-2 * plain.abs().max(), rows


@pytest.mark.parametrize("fmt", ["int8_w8a8", "w4a8"])
def test_norm_quantisation_fusion_gives_the_same_model_output(fmt):
    """The RMSNorm in front of q/k/v and gate/up quantises its own output (one compiled function); the model output stays that of the
    layers quantising it themselves, at 64 and at 8 rows (where the layers use the generic path)."""
    _require_gpu()
    transformers = pytest.importorskip("transformers")
    import quantforge.integrations.nn as qnn

    cfg = transformers.LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, vocab_size=512, max_position_embeddings=64)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg).half().eval()
    qnn.quantize_model(m, fmt)
    norms = [mod for mod in m.modules() if type(mod).__name__.endswith("RMSNorm") and "forward" in vars(mod)]
    assert len(norms) == 4                                             # input_layernorm and post_attention_layernorm of both blocks
    shared = [mod for mod in m.modules() if isinstance(mod, qnn._Int8Shared)]
    assert len(shared) == 4
    for rows in (64, 8):
        ids = torch.randint(0, 512, (1, rows), device="cuda")
        before = sum(sh.pre_hits for sh in shared)
        with torch.no_grad():
            fused = m(ids).logits.float()
            assert sum(sh.pre_hits for sh in shared) - before == (4 if rows == 64 else 0), rows     # used, and only above 16 rows
            saved = [n.forward for n in norms]
            for n in norms:
                del n.forward
            plain = m(ids).logits.float()
            for n, f in zip(norms, saved):
                n.forward = f
        assert torch.isfinite(fused).all()
        assert (fused - plain).abs().max() < 3e-2 * plain.abs().max(), rows

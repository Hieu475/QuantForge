"""quantforge.quantize.gptq: the weight-level algorithm beats round-to-nearest on the calibration distribution, and a
tiny model goes through the whole sequential pipeline."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_w4a16_e2e import _require_gpu  # noqa: E402


def _layer_problem(seed=0, rows=256, cols=512, tokens=4096):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mix = torch.randn(cols, cols, device="cuda", generator=g) / cols ** 0.5     # correlated inputs
    x = torch.randn(tokens, cols, device="cuda", generator=g) @ mix
    x[:, :8] *= 6.0                                                              # a few outlier channels
    w = torch.randn(rows, cols, device="cuda", generator=g) * 0.05
    return w, x, 2.0 * x.t() @ x / tokens


@pytest.mark.parametrize("act_order", [False, True])
def test_gptq_beats_rtn_on_the_layer_output_error(act_order):
    _require_gpu()
    from quantforge.quantize import quant
    import quantforge.quantize.gptq as qg

    w, x, H = _layer_problem()
    q, scale, zero, perm = qg.gptq_quantize_weight(w, H, 128, act_order=act_order)
    assert q.shape == (512, 256) and scale.shape == (4, 256) and zero.shape == (4, 256)
    assert q.min() >= 0 and q.max() <= 15 and (perm is not None) == act_order
    deq = (q.float() - zero.float().repeat_interleave(128, 0)) * scale.float().repeat_interleave(128, 0)   # [in, out]
    xin = x[:, perm] if perm is not None else x
    err_gptq = ((xin @ deq - x @ w.t()) ** 2).mean().item()
    qr, sr, zr = quant.quantize_groupwise(w.t().contiguous(), 128)
    deq_r = (qr.float() - zr.float().repeat_interleave(128, 0)) * sr.float().repeat_interleave(128, 0)
    err_rtn = ((x @ deq_r - x @ w.t()) ** 2).mean().item()
    assert err_gptq < 0.8 * err_rtn, (err_gptq, err_rtn)                        # clearly better, not just equal


def test_gptq_on_a_tiny_llama_end_to_end():
    transformers = pytest.importorskip("transformers")
    _require_gpu()
    import quantforge.integrations.nn as qnn
    import quantforge.quantize.gptq as qg

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = transformers.LlamaForCausalLM(cfg).half().eval()
    ids = torch.randint(0, 512, (16, 64))
    dense = copy.deepcopy(model).cuda()
    st = qg.quantize_model_gptq(model, ids, group_size=64, verbose=False)
    assert st["quantized"] == 2 * 7 and st["fused_qkv"] == 2 and st["fused_mlp"] == 2
    assert all(next(model.parameters()).is_cuda for _ in (0,)) and not any(
        isinstance(m, torch.nn.Linear) and "layers" in n for n, m in model.named_modules())
    x = torch.randint(0, 512, (2, 32), device="cuda")
    with torch.no_grad():
        d, q = dense(x).logits.float(), model(x).logits.float()
    assert torch.isfinite(q).all()
    assert (q - d).abs().mean().item() < 0.2 * d.abs().mean().item()            # close to the fp16 model
    # act-order variant works too (permuted layers stay unfused)
    model2 = copy.deepcopy(dense).cpu()
    st2 = qg.quantize_model_gptq(model2, ids, group_size=64, act_order=True, verbose=False)
    assert st2["act_order"] == 14 and st2["fused_qkv"] == 0
    with torch.no_grad():
        assert torch.isfinite(model2(x).logits).all()


def test_token_clip_keeps_a_massive_token_from_dominating_the_hessian():
    """One token 500x the median norm: without the cap its outer product swamps H; with it, the layer is fitted to the rest."""
    _require_gpu()
    import quantforge.quantize.gptq as qg

    w, x, _ = _layer_problem(seed=3)
    x = x.clone()
    x[0] *= 500.0                                                  # the "attention sink" token

    def hessian(clip):
        nrm = x.norm(dim=1)
        xs = x * (clip * nrm.median() / nrm).clamp(max=1.0).unsqueeze(1) if clip else x
        return 2.0 * xs.t() @ xs / x.shape[0]

    typical = x[1:]                                                # error on the ordinary tokens
    errs = {}
    for clip in (0.0, 30.0):
        q, scale, zero, _ = qg.gptq_quantize_weight(w, hessian(clip), 128)
        deq = (q.float() - zero.float().repeat_interleave(128, 0)) * scale.float().repeat_interleave(128, 0)
        errs[clip] = ((typical @ deq - typical @ w.t()) ** 2).mean().item()
    assert errs[30.0] < errs[0.0], errs


def test_defaults_that_guard_against_the_massive_activation_failure():
    """GPTQ was once worse than RTN on Llama-3.2-1B because a single massive-activation token dominated the Hessian;
    the token-norm cap is the fix and must stay on by default (see the GPTQ post of the blog)."""
    import inspect

    import quantforge.quantize.gptq as qg

    assert inspect.signature(qg.quantize_model_gptq).parameters["token_clip"].default == 10.0


def test_outlier_ratio_is_reported_for_every_linear():
    transformers = pytest.importorskip("transformers")
    _require_gpu()
    import quantforge.quantize.gptq as qg

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = transformers.LlamaForCausalLM(cfg).half().eval()
    st = qg.quantize_model_gptq(model, torch.randint(0, 512, (8, 64)), group_size=64, verbose=False)
    assert len(st["outlier_ratio"]) == 14 and all(r >= 1.0 for r in st["outlier_ratio"].values())


def test_gptq_w4a8_beats_the_w4a8_rtn_on_the_layer_output_error():
    _require_gpu()
    from quantforge.quantize import quant
    import quantforge.quantize.gptq as qg

    w, x, H = _layer_problem()
    packed, gs, zp, sw = qg.gptq_quantize_weight_w4a8(w, H, 128)
    assert packed.shape == (256, 256) and gs.shape == zp.shape == (256, 4) and 1 <= gs.min() and gs.max() <= 16
    assert 0 <= zp.min() and zp.max() <= 15
    deq = quant.w4a8_dequantize(packed, gs, zp, sw)                                # [out, in]
    steps = deq / sw[:, None]
    assert steps.min() >= -128 - 1e-3 and steps.max() <= 127 + 1e-3               # the kernel's int8 arithmetic cannot wrap
    err_gptq = ((x @ deq.t() - x @ w.t()) ** 2).mean().item()
    deq_r = quant.w4a8_dequantize(*quant.w4a8_quantize(w))
    err_rtn = ((x @ deq_r.t() - x @ w.t()) ** 2).mean().item()
    assert err_gptq < 0.8 * err_rtn, (err_gptq, err_rtn)


def test_gptq_w4a8_on_a_tiny_llama_end_to_end():
    transformers = pytest.importorskip("transformers")
    _require_gpu()
    import quantforge.integrations.nn as qnn
    import quantforge.quantize.gptq as qg

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = transformers.LlamaForCausalLM(cfg).half().eval()
    ids = torch.randint(0, 512, (16, 64))
    dense = copy.deepcopy(model).cuda()
    st = qg.quantize_model_gptq(model, ids, fmt="w4a8", verbose=False)
    assert st["quantized"] == 2 * 7 and st["fused_qkv"] == 2 and st["fused_mlp"] == 2
    assert sum(isinstance(m, qnn.W4A8Linear) for m in model.modules()) == 2 * 4   # per block: o_proj, down_proj, the shared q/k/v and the shared gate/up
    x = torch.randint(0, 512, (2, 32), device="cuda")
    with torch.no_grad():
        d, q = dense(x).logits.float(), model(x).logits.float()
    assert torch.isfinite(q).all()
    assert (q - d).abs().mean().item() < 0.3 * d.abs().mean().item()
    with pytest.raises(ValueError):
        qg.quantize_model_gptq(copy.deepcopy(dense).cpu(), ids, fmt="w4a8", act_order=True, verbose=False)

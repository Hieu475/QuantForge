"""vLLM plugin: run the QuantForge W4A16 kernels inside vLLM (``quantization="quantforge"``).

    # install the package (it registers itself through the `vllm.general_plugins` entry point), then:
    from vllm import LLM
    llm = LLM("Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", quantization="quantforge", dtype="float16")

It accepts the checkpoints of vLLM's own ``gptq`` / ``gptq_marlin`` (4 and 8 bit, symmetric or asymmetric, group size 32 / 64 / 128,
``desc_act`` act-order included) and ``awq`` methods. The checkpoint tensors are loaded exactly as vLLM loads them (so
tensor parallelism and fused q/k/v and gate/up layers work unchanged) and converted once, after loading, into the
QuantForge layout; every linear layer then calls ``torch.ops.quantforge.w4a16_gemm``, which works under vLLM's
``torch.compile`` and CUDA-graph capture. The kernels are JIT-compiled per (layer shape, row bucket) on first use and cached
on disk, so the first start of a model takes a while (about 0.3 s per kernel) and later starts do not.

``quantization="quantforge_w4a8"`` quantises an ordinary fp16 / bf16 checkpoint to W4A8 while it loads, or loads a W4A8 checkpoint written by
``w4a8_checkpoint.save_w4a8`` (GPTQ quality, no fp16 round trip) (``QuantForgeW4A8Config``, ``w4a8_op.py``; tested on vLLM 0.25.1 and 0.34.0).

K-folding (``kfold.py``) keeps a second copy of the narrow-output layers: ``QUANTFORGE_KFOLD=0`` disables it,
``QUANTFORGE_KFOLD_BUDGET_MB`` (default 256) caps the extra memory.

Needs vLLM >= 0.24 (the generation tests pass on 0.24.0, 0.25.1 and 0.34.0; the releases in between were not run). Formats: GPTQ 4-bit and 8-bit (symmetric or not, act-order included) and AWQ 4-bit with zero points. Limitations: no MoE layers, no
AWQ with a symmetric / absent zero point, f16 / bf16 activations (bf16 is converted to f16 around the op).
"""
from __future__ import annotations

import os

NAME = "quantforge"


import torch

try:
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.auto_awq import BaseAWQLinearMethod
    from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig, AutoGPTQLinearMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.layers.quantization.utils.gptq_utils import get_linear_quant_method
    from vllm.scalar_type import scalar_types
    HAVE_VLLM = True
except ImportError as _e:                # vLLM missing, or older than 0.24 (before auto_gptq / auto_awq): registers nothing
    HAVE_VLLM = False
    _IMPORT_ERROR = _e

MIN_VLLM = "0.24"                        # first release with AutoGPTQConfig / BaseAWQLinearMethod; run on 0.24.0, 0.25.1, 0.34.0


def register() -> None:
    """Entry point (`vllm.general_plugins`), called by vLLM on every start, whatever model it loads: it must never raise. The
    classes below are defined at import time, at module level, because vLLM pickles the quantization config to its engine
    process; importing this module is what registers the method."""
    if not HAVE_VLLM:
        import warnings

        try:
            from importlib.metadata import version
            found = f"vLLM {version('vllm')}"
        except Exception:                # noqa: BLE001
            found = "no vLLM"
        warnings.warn(f"quantforge: the 'quantforge' quantization method is not available ({found}; needs vLLM >= {MIN_VLLM}: "
                      f"{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR})", stacklevel=2)


_FOLD_BYTES = [0]            # bytes of folded weight copies made so far in this process (see QUANTFORGE_KFOLD_BUDGET_MB)
_BIR_BYTES = [0]             # bytes of register-B weight copies made so far in this process (see QUANTFORGE_BIR_BUDGET_MB)

if HAVE_VLLM:

    def _layer_skipped(prefix: str, ignored: list, mapping) -> bool:
        """``is_layer_skipped`` with substring matching: the keyword changed between vLLM releases (``skip_with_substr=True``
        up to 0.2x, ``match_mode="substring"`` in 0.34)."""
        import inspect

        kw = {"match_mode": "substring"} if "match_mode" in inspect.signature(is_layer_skipped).parameters \
            else {"skip_with_substr": True}
        return is_layer_skipped(prefix, ignored, mapping, **kw)

    def _install(layer: torch.nn.Module, packed, scale, zero, perm, group: int, drop: tuple, bits: int = 4) -> None:
        """Replace the checkpoint tensors of `layer` by the QuantForge layout (shared by the GPTQ and AWQ methods). ``bits`` 3: the layer holds values 0..7 (in
        a 4-bit GPTQ container) and keeps only the 3-bit register-B copy (bir.py)."""
        from ..ops import kfold

        for name in drop:
            if hasattr(layer, name):
                delattr(layer, name)
        param = lambda t: torch.nn.Parameter(t.contiguous(), requires_grad=False)      # noqa: E731
        layer.qf_packed, layer.qf_scale, layer.qf_zero = param(packed), param(scale.half()), param(zero)
        layer.qf_perm = param(perm) if perm is not None else None
        layer.qf_group = group
        # narrow-N decode layers get a second, folded copy of the weights (kfold.py); the others a placeholder, so that
        # every layer calls the same op and the graph vLLM compiles (and caches) does not depend on this choice
        S = 1
        if os.environ.get("QUANTFORGE_KFOLD", "1") != "0":
            S = kfold.plan_ksplit(packed.shape[0], scale.shape[1], group, 4 if packed.shape[1] * 2 == scale.shape[1] else 8)
            extra = packed.numel() * packed.element_size() + scale.numel() * 2 + zero.numel()
            budget = float(os.environ.get("QUANTFORGE_KFOLD_BUDGET_MB", "256")) * 2 ** 20
            if S > 1 and _FOLD_BYTES[0] + extra > budget:        # the folded copy is extra memory: stop when the budget is spent
                S = 1
            elif S > 1:
                _FOLD_BYTES[0] += extra
        from ..ops import bir

        rb = bir.none(packed.device)
        bir_bytes = packed.numel() + scale.numel() * 3                      # INT4 weights + f16 scale + int8 zero of every group
        bir_budget = bir.budget_bytes(packed.device) if bir.enabled() else 0.0
        one_copy = bir.enabled() and bir.one_copy()
        if bits == 3 and not (one_copy and perm is None and bir.applicable(packed.shape[0], scale.shape[1], group)
                              and packed.shape[1] * 2 == scale.shape[1]):
            raise RuntimeError(f"{getattr(layer, 'prefix', '?')}: 3-bit layers need the register-B kernels with one weight copy (QUANTFORGE_BIR=1, QUANTFORGE_BIR_ONE_COPY=1), "
                               "group size 128, K and N multiples of 128, an sm_80+ GPU and no act-order")
        if (bir.applicable(packed.shape[0], scale.shape[1], group) and packed.shape[1] * 2 == scale.shape[1]
                and (one_copy or _BIR_BYTES[0] + bir_bytes <= bir_budget)):
            # register-B kernel (on unless QUANTFORGE_BIR=0): it runs on a repacked copy of the weights (the folded copy is not needed). With one copy
            # (the default) it takes every row count; with two, calls past QUANTFORGE_BIR_MAX_ROWS rows run the other kernels and
            # QUANTFORGE_BIR_BUDGET_MB caps the copies. The op w4a16_gemm_dec decides from the row count of each call
            rb = bir.for_op(packed, scale, zero, bits=bits)
            if one_copy:
                # QUANTFORGE_BIR_ONE_COPY: the layer keeps only the repacked weights (empty packed / zero, scale [0, N] for N)
                N = scale.shape[1]
                layer.qf_packed = param(packed.new_empty(0, N // 2))
                layer.qf_scale = param(torch.empty(0, N, dtype=torch.float16, device=packed.device))
                layer.qf_zero = param(zero.new_empty(0, N))
            else:
                _BIR_BYTES[0] += bir_bytes
            try:                                                              # K split per row count: measured once per shape, cached
                from ..planners import bir_plan

                bir_plan.plan(packed.shape[0], scale.shape[1], rb)
            except Exception:  # noqa: BLE001 - the op falls back to its rule
                pass
            if S > 1:                                                         # no folded copy after all
                _FOLD_BYTES[0] -= extra
            S = 1
        layer.qf_bir = param(rb)
        folded = kfold.fold_k(packed, scale.half(), zero, S) if S > 1 else kfold.no_fold(packed.device)
        if packed.shape[1] * 2 == scale.shape[1] and group > 0 and layer.qf_packed.numel():   # INT4: atomic split-K plans of this shape now
            from ..planners import atomic_plan

            atomic_plan.preplan(packed.shape[0], scale.shape[1], group)
        layer.qf_packed_f, layer.qf_scale_f, layer.qf_zero_f = (param(t) for t in folded)

    def _apply(layer: torch.nn.Module, x: torch.Tensor, bias):
        from ..ops import kfold

        xh = x if x.dtype == torch.float16 else x.half()
        if hasattr(torch.ops.quantforge, "w4a16_gemm_dec"):
            if layer.qf_perm is not None:
                xh = xh.index_select(-1, layer.qf_perm.to(xh.device))
            y = torch.ops.quantforge.w4a16_gemm_dec(xh, layer.qf_packed, layer.qf_scale, layer.qf_zero, layer.qf_packed_f, layer.qf_scale_f,
                                                    layer.qf_zero_f, layer.qf_bir, layer.qf_group, None if bias is None else bias.half())
            return y if x.dtype == torch.float16 else y.to(x.dtype)
        y = kfold.linear(xh, layer.qf_packed, layer.qf_scale, layer.qf_zero,
                         (layer.qf_packed_f, layer.qf_scale_f, layer.qf_zero_f), layer.qf_group,
                         None if bias is None else bias.half(), layer.qf_perm)
        return y if x.dtype == torch.float16 else y.to(x.dtype)

    class QuantForgeAWQLinearMethod(BaseAWQLinearMethod):
        """AWQ-format weights (4-bit, with zero points), QuantForge kernels."""

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            from ..quantize import quant

            packed, scale, zero = quant.from_awq(layer.qweight.data, layer.qzeros.data, layer.scales.data)
            _install(layer, packed, scale, zero, None, packed.shape[0] // layer.scales.shape[0], ("qweight", "qzeros", "scales"))

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return _apply(layer, x, bias)

    class QuantForgeLinearMethod(AutoGPTQLinearMethod):
        """GPTQ-format weights, QuantForge kernels."""

        # attributes that vLLM's own __init__ sets and its create_weights reads (it differs between releases: 0.34 reads
        # use_batch_invariant, 0.24 reads input_dtype); defaults as class attributes so that a new one cannot break us
        use_batch_invariant = False
        input_dtype = None
        kernel = None

        def __init__(self, quant_config: "QuantForgeConfig") -> None:     # no Marlin check: our kernels run on sm_80+
            self.quant_config = quant_config
            self.quant_type = quant_config.quant_type

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            from ..quantize import quant

            cfg = self.quant_config
            qweight, qzeros, scales = layer.qweight.data, layer.qzeros.data, layer.scales.data
            g_idx = layer.g_idx.data if cfg.desc_act else None
            zeros_offset = 0 if str(cfg.full_config.get("checkpoint_format", "")).lower() == "gptq_v2" else 1
            perm = None
            if g_idx is not None and g_idx.numel() and not torch.equal(
                    g_idx.long(), torch.arange(g_idx.numel(), device=g_idx.device) // (g_idx.numel() // scales.shape[0])):
                from_ao = quant.from_gptq8_act_order if cfg.weight_bits == 8 else quant.from_gptq_act_order
                packed, scale, zero, perm = from_ao(qweight, qzeros, scales, g_idx, zeros_offset)
            elif cfg.weight_bits == 8:
                packed, scale, zero = quant.from_gptq8(qweight, qzeros, scales, None, zeros_offset)
            else:
                packed, scale, zero = quant.from_gptq(qweight, qzeros, scales, None, zeros_offset)
            bits = 3 if cfg.layer_is_3bit(getattr(layer, "prefix", "")) else 4
            _install(layer, packed, scale, zero, perm, qweight.shape[0] * (32 // cfg.weight_bits) // scales.shape[0],
                     ("qweight", "qzeros", "scales", "g_idx"), bits)

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return _apply(layer, x, bias)

    try:                              # mixture-of-experts layers (vLLM >= 0.25: RoutedExperts + MoeWNA16Method)
        from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
        from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method
        HAVE_MOE = True
    except ImportError:
        HAVE_MOE = False

    if HAVE_MOE:

        def _wna16_settings(cfg: "QuantForgeConfig") -> "QuantForgeConfig":
            """``MoeWNA16Method.create_weights`` / its weight loader read these from the quantization config (and vLLM keeps the config
            object on the layer, so it has to stay a real ``QuantizationConfig``)."""
            cfg.bit8_pack_factor = 8 // cfg.weight_bits
            cfg.linear_quant_method = "awq" if cfg.awq else "gptq"
            cfg.has_zp = True if cfg.awq else not cfg.is_sym
            return cfg

        class QuantForgeMoEMethod(MoeWNA16Method):
            """Mixture-of-experts layers of a 4-bit GPTQ / AWQ checkpoint: vLLM's own loader fills its WNA16 tensors, after loading they are
            converted to the grouped-GEMM layout (``moe.from_wna16``) and the whole expert MLP of a layer runs as two grouped QuantForge
            kernels (``moe.moe_ffn_impl``): routing with vLLM's router, no host synchronisation, so CUDA graphs capture it."""

            def __init__(self, quant_config: "QuantForgeConfig", moe) -> None:
                FusedMoEMethodBase.__init__(self, moe)            # not MoeWNA16Method's: it would pick one of vLLM's kernels
                self.quant_config = _wna16_settings(quant_config)
                if self.quant_config.weight_bits != 4:
                    raise NotImplementedError("quantforge: only 4-bit mixture-of-experts layers are supported")

            def get_fused_moe_quant_config(self, layer):
                return None

            def process_weights_after_loading(self, layer) -> None:
                from ..ops import moe as qmoe

                has_zp = self.quant_config.has_zp
                get = lambda n: getattr(layer, n).data if hasattr(layer, n) and getattr(layer, n).numel() else None   # noqa: E731
                tensors = qmoe.from_wna16(get("w13_qweight"), get("w13_scales"), get("w13_qzeros") if has_zp else None,
                                          get("w2_qweight"), get("w2_scales"), get("w2_qzeros") if has_zp else None)
                for name in ("w13_qweight", "w13_scales", "w13_qzeros", "w2_qweight", "w2_scales", "w2_qzeros", "w13_weight", "w2_weight"):
                    if hasattr(layer, name):
                        delattr(layer, name)
                layer.qf_moe = tuple(t.contiguous() for t in tensors)
                torch.cuda.empty_cache()
                E, H = tensors[0].shape[0], tensors[0].shape[1]
                qmoe.prepare(E, H, tensors[3].shape[1], layer.top_k, layer.group_size)

            def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
                from ..ops import moe as qmoe

                if layer.expert_map is not None or getattr(layer, "apply_router_weight_on_input", False):
                    raise NotImplementedError("quantforge MoE: expert parallelism / router weights on the input are not supported")
                act = str(getattr(layer, "activation", "silu")).lower()
                if "silu" not in act:
                    raise NotImplementedError(f"quantforge MoE: activation {act!r} is not supported (SwiGLU only)")
                xh = x if x.dtype == torch.float16 else x.half()
                y = qmoe.moe_ffn_impl(xh, topk_ids, topk_weights, *layer.qf_moe, layer.group_size)
                return y if x.dtype == torch.float16 else y.to(x.dtype)

            def apply_monolithic(self, *args, **kwargs):
                raise NotImplementedError("quantforge MoE uses vLLM's router (not monolithic)")

    @register_quantization_config(NAME)
    class QuantForgeConfig(AutoGPTQConfig):
        """vLLM's GPTQ config with the QuantForge linear methods; also reads AWQ (4-bit, zero-point) checkpoints."""

        # (bits, symmetric): asymmetric checkpoints are fine for QuantForge too (it keeps the zero points)
        TYPE_MAP = {(4, True): scalar_types.uint4b8, (4, False): scalar_types.uint4,
                    (8, True): scalar_types.uint8b128, (8, False): scalar_types.uint8}
        awq = False                      # True for an AWQ checkpoint
        pack_factor = 8
        modules_to_not_convert: list = []

        @classmethod
        def get_name(cls):
            return NAME

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        def layer_is_3bit(self, prefix: str) -> bool:
            """Mixed-bit checkpoints (``quantization_config["qf_bits3"]``: a list of regular expressions searched in the layer name, e.g.
            ``"mlp\\.gate_up_proj"``): such layers hold 3-bit values (0..7) in the 4-bit GPTQ container, written by ``save_gptq(..., bits3=...)``."""
            import re

            return any(re.search(p, prefix) for p in (self.full_config or {}).get("qf_bits3", []))

        @classmethod
        def from_config(cls, config):
            if str(config.get("quant_method", "")).lower() != "awq":
                return super().from_config(config)
            bits = cls.get_from_keys(config, ["w_bit", "bits"])
            group = cls.get_from_keys(config, ["q_group_size", "group_size"])
            if bits != 4 or not cls.get_from_keys(config, ["zero_point"]) or group <= 0:
                raise NotImplementedError("quantforge reads 4-bit AWQ checkpoints with zero points and a group size")
            self = cls(bits, group, False, False, cls.get_from_keys_or(config, ["lm_head"], default=False), {}, config, None)
            self.awq, self.pack_factor = True, 32 // bits
            self.modules_to_not_convert = cls.get_from_keys_or(config, ["modules_to_not_convert"], None) or []
            return self

        @classmethod
        def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
            if user_quant == NAME and str(hf_quant_cfg.get("quant_method", "")).lower() in ("gptq", "awq"):
                return NAME
            return None

        def get_quant_method(self, layer, prefix):
            if self.awq:
                if isinstance(layer, LinearBase) or (isinstance(layer, ParallelLMHead) and self.lm_head_quantized):
                    if _layer_skipped(prefix, self.modules_to_not_convert, self.packed_modules_mapping):
                        return UnquantizedLinearMethod()
                    return QuantForgeAWQLinearMethod(self)
                if HAVE_MOE and isinstance(layer, RoutedExperts):
                    return QuantForgeMoEMethod(self, layer.moe_config)
                return None
            if HAVE_MOE and isinstance(layer, RoutedExperts):
                return QuantForgeMoEMethod(self, layer.moe_config)
            # linear layers only (get_linear_quant_method returns None for anything else)
            return get_linear_quant_method(self, layer, prefix, QuantForgeLinearMethod)


    class QuantForgeW4A8Method(UnquantizedLinearMethod):
        """Online W4A8 quantisation of an ordinary fp16 / bf16 checkpoint (``quantization="quantforge_w4a8"``): after loading, every linear layer
        whose sizes are multiples of 128 is quantised to 4-bit weights with integer group scales (``quant.w4a8_quantize``, round-to-nearest) and
        calls ``torch.ops.quantforge.w4a8_hybrid``: the compiled W4A8 kernel (INT8 tensor cores) above 16 rows, the W4A16 decode kernels below,
        both from the same weight. Memory: about one byte per weight (the two layouts), a quarter of fp16 would need dropping the decode copy."""

        def __init__(self, checkpoint: bool = False, rotate: bool = False, group: int = 128) -> None:
            super().__init__()
            self.group = group                    # size of a group of the integer scales along K (128; 64 is more accurate and 2-3 % slower; a checkpoint carries its own)
            self.checkpoint = checkpoint          # True: the checkpoint holds W4A8 tensors (w4a8_checkpoint.save_w4a8); False: online quantisation
            self.rotate = rotate    # block-Hadamard rotation of weights (at load) and activations (per call); part of the method, not an environment switch:
                                                       # vLLM's compile cache is keyed by the quantisation NAME, a graph that differs by an env var would be reused for the other setting

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype,
                           **extra_weight_attrs):
            if self.checkpoint:
                from vllm.model_executor.parameter import ChannelQuantScaleParameter, ModelWeightParameter
                from vllm.model_executor.utils import set_weight_attrs

                N, K = sum(output_partition_sizes), input_size_per_partition
                if N % 128 or K % 128 or K % self.group:
                    raise ValueError(f"a W4A8 checkpoint layer needs sizes that are multiples of 128 (got {N} x {K}, group {self.group})")
                loader = extra_weight_attrs.pop("weight_loader")
                mk = lambda cols, dt: ModelWeightParameter(data=torch.empty(N, cols, dtype=dt), input_dim=1, output_dim=0,   # noqa: E731
                                                           weight_loader=loader)
                # the names are those of ``nn.W4A8Linear`` buffers, which is what ``save_w4a8`` writes
                layer.register_parameter("weight", mk(K // 2, torch.int8))
                layer.register_parameter("group_scale", mk(K // self.group, torch.int8))
                layer.register_parameter("group_zero", mk(K // self.group, torch.int8))
                layer.register_parameter("w_scale", ChannelQuantScaleParameter(data=torch.empty(N, dtype=torch.float32), output_dim=0,
                                                                              weight_loader=loader))
                for name in ("weight", "group_scale", "group_zero", "w_scale"):
                    set_weight_attrs(getattr(layer, name), extra_weight_attrs)
                layer.qf_w4a8 = True
                return
            super().create_weights(layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype,
                                   **extra_weight_attrs)
            # the fp16 weight of a layer that will be quantised is held on the CPU while the checkpoint is read: vLLM moves each module to the
            # GPU only while it processes it (``device_loading_context``), so the GPU never holds the whole fp16 model (QUANTFORGE_W4A8_LOAD_ON_CPU=0
            # keeps the old behaviour). Layers that stay dense (sizes not multiples of 128) must remain on the GPU.
            if (os.environ.get("QUANTFORGE_W4A8_LOAD_ON_CPU", "1") != "0" and input_size_per_partition % 128 == 0
                    and sum(output_partition_sizes) % 128 == 0 and params_dtype in (torch.float16, torch.bfloat16)):
                layer.weight.data = layer.weight.data.cpu()

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            from ..ops import kfold, w4a8_op
            from ..quantize import quant

            if self.checkpoint:
                layer.qf_rot = self.rotate                      # the checkpoint's weights are already in the rotated basis (config.json "rotated"): only the activations are rotated
                packed, gs, zp, sw = (layer.weight.data, layer.group_scale.data, layer.group_zero.data, layer.w_scale.data)
                for name in ("weight", "group_scale", "group_zero", "w_scale"):
                    delattr(layer, name)
                w = packed
                N, K = packed.shape[0], packed.shape[1] * 2
            else:
                w = layer.weight.data
                N, K = w.shape
                layer.qf_w4a8 = bool(N % 128 == 0 and K % 128 == 0 and w.is_cuda and w.dtype in (torch.float16, torch.bfloat16))
                if not layer.qf_w4a8:
                    return super().process_weights_after_loading(layer)
                layer.qf_rot = self.rotate                                 # the weights AND the activations are rotated (see `w4a8_op.rotate`)
                parts = [quant.w4a8_quantize(w4a8_op.rotate_weight(w[r:r + 2048]) if layer.qf_rot else w[r:r + 2048].float(), self.group) for r in range(0, N, 2048)]    # bounded float temporaries
                packed, gs, zp, sw = (torch.cat([p[i] for p in parts]) for i in range(4))
            param = lambda t: torch.nn.Parameter(t.contiguous(), requires_grad=False)      # noqa: E731
            _keep_view = lambda t: torch.nn.Parameter(t, requires_grad=False)              # noqa: E731 - a view into a padded buffer must stay one (`.contiguous()` would copy it away)
            if os.environ.get("QUANTFORGE_W4A8_DECODE", "compact") == "compact":
                # one copy of the nibbles: the decode reads the W4A8 layout itself (slower, a quarter of fp16's memory)
                e = kfold.no_fold(w.device)
                if not self.checkpoint:
                    del layer.weight
                # the INT8 kernel (> 16 rows) reads the integer scales / zero points as [K/128, N] (8 adjacent output channels = one vector load: 3-5 % faster
                # than 8 bytes 32 apart): a second, small copy (3 % of the weights) rides in the slots that stay empty in this layout
                layer.qf_packed, layer.qf_scale, layer.qf_zero = param(e[0]), _keep_view(quant.kmajor_scales(gs)), _keep_view(quant.kmajor_scales(zp))
                layer.qf_packed_f, layer.qf_scale_f, layer.qf_zero_f = param(e[0]), param(e[1]), param(e[2])
                layer.qf_group = self.group
                layer.qf8_scale_nk = param((gs.float() * sw.float()[:, None]).half())
                from ..planners import int8_plan

                int8_plan.preplan(K, N)               # the schedules of the INT8 kernel for this shape, measured now (looked up, never measured, at run time)
                layer.qf8_bir = param(_w4a8_bir(packed, gs, zp, sw, K, N, self.group))
            else:
                if self.group != 128:
                    raise ValueError("QUANTFORGE_W4A8_DECODE=two-layouts keeps the W4A16 layout of group 128; use the compact layout for other group sizes")
                p16, s16, z16 = w4a8_op.from_w4a8(packed, gs, zp, sw.float())
                _install(layer, p16, s16, z16, None, 128, () if self.checkpoint else ("weight",))
                layer.qf8_scale_nk = param(torch.empty(0, device=w.device, dtype=torch.float16))
                layer.qf8_bir = None
            layer.qf8_packed, layer.qf8_gs, layer.qf8_zp, layer.qf8_sw = param(packed), param(gs), param(zp), param(sw.float())

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            if not layer.qf_w4a8:
                return super().apply(layer, x, bias)
            xh = x if x.dtype == torch.float16 else x.half()
            y = torch.ops.quantforge.w4a8_hybrid(
                xh, layer.qf8_packed, layer.qf8_gs, layer.qf8_zp, layer.qf8_sw, None if bias is None else bias.half(),
                layer.qf_packed, layer.qf_scale, layer.qf_zero, layer.qf_packed_f, layer.qf_scale_f, layer.qf_zero_f, layer.qf_group,
                layer.qf8_scale_nk, bool(getattr(layer, "qf_rot", False)),      # rotate: x H inside the op (fused with the INT8 quantisation above 64 rows)
                layer.qf8_bir)
            return y if x.dtype == torch.float16 else y.to(x.dtype)

    def _w4a8_bir(packed, gs, zp, sw, K: int, N: int, group: int) -> torch.Tensor:
        """With QUANTFORGE_W4A8_BIR_COPY=1: a register-B copy of the weights of a compact W4A8 layer for its calls of up to 16 rows; else an empty tensor. Only
        for layers whose output is not wider than their input (the compact decode kernel matches Marlin on the others; RTX 4050: 0.76-0.88 of it on these),
        within QUANTFORGE_BIR_BUDGET_MB. Off by default: the copy takes memory from the KV cache (RTX 4050 6 GB, Llama-3.2-3B: +5 % tokens/s up to 16
        requests, -11 % at 256, where the KV cache bounds the batch)."""
        from ..ops import bir, w4a8_op

        size = K * N // 2 + K // group * N * 3
        if os.environ.get("QUANTFORGE_W4A8_BIR_COPY", "0") != "1" or not (K >= N and bir.applicable(K, N, group, packed.device) and _BIR_BYTES[0] + size <= bir.budget_bytes(packed.device)):
            return bir.none(packed.device)
        p16, s16, z16 = w4a8_op.from_w4a8(packed, gs, zp, sw.float())
        rb = bir.for_op(p16, s16, z16)
        _BIR_BYTES[0] += size
        try:
            from ..planners import bir_plan

            bir_plan.plan(K, N, rb)
        except Exception:  # noqa: BLE001 - the op falls back to its rule
            pass
        return rb

    def _early_down_proj(prefix: str) -> bool:
        """Online quantisation has no calibration data to decide the rotation per layer, so the layers where LLMs put their massive activations stay unrotated: the `down_proj` of
        the first four decoder layers (Llama-3.2-3B layer 1: one token has 500x the median norm and the rotation, which spreads that channel over its block, cost +1.1 perplexity)."""
        import re

        return re.search(r"layers\.[0-3]\.mlp\.down_proj$", prefix) is not None

    @register_quantization_config("quantforge_w4a8")
    class QuantForgeW4A8Config(QuantizationConfig):
        """W4A8: either an unquantised checkpoint quantised while loading (no quantization_config needed), or a checkpoint written by
        ``w4a8_checkpoint.save_w4a8`` (GPTQ or round-to-nearest; its config.json says ``"quant_method": "quantforge_w4a8"``)."""

        ROTATE = True                                  # online quantisation rotates (`quantforge_w4a8_plain` does not)

        GROUP = 128                                    # online quantisation: `quantforge_w4a8_g64` uses 64

        def __init__(self, checkpoint: bool = False, rotated: bool = False, group: int = 0, unrotated: tuple = ()) -> None:
            super().__init__()
            self.unrotated = frozenset(unrotated)             # checkpoint: layers whose calibration decided against the rotation (config.json "unrotated_layers")
            self.checkpoint = checkpoint
            self.group = group or self.GROUP               # checkpoint: config.json "group_size"
            self.rotated = rotated                     # checkpoint: its weights were quantised after the rotation (config.json: "rotated": true)

        @classmethod
        def get_name(cls):
            return "quantforge_w4a8"

        @classmethod
        def get_supported_act_dtypes(cls):
            return [torch.float16, torch.bfloat16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @staticmethod
        def get_config_filenames() -> list:
            return []                                  # vLLM then builds the config with no arguments

        @classmethod
        def from_config(cls, config):
            return cls(checkpoint=str(config.get("quant_method", "")).lower() == "quantforge_w4a8", rotated=bool(config.get("rotated", False)),
                       group=int(config.get("group_size", 128)), unrotated=tuple(config.get("unrotated_layers", ())))

        def get_quant_method(self, layer, prefix):
            return QuantForgeW4A8Method(self.checkpoint, (self.rotated and prefix not in self.unrotated) if self.checkpoint else self.ROTATE and not _early_down_proj(prefix), self.group) if isinstance(layer, LinearBase) else None

    @register_quantization_config("quantforge_w4a8_plain")
    class QuantForgeW4A8PlainConfig(QuantForgeW4A8Config):
        """Online W4A8 without the Hadamard rotation (what ``quantforge_w4a8`` did before 0.5.0), for comparisons."""

        ROTATE = False

        @classmethod
        def get_name(cls):
            return "quantforge_w4a8_plain"

        @classmethod
        def from_config(cls, config):
            return cls(checkpoint=False, rotated=False)

    @register_quantization_config("quantforge_w4a8_g64")
    class QuantForgeW4A8G64Config(QuantForgeW4A8Config):
        """Online W4A8 with the Hadamard rotation and groups of 64 along K (more accurate than 128, 2-3 % slower)."""

        GROUP = 64

        @classmethod
        def get_name(cls):
            return "quantforge_w4a8_g64"

        @classmethod
        def from_config(cls, config):
            return cls(checkpoint=False)

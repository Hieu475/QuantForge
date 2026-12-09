"""QuantForge: MLIR-based INT4 / INT8 / FP8 weight-only GEMM kernels for LLM inference.

    import quantforge.integrations.nn as qnn     # quantize_model(model, "int4")           (RTN)
    import quantforge.quantize.gptq as qgptq     # quantize_model_gptq(model, calib_ids)   (GPTQ)
    import quantforge.ops.torch_ops              # torch.ops.quantforge.w4a16_gemm

Subpackages:

    compiler/      e2e: drives quantforge-opt / mlir-translate / ptxas, loads and launches the generated kernels
    planners/      autotune (tune cache, timing), tile_plan, atomic_plan, int8_plan: per-shape kernel choices
    ops/           torch_ops (the torch.ops.quantforge ops), kfold, bir, w4a8_op, moe
    quantize/      quant (group-wise quantization, AWQ / GPTQ repacks), gptq, checkpoints
    integrations/  nn (Hugging Face modules, quantize_model), vllm_plugin
    tools/         pack (kernel packs), doctor, benchmark, baseline, smoke
    runtime/       C / C++ / CUDA sources of the runtimes

Run ``quantforge-doctor`` (or ``python -m quantforge.tools.doctor``) to check the installation.
The old flat module names (``quantforge.nn``, ``python -m quantforge.pack``, ...) still work: they resolve to the modules above.
"""
import importlib
import importlib.abc
import importlib.machinery
import sys

__version__ = "0.6.0"

_MOVED = {
    "e2e": "compiler",
    "autotune": "planners", "tile_plan": "planners", "atomic_plan": "planners", "int8_plan": "planners",
    "torch_ops": "ops", "kfold": "ops", "bir": "ops", "w4a8_op": "ops", "moe": "ops",
    "quant": "quantize", "gptq": "quantize", "gptq_checkpoint": "quantize", "w4a8_checkpoint": "quantize",
    "nn": "integrations", "vllm_plugin": "integrations",
    "pack": "tools", "doctor": "tools", "benchmark": "tools", "baseline": "tools", "smoke": "tools",
}


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """``quantforge.<old name>`` is the same module object as ``quantforge.<subpackage>.<name>`` (never a second copy, which would
    register the torch ops twice); ``python -m quantforge.<old name>`` runs the new module as ``__main__``."""

    def find_spec(self, fullname, path=None, target=None):
        head, _, name = fullname.rpartition(".")
        if head == __name__ and name in _MOVED:
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return importlib.import_module(self._target(spec.name))

    def exec_module(self, module):
        pass

    def get_code(self, fullname):          # runpy (python -m)
        return compile(f"import runpy\nrunpy.run_module({self._target(fullname)!r}, run_name='__main__', alter_sys=True)", fullname, "exec")

    @staticmethod
    def _target(fullname):
        name = fullname.rpartition(".")[2]
        return f"{__name__}.{_MOVED[name]}.{name}"


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

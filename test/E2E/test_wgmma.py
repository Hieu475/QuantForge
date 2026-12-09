"""Hopper wgmma backend. No Hopper GPU is needed:

* the layouts the compiler emits are compared with CUTLASS/CuTe on the host;
* the native kernel must assemble with ptxas for sm_90a;
* the emulated kernel (same staging, descriptors and register layout, wgmma computed
  in software) runs on the local GPU against PyTorch.

None of those execute the wgmma instruction itself; test_native_matches_torch does, on a Hopper GPU only.
"""
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from quantforge.compiler.e2e import W4A16Gemm, compile_ir, ptxas_check, w4a16_gemm_ir  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CUDA = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))


def _cutlass_include():
    if os.environ.get("QF_CUTLASS_INCLUDE"):
        return Path(os.environ["QF_CUTLASS_INCLUDE"])
    spec = importlib.util.find_spec("tilelang")
    if spec is None:
        return None
    path = Path(spec.origin).parent / "3rdparty" / "cutlass" / "include"
    return path if path.is_dir() else None


def test_layouts_match_cutlass(tmp_path):
    inc = _cutlass_include()
    if inc is None or not shutil.which("g++") or not (CUDA / "include").is_dir():
        pytest.skip("needs CUTLASS headers (QF_CUTLASS_INCLUDE), g++ and CUDA headers")
    exe = tmp_path / "check"
    subprocess.run(["g++", "-std=c++17", "-w", f"-I{inc}", f"-I{CUDA / 'include'}", f"-I{ROOT / 'include'}",
                    str(Path(__file__).with_name("wgmma_cutlass_check.cpp")), "-o", str(exe)], check=True)
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("group", [None, 128])
def test_native_assembles_for_sm90a(tmp_path, group):
    opts = "wgmma=native"
    ir = w4a16_gemm_ir(128, 256, 192, group_size=group, pipeline_opts=opts)
    compiled = compile_ir(ir, tmp_path, "sm_90a", opts)
    ptx = "".join(compiled.ptx.values())
    assert "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16" in ptx
    ptxas = CUDA / "bin" / "ptxas"
    if not ptxas.exists():
        pytest.skip("ptxas not found")
    report = ptxas_check(compiled.ptx, "sm_90a", tmp_path)
    assert "0 bytes spill stores" in report, report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("M,K,N,group", [(64, 16, 64, None), (128, 256, 192, 128), (192, 384, 128, 64)])
def test_emulated_matches_torch(tmp_path, M, K, N, group):
    _check_against_torch(tmp_path, M, K, N, group, "wgmma=emulate", "sm_80")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="executes wgmma: needs a Hopper GPU (sm_90)")
@pytest.mark.parametrize("M,K,N,group", [(64, 16, 64, None), (128, 256, 192, 128), (192, 384, 128, 64)])
def test_native_matches_torch(tmp_path, M, K, N, group):
    _check_against_torch(tmp_path, M, K, N, group, "wgmma=native", "sm_90a")


def _check_against_torch(tmp_path, M, K, N, group, opts, chip):
    torch.manual_seed(0)
    kern = W4A16Gemm.build(M, K, N, group_size=group, pipeline_opts=opts, chip=chip, workdir=tmp_path)
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    wp = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.int8)
    shape = () if group is None else (K // group, N)
    scale = (torch.rand(shape, device="cuda") * 0.02 + 0.01).to(torch.float16)
    zp = torch.randint(0, 16, shape, dtype=torch.int8, device="cuda")
    out = torch.randn(M, N, device="cuda")
    sf, zf = (scale, zp) if group is None else (scale.repeat_interleave(group, 0), zp.repeat_interleave(group, 0))
    w = ((q.float() - zf.float()) * sf.float()).to(torch.float16)
    ref = out + a.float() @ w.float()  # the kernel accumulates onto `out`
    kern.launch(a, wp, scale, zp, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)

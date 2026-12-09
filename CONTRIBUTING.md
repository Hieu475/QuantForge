# Contributing

## Dev loop

```bash
cmake --preset default && cmake --build --preset default
cmake --build build --target check-quantforge        # fast, CPU only
QUANTFORGE_BUILD_DIR=$PWD/build python -m pytest -v   # GPU end-to-end
```

`scripts/check.sh --gpu --sanitize` runs all of it.

## Rules of thumb

* **Every pass gets a lit test** (`test/Transforms/*.mlir`, FileCheck). Test the
    *behaviour* (what is rewritten, what is left alone), not just that it runs.
* **Anything that changes generated code must also pass the E2E tests** on a GPU:
    FileCheck cannot see a wrong result. `test/E2E/test_w4a16_e2e.py` runs the
    pipeline under many option combinations and compares with PyTorch; add the new
    option/config to its `CONFIGS` list.
* A change that can affect synchronisation or shared-memory layout also needs
    `scripts/sanitize.sh` to stay clean (racecheck catches missing barriers).
* **Performance changes need numbers**: `python python/quantforge/tools/benchmark.py 2048 "" "<new option>"`
    (best-of, round-robin between configurations — wall-clock timing on laptop
    GPUs drifts with temperature). Profile with `ncu` before guessing.
    Update `benchmarks/baselines/baseline_*.json` only when a regression is intentional or an
    improvement is permanent, and say so in the commit message.
* LLVM-version workarounds belong next to a comment that says which LLVM bug they
    avoid and how to detect that it is fixed.
* Formatting: LLVM style (`.clang-format`); format only what you touch
    (`git clang-format <base>`). Python: black-ish, 100 columns.

## Supported toolchain

LLVM/MLIR 18.1.x only. Moving to a newer MLIR is a deliberate port (the
`scf.forall`→`gpu.launch`, bufferization and nvgpu APIs all moved), not a flag.

## Commit messages

A short subject (70 characters at most, imperative: `Add ...`, `Fix ...`) and a body explaining *why* and how it was verified.
Measured numbers go in the body and in `CHANGELOG.md`, not in the subject. One change per commit, with its tests and its
measurements; do not add a separate commit for "results" of the same change. Example:
`Double-buffer the K loop in shared memory`, body: `+5 % at 2048³ on an RTX 4050 (benchmarks/ops/...)`.

By contributing you agree that your contribution is licensed under the project's
license (Apache-2.0 with LLVM Exceptions, see `LICENSE`).

## Setting up the GPU CI runner

> **Security:** a self-hosted runner runs the code of whatever it is asked to build. The `gpu` job is therefore skipped for pull
> requests from forks (see the `if:` in `ci.yml`); keep it that way for a public repository, and in the repository settings
> (Actions -> General) require approval for all outside contributors' workflows. Run the runner as an unprivileged user.

The `gpu` job of `.github/workflows/ci.yml` runs on a self-hosted runner with the labels
`self-hosted, linux, gpu`. A machine is ready when `scripts/ci_gpu_preflight.sh` prints
`preflight: all good`; it checks, and names the missing package for:

* cmake >= 3.21, ninja, g++ (the build and the PyTorch C++ extension), `llvm-18-dev libmlir-18-dev mlir-18-tools`
* an NVIDIA GPU with compute capability >= 8.0, the driver, `CUDA_HOME` (default `/usr/local/cuda`) with
    `ptxas`, the CUDA headers and `compute-sanitizer`
* the `python3` on the runner's PATH with `torch` (CUDA build) and `pytest`; `vllm` and `transformers`
    are optional (the Marlin comparison, the real-checkpoint test and the Qwen benchmarks skip without them)
* >= 8 GiB of available RAM (`QUANTFORGE_BUILD_JOBS` caps the build parallelism, default 6) and 5 GiB of disk

The job runs: preflight, build (preset `default`), `pytest`, `scripts/sanitize.sh` and, nightly, the three
regression comparisons against `benchmarks/baselines/baseline_*.json` (15 % tolerance). The baselines were recorded
on an RTX 4050 Laptop GPU: on another GPU `benchmark.py --compare` warns and the comparison is meaningless
until the baselines are regenerated there (`benchmark.py ... --json benchmarks/baselines/baseline_*.json`).
First run populates `~/.cache/quantforge/kernels` and `~/.cache/torch_extensions` (a few minutes, then ~5 s).

## Where things are

* Decode kernels: `python/quantforge/runtime/bir_decode.cu` (host code) and `runtime/bir/*.cuh` (kernels).
* The C++/CUDA units of the extension are listed in `runtime/__init__.py`.
* Environment variables: `ENVIRONMENT.md`.

# Environment variables

Every `QUANTFORGE_*` variable the package reads (`test/E2E/test_env_documented.py` fails when one is missing here). None is needed for normal use.

## Setup and caches
| variable | effect |
|---|---|
| `QUANTFORGE_BUILD_DIR` | build directory holding `quantforge-opt` (default `<repo>/build`) |
| `QUANTFORGE_LLVM_BIN` | directory with `mlir-translate` and `llc` (default `/usr/lib/llvm-18/bin`) |
| `QUANTFORGE_COMPILE_JOBS` | compilations run at once by `prebuild` (default half the CPUs, at most 8) |
| `QUANTFORGE_KERNEL_CACHE` | directory of compiled kernels (default `~/.cache/quantforge/kernels`) |
| `QUANTFORGE_NO_KERNEL_CACHE` | set: do not cache compiled kernels |
| `QUANTFORGE_TUNE_CACHE` | file with the planner and autotune decisions (default `~/.cache/quantforge/tune.json`) |
| `QUANTFORGE_PACK` | kernel pack directories (path-separator list) |
| `QUANTFORGE_PACK_RECORD` | directory that receives a copy of every kernel used (set by the pack tool) |
| `QUANTFORGE_NO_JIT` | set: fail instead of compiling a kernel that is not cached or packed |
| `QUANTFORGE_NO_CPP` | set: do not load the C++ runtime |
| `QUANTFORGE_NO_PREBUILT_EXT` | set: ignore the C++ runtime of a pack and build it |

## Register-B decode
| variable | effect |
|---|---|
| `QUANTFORGE_BIR` | `0` turns it off (default on) |
| `QUANTFORGE_BIR_ONE_COPY` | `0` keeps two copies of the weights (default one) |
| `QUANTFORGE_BIR_MAX_ROWS` | two-copy mode only: largest row count of the register-B kernel (default 64); with one copy it takes every row count |
| `QUANTFORGE_W4A8_BIR_COPY` | `1`: compact W4A8 layers with K >= N keep a register-B weight copy for calls of up to 16 rows (default off: it takes KV cache memory) |
| `QUANTFORGE_BIR_BUDGET_MB` | cap of the second copy in two-copy mode (default 20 % of the GPU) |

## vLLM plugin
| variable | effect |
|---|---|
| `QUANTFORGE_KFOLD` | `0` disables K-folding of narrow-output layers |
| `QUANTFORGE_KFOLD_BUDGET_MB` | extra memory allowed for K-folding (default 256) |
| `QUANTFORGE_W4A8_DECODE` | `compact` (default) or `two-layouts` |
| `QUANTFORGE_W4A8_LOAD_ON_CPU` | `0` stops quantising W4A8 layers from a CPU copy while loading |
| `QUANTFORGE_W4A8_MIN_ROWS` | override the measured row count from which W4A8 is used |

## Switches for A/B measurements and debugging
| variable | effect |
|---|---|
| `QUANTFORGE_NO_ATOMIC` | no split-K with atomic reduction |
| `QUANTFORGE_NO_NARROW_SPLIT` | old split limit for narrow layers |
| `QUANTFORGE_NO_TILE_PLAN` | no measured tile planning |
| `QUANTFORGE_NO_PIPE_PLAN` | no planning of the load pipeline |
| `QUANTFORGE_NO_BIR_PLAN` | no measured K split of the register-B kernel |
| `QUANTFORGE_NO_F16STORE` | no f16-store kernel |
| `QUANTFORGE_NO_VALID_ROWS` | do not skip padded rows |
| `QUANTFORGE_NO_MOE_OPS` | no C++ MoE routing ops |
| `QUANTFORGE_NO_NATIVE_QUANT` | no C++ activation quantisation or Hadamard ops |
| `QUANTFORGE_MOE_ROWS` | force the MoE row tile |
| `QUANTFORGE_PLAN_MID` | `1`: also plan 96..256-row schedules (set by the pack tool) |
| `QUANTFORGE_PLAN_STAT` | `min`: old planner statistic |
| `QUANTFORGE_PLAN_VERBOSE` | print planner measurements |

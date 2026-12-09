# QuantForge

An MLIR-based generator of GPU kernels for **weight-only quantized (W4A16) matrix
multiplication** — the INT4-weights × FP16-activations GEMM that dominates LLM
inference. QuantForge lowers

```mlir
%w  = qf.unpack  %packed : tensor<KxN/2xi8> -> tensor<KxNxi8>      // 2 INT4 per byte
%wf = qf.dequant %w, %scale, %zp : ... -> tensor<KxNxf16>
%c  = linalg.matmul ins(%act, %wf) outs(%acc)
```

to a single PTX kernel that reads the **packed** weights from HBM, dequantizes
them while staging tiles into shared memory, and feeds Tensor Cores
(`mma.sync.m16n8k16` + `ldmatrix`), with `cp.async` + double buffering.

> **Status: alpha (v0.6).** Beyond the compiler this repository ships what is needed to *use* the kernels: a **vLLM plugin** (`quantization="quantforge"` for 4-bit GPTQ / AWQ
> checkpoints, **including mixture-of-experts models**, `quantization="quantforge_w4a8"` for INT4 weights with INT8 activations), PyTorch integration (`quantize_model`, GPTQ, `torch.ops.quantforge.*`,
> `save_gptq` to write a standard GPTQ checkpoint), and **kernel packs**, ready-made kernels that run without LLVM or `nvcc`. NVIDIA sm_80+, Linux, measured mostly on an
> RTX 4050 laptop GPU, plus [one set of runs on an RTX 3090](#rtx-3090-sm_86-82-sms), where the ratios against Marlin differ. See [Limitations](#limitations).

## Quick start

```bash
# download the wheel and the kernel pack from https://github.com/Hieu475/QuantForge/releases
pip install quantforge_llm-*.whl            # (import name `quantforge`) + a CUDA build of torch, and vLLM for the plugin
quantforge-pack install <pack.tar.gz>       # ready-made kernels (or build them, see "Kernel packs"); without a pack the first call compiles them (needs the toolchain)
quantforge-doctor                           # GPU, toolchain, packs; runs a kernel against a reference
quantforge-dashboard --serve 8765           # one page over the compiler, planners, runtime and benchmarks of this machine
python -c "from vllm import LLM; LLM('Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4', quantization='quantforge', dtype='float16')"
```

## Which path to use

| you have | use | why / what to expect (RTX 4050 laptop, vs vLLM's Marlin) |
|---|---|---|
| a 4-bit GPTQ / AWQ checkpoint, small batches (chat, 1-16 requests) | `quantization="quantforge"` | same numerics as Marlin (asymmetric zero points kept, which Marlin cannot load); 0.93-1.0x at 1-16 requests |
| the same, many concurrent requests or long prompts, and W4A8 quality is acceptable | `quantization="quantforge_w4a8"` (online from the fp16 model, or a checkpoint from `benchmarks/checkpoints/make_w4a8_checkpoint.py`) | INT8 activations on the INT8 tensor cores: 1.04-1.18x of Marlin from 128 requests, 1.07-1.14x prefill; 0.95-0.99x below; perplexity +0.4 (GPTQ checkpoint, rotated) to +1.5 online (see "Online W4A8") |
| a mixture-of-experts GPTQ model (OLMoE, Qwen-MoE, Mixtral shapes) | `quantization="quantforge"` | grouped kernels, no host synchronisation: 0.93-0.96x of Marlin MoE in decode, 0.88x in prefill (one model measured) |
| no LLVM / `nvcc` on the serving machine | `quantforge-pack install` a kernel pack | see "Kernel packs"; `quantforge-doctor` checks it |

Start-up cost (Qwen2.5-1.5B, online W4A8, vLLM 0.25.1): 143 s the first time (kernels compiled, tile schedules measured), 38 s from the caches; a kernel pack of the model skips the compiling and the measuring.

Quality through vLLM itself (`benchmarks/vllm/vllm_ppl.py`, Qwen2.5-1.5B-Instruct, wikitext-2 test, 40 windows of 512 tokens, the kernels vLLM really runs):

| model / path | perplexity |
|---|--:|
| fp16 | 11.932 |
| GPTQ-Int4 through Marlin | 13.636 |
| the same checkpoint through `quantforge` (W4A16) | 13.637 |
| fp16 weights quantised online to W4A8, no rotation (`quantforge_w4a8_plain`: round-to-nearest weights, INT8 activations) | 13.949 |
| the same with the Hadamard rotation (`quantforge_w4a8`, the default) | **13.395** |

With this repository's own GPTQ (128 windows of wikitext-2 *train* for calibration, so the test split is in-domain and these numbers are flattering in absolute terms; the public checkpoint above was calibrated on other data):

| same calibration, same model | perplexity |
|---|--:|
| GPTQ W4A16 through `quantforge` (asymmetric: Marlin refuses to load it) | 12.605 |
| GPTQ W4A8 checkpoint (`benchmarks/checkpoints/make_w4a8_checkpoint.py`, INT8 activations, integer group scales) | 12.864 |
| the same GPTQ in the rotated basis (`make_w4a8_checkpoint.py --rotate`) | **12.331** |

So the exact path reproduces Marlin to the third decimal. Without the rotation the faster W4A8 path costs +0.26 perplexity with GPTQ weights; **with the block-Hadamard rotation (below) W4A8 is more accurate than W4A16 GPTQ**: 12.331 against 12.605 (+0.40 over fp16 against +0.67), and 13.395 against 13.949 for online round-to-nearest weights. Before the rotation: +0.92 over fp16 against +0.67 for W4A16; online round-to-nearest weights cost more (13.991 against the public GPTQ's 13.636).

The honest summary: exact-numerics W4A16 is on par with Marlin up to 16 rows and 0.75-0.94x above; the faster-than-Marlin numbers need the W4A8 path.

## Headline results

> **Update (2026-12-07).** The `quantforge` (W4A16) decode figures in this section were measured before register-B decode, which is now on by default: see [Register-B decode](#register-b-decode-int4-hand-written-kernels-since-2026-12-07).

Decode throughput in vLLM against its Marlin kernel on the same GPU, same model, tokens/s summed over the concurrent requests (RTX 4050 laptop, 6 GB; Qwen2.5-1.5B; two
interleaved runs; details, other models and every negative result in the sections below and in [CHANGELOG.md](CHANGELOG.md)):

| concurrent requests | 1 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|--:|--:|--:|--:|--:|--:|--:|
| `quantforge` (W4A16, GPTQ checkpoint) / Marlin | 0.94 | 0.94 | 0.89 | 0.84 | 0.80 | 0.86 | 0.85 |
| `quantforge_w4a8` (INT4 weights, INT8 activations, Hadamard-rotated) / Marlin | 0.92 | 0.93 | 0.97 | 0.98 | **1.01** | **1.11** | **1.16** |
| `quantforge_w4a8_plain` (the same without the rotation) / Marlin | 0.95 | 0.96 | 0.99 | 0.99 | **1.04** | **1.13** | **1.18** |

The W4A8 row is the dense-GEMM answer to "faster than Marlin": at the level of one layer (`benchmarks/ops/compare_marlin_ops.py`: the ops the plugin calls, CUDA-graph replay, cold weights, interleaved rounds)
the W4A8 op against Marlin's GEMM is

| rows | 1 | 16 | 32 | 64 | 96 | 128 | 192 | 256 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 4096 x 4096 | 0.87 | 0.89 | 0.97 | 0.97 | 0.93 | **1.04** | **1.08** | **1.17** |
| 4096 x 11008 | 0.93 | 0.93 | 0.98 | 0.99 | 0.97 | **1.07** | **1.07** | **1.17** |
| 11008 x 4096 | 0.81 | 0.80 | 0.96 | 0.86 | 0.95 | **1.05** | **1.10** | **1.12** |
| 8960 x 1536 (1.5B down) | 0.78 | 0.84 | 0.91 | 0.86 | **1.10** | 0.85 | **1.12** | **1.22** |

> **Correction (2026-12-01).** The earlier table was too kind to this repository. `compare_marlin_ops.py` timed Marlin first after each GPU warm-up, in every round, and that first timing reads slow: with the old tool and the fixed one
> run back to back on the same code (two passes each, RTX 4050), Marlin's times were 10 % too long on average and up to 23 %, ours 0.2-2 %. The fixed tool throws one timing away after each warm-up and alternates the order; it also repeats
> better (median difference between two passes 0.1-0.8 % instead of 2.1-2.4 %). The table is the mean of its two passes. W4A8 beats Marlin in 12 of these 32 cells (the old tool: 17), as a rule from 128 rows, not from 64. The vLLM tokens/s above
> do not come from this tool, and `compare_marlin.py` (the tables of "Performance snapshot", CUPTI kernel times) does not show the effect (at most 0.6 % on Marlin).

(the W4A16 op, exact Marlin numerics, is 0.99 / 0.98 / 0.96 / 0.69 / 0.85 / 0.74 / 0.85 / 0.83 on 4096 x 4096). What changed it: the INT8 kernel's schedule is now *measured per layer shape* (`int8_plan.py`; `ncu` showed the kernel
waiting on global loads, long-scoreboard 67 % of the stalls, and a 64 x 64 block with a 256-deep K tile keeps more weight bytes in flight than the old rule's 64 x 128 block: 115 -> 65 us at 64 rows, 253 -> 145 us at 64 x 4096 x 11008) and the integer scales are kept K-major
(8 adjacent output channels = one vector load). Below ~128 rows Marlin is mostly still ahead because the W4A8 op has two extra costs it does not: quantising the activations (one kernel, ~3 us and its launch gap) and, at 1-16 rows, a decode kernel that is not as tight.

Prefill (vLLM, 16 prompts of ~1000 tokens, Qwen2.5-1.5B, two runs): W4A16 0.90-0.92x of Marlin (11445 / 11068 tokens/s for Marlin, 10289 / 10188 here; an earlier claim of 1.1-1.15x does not hold on this model: the GEMMs take 1162 ms against Marlin's 1050 and a padded tail chunk still copies), W4A8 1.07-1.14x. The W4A8 path is not the same numerics as Marlin's W4A16 (INT8 activations; weights quantised by round-to-nearest on load, or GPTQ-quantised into a
W4A8 checkpoint: wikitext-2 perplexity of Qwen2.5-0.5B 23.7 / 21.1 against 20.5 for GPTQ W4A16). Qwen2.5-3B reaches 0.93 / 0.87 / 0.78 / 0.76-0.82 of Marlin at 1 / 32 / 64 / 96-256 requests with W4A16;
Llama-3.2-1B (checkpoint made with this repository) gives the same greedy text as Hugging Face.

## RTX 3090 (sm_86, 82 SMs)

> **Update (2026-12-07).** The `quantforge` (W4A16) decode figures in this section were measured before register-B decode, which is now on by default: see [Register-B decode](#register-b-decode-int4-hand-written-kernels-since-2026-12-07).

One session on one of the two cards of a shared server (driver 535.183.01, torch 2.11.0+cu129, vLLM 0.25.1+cu129), an empty plan cache (the plugin planned its own schedules while loading), two interleaved
rounds (spread at most 2.5 %), every run with no other process seen on that GPU (sampled every 5 s). Throughput: `benchmarks/vllm/vllm_batch_sweep.py` (generated tokens/s over the concurrent requests, short prompts, 128 new tokens,
best of 3, `QF_GPU_UTIL=0.8`). `quantforge` and Marlin serve the same GPTQ-Int4 checkpoint; `quantforge_w4a8` quantises the fp16 checkpoint online, so **its 4-bit weights are not Marlin's** (and its activations are INT8).

| concurrent requests | 1 | 16 | 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **Qwen2.5-7B**: Marlin, tokens/s | 154 | 2110 | 3046 | 3544 | 3480 | 3908 | 3748 | 3942 | 3885 | 4043 |
| `quantforge` (W4A16) / Marlin | 0.71 | 0.75 | 0.77 | 0.84 | 0.79 | 0.81 | 0.82 | 0.83 | 0.83 | 0.87 |
| `quantforge_w4a8` / Marlin | 0.61 | 0.67 | **1.07** | **1.34** | **1.30** | **1.55** | **1.34** | **1.53** | **1.34** | **1.72** |
| **Qwen2.5-1.5B**: Marlin, tokens/s | 376 | 5160 | 8264 | 10721 | 10764 | 13002 | 12502 | 13536 | 13172 | 14358 |
| `quantforge` (W4A16) / Marlin | 0.84 | 0.84 | 0.86 | 0.95 | 0.90 | 0.82 | 0.89 | 0.88 | 0.90 | 0.88 |
| `quantforge_w4a8` / Marlin | 0.68 | 0.75 | 0.94 | **1.22** | **1.29** | **1.27** | **1.30** | **1.35** | **1.30** | **1.36** |

Perplexity in the same session (wikitext-2 test, 40 windows of 512 tokens; long prompts, so mostly the large-batch kernels):

| | fp16 | GPTQ-Int4, Marlin | the same checkpoint, `quantforge` | online `quantforge_w4a8` |
|---|--:|--:|--:|--:|
| Qwen2.5-7B | 8.851 | 9.374 | 9.374 | 9.313 |
| Qwen2.5-1.5B | 11.932 | 13.636 | 13.637 | 13.376 |

* **The RTX 4050 summary above does not carry over:** here the exact W4A16 path is behind Marlin at every batch size (0.71-0.87x on the 7B), also at 1-16 requests. W4A8 is behind below 32 requests and ahead from 32 (7B) / 64 (1.5B).
* Per GEMM on the 7B shapes (`benchmarks/ops/compare_marlin_ops.py` after its 2026-12-01 fix, cold weights; a later session with the current planner and its own fresh plan cache, one run, 1 / 16 / 32 / 64 / 128 / 256 rows), speed against Marlin:

    | rows | 1-16 | 32 | 64-256 |
    |---|--:|--:|--:|
    | W4A16, 3584-input layers (`qkv`, `o_proj`, `gate_up`) | 0.60-0.91 | 0.63-0.85 | 0.85-0.94 |
    | W4A16, `down_proj` (18944 x 3584) | 0.57-0.60 | 0.73 | 0.78-0.85 |
    | W4A8, all four shapes | 0.39-0.76 | 0.88-1.38 | **1.28-2.47** |

    (The numbers published here before came from the tool with the bias described under "Headline results" and from an older planner.)
* **After the split-K load fix (2026-12-02)**, same tool, two further runs on this card with the fixed compiler: `down_proj` W4A16 / Marlin 0.65-0.68 at 1-16 rows, 0.82 at 32, 0.84-0.88 at 64-128 (the fix made split-K kernels 6-20 % faster through the op: 79.9 -> 66.6 us at 1 row; the two runs agree within 0.03). `o_proj` (3584 x 3584, 16-row split-K now allowed on a GPU above 20 SMs): 25.6 -> 19.5 us at 1 row, W4A16 / Marlin 0.60 -> 0.79. 256 rows of `down_proj` read 849-953 us (Marlin 531): the planner is unstable there, not yet understood. The vLLM runs of that day were disturbed by a load on the card that nothing in the process list showed and are not quoted; the 7B throughput table above predates the fix. Details: [CHANGELOG](CHANGELOG.md).
* The first 7B run of this card gave 0.55-0.81x for W4A16. What changed it: limits of the planners that had been measured on 20 SMs (split-K width, narrow column blocks), a planner bug for the 128-row rule of very wide
    outputs, and planning `gate_up` at 96..256 rows (details and the dead ends in the [CHANGELOG](CHANGELOG.md)). Schedules differ somewhat from one fresh plan cache to the next (several candidates are within a few per cent).

**Split-K above 64 rows** (added after the tables above, which do not include it). A later session, A/B on one plan cache: A as the plugin planned it, B the same cache with only the split-K plans of 96..256 rows removed. `quantforge`, vLLM,
three rounds, median tokens/s of A against B (spread of either at most 2.1 %, no run with a foreign process):

| concurrent requests | 64 | 96 | 128 | 160 | 192 | 224 | 256 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Qwen2.5-7B | (-0.2 %) | **+3.4 %** | **+4.3 %** | (+0.6 %) | **+2.8 %** | (-0.1 %) | (+0.1 %) |
| Qwen2.5-1.5B | (+0.5 %) | **+4.0 %** | **+9.4 %** | **+3.0 %** | **+2.8 %** | **+2.4 %** | **+5.4 %** |

In parentheses: both sides ran the same schedules (64 rows is outside the change; elsewhere the planner did not take split-K for `down_proj`). Every bold cell was faster in each of the three rounds. Alone, `down_proj` takes 10-20 % less time
at the row counts of the 7B that use it (18944 x 3584: 360 -> 291, 367 -> 329, 573 -> 482 us at 96 / 128 / 192 rows) and 9-31 % less on the 1.5B (8960 x 1536, 96..256 rows). B is within 1.6 % of the W4A16 runs behind the first
table. Dividing A by that session's Marlin therefore gives, as an estimate across sessions, 0.82 / 0.84 / 0.85 at 96 / 128 / 192 requests on the 7B (was 0.79 / 0.81 / 0.83) and 0.90-0.95 at 96..256 on the 1.5B (was 0.82-0.90). The 7B plan at
128 rows passed the planner's 8 % margin only just (0.917x of the plain kernel), so another fresh cache may leave it out.

**Median-timing planners and the pipeline-depth stage** (a later session; also not in the first tables). Qwen2.5-7B, vLLM. "Old" is the previous planner (`QUANTFORGE_PLAN_STAT=min QUANTFORGE_NO_PIPE_PLAN=1`), "new" the default; each
planned into its own empty cache; three interleaved rounds. The card also held another user's idle `llama-server` (162 MiB, no utilisation in any sample); no other process appeared.

| concurrent requests | 1 | 16 | 32 | 64 | 96 | 128 | 192 | 256 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| new / old, mean of three rounds | **+0.9 %** | **+2.3 %** | +1.2 % | 0.0 % | -0.4 % | -0.5 % | +0.2 % | 0.0 % |
| new / Marlin (one Marlin run) | 0.73 | 0.78 | 0.79 | 0.84 | 0.83 | 0.84 | 0.86 | 0.88 |

Only 1 and 16 requests are a gain: the same in all three rounds (repeats of one side within 0.1 %; at 1 request the 0.9 % is a single step of the whole tokens/s that are reported). At 32 the rounds read +2.4 / +0.2 / +1.1 % with repeats
1.1-1.4 % apart, and 64..256 are within those repeats. Through the op, the gain is the deeper load pipeline (`smem-stages=2`) at 16 rows: `o_proj` 30.7 -> 25.6 us, `qkv` 31.7 -> 25.7 us at one row (steps of the timer are about 1 us).
At 16 requests, 28 layers of these savings predict 0.29 ms per step and 0.23 ms was observed; at 1 request they predict 0.31 ms and about 0.08 ms was observed (cause unknown). Unlike on the RTX 4050, the pipeline stage gave `gate_up` no new schedule here, and
the median timing alone gave no gain (five cells where it chose another kernel: -7 % to +3 %). The extra stage makes planning these four shapes take 2-4x as long (12-37 s against 6-15 s), once per shape.

## Performance snapshot

RTX 4050 Laptop (sm_89, 20 SMs, ~192 GB/s), f32 accumulate, group size 128 for the
Marlin comparison. Reproduce with `benchmarks/ops/compare_marlin.py` and
`python/quantforge/tools/benchmark.py`.

**vs. Marlin** (vLLM 0.25.1's hand-written W4A16 kernel; same INT4 weights and scales;
device kernel time from the CUPTI trace, L2 flushed before every call so the weights
come from DRAM; kernels timed in interleaved rounds after a GPU warm-up (laptop clocks drift ±30 % otherwise); QuantForge autotuned per shape;
[`benchmarks/baselines/marlin_rtx4050_sm89.json`](benchmarks/baselines/marlin_rtx4050_sm89.json)):

| M × K × N | Marlin (µs) | QuantForge (µs) | cuBLAS fp16 (µs, 4× the weight bytes) | QuantForge / Marlin speed |
|---|--:|--:|--:|--:|
| 1 × 4096 × 4096 | 49.6 | 50.0 | 180.9 | 0.99× |
| 4 × 4096 × 4096 | 49.4 | 49.8 | 181.5 | 0.99× |
| 16 × 4096 × 4096 | 50.0 | 49.8 | 182.3 | 1.01× |
| 1 × 4096 × 11008 | 126.8 | 135.7 | 482.4 | 0.93× |
| 1 × 11008 × 4096 | 127.2 | 131.1 | 484.0 | 0.97× |
| 16 × 4096 × 11008 | 127.7 | 135.5 | 499.9 | 0.94× |
| 32 × 4096 × 4096 | 50.9 | 58.8 | 181.0 | 0.87× |
| 32 × 4096 × 11008 | 130.3 | 149.3 | 497.3 | 0.87× |
| 64 × 4096 × 4096 | 58.3 | 87.4 | 181.4 | 0.67× |
| 64 × 4096 × 11008 | 139.9 | 200.0 | 506.9 | 0.70× |
| 128 × 4096 × 4096 | 105.1 | 152.2 | 188.7 | 0.69× |
| 256 × 4096 × 4096 | 201.0 | 263.0 | 208.2 | 0.76× |
| 512 × 4096 × 4096 | 391.5 | 461.6 | 373.4 | 0.85× |
| 2048 × 4096 × 4096 | 1532.1 | 1775.8 | 1453.0 | 0.86× |

### Against other kernels (gemlite, bitsandbytes)

Same method as above (`benchmarks/ops/compare_baselines.py`, [`benchmarks/baselines/compare_baselines_rtx4050_sm89.json`](benchmarks/baselines/compare_baselines_rtx4050_sm89.json)),
kernel time in µs, the fastest of the three INT4 kernels in bold. gemlite is a Triton W4A16 kernel (0.6.0, its own autotuner,
same INT4 weights and scales); bitsandbytes uses its NF4 code book on the same fp16 matrix (a different quantiser, listed for speed
only); cuBLAS reads the pre-dequantised fp16 weights (4× the bytes).

| M × K × N | QuantForge | Marlin | gemlite (Triton) | bitsandbytes NF4 | cuBLAS fp16 |
|---|--:|--:|--:|--:|--:|
| 1 × 4096 × 4096 | 50.0 | 49.3 | **49.3** | 55.9 | 180.8 |
| 4 × 4096 × 4096 | 49.8 | **49.3** | 100.0 | 155.1 | 181.7 |
| 16 × 4096 × 4096 | **49.8** | 50.0 | 61.4 | 156.8 | 182.6 |
| 32 × 4096 × 4096 | 58.8 | **50.9** | 71.0 | 160.0 | 180.9 |
| 64 × 4096 × 4096 | 87.4 | **57.8** | 89.8 | 194.3 | 181.5 |
| 128 × 4096 × 4096 | 152.2 | **104.4** | 159.2 | 241.0 | 188.3 |
| 256 × 4096 × 4096 | 263.0 | **199.6** | 300.3 | 457.6 | 207.6 |
| 512 × 4096 × 4096 | 461.6 | **388.9** | 529.9 | 600.9 | 371.1 |
| 2048 × 4096 × 4096 | 1775.8 | **1527.5** | 2002.7 | 1711.1 | 1457.4 |
| 1 × 4096 × 11008 | 135.7 | **126.8** | 129.3 | 139.6 | 482.4 |
| 1 × 11008 × 4096 | 131.1 | **127.1** | 129.2 | 146.4 | 484.2 |

QuantForge is on par with gemlite at M = 1 (49.9 / 49.3 µs), ahead of it for M = 4 … 2048 (gemlite needs 100 µs at M = 4 and
61 µs at M = 16 where QuantForge needs 50), and 5 % behind it on the wide decode shape 1 × 4096 × 11008 (135.7 against 129.4 µs, after the wave-aware K tile described in `PIPELINE.md`; it was 149.5 µs before). Marlin is
the fastest kernel from M = 32 up. The Triton kernel's strength is its autotuned decode path; its prefill kernel is ~15 % slower than
QuantForge's.

### End to end against vLLM

vLLM 0.25.1 (offline engine, CUDA graphs, one request, 256 new tokens, best of 3; `benchmarks/vllm/vllm_e2e.py`) on Qwen2.5-0.5B-Instruct:
fp16 **165 tokens/s**, the official GPTQ-Int4 checkpoint with Marlin kernels **310 tokens/s** (1.88× faster). QuantForge inside a plain
Hugging Face model with a static cache and a CUDA graph: fp16 129, INT4 (+ INT8 head) 209 tokens/s (1.62×), 226 with
`torch.compile` (1.75×). In absolute terms vLLM is faster, because its model implementation is fully fused (norms, rotary, residuals,
sampling) while the Hugging Face graph launches ~1400 small kernels per step; for the GEMMs themselves the table above shows
QuantForge on par with Marlin at batch 1. Running the QuantForge kernels *inside* vLLM (a plugin) would be the fair end-to-end
comparison and is not done.

QuantForge is 3.2–3.7× faster than an fp16 cuBLAS GEMM at decode (it moves a quarter of the bytes) and
0.67–1.01× of Marlin. **The "≥ 90 % of Marlin" goal is reached for decode (M ≤ 16): 4096 × 4096 (0.99–1.01×), 1 × 11008 × 4096 (0.97×), 1 × 4096 × 11008 (0.93×) and 16 × 4096 × 11008 (0.94×); it is not reached for M = 32 … 256 (0.67–0.87×;
M = 64 / 128 are the worst: the kernel is limited by the Tensor Core / `ldmatrix` path at ~50 % tensor-pipe activity, not
by DRAM, while Marlin stays memory-bound up to M = 64) and for the prefill GEMMs (0.85–0.86×)**. Activations are
re-touched after the L2 flush (they are L2-resident in a real model, written by the previous layer). At prefill sizes the
compute-bound kernel is ~25 % slower than cuBLAS fp16 with group-wise parameters.

> **Correction (2026-11-20).** Earlier versions of this README reported 38.0 µs / 1.30× Marlin for M = 1 and 4 at
> 4096 × 4096 (and 0.91 / 0.94× for the wide decode shapes). That figure could not be reproduced: re-running the same
> harness on the very commit that recorded it gives 50.2 µs (0.99×). With the current method the kernel is on the DRAM
> limit: `ncu` (`dram__bytes_read`, caches flushed) shows 9.2 MB read from DRAM for the 8.65 MB of weights and scales, i.e.
> ~184 GB/s at 50 µs, and a 1 GB flush instead of the 256 MB one changes neither kernel's time (50.3 µs both).
> The table above was regenerated in one run (`benchmarks/ops/compare_marlin.py --autotune`, interleaved rounds);
> `benchmarks/ops/l2_residency_check.py` reproduces the flush and DRAM-byte checks.

Without group-wise parameters (per-tensor scale), TFLOP/s, 4096³: 36.9 (cuBLAS fp16
43.6); 1 × 4096 × 4096 decode: ~49 µs with the weights L2-resident (the kernel is latency-bound there, 3.7× faster than cuBLAS). Numbers from a
laptop GPU are only meaningful relative to the same machine and clock state.

## Install the Python package

```bash
# 1. build the C++ tool once (see Build below), 2. install the Python part, 3. check
pip install ./python[hf]                      # needs a CUDA build of torch; [hf] adds transformers / safetensors / pandas
export QUANTFORGE_BUILD_DIR=$PWD/build        # the CMake build directory containing tools/quantforge-opt
quantforge-doctor                             # GPU, nvcc / ptxas, quantforge-opt, and one small kernel against a reference
```

### Kernel packs: run without LLVM, `quantforge-opt` or `nvcc`

The compiler is only needed to *make* kernels. Every kernel it produces is a ~55 KB shared library that links against `libcuda` alone (the device code is PTX, which the driver compiles
for whatever GPU it finds, so one pack serves every sm_80+ card). A **kernel pack** is a directory of those libraries for the layer shapes of a model, plus the measured plans (K-fold factors, atomic split-K) and the C++ torch runtime built for one torch / CUDA:

```bash
# on a machine with the toolchain (once per set of models; `build` plans first, then records the kernels in a fresh process)
python -m quantforge.tools.pack build --out ./qwen15-pack --model Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4     # any HF id / config.json; --tp 1 2 for tensor parallel
python -m quantforge.tools.pack ext   --out ./qwen15-pack                                                 # the C++ runtime for this torch (no nvcc needed to load it)
python -m quantforge.tools.pack check ./qwen15-pack --model Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4          # every row count 1..300 and up to 8192 with JIT off: fails on any gap

python -m quantforge.tools.pack archive ./qwen15-pack qwen15-pack.tar.gz                                 # one file to ship: the release pack (the layer shapes of Qwen2.5 0.5B-7B, Llama-3.2 1B / 3B, Llama-3.1 8B, Mistral-7B and Phi-3.5-mini, with the C++ runtime for torch 2.11 / CUDA 12.8 / Python 3.12)

# on the machine that serves (pip install the package, no compiler, no LLVM)
quantforge-pack install qwen15-pack.tar.gz                                                       # file or https URL -> ~/.cache/quantforge/pack (or --dest DIR + QUANTFORGE_PACK=DIR)
quantforge-doctor                                                                                # runs a kernel from the pack against a reference
python -c "from vllm import LLM; LLM('Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4', quantization='quantforge', dtype='float16')"
```

A pack of Qwen2.5-0.5B is 110 kernels / 5.9 MiB, of Qwen2.5-1.5B 104 kernels / 5.7 MiB. Measured inside vLLM with `QUANTFORGE_NO_JIT=1`, the kernel cache and the plan cache disabled and the pack as the only source of kernels and decisions, against Marlin in the same session (tokens/s, two interleaved runs agree to 1 %):

| model | requests | Marlin | QuantForge from a pack | ratio |
|---|--:|--:|--:|--:|
| Qwen2.5-1.5B GPTQ-Int4 | 1 / 4 / 16 / 32 / 64 | 141 / 553 / 2086 / 3680 / 5820 | 129 / 507 / 1914 / 3356 / 4861 | 0.92 / 0.92 / 0.92 / 0.91 / **0.84** |
| Qwen2.5-3B GPTQ-Int4 | 1 / 4 / 16 / 32 / 64 | 81 / 320 / 1210 / 2193 / 3534 | 75 / 296 / 1130 / 1894 / 2771 | 0.93 / 0.93 / 0.93 / 0.86 / **0.78** |

At 64-256 concurrent requests (GEMMs of 65-256 rows, compute bound), same setup, average of two interleaved runs: Qwen2.5-1.5B 64 / 96 / 128 / 192 / 256 requests 0.84 / 0.84 / 0.81 / 0.88 / 0.87 of Marlin, Qwen2.5-3B 0.77 / 0.79 / 0.82 / 0.79 / 0.76 (before the 32-row buckets of `_mid_opts` the 1.5B was at 0.63 / 0.69 / 0.70 / 0.85 for 96 / 128 / 192 / 256).

The weak regime is 32-64 concurrent requests, where the 32- and 64-row GEMMs are compute bound and the compiler's mma loop reaches ~29 of the 44 TFLOP/s the hardware peaks at (Marlin ~37); split-K with atomics (`atomic_plan`, rows 32 / 64) lifted the narrow layers there (1.5B at 64 requests 0.81 -> 0.84, 3B 0.76 -> 0.78), the wide GEMMs are what is left (see `CHANGELOG.md`). The same check was run for a pack of nine models at once (Qwen2.5 0.5B / 1.5B / 3B / 7B, Llama-3.2 1B / 3B, Llama-3.1 8B, Mistral-7B-v0.3, Phi-3.5-mini: 28 distinct layer shapes, 950 kernels, 49 MiB with the 96-256-row buckets, built in 8 minutes the first time): every row count from 1 to 130 plus samples up to 8192 runs with the JIT off, no dense fallback and no kernel missing (`pack check` fails on either). `pack build --w4a8` also records the kernels of the W4A8 hybrid op (`quantization="quantforge_w4a8"`, both weight layouts, every row count); a nine-model pack with it is 1566 kernels / 94 MiB and `pack check --w4a8` finds no gap. Qwen2.5-1.5B online W4A8 from that pack alone (JIT and caches off) against Marlin at 1 / 16 / 64 / 128 / 192 / 256 requests (`QF_GPU_UTIL=0.7`): 0.93 / 0.94 / 0.86 / 0.95 / **1.06 / 1.06** (7915 and 8131 against 7482 and 7661 tokens/s at 192 and 256). A W4A8 shape the pack lacks is served by the W4A16 kernels (dual layout) or a dense torch matmul (compact), with a one-time warning (`w4a8_op.FALLBACKS`).
A shape the pack does not hold is not an error:
the op warns once and serves it with a dense torch path (dequantise + cuBLAS: correct, several times slower), so a model never fails to load because of a missing kernel; `quantforge.ops.torch_ops.DENSE_FALLBACKS` counts those calls.
vLLM has build needs of its own that a pack does not remove: in a bare `ubuntu:24.04` container (vLLM 0.25.1, 2026-12-09) QuantForge ran from the pack with no LLVM and no `quantforge-opt`, but vLLM's dependencies asked for `gcc`, `g++`, `libGL` and, for FlashInfer's sampler, a CUDA toolkit with `nvcc`.
`QUANTFORGE_PACK` takes several directories; `~/.cache/quantforge/pack` and the package's own `kernel_pack` are always searched. Limits: the tile rules and plans were measured on one RTX 4050 (a pack built on another GPU
carries that GPU's plans; the plans of another GPU model are not used without the compiler), the C++ extension is tied to the torch major.minor / CUDA / Python it was built for (`ext/torchX.Y-cuZ.W-abi1-pyNNN/`): a pack can carry several (`scripts/build_ext_matrix.sh` builds a matrix of torch 2.8-2.15 and Python 3.10-3.13 from throwaway venvs), and `quantforge-pack install --build-ext` / `quantforge-pack ext` builds the missing one (`--cuda-home` picks the toolkit), otherwise it is built on first use if `nvcc` exists, else the slower, equally correct Python op runs (measured on torch 2.15, 36 instead of 21 us per call). The kernels themselves are PTX and do not depend on torch: a pack built with torch 2.11 runs under torch 2.15 once the extension exists.

### Docker (no toolchain on the host)

```bash
docker build -f docker/Dockerfile -t quantforge .                    # builds quantforge-opt (LLVM 18), installs torch (CUDA 12.8) and the package
docker build -f docker/Dockerfile --build-arg WITH_VLLM=1 -t quantforge:vllm .      # + vLLM with the `quantization="quantforge"` plugin
docker run --rm --gpus all quantforge                                # quantforge-doctor: GPU, toolchain, one kernel against a reference
docker run --rm --gpus all -v ~/.cache/quantforge:/root/.cache/quantforge -v ~/.cache/huggingface:/root/.cache/huggingface \
    quantforge:vllm python your_script.py                            # mount the caches: kernels compile once, models download once
```

Needs the NVIDIA container toolkit on the host. The image is large (9.6 GB compressed, 27 GB on disk: the CUDA toolkit is needed at run time for `nvcc` / `ptxas`, plus the CUDA wheels of
torch). Checked on the RTX 4050: `quantforge-doctor` passes inside the container and the torch op matches a dense reference. The `.github/workflows/docker.yml` workflow builds the image
(manual trigger; it only pushes to a registry if you ask it to).

### INT8 W8A8 (the INT8 tensor cores: 2.0x in hardware, lost around the GEMM)

`quantize_model(model, "int8_w8a8")` (`INT8W8A8Linear`, cuBLASLt `torch._int_mm`, column-major B). Measured on the RTX 4050: the INT8 `mma` peaks at 88.2 TOPS against 44.1 for fp16
(`benchmarks/ops/mma_peak.cu`, the instruction LLVM 18 can emit, unlike FP8), cuBLASLt reaches 80-83 TOPS against 37-38 TFLOP/s (a row-major B silently falls to 24 TOPS), but whole-model prefill is
0.90x (Qwen2.5-0.5B) and 1.07x (Llama-3.2-1B) of fp16 because the activation quantisation and the scale epilogue cost about as much as the saving; perplexity +0.33 to +0.41 on wikitext-2. A kernel generated by the
compiler with those two fused is the open path to beat cuBLAS fp16 at prefill (about 1.8x for large layers by the arithmetic of the blog post); it is not built.

**A compiler-generated INT8 GEMM (experimental).** `quantforge.compiler.e2e.Int8Gemm` compiles `C[int32] = A[int8] @ Bt[int8]^T` through the existing pipeline onto the INT8 Tensor Cores
(`mma.m16n8k32.s8`; options `thread-tile-k=32 smem-pad=16 accumulate=false`, `block-swizzle=16` for weights larger than the L2). Bit-exact against cuBLASLt for all 129 schedules of a sweep, 59-65 TOPS on large shapes
(instruction peak 88, cuBLASLt 70-78) and **1.1-1.7x cuBLAS fp16 on every shape tried** (`benchmarks/ops/int8_gemm_probe.py`). `Int8GemmDq` adds `epilogue=int8-dequant`: the dequantisation
`y[f16] = (A @ Bt^T) * sx[m] * sw[n] + bias[n]` is folded into the GEMM's stores, **one kernel, no int32 intermediate** (bit-exact against the f32 reference; **1.29-1.81x cuBLAS fp16 for the whole GEMM + dequantisation**).
`quantize_model(model, "int8_w8a8")` uses it (`INT8W8A8Linear`, per-token activation scale, per-channel weight scale): whole-model prefill of 2048 tokens is **1.10x (Qwen2.5-0.5B), 1.18x (Llama-3.2-1B) and 1.20x (Qwen2.5-1.5B)**
of fp16 (the cuBLASLt route was 0.91-1.08x), wikitext-2 perplexity +0.33..0.41. The layer GEMMs are 1.46x faster; 28 % of the fp16 prefill is the element-wise ops of an eager Hugging Face model, the head stays fp16 and the activation quantisation costs 7.6 ms (profile in the blog). q/k/v and gate/up share one quantisation and one GEMM (1-3 %), and `silu(gate) * up` + the per-token quantisation of `down_proj`'s input is one compiled function (`_silu_mul_quantize`; perplexity unchanged to 0.01): 8-14 % faster than without it; the RMSNorm in front of q/k/v and gate/up also quantises its own output (one compiled function returns the fp16 output and the int8 values + scales, `_install_norm_quantisation`; 5-10 % more). Whole-model prefill of the three models: **1.37x / 1.46x / 1.49x of eager fp16** (90.0 / 184.6 / 239.7 ms), or **1.28x / 1.34x / 1.43x of fp16 with compiled RMSNorms** (84.3 / 169.6 / 229.1 ms: compiling the norms alone is worth 4-9 % for fp16 too, so that is the fairer baseline); perplexity unchanged (+0.006 at most). `block-swizzle=8` only pays for a weight larger than the L2 (2.3x there, 12-14 % slower below). It
needed an integer extension-folding pattern in the vectorization pass, the `thread-tile-k` option, an i32-aware overwrite pass, a fix to the shared-memory promotion pass (a transposed B tile was only recognised when block N equalled
block M: half the output or more was wrong for the other block shapes; the sweep that compared every result with cuBLASLt found it) and the new epilogue kind.

**W4A8 (INT4 weights, INT8 activations, experimental).** `quantize_model(model, "w4a8")` (`W4A8Linear`, kernel `quantforge.compiler.e2e.W4A8GemmDq`): QServe-style progressive quantisation (INT8 per channel, then INT4 per group of 128 with an
*integer* scale and zero point), so the tensor cores get `(nibble - zero) * scale` as int8 built while the tile is staged, the accumulation is one int32 over K and the only float scale is the per-channel one of the `int8-dequant` store: one kernel,
no compiler change (the weight is a `linalg.generic` the producer-fusion pass recomputes at the loads; `python/quantforge/PIPELINE.md`). Kernel: 1.30-1.48x cuBLAS fp16 and 1.45-2.20x the QuantForge W4A16 kernel at 2048 rows (55-63 TOPS), 6-21 % behind the INT8 kernel
(`benchmarks/ops/w4a8_gemm.py`). Whole-model prefill (2048 tokens, with the fused silu * up and norm quantisations below): 1.23x / 1.26x / 1.34x of fp16 with compiled norms for Qwen2.5-0.5B / Llama-3.2-1B / Qwen2.5-1.5B (INT8: 1.30x / 1.33x / 1.43x; before the packed dequantisation pass 1.16x / 1.22x / 1.28x; 1.03x / 1.07x / 1.10x without the fusions) against 0.83x / 0.88x for INT4 W4A16, at INT4 quality (perplexity 23.7 / 22.1 against 22.9 / 22.3 for W4A16 RTN; 14.7 against 12.7 for fp16 on the 1.5B)
and the smallest memory (0.47 / 1.05 / 1.19 GB against 1.01 / 2.48 / 3.10 for fp16). INT8 W8A8 is faster (1.37-1.49x of eager fp16) and closer to fp16 when the memory is affordable. On Qwen2.5-3B (about 6 GB in fp16: it does not fit this 5.6 GB card; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, fragmentation otherwise runs the benchmark out of memory) W4A8 prefill of 2048 tokens takes 356 ms in 2.07 GB against 498 ms in 2.25 GB for INT4 W4A16 (1.40x), INT8 W8A8 310 ms in 3.42 GB; wikitext-2 perplexity RTN / GPTQ: W4A8 13.47 / 12.54, INT4 W4A16 13.13 / 12.06, INT8 12.15. Prefill / large-batch format (fewer than 17 rows use a dequantised fp16 matmul); needs in/out features that are multiples of 128;
`quantforge.quantize.gptq.quantize_model_gptq(model, ids, fmt="w4a8")` adds GPTQ (wikitext-2 perplexity, fp16 head, RTN -> GPTQ: Qwen2.5-0.5B 23.7 -> 21.1 (INT4 W4A16 GPTQ 20.5), Llama-3.2-1B 22.1 -> 19.9 (20.2), Qwen2.5-1.5B 14.7 -> 13.7 (13.4); `benchmarks/hf/w4a8_gptq.py`; no act-order). The first version used a symmetric range and was 5 perplexity points worse than INT4: the group zero point matters (blog, update 5).

## Build

Supported toolchain: **LLVM/MLIR 18.1.x** (the MLIR C++ API changes every release;
CMake refuses other majors unless `-DQUANTFORGE_ALLOW_UNSUPPORTED_LLVM=ON`).

```bash
# Ubuntu 24.04
sudo apt install cmake ninja-build llvm-18-dev libmlir-18-dev mlir-18-tools
pip install lit                    # for `check-quantforge` (any python env on PATH)

cmake --preset default             # RelWithDebInfo, apt LLVM 18, ./build
cmake --build --preset default
```

For another LLVM 18 install pass `-DMLIR_DIR=<prefix>/lib/cmake/mlir -DLLVM_DIR=<prefix>/lib/cmake/llvm`.

## Test

```bash
cmake --build build --target check-quantforge     # 37 FileCheck tests, CPU only
ctest --test-dir build -L lit                     # same, via CTest

# GPU end-to-end (needs an NVIDIA GPU, CUDA toolkit in /usr/local/cuda or $CUDA_HOME,
# python with torch + pytest). Skipped automatically when unavailable.
QUANTFORGE_BUILD_DIR=$PWD/build python -m pytest -v
scripts/ci_gpu_preflight.sh                       # checks a (CI) machine: toolchain, CUDA, torch, RAM
scripts/sanitize.sh                               # compute-sanitizer memcheck + racecheck (27 pipeline variants, 54 runs)
python python/quantforge/tools/benchmark.py --cold --group-size 128 --shape 1x4096x4096 \
    "decode=true" --compare benchmarks/baselines/baseline_decode_rtx4050_sm89.json   # perf regression (--cold: DRAM weights)
scripts/check.sh --gpu --sanitize                 # everything
```

## Use

```bash
# qf IR -> LLVM dialect with embedded PTX
build/tools/quantforge-opt in.mlir --quantforge-gpu-pipeline='chip=sm_80' -o lowered.mlir
```

```python
import sys; sys.path.insert(0, "python")
from quantforge.compiler.e2e import W4A16Gemm, pack_int4
from quantforge.quantize import quant
from quantforge.planners import autotune

# per-tensor scale / zero point, any shape (N even)
kern = W4A16Gemm.build(M=100, K=70, N=90, pad=True)
out = kern.run(act_f16, pack_int4(q_uint4), scale_f16, zero_point_i8)   # C += A @ dequant(W)

# group-wise (G rows of K share a scale/zero point): scale f16[K/G, N], zero point i8[K/G, N]
kern = W4A16Gemm.build(M=1, K=4096, N=4096, group_size=128, decode=True, pad=True)
out = kern.run(act, packed, scale, zero)                  # bias=/residual= are fused as accumulator init

# checkpoints: AWQ / GPTQ int32 tensors -> QuantForge layout
packed, scale, zero = quant.from_awq(qweight, qzeros, scales)
packed, scale, zero = quant.from_gptq(qweight, qzeros, scales, g_idx)

# INT8 weights (W8A16): packed_w is a plain int8 [K, N] tensor
kern = W4A16Gemm.build(M=128, K=4096, N=4096, bits=8, group_size=128)

# fused gated MLP: one GEMM for gate+up, silu(x@Wg) * (x@Wu) written directly
w_gu = quant.interleave_gate_up((packed_g, scale_g, zero_g), (packed_u, scale_u, zero_u))
kern = W4A16Gemm.build(M=1, K=4096, N=2 * 11008, group_size=128, decode=True, pad=True, epilogue="swiglu")
hidden = kern.run(act, *w_gu)                              # [1, 11008]

# fused activation on the accumulator: relu | silu | gelu (f32 accumulator)
kern = W4A16Gemm.build(M=1, K=4096, N=11008, group_size=128, decode=True, pad=True, epilogue="silu")

# best tile configuration per (GPU, shape), measured once and cached in ~/.cache/quantforge
kern = autotune.autotune(M=1, K=4096, N=11008, group_size=128)
```

### Quantise a whole model

```python
import torch, quantforge.integrations.nn as qnn
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.float16)
stats = qnn.quantize_model(model, fmt="int4", group_size=128)   # int4 | int8 | fp8, RTN, layer by layer on the GPU
qnn.quantize_model(model, "int8", only=("lm_head",), fuse=False)  # optional: a lossless INT8 head (+2-16 % decode)
out = model.generate(ids.cuda(), max_new_tokens=64)             # the Linears are QuantLinear modules now
```

`quantize_model` replaces every `nn.Linear` (the `lm_head` stays dense unless asked) with
`quantforge.integrations.nn.QuantLinear`, fuses q / k / v into one GEMM and a SiLU-gated MLP into gate + up (swiglu
epilogue) for Llama / Qwen / Mistral style blocks, and works under `torch.compile` and CUDA graphs.
Layers whose `in_features` is not a multiple of the group size fall back to 64 / 32 / 16 (else stay dense).
`QuantLinear.from_quantized(packed, scale, zero, ...)` wraps GPTQ / AWQ tensors converted with `quantforge.quantize.quant`.

Real AWQ / GPTQ checkpoints go through `load_quantized_checkpoint` (4-bit, group-wise; `desc_act` act-order GPTQ is
handled with a row permutation, `zeros_offset=0` for `gptq_v2`):

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16)   # the architecture
qnn.load_quantized_checkpoint(model, "Qwen2.5-0.5B-Instruct-GPTQ-Int4/model.safetensors", method="gptq")
```

The embeddings and norms are copied from the checkpoint as well (AWQ folds its activation scales into the norms, so
the dense base model's norms are *not* the right ones). Checked against a dense twin (same dequantised weights in
`nn.Linear`) with `benchmarks/hf/hf_load_checkpoint.py`, wikitext-2 16 x 512: Qwen2.5-0.5B GPTQ-Int4 ppl 26.336
vs 26.335, 59/59 greedy tokens identical, 182 tok/s CUDA-graph decode; AWQ ppl 26.689 vs 26.689, 59/59, 184 tok/s;
**TinyLlama-1.1B-Chat GPTQ with `desc_act=True`** (TheBloke; all 154 layers act-ordered) ppl 17.259 vs 17.259, 60/60 greedy tokens;
**a real FP8 checkpoint** (`RedHatAI/Qwen2.5-0.5B-Instruct-FP8-dynamic`, `method="fp8"`, per-channel scales expanded to group 128)
ppl 22.543 vs 22.543 for its twin and 22.441 for the fp16 base model (greedy decoding diverges after 28 of 59 tokens: near-ties
flip under the different fp16 rounding of the twin's matmul; the logits agree to 99.4 % top-1).
Example with perplexity and decode speed: `benchmarks/hf/hf_quantize_model.py` (RTN INT4, group 128, INT8 head). Perplexity on the
**whole** Wikitext-2 test split (the Phi row: first 8 windows only, marked *); decode speed is the mean of 7 interleaved CUDA-graph
runs in one session on the 6 GB RTX 4050 (`benchmarks/hf/decode_repeat.py`, spread in the table below):

| model | fp16 | INT4 + INT8 head |
|---|---|---|
| Qwen2.5-0.5B-Instruct | ppl 18.79, 120 tok/s | 22.91, 197 tok/s |
| Qwen2.5-1.5B-Instruct | 12.66, 48 tok/s (3.1 GB) | 14.30, 91 tok/s (1.5 GB) |
| Qwen2.5-3B-Instruct | does not fit in 6 GB | 13.13, ~61 tok/s (2.5 GB; speed from an earlier session) |
| Llama-3.2-1B-Instruct | 17.91, 63 tok/s (2.5 GB) | 22.28, 132 tok/s (1.3 GB) |
| OLMo-2-0425-1B-Instruct | 17.24, 57 tok/s (3.0 GB) | 19.02, 129 tok/s (1.2 GB) |
| Phi-3.5-mini-instruct (3.8B) | does not fit in 6 GB | 9.62 *, 2.2 GB (gate_up_proj fused into swiglu; CUDA-graph capture fails inside HF's LongRoPE) |

`--compile` (`torch.compile` of the quantised model before the CUDA-graph capture, which fuses HF's norm / rotary /
elementwise kernels) adds ~10 % on the 0.5B model (206 -> 226 tok/s, 86 of 96 greedy tokens identical: fp16 rounding
differs), 4 % on Qwen2.5-1.5B (97 -> 101) and 3 % on Llama-3.2-1B (142 -> 146); the share of those kernels shrinks as
the GEMMs grow.

(RTN INT4 costs 2-4 perplexity points on these models; quantise with GPTQ / AWQ and wrap the result with
`QuantLinear.from_quantized` for a better quality.) Layers are quantised in row chunks, so the 150k-row
`lm_head` of a 3B model needs no fp32 copy of itself on the GPU.

### Better 4-bit quality: GPTQ in the library

```python
import quantforge.quantize.gptq as qgptq
calib = qgptq.calibration_ids(tokenizer, train_text, nsamples=128, seqlen=512)    # [128, 512] token ids
qgptq.quantize_model_gptq(model, calib, group_size=128)                          # INT4, replaces RTN
qnn.quantize_model(model, "int8", only=("lm_head",), fuse=False)                  # lossless INT8 head
```

Sequential GPTQ (Hessian of every Linear input from the already quantised blocks, column-wise error compensation
through the Cholesky factor of H^-1, scales rounded to f16 before the error is propagated, calibration token norms capped at
10x the median, see below). 49 s for Qwen2.5-0.5B, ~150 s for 1.5B, 300 s for 3B on the RTX 4050. Wikitext-2 perplexity on the
**whole test split** (564-584 windows of 512 tokens; calibration: 128 x 512 tokens from the first 20 000 rows of the *train* split;
INT8 head; `benchmarks/hf/hf_gptq.py --nseq 0 --fp16`):

| model | fp16 | RTN INT4 | GPTQ INT4 | share of the RTN loss recovered |
|---|--:|--:|--:|--:|
| Qwen2.5-0.5B-Instruct | 18.79 | 22.91 | **20.45** | 60 % |
| Qwen2.5-1.5B-Instruct | 12.66 | 14.30 | **13.38** | 56 % |
| Llama-3.2-1B-Instruct | 17.91 | 22.28 | **20.21** | 47 % |
| OLMo-2-0425-1B-Instruct | 17.24 | 19.02 | **18.13** | 50 % |
| Qwen2.5-3B-Instruct (no fp16 reference: does not fit) | - | 13.13 | **12.06** | - |

The speed of the kernels does not change (same layout).

**A pitfall that the first version of this table hid.** On 8 test windows GPTQ looked better than RTN everywhere; on the
whole test split it was *worse than RTN on Llama-3.2-1B* (24.08 against 22.28) and recovered only 24 % on Qwen2.5-1.5B.
`benchmarks/hf/ppl_per_window.py` showed GPTQ better than RTN in 83 % of the windows but with a few windows completely broken
(loss 9-10 per token instead of ~3), and a layer-by-layer comparison traced it to `layers.1.mlp.down_proj`: the layer that
creates the "massive activation" of the attention-sink token (its input has a token 675x the median norm in Llama-3.2,
790x in Qwen2.5-1.5B). That token dominates the Hessian and the error compensation then damages other tokens. Capping every
calibration token's norm at a multiple of the median before it enters the Hessian (`token_clip`) fixes it. A cap of 30 fixed the
whole-split perplexity (Llama 20.12) but a slow regression test on the windows that had been broken (`test/E2E/test_gptq_real_model.py`)
showed one still broken (window 70: loss 5.9 against 3.0 for fp16); a per-window analysis of all 564 windows found no window worse than
round-to-nearest at a cap of 10 (30: two windows, one by 2.8 nats; 5: none, but 0.2 ppl worse), so **10 is the default**
(`token_clip=10`; cost: ~0.07 ppl against 30). Quantising just the massive-activation layer with RTN also fixes Llama, but *hurts*
Qwen-0.5B, so a fixed list of layers does not work. Options that did not help consistently, hence off by default: `clip=True`
(per-group range shrinking), `act_order=True` (the layers lose the q/k/v fusion), larger damping, more calibration windows.

**How robust is it?** (`benchmarks/hf/hf_gptq.py --seed/--train`, `benchmarks/hf/arc_eval.py`; whole Wikitext-2 test split, cap 10)

| check | Qwen2.5-0.5B | Llama-3.2-1B | Qwen2.5-1.5B |
|---|--:|--:|--:|
| RTN INT4 | 22.91 | 22.28 | 14.30 |
| GPTQ, Wikitext-2 calibration, 3 seeds | 20.45 / 20.46 / 20.48 (sd 0.01) | 20.21 / 20.22 / 20.25 (sd 0.02) | 13.38 (one seed) |
| GPTQ, calibration on a different corpus (cnn_dailymail articles) | 20.70 | 20.43 | 13.65 |

The spread between calibration seeds is 0.01-0.02 (it was 0.08-0.15 with a cap of 30: the cap also stabilises the result); calibrating on
another domain costs 0.2-0.3 points on Wikitext-2 and still beats RTN by 2 points or more (the numbers in the first row are *in-domain*).
Zero-shot ARC accuracy of the GPTQ models (lm-evaluation-harness scoring, `acc` / `acc_norm`, %; standard error 1.0 pp on ARC-Easy, n = 2376,
1.4 pp on ARC-Challenge, n = 1172):

| model | variant | ARC-Easy | ARC-Challenge |
|---|---|--:|--:|
| Qwen2.5-0.5B | fp16 / RTN / GPTQ | 65.6 / 62.5 / 63.3 · 59.2 / 59.3 / 60.5 | 30.7 / 31.7 / 29.4 · 33.8 / 32.3 / 33.0 |
| Llama-3.2-1B | fp16 / RTN / GPTQ | 69.0 / 64.3 / 66.4 · 63.8 / 60.4 / 62.5 | 34.6 / 33.5 / 33.2 · 37.9 / 35.3 / 36.9 |
| OLMo-2-1B | fp16 / RTN / GPTQ | 71.8 / 71.2 / 70.4 · 71.0 / 68.3 / 69.5 | 41.0 / 39.8 / 39.3 · 42.0 / 40.7 / 42.2 |
| Qwen2.5-1.5B | fp16 / RTN / GPTQ | 76.8 / 65.6 / **73.1** · 76.0 / 62.3 / **72.0** | 43.5 / 37.0 / **40.5** · 46.7 / 39.7 / **44.0** |

(each cell: `acc` triple, then `acc_norm` triple.) Perplexity understated the damage of round-to-nearest on Qwen2.5-1.5B: it loses 11 points on ARC-Easy
(76.8 -> 65.6) and GPTQ gets back 7.5 of them (73.1; 75.0 with a cap of 30, within about 2 standard errors); for the other three models the differences
between the variants are mostly within the standard error, i.e. these small models lose little on ARC at INT4 either way.

**Run-to-run spread** (`benchmarks/hf/decode_repeat.py`, `benchmarks/ops/kernel_repeat.py`). Batch-1 CUDA-graph decode, 7 repetitions with fp16 and INT4
(+ INT8 head) interleaved, mean +- standard deviation, one session:

| model | fp16 (tok/s) | INT4 + INT8 head (tok/s) | speed-up |
|---|--:|--:|--:|
| Qwen2.5-0.5B | 120.2 +- 0.6 | 197.1 +- 1.6 | 1.64x +- 0.02 |
| Qwen2.5-1.5B | 47.9 +- 2.1 | 91.3 +- 5.4 | 1.91x +- 0.07 |
| Llama-3.2-1B | 62.5 +- 3.3 | 132.0 +- 7.3 | 2.11x +- 0.12 |
| OLMo-2-1B | 57.2 +- 2.6 | 128.9 +- 7.7 | 2.26x +- 0.16 |

Absolute speeds drift by 5-10 % within a session and by up to 15 % between sessions (the GPU is shared with a desktop; the single numbers
quoted elsewhere in this README come from the faster sessions), the *speed-up* is stable to about 5 %. Kernel time against Marlin, 5 independent
invocations of `compare_marlin.py --autotune`: 1 x 4096 x 4096 ratio 0.990 +- 0.000 (Marlin 49.7 +- 0.1 us, QuantForge 50.2 +- 0.1), 1 x 4096 x 11008
0.930 +- 0.000, 64 x 4096 x 4096 0.676 +- 0.005, 2048 x 4096 x 4096 0.842 +- 0.011 (the long prefill kernels drift by ~1.5 % with the GPU temperature,
both kernels together).

### As a PyTorch op

```python
import quantforge.ops.torch_ops                       # registers torch.ops.quantforge.w4a16_gemm
y = quantforge.ops.torch_ops.w4a16_linear(x, packed, scale, zero_point, group_size=128, bias=b)
# x: f16 [..., K]  ->  y: f16 [..., N] (f32 accumulation); also works under torch.compile
```

The op is a `torch.library.custom_op` (fake implementation included), is covered by `opcheck`,
`torch.compile(fullgraph=True)` and CUDA-graph capture/replay (`test/E2E/test_torch_op.py`).
The op is registered by a small C++ extension (`runtime/torch_runtime.cpp`, built on first import in
about 10 s and cached by torch; `QUANTFORGE_NO_CPP=1` or a failed build falls back to the Python
implementation) that keeps the whole call in C++ and calls back into Python only to compile a new
shape or for the uncommon cases (K / N padding, per-tensor parameters, unaligned tensors).
Kernels are compiled for a *row bucket* (≤ 16, 64, 128, 256, 384, 512, … 4096, then multiples of 1024; the
activations are zero-padded to the bucket) on first use, so 24 different prompt lengths need 9 kernels, and the
compiled libraries are kept in `~/.cache/quantforge/kernels` (key = IR + options + tool binaries + shim source;
`QUANTFORGE_KERNEL_CACHE` relocates it, `QUANTFORGE_NO_KERNEL_CACHE=1` disables it): a restarted server
compiles nothing (the test suite takes 4 s instead of 46 s on a warm cache). The first start also measures schedules for every
layer shape; the planners compile their candidates in parallel (`QUANTFORGE_COMPILE_JOBS`, default half the CPUs, at most 8; 1 = one after
another). Kernels are compiled per shape and cached; **warm each shape up once before
capturing a graph** (module loading is not allowed during capture). `set_autotune(True)` tunes
the tile options per shape instead of using the default decode schedule.
Measured 4096 × 4096, weights L2-resident (8 MB < 24 MB L2): op ≈ 52–61 µs per call (eager or
graph) against Marlin's 19–25 µs — with the L2 warm the QuantForge kernel (~43 µs) is
latency-bound, Marlin is not. With the weights streamed from DRAM (a real model has far more weight
than L2) the kernel is on par with Marlin at decode ("Performance snapshot"); the extra small kernels around it
(output init, f16 conversion, M < 16 padding) cost a few µs.

The generated kernels issue 16-byte vector loads on the packed weights, scales and zero
points: those tensors must be 16-byte aligned (cudaMalloc / PyTorch allocations are; the
harness raises on interior views).

The whole lowering is described in [`python/quantforge/PIPELINE.md`](python/quantforge/PIPELINE.md)
(stages, every option, measured effect of each optimization).

## Repository layout

| path | content |
|------|---------|
| `include/QuantForge`, `lib/Dialect` | the `qf` dialect (`qf.unpack`, `qf.dequant` with per-tensor / group-wise parameters) |
| `lib/Transforms` | passes + `--quantforge-gpu-pipeline` (`GPUPipeline.cpp`) |
| `tools/quantforge-opt` | `mlir-opt`-style driver (all upstream passes + QuantForge's) |
| `python/quantforge/compiler` | `e2e.py`: compile + run harness (drives `quantforge-opt`, `mlir-translate`, `ptxas`; loads and launches the kernels) |
| `python/quantforge/planners` | `autotune.py` (tune cache, timing), `tile_plan.py`, `atomic_plan.py`, `int8_plan.py`: per-shape kernel choices |
| `python/quantforge/ops` | `torch_ops.py` (`torch.ops.quantforge.*`), `kfold.py`, `bir.py`, `w4a8_op.py`, `moe.py` |
| `python/quantforge/quantize` | `quant.py` (group-wise quantization, AWQ/GPTQ repack), `gptq.py`, checkpoint writers |
| `python/quantforge/integrations` | `nn.py` (Hugging Face modules, `quantize_model`), `vllm_plugin.py` |
| `python/quantforge/tools` | `pack.py` (kernel packs), `doctor.py`, `benchmark.py`, `baseline.py`, `smoke.py` |
| `python/quantforge/runtime` | C / C++ / CUDA: the CUDA driver shim of the harness and the C++ torch runtime |
| `test/Transforms`, `test/Dialect` | lit/FileCheck tests |
| `test/E2E` | GPU tests: compile → run → compare with PyTorch |
| `benchmarks/` | `ops/`, `hf/`, `vllm/`, `checkpoints/`, `baselines/` (recorded JSON), `proto/`, `results/` (raw runs); see `benchmarks/README.md` |
| `scripts/` | `check.sh`, `sanitize.sh`, CI helpers |

The old flat module names (`import quantforge.nn`, `python -m quantforge.pack`) still resolve to these modules.

## End-to-end on a real model

`benchmarks/hf/qwen_end_to_end.py` and `benchmarks/hf/qwen_decode_graph.py` run **Qwen2.5-0.5B-Instruct**
with its official GPTQ-Int4 checkpoint, every decoder Linear replaced by the QuantForge kernel (the
`gate_proj` + `up_proj` fused into one GEMM with the `swiglu` epilogue, `q/k/v_proj` fused into one
GEMM with `quant.concat_columns`), on the RTX 4050 laptop GPU:

| wikitext-2 test, 8 × 512 tokens | perplexity |
|---|--:|
| fp16 original | 19.93 |
| GPTQ weights dequantised to dense fp16 (reference) | 23.195 |
| **QuantForge** | **23.194** |
| QuantForge + `lm_head` RTN 4-bit (`--quant-head`, not in the checkpoint) | 25.36 |

The QuantForge model reproduces the dequantised reference (logit |Δ|max 0.10 on a logit std of 2.9,
top-1 agreement 99.2 %, the fused gate/up keeps `silu * up` in f32 where the reference rounds to f16
in between; 48 of 48 greedy tokens identical). Batch-1 decode, whole step captured in a CUDA graph (static KV cache):

| | tokens/s |
|---|--:|
| fp16 | 129 |
| QuantForge (GPTQ checkpoint) | 196 (176 with q/k/v as three GEMMs) |
| QuantForge + RTN 4-bit `lm_head` | 239 (perplexity +2.2: not recommended) |

GPU time of one decode step before the q/k/v and gate/up fusions: the 168 W4A16 kernels took 2.6 ms
against 4.4 ms for the same layers in cuBLAS fp16 (now 120 kernels); what stays is the fp16 `lm_head` (272 MB, ~1.7 ms), attention / norms (~1.3 ms)
and the small kernels around each call (activation padding, f32 → f16).
Without the graph (HF `generate`, Python launching every kernel) the per-call overhead decides:
the Python op gives 54 tokens/s, the C++ dispatcher hot path (see "As a PyTorch op") ~79 (71 before
the fused gate/up, q/k/v and the overwrite kernel removed launches), fp16 ~100 — the layers
of a 0.5 B model are only 10–15 µs of GPU time each and every call still launches four small
kernels around the GEMM (activation pad, f32 → f16 conversion, plus the GEMM; the accumulator
zero-init is gone since kernels can overwrite their output).

### Inside vLLM (plugin)

```bash
pip install -e ./python --no-deps       # registers the plugin through the `vllm.general_plugins` entry point
export QUANTFORGE_BUILD_DIR=$PWD/build
python -c "from vllm import LLM; LLM('Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4', quantization='quantforge', dtype='float16')"
```

`quantization="quantforge"` loads a 4-bit GPTQ checkpoint exactly as vLLM does (tensor parallelism, fused qkv / gate_up layers, `desc_act`) and converts it once into
the QuantForge layout; every linear layer then runs `torch.ops.quantforge.w4a16_gemm` (works under vLLM's `torch.compile` and CUDA graphs). Same GPTQ checkpoint,
same engine, throughput in tokens/s summed over the concurrent requests (RTX 4050, best of 3, two independent runs agreed to 1-2 %;
`benchmarks/vllm/vllm_batch_sweep.py`):

| model | requests | Marlin (vLLM) | QuantForge | QuantForge / Marlin |
|---|--:|--:|--:|--:|
| Qwen2.5-0.5B GPTQ-Int4 | 1 | 298 | 231 | 0.78 |
| | 4 | 1153 | 893 | 0.77 |
| | 16 | 4188 | 3403 | 0.81 |
| | 64 | 10418 | 7747 | 0.74 |
| Qwen2.5-1.5B GPTQ-Int4 | 1 | 138 | 99 | 0.72 |
| | 16 | 2012 | 1542 | 0.77 |
| | 64 | 4929 | 3528 | 0.72 |

Output agrees with Marlin (`benchmarks/vllm/vllm_compare_outputs.py`: 4 of 5 prompts identical over 64 greedy tokens, the fifth for 34 tokens; mean |log-probability
difference| 0.002, max 0.017). The kernel-level table (M = 1, K x N) showed where the rest went: qkv 1536 x 2048 0.94x, gate/up 1536 x 17920 0.93x, but `o_proj`
1536 x 1536 **0.73x**, `down_proj` 8960 x 1536 **0.62x** and 4864 x 896 **0.55x**: a long K with a narrow N gives only 12-24 blocks for 20 SMs. No tile / prefetch
option fixes it (swept), so the plugin **folds K** (`python/quantforge/ops/kfold.py`, `QUANTFORGE_KFOLD=0` to disable): K is cut into S slices that are laid side by side as
columns of one wider GEMM (and as S rows of the activation). The tensor-core tile already has 16 rows, so while `M * S <= 16` the S-fold redundant arithmetic is free, the weights
are still read once, by S times as many blocks with a K loop S times shorter. No compiler change; costs a second copy of the weights of the folded layers (only layers with
N <= 2048). Kernel level, M = 1 (us, whole op in a CUDA graph): 4864 x 896 37.7 -> 23.3, 8960 x 1536 68.5 -> 43.0, 1536 x 1536 14.4 -> 12.6. Inside vLLM, same checkpoint
(tokens/s summed over the requests, interleaved A/B, two runs each, identical across runs):

| model | requests | Marlin (tok/s) | QuantForge (tok/s) | ratio: first version | + K-fold | + shape-aware schedules | + narrow blocks | + one kernel per call (now) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 1 | 289 | 277 | 0.78 | 0.85 | 0.87 | 0.96 | 0.95 |
|  | 4 | 1112 | 1050 | 0.77 | 0.86 | 0.88 | 0.94 | 0.95 |
|  | 16 | 4066 | 3796 | 0.81 | 0.84 | 0.86 | 0.93 | 0.92 |
|  | 32 | 7289 | 6533 | n/a | n/a | n/a | 0.90 | n/a |
|  | 64 | 11076 | 9590 | 0.74 | 0.70 | 0.80 | 0.87 | 0.87 |
| Qwen2.5-1.5B | 1 | 141 | 122 | 0.72 | 0.85 | 0.84 | 0.87 | 0.91 |
|  | 4 | 546 | 446 | n/a | 0.74 | 0.80 | 0.82 | 0.88 |
|  | 16 | 2095 | 1702 | 0.77 | 0.80 | 0.82 | 0.81 | 0.86 |
|  | 32 | 3681 | 2896 | n/a | n/a | n/a | 0.79 | n/a |
|  | 64 | 5796 | 4300 | 0.72 | 0.68 | 0.73 | 0.74 | 0.81 |

**One-kernel epilogue (last column, a later session: Marlin 303 / 1168 / 4333 / 11665 and 140 / 548 / 2070 / 5814 tokens/s, QuantForge 286 / 1091 / 3974 / 10191 and 128 / 461 / 1771 / 4711).** An `nsys` kernel summary showed 33 000 `float16_copy` kernels in the QuantForge run that Marlin does not have: the plain decode call was memcpy (padding) + GEMM into an f32 buffer + conversion, and with a bias (the q/k/v of Qwen) two more kernels to expand it. `epilogue=f16-store` (`quantforge-fuse-epilogue`, the machinery of `int8-dequant` for an f32 accumulator) makes the GEMM write f16 + bias itself, and `valid-rows=R` (`quantforge-smem-promotion` zero-fills the missing rows of the activation tile with `cp.async` src-size 0, `quantforge-fuse-epilogue` skips their stores) lets the call at M = 1, 2, 4, 8 (vLLM's CUDA-graph sizes) pass `x` itself instead of a padded copy: **one kernel per call** for the unfolded layers (qkv 10.7 -> 5.4 us at M = 1, Marlin 6.4; a test fills the neighbouring rows with NaN to prove nothing is read past the rows); the folded layers keep their reduce kernel. Decode ratios 0.5B 0.95 / 0.95 / 0.92 / 0.88 and 1.5B 0.91 / 0.88 / 0.86 / 0.81 (second measurement: 289 / 1112 / 3964 / 10240 and 127 / 478 / 1772 / 4723 tokens/s against Marlin 305 / 1168 / 4328 / 11605 and 140 / 546 / 2070 / 5806), i.e. the 1.5B went from 0.74-0.87 and the 0.5B stays inside the noise between sessions: at the kernel level, with cold weights, wide layers are 0.87-0.95 of Marlin (the gate / up layer reads 79 % of the DRAM bandwidth against 92 %; `--autotune` finds 84.2 against 90.5 us for 1536 x 17920 but there is no single rule: the best schedule differs for each wide shape) and the K-folded narrow layers about 0.8. Prefill through the plugin 20.6k -> 28.0k tokens/s (no f32 buffer; Marlin 33.7k).

**Split-K with an in-kernel reduction (`epilogue=atomic-add`, a later session).** The narrow, long-K layers (`down_proj`: 8960 x 1536 on the 1.5B, 4864 x 896 on the 0.5B) only had K-folding, which serves `16 // S` rows, so from 4 requests up they ran the plain kernel at 0.6-0.8 of Marlin (8960 x 1536 at 16 rows: 60 us against 41). The K reduction is now cut over S blocks that add their partial results with `red.global.add.f32` to a zeroed f32 buffer (`quantforge-fuse-epilogue`; the partial buffer and the reduce kernel of the old experimental `split-k` are gone, so there is no per-call allocation and the call is CUDA-graph safe), and the op converts it to f16 + bias with one more kernel; no second copy of the weights, any 1..16 rows. A planner (`atomic_plan.py`, measured once per GPU and shape) turns it on only where it is at least 12 % faster: 8960 x 1536 60 -> 46 us, 4864 x 896 26.7 -> 24.3 us; 1536 x 1536 and 896 x 896 keep the plain kernel. vLLM decode, QuantForge / Marlin at 1 / 4 / 16 / 64 requests (two interleaved runs each): **1.5B 0.92 / 0.92 / 0.92 / 0.81** (was 0.91 / 0.88 / 0.86 / 0.81; 129 / 509 / 1924 / 4783 tokens/s against Marlin 142 / 554 / 2091 / 5893), **0.5B 0.96 / 0.96 / 0.93 / 0.88** (was 0.95 / 0.95 / 0.92 / 0.88; 297 / 1133 / 4082 / 10387 against 308 / 1181 / 4368 / 11721). The summation order of the atomic adds varies, so two runs differ by an ulp in the layer outputs; `QUANTFORGE_NO_ATOMIC=1` restores the deterministic path. What is left at the kernel level is the gate / up layer (0.89-0.90, 79 % of the DRAM bandwidth) and the 64-row kernels (0.67 at 4096 x 4096): a hand-written CUDA prototype with Marlin's register-resident B layout (`benchmarks/proto/bir_w4a16.cu`, 16 rows) reached 52.2 us at 4096 x 4096 (compiler 50, Marlin 49.6) and 178 / 155 us at 4096 x 11008 (compiler 135.7, Marlin ~126), so repacking the weights is not what separates them from Marlin.

Fold helps for 1-4 requests (+9 % / +15 % at the time, about +4 % now that the plain schedules are better) and does nothing from 16 requests up (more than `16 // S` rows: the plain kernel runs). The last two columns add, first, the width-aware default schedules (the tile options of the 17 to 64-row kernels and of the narrow-output decode kernels were tuned on 4096 x 4096 and were 1.5 to 3 times too slow for the small shapes of these models; autotune picks 32 / 64-column blocks and a look-ahead there, and I turned its winners into rules, `benchmarks/ops/sweep_skinny.py`), then a second sweep that found 32 and 64-column blocks 11 to 52 % faster than 128-column ones for N <= 2048 at 32 and 64 rows (for wide outputs no candidate of 74 beat the defaults by more than 4 %, `benchmarks/ops/sweep_skinny_blocks.py`) and a fused epilogue kernel for the folded layers (3 kernels per call instead of 5 to 7: 20 to 35 % faster per layer, but invisible in whole-model time, about 1 to 2 %, because the GPU is busy 97 % of the time anyway). Together: the 0.5B model reaches 0.87 to 0.96 of Marlin at 1 to 64 requests, the 1.5B model 0.74 to 0.87; the absolute speed rose by 4 to 7 % over the previous column. Ratios come from one run of Marlin and QuantForge back to back; Marlin itself moves by about 4 % between runs with the laptop's clocks.

**Split-K in the compiler (experimental, off by default).** The `ncu` comparison at 64 rows shows Marlin running 20 persistent blocks (one per SM, tensor pipe 67-75 % busy) where this
compiler launches 32-76 blocks (50 %). `--quantforge-gpu-pipeline='... split-k=S'` cuts the K reduction into S grid chunks (`linalg::tileReductionUsingForall`, merged into one 3-D `scf.forall`, partial
results `[S, M, N]` plus a reduce kernel). It is correct (relative error 2e-4, `test/Transforms/gpu_pipeline_split_k.mlir`, `test/E2E/test_split_k.py`) but not worth enabling: 14-23 % faster on long-K,
narrow-N layers at 32 rows (8960 x 1536: 86.5 -> 66.2 us), slower at 64 rows for most shapes (4096 x 4096: 94 -> 114 us) and behind K-folding at 16 rows, because of the second kernel, the extra
partial-result traffic and a per-call buffer (which would break CUDA graphs). Details and the full table in the blog post.

**Pitfall found on the way:** vLLM caches its compiled graphs (`~/.cache/vllm/torch_compile_cache`) by a hash that does not see the plugin, so a graph compiled before a plugin change is
silently reused (my first A/B measured nothing for that reason). The plugin therefore makes every layer call the same op and derives the fold factor from tensor shapes at run time; after
upgrading the plugin, clear that cache once.

vLLM versions: needs >= 0.24 (the classes it extends do not exist before); the generation tests (GPTQ 4-bit, GPTQ 8-bit, AWQ against the matching Marlin method) pass on **0.24.0, 0.25.1 and 0.34.0**, the releases in between were not run. Two API changes had to be absorbed on the way (0.34 reads `use_batch_invariant` in `create_weights`; `is_layer_skipped` changed its keyword), which shows that a new vLLM release may need a small fix. Formats: GPTQ 4-bit and 8-bit (symmetric or not, act-order included) and AWQ 4-bit with zero points (`quantization="quantforge"` picks the reader from the checkpoint). Limitations: no MoE
layers, no AWQ without zero points. Other checkpoint formats (Qwen2.5-0.5B, the same engine, tokens/s summed over the requests, two runs agreed to 1 %; each against its own Marlin method):

| format | requests | Marlin | QuantForge | QuantForge / Marlin | output vs Marlin |
|---|--:|--:|--:|--:|---|
| AWQ 4-bit (`awq_marlin`) | 1 | 307 | 270 | 0.88 | 287 of 320 greedy tokens identical, mean abs. log-prob diff 0.0020 |
| | 4 | 1168 | 1040 | 0.89 | |
| | 16 | 4357 | 3811 | 0.87 | |
| | 64 | 11715 | 9509 | 0.81 | |
| GPTQ 8-bit (`gptq_marlin`) | 1 | 239 | 222 | 0.93 | 320 of 320 identical, mean diff 0.0018 |
| | 4 | 919 | 856 | 0.93 | |
| | 16 | 3482 | 3235 | 0.93 | |
| | 64 | 10157 | 8600 | 0.85 | |

Other models (same engine, GPTQ 4-bit; tokens/s summed over the requests, two runs agreed to 1 %):

| model | requests | Marlin | QuantForge | QuantForge / Marlin | output vs Marlin |
|---|--:|--:|--:|--:|---|
| TinyLlama-1.1B (Llama architecture, `desc_act=true`: real act-order) | 1 | 232 | 209 | 0.90 | 320 of 320 greedy tokens identical, mean abs. log-prob diff 0.0012 |
| | 4 | 904 | 804 | 0.89 | |
| | 16 | 3288 | 3003 | 0.91 | |
| | 64 | 8604 | 6547 | 0.76 | |
| Qwen2.5-3B | 1 | 81.5 | 71 | 0.87 | 320 of 320 identical, mean diff 0.0019 |
| | 4 | 320 | 280 | 0.88 | |
| | 16 | 1215 | 1073 | 0.88 | |

K-folding changes nothing for the 3B model (71 tokens/s with and without it): its narrow layers (2048 outputs) did not gain enough to be folded. **Memory:** a first run of the 3B model failed to start
on the 6 GB card (vLLM reported -0.32 GiB for the KV cache): the op allocated an f32 accumulator for all the rows of a call, and vLLM's profiling pass sends 8192 tokens, i.e. 720 MB for the
22016-wide gate/up layer. The op now processes long inputs in chunks of 2048 rows written straight into the f16 result (temporary memory bounded, KV cache +0.1 GiB against Marlin's +0.24).

### Register-B decode (INT4, hand-written kernels; since 2026-12-07)

For 4-bit layers with group size 128 the vLLM plugin keeps a second copy of the weights, repacked in the order of the tensor-core fragments, and runs calls of up to 64 rows with the hand-written kernels of `runtime/bir_decode.cu` (they are **not** generated by the MLIR compiler). It is on by default.

| concurrent requests | 1 | 4 | 8 | 16 | 32 | 64 |
|---|--:|--:|--:|--:|--:|--:|
| RTX 3090, Qwen2.5-7B GPTQ: register-B, tokens/s | 155 | 589 | 1131 | 1971 | 2623 | 3049 |
| the same with `QUANTFORGE_BIR=0` | 122 | 472 | 930 | 1760 | 2522 | 3025 |
| Marlin (16-64 requests: an earlier run of the same script) | 153 | 588 | 1146 | 2096 | 2995 | 3478 |
| RTX 4050, Qwen2.5-1.5B GPTQ: register-B | 143 | 551 | 1065 | 2060 | 3592 | 5167 |
| the same with `QUANTFORGE_BIR=0` | 132 | 514 | 1009 | 1962 | 3421 | 4976 |
| Marlin | 142 | 553 | 1082 | 2091 | 3675 | 5841 |

By default only the repacked copy is kept and prefill runs from it, so it costs no memory (7B on the RTX 3090 at `gpu_memory_utilization=0.55`: 125k cached tokens; with `QUANTFORGE_BIR_ONE_COPY=0`, two copies, 64k). The table above was measured with two copies.

### Hadamard rotation of W4A8 (new in 0.5.0)

INT8 per-token activation quantisation is hurt by outlier channels, and 4-bit weights by outlier weights. Both are fixed in the same way as in QuaRot / SpinQuant: multiply the input by an orthonormal matrix
`B` (block diagonal, one 128 x 128 Walsh-Hadamard block per group of 128 inputs) and the weight by the same, `(x B)(W B)^T = x W^T`, so the layer is unchanged in exact arithmetic but both operands are flatter when they are quantised.
Here `W B` is computed once when the weights are quantised (online at load, or in GPTQ with the Hessian rotated to `B^T H B`), and the activation side costs one pass over the activations: inside the INT8
quantisation kernel above 64 rows (`quantize_rows_rot`: the rotated row waits in shared memory for its scale, bit-identical to rotating and then quantising), as a small kernel below. 2-4 % of the decode step at 1-64 requests, 1-2 % above.

Wikitext-2 perplexity (`benchmarks/vllm/vllm_ppl.py`, the kernels vLLM really runs; fake-quantisation of the same experiment: `research/rotation_ppl.py`):

| model | fp16 | W4A8, no rotation | W4A8 rotated |
|---|--:|--:|--:|
| Qwen2.5-1.5B, online round-to-nearest | 11.932 | 13.949 | **13.395** |
| Qwen2.5-0.5B, online round-to-nearest | 18.10 | 23.148 | **21.195** |
| OLMo-2-0425-1B-Instruct (another family), online round-to-nearest | 17.188 | 20.843 | **18.953** |
| Qwen2.5-1.5B, GPTQ checkpoint | 11.932 | 12.864 | **12.331** |

What the simulation says and a rotation of 128 does not: the damage done by the INT8 activations (+0.42 / +0.63 on the two models) all but disappears (+0.01 / +0.04 on top of the rotated W4 weights); the effect on the 4-bit weights themselves
depends on the block size without a clear rule (1.5B, W4 only: no rotation 13.512; blocks of 16 / 32 / 64 / 128 / 256: 13.550 / 13.710 / 13.184 / 13.600 / 13.540), so the block was fixed at 128, the group size of the kernels, rather than tuned on this model.
`quantization="quantforge_w4a8"` rotates by default; `quantforge_w4a8_plain` is the old method (a different name because vLLM's compile cache is keyed by it, a switch that changes the graph must not be an environment variable);
a rotated checkpoint says `"rotated": true` in its `quantization_config`. Not applicable to the GPTQ / AWQ W4A16 checkpoints of other people (their weights are not in the rotated basis).
**Other models, and where the rotation hurts** (vLLM perplexity of the online round-to-nearest W4A8, wikitext-2, window 512; fp16 in the first column where the model fits the 6 GB card):

| model | fp16 | no rotation (`_plain`) | rotated everywhere | rotated, early `down_proj` excluded (the default) |
|---|--:|--:|--:|--:|
| Qwen2.5-1.5B | 11.932 | 13.949 | 13.395 | **13.376** |
| Qwen2.5-0.5B | 18.10 | 23.148 | 21.195 | 21.395 |
| OLMo-2-0425-1B | 17.188 | 20.843 | 18.953 | 18.987 |
| Phi-3.5-mini | - | 9.472 | 9.007 | **8.718** |
| Qwen2.5-3B | - | 12.767 | - | **11.830** |
| Llama-3.2-1B | 18.353 | 22.930 | 22.257 | **21.539** |
| Llama-3.2-3B | - | 16.640 | **17.752** (worse) | 16.658 |

The Llama-3.2-3B failure is one layer: the input of the `down_proj` of layer 1 has a token 530 times the median norm (a massive activation, the attention sink) and the rotation, which spreads that single channel over its block of 128, raises that layer's output error from 0.054 to 0.080 and the model's perplexity by 1.1 (rotating only that `down_proj` gives 17.71, rotating everything else 16.74). Nothing in the weights flags such a layer (column norms are ordinary), so the online method, which has no activations, leaves the `down_proj` of the first four decoder layers unrotated (`vllm_plugin._early_down_proj`): the seven models above are the evidence for that rule, not a proof for other families. Quantising with GPTQ has calibration data, so there the decision is made per layer (`gptq._rotation_helps`: the output error of the rotated and the plain quantisation on a few tokens of every window, including the one of largest norm) and the layers that stay plain are listed in `config.json` (`unrotated_layers`; Llama-3.2-3B: layer 1 `down_proj` and layer 23 `o_proj`): GPTQ W4A8 of Llama-3.2-3B 16.537 plain, 16.377 with the per-layer decision.

**Groups of 64** (`quantization="quantforge_w4a8_g64"` online, or `make_w4a8_checkpoint.py --group 64`, the checkpoint carries `"group_size": 64`): the integer group scale of the format (1..16) is its coarse part, and halving the group helps: Qwen2.5-1.5B online 13.395 -> **13.186**; GPTQ checkpoint 12.331 -> **12.253** (the calibrated weights gain less). The INT8 kernel pays 2-3 % for the doubled scale / zero-point traffic (vLLM, 1.5B GPTQ checkpoint, tokens/s at 1 / 16 / 64 / 128 / 256 requests: 131 / 1958 / 5727 / 7390 / 9114 for group 128 against 128 / 1909 / 5624 / 7270 / 8964 for group 64, Marlin 131-141 / 1933-2090 / 5439-5847 / 7043-7242 / 7796-7875 in the two runs, which are noisy). Group 128 stays the default; groups of 32 compile and are exact but cost 4-10 % (CHANGELOG).

Measured on two Qwen2.5 sizes and OLMo-2 1B only; speed at 128 requests and below is 3-4 % under the unrotated W4A8 (the table above).

### Mixture-of-experts models (`quantization="quantforge"`)

A MoE layer is many small GEMMs with the same shape and different weights. The compiler gets one more feature for it (`ExpertBatchPass.cpp`, pipeline options
`expert-problems` / `expert-roles`): the ordinary dense kernel is launched with `grid.z` = a list of *row-block problems*, takes the expert of each from a device `int32` array
(`meta[z]`; a negative entry is padding and the block returns at once) and advances its weight / scale / zero-point pointers by that expert's slab, its activation / output
pointers by the problem's slab. Rows are sorted by expert and padded to the row tile, so every row block belongs to one expert; everything has static shapes and no host
synchronisation (CUDA graphs capture it). `quantforge.ops.moe` wraps it: three small CUDA kernels (`runtime/moe_kernels.cu`: routing, gather, combine) around two grouped GEMMs (gate/up with the fused
SwiGLU epilogue, then down); `QuantForgeMoEMethod` in the vLLM plugin takes vLLM's own MoE weight loader and router and replaces only the expert computation (vLLM 0.25.1 and 0.34.0, 4-bit GPTQ / AWQ, silu-gated experts, no expert parallelism).

Measured on OLMoE-1B-7B GPTQ (64 experts, top-8, 3.7 GiB; the checkpoint quantises the router too, which vLLM cannot load, so the router was dequantised to fp16 in a local copy used by both sides),
RTX 4050 laptop, vLLM 0.34, CUDA graphs, pure decode step time with the KV cache not limiting:

| concurrent requests | 1 | 8 | 16 | 32 |
|---|--:|--:|--:|--:|
| Marlin MoE (vLLM), tokens/s | 197 | 814 | 1556 | 2536 |
| QuantForge, tokens/s | 189 | 771 | 1475 | 2354 |
| ratio | **0.96** | **0.95** | **0.95** | **0.93** |

(mean of four interleaved rounds for 16 and 32 requests, two for 1 and 8). An earlier version of this section said 0.66x at 32 requests: that run had a smaller KV cache (the f32 gate/up buffer of this op, which no longer exists, took memory from it) and vLLM preempted; with the buffer gone the same measurement gives 0.93x.

Prefill (16 prompts of ~1275 tokens, 1024-token steps; vLLM's Marlin MoE 12117 / 11809 tokens/s): this op ran at 6873 / 6944 (0.58x), now 10616 / 10518 (0.88x). What changed it: the gate/up kernel writes `silu(gate) * up` as f16 itself (`quantforge.swiglu_out`,
`GroupedGemm(kind="swiglu16")`: no f32 buffer, no conversion kernel, so the chunks could grow from 256 to 512 tokens and every expert's weights are read half as often), and the grouped kernels got their own schedules for 32 / 64-row tiles (a sweep over
64-256-column blocks, warp tiles, K tiles, stages: K tile 64, one stage, look-ahead 1, 128-column blocks, 17-27 % faster than the dense schedule of the same row count, which also read the weights twice per 128-row problem); the row tile is 16 / 32 / 64 by rows per expert (128 never won).

The generated text is identical to the one of vLLM's Marlin MoE on four prompts (40 tokens each; first-token log-probabilities within 0.001). Real decode routing is clustered (14.8 distinct experts per layer for 32 requests, 27 row blocks because experts with more than 16 tokens run as several blocks); the 16-row tile stays best there (32- / 64-row tiles measured slower). `QUANTFORGE_MOE_ROWS` forces the row tile for experiments. Only this one model was run end to end;
`pack build` records the grouped kernels of any MoE config (Mixtral, Qwen-MoE, Qwen3-MoE shapes compile, they were not run). Shared experts (Qwen-MoE) go through the dense layers and were not tested.

### Online W4A8 in vLLM (`quantization="quantforge_w4a8"`, experimental)

An ordinary fp16 / bf16 checkpoint (no GPTQ needed) is quantised to W4A8 (round-to-nearest, `quant.w4a8_quantize`, after the Hadamard rotation of ["Hadamard rotation of W4A8"](#hadamard-rotation-of-w4a8-new-in-050); `quantforge_w4a8_plain` skips it, `quantforge_w4a8_g64` uses groups of 64) while vLLM loads it: `LLM("Qwen/Qwen2.5-0.5B-Instruct", quantization="quantforge_w4a8", dtype="float16")`.
Every linear layer whose sizes are multiples of 128 calls `torch.ops.quantforge.w4a8_hybrid` (`w4a8_op.py`): above 16 rows the compiled W4A8 kernel on the INT8 tensor cores (the per-token activation quantisation is the compiled
`_int8_quantize_tokens`; with an eager one the prefill was half as fast), up to 16 rows the W4A16 decode kernels (with K-folding), both from the same weight; the branch is inside the op, so `torch.compile` and CUDA graphs see none.
Measured on vLLM 0.25.1 (RTX 4050; `benchmarks/vllm/vllm_prefill.py`: prefill of 16 prompts of 975 tokens, decode of 1 / 16 requests; tokens/s, best of 3):

| model, method | prefill | decode 1 | decode 16 |
|---|--:|--:|--:|
| Qwen2.5-0.5B fp16 | 31786 | 152 | 2297 |
| 0.5B **quantforge_w4a8** (online, two layouts) | **33320** | 257 | 3583 |
| 0.5B GPTQ-Int4, `gptq_marlin` | 32880 | 297 | 4230 |
| 0.5B GPTQ-Int4, `quantforge` (W4A16) | 20622 | 251 | 3524 |
| Qwen2.5-1.5B **quantforge_w4a8** | **12045** | 114 | 1603 |
| 1.5B GPTQ-Int4, `gptq_marlin` | 11517 | 135 | 1998 |
| 1.5B GPTQ-Int4, `quantforge` (W4A16) | 7034 | 117 | 1638 |

**High concurrency (a 6 GB card, vLLM, Qwen2.5-1.5B, `QF_GPU_UTIL=0.7` of `benchmarks/vllm/vllm_batch_sweep.py`; two interleaved runs):** the INT8 tensor cores pay off where the GEMMs are compute bound. Marlin 5642 / 7074 / 7480 / 7663 tokens/s at 64 / 128 / 192 / 256 requests; QuantForge W4A16 4823 / 5666 / 6470 / 6564 (0.85 / 0.80 / 0.87 / 0.86); **QuantForge W4A8 4890 / 6727 / 7963 / 8175 (0.87 / 0.95 / 1.06 / 1.07)**, i.e. it is faster than Marlin from about 192 concurrent requests on, at the quality of W4A8 (INT8 activations; perplexity 23.7 round-to-nearest, 21.1 with the GPTQ-quantised W4A8 checkpoint, against 20.5 for GPTQ W4A16 on the 0.5B). Mind the KV cache: with the 0.55 memory budget of the sweep script the two-layout weights leave no room for 256 sequences and the run is slower for that reason alone.

**Update: the one-copy layout (`compact`) is now the default** and, with tuned decode and 32 / 64-row INT8 schedules, runs at 0.95 / 0.96 / 0.95 / 0.97 / 0.95 / 0.96 of Marlin at 1 / 16 / 32 / 64 / 96 / 128 requests and 1.06 at 192-256 (Qwen2.5-1.5B, two interleaved runs; weights 1.13 GiB instead of 2.04): the numbers of the table above and of the next paragraph describe the older two-layout default (`QUANTFORGE_W4A8_DECODE=w4a16`).

`QUANTFORGE_W4A8_DECODE=compact` keeps ONE copy of the nibbles: the decode reads the W4A8 layout itself (`e2e.W4A8DecodeGemm`, an f16 `matmul_transpose_b` with the weight tile built by a producer fused into the loads; `benchmarks/ops/w4a8_decode_layout.py`: 1.0-1.75x slower than the dedicated W4A16 decode kernel) and the weights take 1.13 GiB instead of 2.04 GiB on the 1.5B; with the packed dequantisation pass below: prefill 36948 / 13273 / 6678 tokens/s (0.5B / 1.5B / 3B: 1.12x / 1.15x / 1.15x of Marlin), decode 269 / 3928 (0.5B), 115 / 1719 (1.5B), 69 / 1029 (3B) at 1 / 16 requests (after the f16-store epilogue and `valid-rows` also reached this kernel), i.e. 0.82-0.91x of Marlin. The fp16 weight of a layer that will be quantised is held on the CPU while the checkpoint is read (vLLM moves one module at a time to the GPU while it processes it), so the GPU never holds the whole fp16 model: **Qwen2.5-3B (6 GB in fp16) runs on this 5.6 GB card** in compact mode, 2.01 GiB of weights, prefill 6308 / decode 61 and 935 tokens/s at 1 / 16 requests, against 5782 / 81 / 1201 for GPTQ-Int4 with Marlin and 3923 / 71 / 1063 for the W4A16 plugin (`QUANTFORGE_W4A8_LOAD_ON_CPU=0` restores the old behaviour; the two-layout mode needs ~3.9 GiB and does not fit).

So the prefill is at the level of fp16 / Marlin (1.05x on the 1.5B) and 1.6-1.7x the W4A16 plugin, the decode is the W4A16 kernels' (0.80-0.85x of Marlin). It is not a clear win over Marlin: its advantages are that it quantises a plain checkpoint and
that the prefill GEMMs run on the INT8 tensor cores; its costs are that the weights are kept in both layouts (about one byte per weight, the memory of INT8 rather than of INT4), the quantisation is round-to-nearest (no GPTQ; perplexity of the 0.5B
23.7 against 20.5 with GPTQ), and it was tested on vLLM 0.25.1 and 0.34.0 (torch 2.14; same text, the same speed: 0.5B prefill 37370 tokens/s against 33998 for Marlin, decode 252 / 3911 against 300 / 4481; all the W4A8, checkpoint and plugin tests pass, slow ones included). Tests: `test/E2E/test_w4a8_op.py` (both paths against the dequantised reference, `torch.compile(fullgraph=True)`, generation under vLLM with `QUANTFORGE_SLOW_TESTS=1`).

### GPTQ checkpoints made with this repository, served by vLLM

`benchmarks/checkpoints/make_gptq_checkpoint.py <hf model> <out dir> --train <wikitext-2 train parquet>` quantises a Hugging Face model with the GPTQ of this repository (`quantize_model_gptq(..., fuse=False)`) and writes it with `quantforge.quantize.gptq_checkpoint.save_gptq` in the ordinary AutoGPTQ tensor layout (`qweight` / `qzeros` / `scales` / `g_idx` per decoder linear layer, the rest fp16; act-order layers are refused for now): `LLM("out_dir", quantization="quantforge")` loads it. Checked on Llama-3.2-1B-Instruct (GQA with 8 KV heads, tied head, no q/k/v bias; 96 s to quantise on the RTX 4050): `benchmarks/vllm/vllm_check_gptq_checkpoint.py` runs the checkpoint in vLLM and the same dequantised weights in Hugging Face: all 5 prompts give identical greedy text (289 of 289 tokens), mean |log-probability difference| 0.001-0.003. From a kernel pack alone (JIT off) it decodes 151 / 583 / 2119 / 5419 / 6791 / 7375 tokens/s at 1 / 4 / 16 / 64 / 128 / 256 requests, and the online W4A8 path on the fp16 checkpoint 151 / 581 / 2137 / 5427 / 7565 / 8995 (`QF_GPU_UTIL=0.7`). The checkpoint keeps the zero points (asymmetric, `sym=false`), which is better quantisation but vLLM's Marlin loads symmetric GPTQ only: there is no Marlin run to compare with, `quantization="quantforge"` is the way to serve it.

### W4A8 checkpoints for vLLM (GPTQ quality, loads in seconds)

`benchmarks/checkpoints/make_w4a8_checkpoint.py <model> <out_dir> --train <wikitext-2 train parquet>` quantises a Hugging Face model with the GPTQ of this format (`quantize_model_gptq(..., fmt="w4a8")`; `--rtn` for round-to-nearest; `--rotate` for the Hadamard rotation, decided per layer; `--group 64`) and writes it with
`quantforge.quantize.w4a8_checkpoint.save_w4a8`: per decoder linear layer `weight` (int8 `[N, K/2]`, the `pack_k8` layout), `group_scale` / `group_zero` (int8 `[N, K/128]`), `w_scale` (f32 `[N]`), everything else dense fp16, and
`quantization_config = {"quant_method": "quantforge_w4a8"}` in `config.json`. `LLM("out_dir", quantization="quantforge_w4a8")` then loads the quantised tensors as they are (the loader shards them like any other layer): no fp16 copy, no round-to-nearest
step. Qwen2.5-3B (GPTQ, perplexity 12.54 against 13.47 for the online round-to-nearest): 1.99 GiB, **loads in 2 s** (25 s online), prefill 6678 tokens/s, decode 65 / 994 at 1 / 16 requests (compact mode), the same speed as the online path.
The first-token log-probabilities of vLLM and of the Hugging Face model the checkpoint came from agree to 0.001 (`test/E2E/test_w4a8_checkpoint.py`, slow tests with `QUANTFORGE_SLOW_TESTS=1`). Every decoder linear layer must have sizes that are multiples of 128; the layout is `format_version` 1.

### FP8 W8A8 on the Ada FP8 tensor cores (a negative result, for now)

`quantize_model(model, "fp8_w8a8")` replaces the Linears with `FP8W8A8Linear`: FP8 E4M3 weights *and* activations (per-output-channel weight scale, dynamic per-token
activation scale) through `torch._scaled_mm` (cuBLASLt) on the FP8 tensor cores of sm_89, which are 1.9-2.1x faster than the fp16 ones for a bare GEMM on this card
(72-77 against 37-38 TFLOP/s sustained; an earlier version of this document said 1.8-2.6x from an fp16 baseline measured before the GPU reached its sustained clocks). It is **not** generated by the QuantForge compiler (LLVM 18 cannot emit the FP8 `mma`). Quality is good
(Qwen2.5-0.5B wikitext-2 perplexity 19.10 against 18.79 for fp16 and 22.91 for INT4 RTN; Llama-3.2-1B 18.13 against 17.91), but the **speed is not**: whole-model
prefill of Qwen2.5-0.5B takes 117 ms for 1 x 2048 tokens against 108 ms in fp16 (0.92x; per-tensor scales: 103 ms, but 326 against 214 ms for 8 x 512), because the quantise /
rescale passes around the GEMM cost as much as the GEMM saves at these layer sizes (`benchmarks/hf/hf_fp8_w8a8.py`). Per layer the speed ranges from 0.35x to 1.5x of fp16
depending on the shape. A speed-up would need the activation quantisation and the scale epilogue fused into the GEMM (a compiler job). Use it for the 2x smaller weights
and the quality, not for speed.

### Other models (from a Hugging Face cache)

`benchmarks/hf/hf_quantize_and_run.py` takes any fp16 Llama / Qwen2 / OLMo-2 / Phi-3 style model, quantises
every decoder Linear to INT4 (round-to-nearest, asymmetric, group 128 — a plain quantiser: use GPTQ / AWQ
checkpoints for quality), runs it on the kernels (q/k/v and gate/up fused) and compares it with the
original fp16 model and with the same INT4 weights dequantised to dense fp16. wikitext-2 test, 8 × 512
tokens, RTX 4050 laptop (6 GB):

| model | perplexity fp16 | INT4 dense reference | **QuantForge** | greedy tokens = reference | decode tokens/s, CUDA graph, fp16 → QuantForge |
|---|--:|--:|--:|--:|--:|
| Qwen2.5-1.5B-Instruct | 13.48 | 15.296 | **15.297** | 48/48 | 52 → 90 |
| Llama-3.2-1B-Instruct | 20.15 | 24.399 | **24.403** | 48/48 | 67 → 124 |
| OLMo-2-0425-1B-Instruct | 19.32 | 21.294 | **21.294** | 48/48 | 63 → 124 |
| Qwen2.5-3B-Instruct | does not fit | – | 14.284 | – | – → 56 |
| Llama-3.2-3B-Instruct | does not fit | – | 18.544 | – | – → 55 |
| Phi-3.5-mini-instruct (3.8 B) | does not fit | – | 9.618 | – | – (HF generate: 54) |

A 7 B model fits the 6 GB card too, from a bitsandbytes NF4 checkpoint (`benchmarks/hf/hf_bnb_to_quantforge.py`
dequantises each Linear and re-quantises it to uniform INT4, layer by layer in place, since NF4's
non-uniform code cannot be fed to an INT4 GEMM): `Mistral-7B-Instruct-v0.3` has wikitext-2 perplexity
8.366 under bitsandbytes and 8.506 under QuantForge (the extra 0.14 is the second quantisation), 4.2 GB of
GPU memory (4.8 GB peak), coherent generation. Its batch-1 decode matches bitsandbytes' own NF4 kernel:
37 vs 38 tokens/s with HF `generate` (CUDA graph: 36). One decode step is 29 ms of GPU time: the
fused gate/up GEMM (4096 → 28672) 13.8 ms, o_proj + down_proj 7.6 ms, q/k/v 2.7 ms, the fp16 `lm_head` 2.1 ms
and 1400 small non-GEMM kernels 2.9 ms; at 180 GB/s the weights alone would take 22 ms. Profiling that step
found that the K tile of the default decode schedule matters for wide layers (128 beats 64 by 18 % at
N = 14336 and 28 % at N = 28672, loses by 10–15 % at N <= 6144), now chosen by the output width
(32 → 36 tokens/s); an occasional 1.4 ms outlier in a 0.4 ms kernel is another process sharing the GPU.

The kernels reproduce the dense INT4 reference to 0.004 perplexity (logits top-1 agreement 99.6–100 %); the
gap to fp16 is the round-to-nearest quantiser's. The 3 B and 3.8 B models only run quantised on this
card: 3.1 / 3.2 / 2.6 GB of GPU memory at peak (their fp16 weights are 5.6 – 7.3 GB). Phi-3.5's CUDA-graph
capture fails inside Hugging Face's LongRoPE code (a data-dependent `if` on a GPU tensor), not in the
kernels; its numbers above are from `generate`. Models with a fused `qkv_proj` / `gate_up_proj` (Phi-3)
are handled, models whose `in_features` is not a multiple of 128 are rejected.

## Limitations

> **Update (2026-12-07).** The `quantforge` (W4A16) decode figures in this section were measured before register-B decode, which is now on by default: see [Register-B decode](#register-b-decode-int4-hand-written-kernels-since-2026-12-07).

* **Speed:** the W4A16 kernels are on par with Marlin up to 16 rows and 0.90-0.92x of it in vLLM prefill (0.9-1.04x at the GEMM level for 384-2048 rows), 0.8-0.9x at 32-256 concurrent rows of decode (the table
    above was measured at the start of the work; the tile planners, 32-row buckets and split-K added later raised the end-to-end ratios, see "Headline results" and the CHANGELOG): there the GEMM is
    compute bound and the compiler's mma loop reaches ~29 of the 44 TFLOP/s the hardware peaks at (Marlin ~37). The gap is not DRAM, tile choice or dequantisation
    arithmetic (ablated); a hand-written CUDA prototype that keeps B in registers like Marlin reaches 33-36 TFLOP/s when balanced (`PIPELINE.md`), closing it needs
    that layout (a change of the weight format), which is not done. The W4A8 path (INT8 tensor cores, measured schedules) is what beats Marlin as a rule from ~128 rows of GEMM and from 128 concurrent requests end to end (1.04 / 1.13 / 1.18x at 128 / 192 / 256), at W4A8 quality; at 1-96 rows of one GEMM it is mostly 0.8-1.0x of Marlin (the INT8 kernel itself is on par; the activation quantisation and, at 1-16 rows, the decode kernel cost the rest).
* W4A8 rotation: measured on Qwen2.5 (0.5B, 1.5B), OLMo-2 1B, Phi-3.5-mini and Llama-3.2 (1B, 3B) only; it is not a free win (rotated everywhere, Llama-3.2-3B gets 1.1 perplexity worse because of one massive-activation layer) and the online method relies on a rule (the `down_proj` of the first four layers stays unrotated) that seven models support, not prove. Use `quantforge_w4a8_plain` as the reference when trying a new family; the GPTQ path decides per layer from calibration data.
* MoE: 4-bit silu-gated experts only, one model run end to end (see "Mixture-of-experts models"), 0.93-0.96 of Marlin MoE at 1-32 concurrent requests, 0.88 in prefill. Not supported: expert parallelism, AMD / Apple GPUs, GPUs older than sm_80, tensor-parallel
    runs were not tested on more than one GPU, act-order layers cannot be written by `save_gptq`. Two GPU models were measured (an RTX 4050 laptop GPU and, for the two Qwen2.5 sizes above, an RTX 3090); the planners measure per GPU, a pack built on
    one GPU carries its decisions (other GPU models fall back to the rule-based schedules without a compiler).
* Schedules by rows: M ≤ 16 one 16-row decode tile, ≤ 32 / ≤ 64 skinny 32 / 64-row tiles, larger M 64 / 128-row
    tiles (the torch op buckets M and picks them; `autotune` searches them).
* W4A16, W8A16 and FP8 (E4M3) weights with f16 activations (the torch op picks the kernel from the
    weight: packed INT4 `[K, N/2]`, plain int8 `[K, N]`, or a `torch.float8_e4m3fn` `[K, N]` from
    `quant.quantize_fp8`; 8-bit weights are group-wise only and have no fused swiglu, FP8 ignores the zero
    point). No NF4, no activation quantization (FP8 *activations* / FP8 tensor cores are not used). Act-order GPTQ (`desc_act=True`)
    works through `quant.from_gptq_act_order` (rows permuted offline, `perm=` in `w4a16_linear`
    gathers the activations: one extra small kernel per call).
    Zero points are stored unpacked (`int8 [K/G, N]`); AWQ / GPTQ checkpoints are repacked
    offline in Python (`quantforge.quantize.quant`). Besides round-trip tests against independent packers,
    real 4-bit checkpoints (Qwen2.5-0.5B-Instruct AWQ and GPTQ-Int4, group size 128, layers of
    shape 896 → 4864, 4864 → 896, 896 → 128, 896 → 896) are run through the kernels and compared
    with vLLM's AWQ dequantisation and an f32 reference built from the GPTQ file format
    (`test/E2E/test_real_checkpoints.py`: downloads a few MB with HTTP Range requests, skips offline).
    Real checkpoints are covered for `desc_act=False` and `desc_act=True` GPTQ, `zero_point=True` AWQ (GEMM version) and
    FP8-dynamic (weights only: 0.55 % of its bf16 scales are subnormal in f16).
* Epilogue: bias and residual are fused by initializing the accumulator
    (`run(bias=, residual=)`); `relu` / `silu` / `gelu` (tanh form) are applied to the f32
    accumulator before the store (`build(epilogue="silu")`, `activation=` in the torch op), i.e.
    `act(bias + A @ W)`. A gated MLP is one GEMM: `quant.interleave_gate_up` interleaves the gate and
    up weights by column and `epilogue="swiglu"` stores `silu(x @ Wg) * (x @ Wu)` (`activation="swiglu"`
    in the op, output half as wide, no bias). `accumulate=False` makes any kernel write `C = A @ W`
    without reading C. Not fused: gelu-gated variants, residual after the activation, quantised output.
* Tile-aligned static shapes in the compiler; other shapes work through zero-padding
    in the Python harness. The degenerate decode case of a single block (N = 64) is not
    fused into one kernel (correct, but two launches).
* NVIDIA sm_80+ only (PTX is JIT-compiled by the driver); no Hopper `wgmma`/TMA.
* The scalar FMA fallback (`tensor-core=false`) is correct but ~10× slower; LLVM 18's
    NVPTX backend miscompiles one variant of it (documented in `PIPELINE.md`).
* Kernels are PTX loaded through a small CUDA driver shim (`runtime/mgpu_cuda_runtime.c`):
    the JIT-compiled module is cached and launches go on PyTorch's current stream,
    asynchronously like any other op (host cost ~45–50 µs per call from Python for a
    4096 × 4096 decode GEMM, kernel ~50 µs; Marlin's launch is ~20–25 µs wall). The torch op's hot path is C++
    (no interpreter per call); the Python `W4A16Gemm.run` still costs ~45 µs. The benchmark tables report device kernel time.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0 with LLVM Exceptions (the same license as LLVM/MLIR) — see [LICENSE](LICENSE).

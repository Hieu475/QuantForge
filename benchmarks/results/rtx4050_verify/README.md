# Which kernels run in vLLM, and Marlin vs QuantForge in one session (RTX 4050, 2026-12-09)

Model `Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4` (sym, so Marlin can load it), vLLM 0.25.1, `benchmarks/vllm/vllm_batch_sweep.py`
(max_model_len 1024, gpu_memory_utilization 0.55, 128 new tokens, ignore_eos, best of 3), the three backends run one after the other, two rounds.

| requests | Marlin r1 / r2 | QuantForge r1 / r2 | QF / Marlin |
|---|---|---|---|
| 1 | 138 / 140 | 140 / 139 | 1.00 |
| 16 | 2040 / 2047 | 2015 / 2003 | 0.98 |
| 32 | 3582 / 3608 | 3545 / 3510 | 0.98 |
| 64 | 5726 / 5645 | 4980 / 4974 | 0.87 |

Humming could not be run in this environment (engine start fails: the package is not installed here); the committed Humming logs of
`../rtx4050_humming` (64 requests 5610, same script and settings) put it at Marlin's level, so the gap to both is the 64-request row.

## Kernels (nsys, `--trace=cuda --cuda-graph-trace=node`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`)

The log line "Using MarlinLinearKernel for AutoGPTQLinearMethod" appears with `quantization=quantforge` (QuantForgeLinearMethod subclasses
AutoGPTQLinearMethod) but **no Marlin kernel runs**: 0 kernels with "marlin" in the name. At 64 requests the GPU time is
`bir_gemm_mk<4,4,2>` 37.9 %, `bir_gemm_pf<2,2,3>` 18.1 % (prefill), `bir_gemm_pf<4,4,3>` 6.6 %, cuBLAS fp16 (lm_head) 15.2 %, flash-attn 6.4 %,
the fused triton norm/silu kernels (they call the quantforge op) a few %. So the vLLM number at 64 requests is the medium kernel at 49-64 rows
(0.61-0.76x Marlin at op level, see CHANGELOG / phase A notes): the two agree.
With the asymmetric local checkpoint (Marlin cannot load it) the mix is the same (`bir_gemm_mk` 21.5 + 9.9 %, `bir_gemm_sw` 9.5 %, `bir_gemm_pf` 10.7 + 3.7 %).
A run of `FillFunctor<int>` kernels (5730 launches, 130 us each) at the start of the trace belongs to engine start-up (before the first bir kernel), not to decoding.

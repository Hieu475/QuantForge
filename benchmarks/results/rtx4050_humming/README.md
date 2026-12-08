Qwen2.5-1.5B-Instruct-GPTQ-Int4, vLLM 0.25.1, humming-kernels 0.1.10, RTX 4050 Laptop, two runs each, tokens/s at 1/4/8/16/32/64 requests (`sweep_*.txt`).
Humming needs the CUDA headers matching torch here: `CUDA_HOME=/usr/local/cuda-12.8 HUMMING_COMPILER=nvcc QF_BACKEND=humming`.

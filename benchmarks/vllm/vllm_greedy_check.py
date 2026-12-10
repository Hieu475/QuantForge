"""Greedy tokens of a quantized model in vLLM under the current environment, written to a JSON file; with two files, where they part.

    python benchmarks/vllm/vllm_greedy_check.py <model> <quantization> out.json      # generate (18 prompts, 64 tokens, CUDA graphs on)
    python benchmarks/vllm/vllm_greedy_check.py --compare a.json b.json               # first differing token per prompt

Catches kernels that are fast but wrong only inside vLLM (CUDA graphs, buffers shared between captured graphs): unit tests of the op miss
those. Two correct runs usually agree on most prompts and part late elsewhere (near ties); garbage parts at token 1-2 on all of them.
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def compare(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    pairs = list(zip(a["tokens"], b["tokens"]))
    # per prompt: the first differing token (the length if there is none)
    first = [next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))) for x, y in pairs]
    same = sum(x == y for x, y in pairs)
    print(f"GREEDY identical {same}/{len(first)} first-difference {sorted(first)}")
    for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])):
        j = next((j for j, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if j is not None and "margin" in a and "margin" in b:
            typical = sorted(a["margin"][i])[len(a["margin"][i]) // 2]
            print(f"  prompt {i} token {j}: top-2 gap {a['margin'][i][j]:.4f} / {b['margin'][i][j]:.4f} (median of the prompt {typical:.2f})")
    print("A:", a["text"][-1][:80].replace("\n", " "))
    print("B:", b["text"][-1][:80].replace("\n", " "))


def main():
    if sys.argv[1] == "--compare":
        return compare(sys.argv[2], sys.argv[3])
    from vllm import LLM, SamplingParams

    model, quant, out = sys.argv[1:4]
    llm = LLM(model=model, quantization=quant, dtype="float16", gpu_memory_utilization=float(os.environ.get("QF_GPU_UTIL", "0.55")), max_model_len=1024, enable_prefix_caching=False)
    prompts = [f"Write a short story about a robot named Unit {i} who learns to paint." for i in range(16)]
    prompts += ["What is 17 * 23? Answer:", "The capital of France is"]
    res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64, logprobs=2))
    json.dump({"tokens": [list(r.outputs[0].token_ids) for r in res], "text": [r.outputs[0].text for r in res],
               # per token: log-probability gap between the best and the second token (near 0 = a tie that rounding decides)
               "margin": [[(lambda v: v[0] - v[1])(sorted((l.logprob for l in step.values()), reverse=True)) for step in r.outputs[0].logprobs]
                          for r in res]}, open(out, "w"))
    print("TEXT", res[-1].outputs[0].text[:60].replace("\n", " "))


if __name__ == "__main__":
    main()

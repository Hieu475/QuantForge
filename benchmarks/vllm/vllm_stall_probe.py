"""Every repetition of a vLLM decode sweep, with the machine's state next to it, to find what an intermittent slowdown goes with.

    python benchmarks/vllm/vllm_stall_probe.py <model> <quantization> [--batches 16,32] [--reps 12]

The sweep script keeps the best of 3; this one prints each repetition: tokens/s, wall time and the CPU time of the engine processes, then the GPU's SM clock, memory
clock, power and throttle reasons (sampled every 0.2 s while it ran: minimum clock, maximum power) and the host's 1-minute load average.
Read it so: slow repetitions with a low SM clock or a throttle reason = the GPU; with a high load average or engine CPU time far below wall = the
host; with neither = the software path.
"""
import argparse
import os
import subprocess
import threading
import time
import warnings

warnings.filterwarnings("ignore")


def child_cpu_seconds():
    """CPU seconds used so far by every descendant of this process (vLLM runs its engine and the GPU launches in a child)."""
    stats = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
            except OSError:
                continue
            stats[int(d)] = (int(f[1]), int(f[11]) + int(f[12]))      # parent pid, utime + stime
    mine, frontier = 0, {os.getpid()}
    while frontier:
        frontier = {pid for pid, (parent, _) in stats.items() if parent in frontier}
        mine += sum(stats[pid][1] for pid in frontier)
    return mine / os.sysconf("SC_CLK_TCK")


class Sampler(threading.Thread):
    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu, self.rows, self.stop = gpu, [], threading.Event()

    def run(self):
        query = "--query-gpu=clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active"
        while not self.stop.is_set():
            out = subprocess.run(["nvidia-smi", "-i", self.gpu, query, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            parts = [p.strip() for p in out.strip().split(",")]
            if len(parts) == 4:
                self.rows.append(parts)
            self.stop.wait(0.2)

    def summary(self):
        if not self.rows:
            return "gpu=?"
        num = lambda i: [float(r[i]) for r in self.rows if r[i].replace(".", "", 1).isdigit()] or [0.0]    # noqa: E731
        reasons = sorted({r[3] for r in self.rows})
        return f"sm_min={min(num(0)):.0f} mem_min={min(num(1)):.0f} power_max={max(num(2)):.0f} throttle={'|'.join(reasons)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("quant")
    ap.add_argument("--batches", default="16,32")
    ap.add_argument("--reps", type=int, default=12)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, quantization=a.quant, dtype="float16", gpu_memory_utilization=float(os.environ.get("QF_GPU_UTIL", "0.55")),
              max_model_len=1024, enable_prefix_caching=False)
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    batches = [int(v) for v in a.batches.split(",")]
    prompts = [f"Explain topic number {i} of physics in one paragraph." for i in range(max(64, max(batches)))]
    llm.generate(prompts, sp)
    gpu = os.environ.get("QF_PROBE_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for b in batches:
        for rep in range(a.reps):
            s = Sampler(gpu)
            s.start()
            t, c = time.time(), child_cpu_seconds()
            res = llm.generate(prompts[:b], sp, use_tqdm=False)
            wall, cpu = time.time() - t, child_cpu_seconds() - c
            s.stop.set()
            s.join()
            tokens = sum(len(r.outputs[0].token_ids) for r in res)
            print(f"REP {a.quant} batch={b} rep={rep} tok_s={tokens / wall:.0f} wall={wall:.3f} engine_cpu={cpu:.2f} {s.summary()} "
                  f"load1={os.getloadavg()[0]:.1f}", flush=True)
    print("RESULT done")


if __name__ == "__main__":
    main()

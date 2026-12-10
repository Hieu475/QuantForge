"""A one-page HTML view of a QuantForge installation: compiler, planners (optimizer), runtime, benchmarks (profiler) and tests.

    python -m quantforge.tools.dashboard                  # writes quantforge-dashboard.html and prints its path
    python -m quantforge.tools.dashboard -o page.html
    python -m quantforge.tools.dashboard --serve 8765     # http://127.0.0.1:8765, rebuilt on every reload, live GPU charts

Everything is read from this machine when the page is built: the compiler binary and its passes, the plan cache of the planners
(tune.json), the compiled-kernel cache, the kernel packs, the C++ runtime builds, the QUANTFORGE_* environment knobs, the benchmark
baselines and the vLLM RESULT lines under benchmarks/results, and the git state of the checkout. It imports neither torch nor CUDA,
so it works (and is quick) on a machine without a GPU; what it cannot find is shown as missing.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from importlib import metadata
from pathlib import Path
from typing import Any

PKG = Path(__file__).resolve().parents[1]                       # python/quantforge
REPO = PKG.parents[1]                                           # the checkout (if this is one)
CACHE = Path.home() / ".cache" / "quantforge"


# ----------------------------------------------------------------------------------------------------------------- collection


def _run(cmd: list[str], cwd: Path | None = None, timeout: float = 10.0) -> str | None:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


_GPU_FIELDS = ("name", "cc", "mem_total_mib", "mem_used_mib", "driver", "util", "temp", "clock", "clock_max", "power", "power_limit",
               "mem_util")


def gpu_sample() -> list[dict]:
    """One nvidia-smi reading per GPU (numbers as floats where they parse); [] without nvidia-smi."""
    smi = _run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.used,driver_version,utilization.gpu,temperature.gpu,"
                "clocks.sm,clocks.max.sm,power.draw,power.limit,utilization.memory", "--format=csv,noheader,nounits"], timeout=5)
    gpus = []
    for line in (smi or "").strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < len(_GPU_FIELDS):
            continue
        g: dict[str, Any] = {}
        for k, v in zip(_GPU_FIELDS, f):
            try:
                g[k] = v if k in ("name", "cc", "driver") else float(v)
            except ValueError:
                g[k] = None
        g["t"] = time.time()
        gpus.append(g)
    return gpus


def collect_environment() -> dict:
    from .. import __version__

    env: dict[str, Any] = {"quantforge": __version__, "python": sys.version.split()[0], "executable": sys.executable,
           "packages": {d: _version(d) for d in ("torch", "vllm", "transformers", "safetensors", "triton")}}
    gpus = gpu_sample()
    env["gpus"] = gpus
    procs = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    env["gpu_processes"] = [p.split(", ") for p in (procs or "").strip().splitlines() if p.strip()]
    def read(path: str) -> str | None:
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    env["power"] = {"platform_profile": read("/sys/firmware/acpi/platform_profile"),
                    "cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                    "on_ac": next((read(str(p / "online")) == "1" for p in Path("/sys/class/power_supply").glob("*")
                                   if read(str(p / "type")) == "Mains"), None) if Path("/sys/class/power_supply").exists() else None}
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    env["nvcc"] = shutil.which("nvcc") or (str(Path(cuda) / "bin" / "nvcc") if (Path(cuda) / "bin" / "nvcc").exists() else None)
    if env["nvcc"]:
        out = _run([env["nvcc"], "--version"]) or ""
        m = re.search(r"release ([\d.]+)", out)
        env["nvcc_version"] = m.group(1) if m else None
    git: dict[str, Any] = {}
    if (REPO / ".git").exists():
        git["head"] = (_run(["git", "log", "-1", "--format=%h %cs %s"], REPO) or "").strip()
        git["branch"] = (_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], REPO) or "").strip()
        git["dirty"] = [line for line in (_run(["git", "status", "--porcelain"], REPO) or "").splitlines() if line.strip()]
        git["recent"] = [line for line in (_run(["git", "log", "-12", "--format=%h|%cs|%s"], REPO) or "").splitlines() if line]
        ahead = _run(["git", "rev-list", "--count", "@{u}..HEAD"], REPO)
        git["unpushed"] = int(ahead) if ahead and ahead.strip().isdigit() else None
    env["git"] = git
    return env


def collect_compiler() -> dict:
    cands = [Path(os.environ["QUANTFORGE_BUILD_DIR"])] if os.environ.get("QUANTFORGE_BUILD_DIR") else [REPO / "build", CACHE / "build"]
    build = next((b for b in cands if (b / "tools" / "quantforge-opt" / "quantforge-opt").exists()), cands[0])
    opt = build / "tools" / "quantforge-opt" / "quantforge-opt"
    if not opt.exists():
        opt = Path(shutil.which("quantforge-opt") or "")
    c: dict[str, Any] = {"build_dir": str(build), "opt": str(opt) if opt.name else None, "passes": []}
    if c["opt"]:
        st = opt.stat()
        c["opt_built"] = st.st_mtime
        c["opt_size"] = st.st_size
        out = _run([str(opt), "--help"]) or ""
        cur = None
        for line in out.splitlines():
            m = re.match(r"^      --([\w-]+)\s+-\s+(.*)$", line)
            if m:
                cur = {"name": m.group(1), "doc": m.group(2).strip(), "options": []}
                c["passes"].append(cur)
                continue
            m = re.match(r"^        --([\w-]+)=?\S*\s+-\s+(.*)$", line)
            if m and cur is not None:
                cur["options"].append({"name": m.group(1), "doc": m.group(2).strip()})
    # the project's own passes (their getArgument() in lib/); the driver also lists every upstream MLIR pass
    own = set()
    for src in (REPO / "lib").rglob("*.cpp") if (REPO / "lib").exists() else []:
        own.update(re.findall(r'getArgument\(\) const(?: override)? \{\s*return "([\w-]+)"', src.read_text(errors="replace")))
    c["own_passes"] = sorted(own)
    c["passes"] = [p for p in c["passes"] if p["name"] in own or (not own and "quantforge" in p["name"])]
    # the pass order of the default W4A16 pipeline, as the driver expands it
    c["pipeline"] = []
    if c["opt"]:
        try:
            r = subprocess.run([str(opt), "--quantforge-gpu-pipeline", "--dump-pass-pipeline", "-o", os.devnull], input="module {}",
                               capture_output=True, text=True, timeout=20)
            dump = r.stdout + r.stderr
        except (OSError, subprocess.SubprocessError):
            dump = ""
        # the dumped pipeline only: the balanced builtin.module( ... ). MLIR 18 crashes while printing the null `handler` option of
        # gpu-module-to-binary, so the dump may stop there, with the crash message on the same line: then take what was printed.
        body = ""
        i = dump.find("builtin.module(")
        if i >= 0:
            depth = 0
            start = i + len("builtin.module(")
            for j in range(start - 1, len(dump)):
                depth += {"(": 1, ")": -1}.get(dump[j], 0)
                if depth == 0:
                    body = dump[start:j]
                    break
            else:
                body = re.sub(r"\{[^{}]*$", "", re.split(r"PLEASE submit|Stack dump", dump[start:])[0])   # drop the cut option list
        if body:
            for name, opts in re.findall(r"([A-Za-z][\w.-]*)(\{[^{}]*\})?", body):
                if name in ("func.func", "gpu.module", "gpu.func", "canonicalize", "cse"):
                    continue
                c["pipeline"].append({"name": name, "options": opts.strip("{}").strip(), "own": name in own})
    llvm = Path(os.environ.get("QUANTFORGE_LLVM_BIN", "/usr/lib/llvm-18/bin"))
    c["llvm_bin"] = str(llvm) if (llvm / "mlir-translate").exists() else None
    tests = REPO / "test"
    c["lit_tests"] = sorted(str(p.relative_to(tests)) for p in tests.rglob("*.mlir")) if tests.exists() else []
    c["e2e_tests"] = {}
    if (tests / "E2E").exists():
        for p in sorted((tests / "E2E").glob("test_*.py")):
            c["e2e_tests"][p.name] = len(re.findall(r"^def test_", p.read_text(errors="replace"), re.M))
    kdir = Path(os.environ.get("QUANTFORGE_KERNEL_CACHE", CACHE / "kernels"))
    count = size = 0
    newest = 0.0
    per_day: Counter = Counter()
    if kdir.exists():
        with os.scandir(kdir) as it:
            for e in it:
                if not e.is_dir():
                    continue
                count += 1
                made = 0.0
                with os.scandir(e.path) as files:
                    for f in files:
                        st = f.stat()
                        size += st.st_size
                        made = max(made, st.st_mtime)
                newest = max(newest, made)
                if made:
                    per_day[time.strftime("%Y-%m-%d", time.localtime(made))] += 1
    c["kernel_cache"] = {"dir": str(kdir), "kernels": count, "bytes": size, "newest": newest or None,
                         "disabled": bool(os.environ.get("QUANTFORGE_NO_KERNEL_CACHE")),
                         "per_day": dict(sorted(per_day.items()))}
    return c


# what each plan-cache key prefix of tune.json belongs to (planners/*.py)
_PLANNERS = {
    "": ("autotune", "full schedule search of one GEMM (v1 keys)"),
    "v2": ("autotune", "full schedule search, v2 keys"),
    "v3": ("autotune", "full schedule search, v3 keys"),
    "tile1": ("tile_plan", "W4A16 block / warp tile per shape and row bucket"),
    "tile1n": ("tile_plan", "W4A16 tile, narrow-N variant"),
    "tilei8_1": ("int8_plan", "INT8 (W4A8) tile per shape and row bucket"),
    "pipe1": ("tile_plan", "pipeline depth (smem stages / prefetch) per shape"),
    "atomic1": ("atomic_plan", "atomic split-K slices for 17..64 rows (empty = plain kernel wins)"),
    "kfold1": ("kfold", "K-fold factor for decode (copy of the weights)"),
    "kfold2": ("kfold", "K-fold factor, v2"),
    "birgemm3": ("bir_plan", "S + 64 T (K slices, 16-row tiles per block) of the register-B kernel per row bucket (8 .. 512 rows)"),
}


def _parse_key(key: str) -> dict:
    parts = key.split("|")
    if parts[0] in _PLANNERS:
        prefix, rest = parts[0], parts[1:]
    elif parts[0].startswith(("NVIDIA", "Tesla", "Quadro")) or "_" in parts[0] and "GPU" in parts[0]:
        prefix, rest = "", parts
    else:
        prefix, rest = parts[0], parts[1:]
    gpu = rest[0].replace("_", " ") if rest else "?"
    fields: dict[str, Any] = {}
    for p in rest[1:]:
        m = re.match(r"^([A-Za-z]+)(\d+)$", p)
        if m:
            fields[m.group(1)] = int(m.group(2))
        else:
            fields.setdefault("tags", []).append(p)
    return {"prefix": prefix, "gpu": gpu, **fields}


def collect_optimizer() -> dict:
    path = Path(os.environ.get("QUANTFORGE_TUNE_CACHE", CACHE / "tune.json"))
    o: dict[str, Any] = {"path": str(path), "entries": [], "by_planner": {}, "by_gpu": {}}
    if not path.exists():
        return o
    o["mtime"] = path.stat().st_mtime
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        o["error"] = f"{type(e).__name__}: {e}"
        return o
    planners, gpus = Counter(), Counter()
    for key, val in data.items():
        k = _parse_key(key)
        name = _PLANNERS.get(k["prefix"], (k["prefix"] or "?", ""))[0]
        if isinstance(val, dict):
            decision, us, tried = val.get("opts", ""), val.get("us"), val.get("tried")
        else:
            decision, us, tried = val, None, None
        decision = "" if decision is None else str(decision)
        o["entries"].append({"planner": name, "key": k["prefix"] or "v1", "gpu": k["gpu"],
                             "M": k.get("M", k.get("r")), "K": k.get("K"), "N": k.get("N"), "g": k.get("g"),
                             "tags": " ".join(k.get("tags", [])), "decision": decision if decision != "" else "(default)", "us": us,
                             "tried": tried})
        planners[f"{name} / {k['prefix'] or 'v1'}"] += 1
        gpus[k["gpu"]] += 1
    o["by_planner"] = dict(planners.most_common())
    o["by_gpu"] = dict(gpus.most_common())
    o["explain"] = {f"{v[0]} / {k or 'v1'}": v[1] for k, v in _PLANNERS.items()}
    return o


def collect_runtime() -> dict:
    r: dict[str, Any] = {"ops": [], "extensions": [], "packs": [], "knobs": []}
    lit = r'"(?:[^"\\]|\\.)*"'                                         # a C string literal
    for src in sorted((PKG / "runtime").glob("*.c*")):
        for m in re.finditer(rf"m\.def\(((?:\s*{lit}\s*)+)\)", src.read_text(errors="replace")):
            schema = "".join(x[1:-1].replace('\\"', '"') for x in re.findall(lit, m.group(1)))
            if "->" in schema:                                          # torch op schemas, not pybind helpers
                r["ops"].append(schema)
    r["sources"] = [{"name": p.name, "lines": sum(1 for _ in p.open(errors="replace")), "mtime": p.stat().st_mtime}
                    for p in sorted((PKG / "runtime").rglob("*")) if p.suffix in (".cu", ".cpp", ".h", ".cuh")]
    newest_src = max((s["mtime"] for s in r["sources"]), default=0)
    tv = _version("torch") or ""
    cu = re.search(r"\+cu(\d+)", tv)
    r["torch_tag"] = f"py{sys.version_info.major}{sys.version_info.minor}_cu{cu.group(1)}" if cu else None
    ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache" / "torch_extensions"))
    for so in sorted(ext_root.glob("*/quantforge_rt*/quantforge_rt*.so")):
        st = so.stat()
        r["extensions"].append({"path": str(so), "tag": so.parent.parent.name, "name": so.parent.name, "bytes": st.st_size,
                                "built": st.st_mtime, "current": so.parent.parent.name == r["torch_tag"],
                                "stale": so.parent.parent.name == r["torch_tag"] and st.st_mtime < newest_src})
    try:
        from ..compiler.e2e import pack_dirs

        for d in pack_dirs():
            plans = d / "plans.json"
            r["packs"].append({"path": str(d), "kernels": len(list((d / "kernels").glob("*.so"))),
                               "plans": len(json.loads(plans.read_text())) if plans.exists() else 0,
                               "ext": sorted(p.name for p in (d / "ext").glob("*")) if (d / "ext").exists() else []})
    except Exception as e:  # noqa: BLE001
        r["packs_error"] = f"{type(e).__name__}: {e}"
    uses = defaultdict(set)
    for p in list(PKG.rglob("*.py")) + list((PKG / "runtime").glob("*.c*")):
        if "__pycache__" in p.parts or p.name in ("dashboard.py", "dashboard_ui.py"):
            continue
        for name in set(re.findall(r"\b(QUANTFORGE_[A-Z0-9_]+)\b", p.read_text(errors="replace"))):
            uses[name].add(str(p.relative_to(PKG)))
    for name in sorted(uses):
        r["knobs"].append({"name": name, "value": os.environ.get(name), "used_in": sorted(uses[name])})
    return r


def _gpu_of(path: str) -> str:
    m = re.search(r"(rtx|a|h|l)(\d{2,4})", path.lower())
    return f"{m.group(1).upper()} {m.group(2)}" if m else ""


def collect_profiler() -> dict:
    """Op timings per (K, N, rows) with Marlin in them, grouped in data sets (one per results directory or baseline file),
    the vLLM RESULT lines, and the result directories."""
    p: dict[str, Any] = {"ops": {}, "vllm": [], "result_dirs": []}

    def add(ds: str, K, N, M, us: dict, src: str, mtime: float = 0.0):
        if not (K and N and M and isinstance(us, dict) and "Marlin" in us):
            return
        clean = {str(k): float(v) for k, v in us.items() if isinstance(v, (int, float)) and v > 0}
        e = p["ops"].setdefault(ds, {"gpu": _gpu_of(ds), "rows": [], "mtime": 0.0})
        e["rows"].append({"K": int(K), "N": int(N), "M": int(M), "us": clean, "src": src})
        e["mtime"] = max(e["mtime"], mtime)

    base = REPO / "benchmarks" / "baselines"
    for f in sorted(base.glob("*.json")) if base.exists() else []:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        rows = d.get("results", []) if isinstance(d, dict) else []
        for x in rows:
            if "quantforge_vs_marlin" in x:
                add(f"baselines/{f.stem}", x["K"], x["N"], x["M"], {"QuantForge": x["quantforge"]["us"], "Marlin": x["marlin"]["us"],
                                                                    "cuBLAS fp16": x.get("cublas_fp16", {}).get("us")}, f.name, f.stat().st_mtime)
            elif isinstance(x.get("us"), dict):
                add(f"baselines/{f.stem}", x.get("K"), x.get("N"), x.get("M"), x["us"], f.name, f.stat().st_mtime)
    res = REPO / "benchmarks" / "results"
    if res.exists():
        for d in sorted(x for x in res.iterdir() if x.is_dir()):
            files = [q for q in d.rglob("*") if q.is_file()]
            p["result_dirs"].append({"name": d.name, "files": len(files), "bytes": sum(q.stat().st_size for q in files),
                                     "newest": max((q.stat().st_mtime for q in files), default=0), "gpu": _gpu_of(d.name)})
        for f in sorted(res.rglob("*.json")):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(d, list):
                rel = str(f.parent.relative_to(res))
                for x in d:
                    if isinstance(x, dict):
                        add(rel, x.get("K"), x.get("N"), x.get("M") or x.get("rows"), x.get("us"), f.name, f.stat().st_mtime)
        for q in sorted(res.rglob("*.txt")):
            for line in q.read_text(errors="replace").splitlines():
                m = re.match(r"^RESULT (\S+) ((?:\d+:\d+(?:\.\d+)?\s*)+)$", line.strip())
                if m:
                    pts = {int(a): float(b) for a, b in (t.split(":") for t in m.group(2).split())}
                    rel = q.relative_to(res)
                    p["vllm"].append({"file": str(rel), "set": str(rel.parent), "gpu": _gpu_of(str(rel)), "backend": m.group(1),
                                      "points": pts, "tag": re.sub(r"^vllm_|_?\d+$", "", q.stem)})
    # one backend run under several settings in one set (e.g. vllm_on_1 / vllm_off_1, both "quantforge"): tell them apart by file name
    seen: dict[tuple, set] = {}
    for r in p["vllm"]:
        seen.setdefault((r["set"], r["backend"]), set()).add(r["tag"])
    for r in p["vllm"]:
        if len(seen[(r["set"], r["backend"])]) > 1 and r["tag"]:
            r["backend"] = f"{r['backend']} · {r['tag']}"
    return p


def _ratio_gpu(name: str) -> str:
    return _gpu_of(name) or "?"


def recommendations(d: dict) -> list[dict]:
    """Ranked findings from the collected data: severity (high / medium / low / info), what was seen, an estimate, the evidence,
    and the exact change. Only facts that are in the data (plus the measured BIR result of the CHANGELOG) go in."""
    out: list[dict] = []
    env, comp, opt, rt, prof = (d.get(k, {}) for k in ("environment", "compiler", "optimizer", "runtime", "profiler"))

    def add(sev, area, title, why, action, evidence=(), estimate="", page="", rid=None, gpu=""):
        out.append({"id": rid or re.sub(r"\W+", "-", title.lower())[:60], "severity": sev, "area": area, "title": title, "why": why,
                    "estimate": estimate, "evidence": list(evidence), "action": action, "page": page, "gpu": gpu})

    # 1. benchmark conditions
    pw = env.get("power", {}) or {}
    bad = []
    if pw.get("platform_profile") and pw["platform_profile"] != "performance":
        bad.append(f"platform profile {pw['platform_profile']}")
    if pw.get("cpu_governor") and pw["cpu_governor"] != "performance":
        bad.append(f"CPU governor {pw['cpu_governor']}")
    if pw.get("on_ac") is False:
        bad.append("on battery")
    if bad:
        add("medium", "Benchmarks", "Timings taken now may read slow",
            "The machine is not in its performance state (" + ", ".join(bad) + "). On 2026-12-07 the RTX 4050 ran Marlin and the "
            "prototypes 1.5-2x slower than in earlier sessions in such a state; only ratios measured in the same session compare.",
            "powerprofilesctl set performance        # or: echo performance | sudo tee /sys/firmware/acpi/platform_profile",
            evidence=bad, estimate="up to 2x on absolute timings", page="results", rid="power-state")

    # 2. runtime build older than its sources
    stale = [x for x in rt.get("extensions", []) if x.get("stale")]
    if stale:
        add("low", "Runtime", "C++ runtime is older than its sources",
            "The first QuantForge op of the next process recompiles it (about a minute), and a vLLM sweep started now would "
            "rebuild it in every worker.", 'python -c "import quantforge.ops.torch_ops as q; q._load_cpp_runtime()"',
            evidence=[x["path"] for x in stale], estimate="~1 min once", page="runtime", rid="stale-runtime")

    # 3. plans measured on an older code generator
    if opt.get("mtime") and comp.get("opt_built") and comp["opt_built"] > opt["mtime"] and opt.get("entries"):
        days = (comp["opt_built"] - opt["mtime"]) / 86400
        add("medium", "Optimizer", "Planner decisions predate the compiler build",
            f"quantforge-opt was built {days:.1f} days after the plan cache was last written: the {len(opt['entries'])} decisions "
            "were measured on an older code generator and may no longer be the fastest.",
            f"mv {opt['path']} {opt['path']}.old      # the planners measure again on first use",
            evidence=[f"plan cache: {opt['path']}", f"compiler: {comp.get('opt')}"], page="optimizer", rid="plans-stale")

    # 4. kernel gaps against Marlin, per data set and row range
    ranges = ((1, 16, "1-16 rows (decode)"), (17, 64, "17-64 rows"), (65, 256, "65-256 rows"), (257, 1 << 30, "257+ rows (prefill)"))
    hint = {
        "1-16 rows (decode)": "Decode is bound by reading the weights; the register-B kernels (on by default; QUANTFORGE_BIR=0 turns them off) match Marlin at 1-16 rows.",
        "17-64 rows": "With group size 128 the register-B kernel (on by default) takes these rows; check that the layer is not on the compiled "
                      "kernels (QUANTFORGE_BIR=0, another group size).",
        "65-256 rows": "The W4A16 mma loop reaches ~55 % of the fp16 peak against Marlin's ~84 %; the W4A8 path overtakes Marlin "
                       "from ~128 rows (different numerics).",
        "257+ rows (prefill)": "Tensor-core bound; the gap is the mma / dequantisation overlap of the generated loop.",
    }
    chosen: dict[str, tuple[str, dict]] = {}       # per GPU: a baseline file first, else the newest results directory
    for name, ds in (prof.get("ops") or {}).items():
        g = ds.get("gpu") or "?"
        key = (name.startswith("baselines/"), ds.get("mtime", 0))
        if g not in chosen or key > (chosen[g][0].startswith("baselines/"), chosen[g][1].get("mtime", 0)):
            chosen[g] = (name, ds)
    for name, ds in sorted(chosen.values(), key=lambda t: t[0]):
        for lo, hi, label in ranges:
            rows = []
            for r in ds["rows"]:
                if not lo <= r["M"] <= hi:
                    continue
                ours = {k: v for k, v in r["us"].items() if k != "Marlin" and "cublas" not in k.lower() and "gemlite" not in k.lower()
                        and "bitsandbytes" not in k.lower()}
                if not ours:
                    continue
                k, us = min(ours.items(), key=lambda kv: kv[1])
                rows.append((r, k, us, r["us"]["Marlin"]))
            slow = [(r, k, us, m) for r, k, us, m in rows if m / us < 0.9]
            if not slow or len(slow) * 2 < len(rows):
                continue
            lost = sum(us - m for _, _, us, m in slow)
            worst = min(slow, key=lambda t: t[3] / t[2])
            ratio = worst[3] / worst[2]
            add("high" if ratio < 0.75 else "medium", "Kernels", f"{ds.get('gpu') or '?'} · {label}: {len(slow)} of {len(rows)} problems below 0.9x Marlin",
                hint[label] + f" Data: {name}.", f"python benchmarks/ops/compare_marlin.py --shape {worst[0]['M']}x{worst[0]['K']}x{worst[0]['N']}",
                evidence=[f"{r['M']} rows {r['K']}x{r['N']}: {m / us:.2f}x ({k} {us:.1f} us, Marlin {m:.1f} us)"
                          for r, k, us, m in sorted(slow, key=lambda t: t[3] / t[2])[:5]],
                estimate=f"{lost:.0f} us per pass over these {len(slow)} problems", page="kernels",
                rid=f"gap-{name}-{lo}", gpu=ds.get("gpu", ""))

    # 5. serving: per GPU, the run set with the most concurrency points that has Marlin, W4A16 and W4A8 runs
    sets: dict[str, dict[str, dict[int, list[float]]]] = {}
    for r in prof.get("vllm", []):
        b = sets.setdefault(r["set"], {}).setdefault(r["backend"], {})
        for k, v in r["points"].items():
            b.setdefault(int(k), []).append(v)
    med = lambda a: sorted(a)[len(a) // 2]
    best_set: dict[str, str] = {}
    for name, bk in sets.items():
        if not any("marlin" in b for b in bk):
            continue
        g = _ratio_gpu(name)
        score = lambda nm: (2 if "final" in nm else 1 if "clean" in nm else 0, sum(len(v) for v in sets[nm].values()))
        if g not in best_set or score(name) > score(best_set[g]):
            best_set[g] = name
    for g, name in sorted(best_set.items()):
        bk = sets[name]
        mk = next(b for b in bk if "marlin" in b)
        def best_of(names):
            return max(names, key=lambda b: sum(med(v) / med(bk[mk][c]) for c, v in bk[b].items() if c in bk[mk])) if names else None

        keep = {best_of([b for b in bk if "w4a8" in b]), best_of([b for b in bk if b != mk and "w4a8" not in b])}
        for b in bk:
            if b not in keep:
                continue
            common = sorted(set(bk[b]) & set(bk[mk]))
            rat = {c: med(bk[b][c]) / med(bk[mk][c]) for c in common}
            win = [c for c in common if rat[c] >= 1.05]
            lose = [c for c in common if rat[c] < 0.9]
            if "w4a8" in b and win:
                add("info", "Serving", f"{g}: W4A8 beats Marlin from {win[0]} concurrent requests",
                    f"In {name}, {b} reaches {max(rat[c] for c in win):.2f}x Marlin's tokens/s at {len(win)} of {len(common)} "
                    "concurrency levels. Not the same numerics: INT8 activations (check perplexity for your model).",
                    'LLM(model, quantization="quantforge_w4a8", dtype="float16")',
                    evidence=[f"{c} requests: {rat[c]:.2f}x" for c in win], page="vllm", rid=f"w4a8-{g}", gpu=g)
            elif "w4a8" not in b and lose:
                add("medium", "Serving", f"{g}: W4A16 below 0.9x Marlin at {len(lose)} of {len(common)} concurrency levels",
                    f"In {name}, {b} (its best W4A16 setting) reaches {min(rat[c] for c in lose):.2f}-{max(rat[c] for c in lose):.2f}x Marlin there; the "
                    "kernel gaps above are where the time goes.",
                    f"python benchmarks/vllm/vllm_batch_sweep.py <model> quantforge {','.join(map(str, lose))}",
                    evidence=[f"{c} requests: {rat[c]:.2f}x" for c in lose], page="vllm", rid=f"w4a16-{g}", gpu=g)

    # 6. register-B decode off
    knobs = {k["name"]: k["value"] for k in rt.get("knobs", [])}
    if knobs.get("QUANTFORGE_BIR") == "0":
        add("info", "Runtime", "Register-B decode is turned off (QUANTFORGE_BIR=0)",
            "Measured with vLLM at 1 / 4 / 8 requests (CHANGELOG): RTX 3090, Qwen2.5-7B GPTQ: 156 / 593 / 1121 tokens/s with it, "
            "121 / 467 / 920 without, Marlin 153 / 588 / 1146; RTX 4050, Qwen2.5-1.5B: 138 / 531 / 1031, 127 / 498 / 979 without, Marlin "
            "137 / 537 / 1052. It keeps a second copy of the weights (cap: QUANTFORGE_BIR_BUDGET_MB), which vLLM takes from the KV cache.",
            "unset QUANTFORGE_BIR", estimate="+22-29 % tokens/s at 1-8 requests (RTX 3090)", page="runtime", rid="bir-off")

    # 7. kernel cache size
    kc = comp.get("kernel_cache", {})
    if kc.get("bytes", 0) > 2 << 30:
        add("low", "Compiler", f"Compiled-kernel cache holds {kc['kernels']:,} kernels",
            f"{kc['bytes'] / 2**30:.1f} GiB in {kc['dir']}; kernels are compiled again on demand (and a kernel pack needs none).",
            f"rm -rf {kc['dir']}", estimate=f"{kc['bytes'] / 2**30:.1f} GiB of disk", page="compiler", rid="kernel-cache")

    # 8. no kernel pack
    if not rt.get("packs"):
        add("info", "Runtime", "No kernel pack installed",
            "A serving machine without LLVM / nvcc needs a pack (ready-made kernels, plans and the C++ runtime); this one compiles "
            "on demand.", "quantforge-pack build --help", page="runtime", rid="no-pack")

    rank = {"high": 0, "medium": 1, "low": 2, "info": 3}
    out.sort(key=lambda x: rank[x["severity"]])
    return out


def collect() -> dict:
    out: dict[str, Any] = {"built": time.time()}
    for name, fn in (("environment", collect_environment), ("compiler", collect_compiler), ("optimizer", collect_optimizer),
                     ("runtime", collect_runtime), ("profiler", collect_profiler)):
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001  (one broken source must not take the page down)
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    try:
        out["recommendations"] = recommendations(out)
    except Exception as e:  # noqa: BLE001
        out["recommendations"] = [{"id": "error", "severity": "low", "area": "dashboard", "title": "Could not build recommendations",
                                   "why": f"{type(e).__name__}: {e}", "action": "", "evidence": [], "estimate": "", "page": "", "gpu": ""}]
    return out


# ----------------------------------------------------------------------------------------------------------------- rendering


def render(d: dict, live: bool = False) -> str:
    """The page: the collected data as JSON plus the client-side UI (dashboard_ui.py: no external scripts, works offline).
    `live`: served by --serve, so the page can poll /api/gpu and reload /api/data."""
    from .dashboard_ui import CSS, JS

    data = json.dumps(d, default=str, separators=(",", ":")).replace("</", "<\\/")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d.get("built", time.time())))
    return (f'<!DOCTYPE html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>QuantForge</title><style>{CSS}</style></head>'
            f'<body><div id="app" data-built="{html.escape(stamp)}" data-live="{int(live)}"></div>'
            f'<script>window.QF={data};</script><script>{JS}</script></body></html>')


# ----------------------------------------------------------------------------------------------------------------- CLI


def make_server(host: str, port: int):
    """The HTTP server of --serve (port 0 picks a free one): the page, /api/data, /api/gpu (latest sample) and /api/gpu/history
    (the samples of the last 30 minutes, taken every 2 s by a background thread)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import collections
    import threading

    # GPU history kept by the server (30 min at one sample per 2 s), so a page opened late still shows the last minutes
    history: collections.deque = collections.deque(maxlen=900)
    lock = threading.Lock()
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            g = gpu_sample()
            if g:
                with lock:
                    history.append(g)
            stop.wait(2.0)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body, ctype = render(collect(), live=True).encode(), "text/html; charset=utf-8"
            elif path == "/api/data":
                body, ctype = json.dumps(collect(), default=str).encode(), "application/json"
            elif path == "/api/gpu":
                with lock:
                    last = history[-1] if history else None
                body, ctype = json.dumps(last if last is not None else gpu_sample()).encode(), "application/json"
            elif path == "/api/gpu/history":
                with lock:
                    body = json.dumps(list(history)).encode()
                ctype = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002  (quiet)
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def shutdown(self):
            stop.set()
            super().shutdown()

    try:
        srv = Server((host, port), Handler)
    except OSError as e:
        raise SystemExit(f"cannot listen on {host}:{port}: {e.strerror} (another dashboard already running there? try --serve {port + 1})")
    threading.Thread(target=sampler, name="gpu-sampler", daemon=True).start()
    return srv


def _serve(port: int, host: str) -> None:
    srv = make_server(host, port)
    print(f"QuantForge dashboard on http://{host}:{srv.server_address[1]} (data rebuilt on every reload, GPU charts live; Ctrl-C stops)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quantforge-dashboard", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("-o", "--output", default="quantforge-dashboard.html", help="where to write the page (default: %(default)s)")
    ap.add_argument("--serve", type=int, metavar="PORT", help="serve the page instead, rebuilt on every reload")
    ap.add_argument("--host", default="127.0.0.1", help="address for --serve (default: %(default)s, this machine only)")
    ap.add_argument("--json", action="store_true", help="print the collected data as JSON instead")
    a = ap.parse_args(argv)
    if a.serve:
        _serve(a.serve, a.host)
        return 0
    data = collect()
    if a.json:
        print(json.dumps(data, indent=1, default=str))
        return 0
    out = Path(a.output).resolve()
    out.write_text(render(data), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

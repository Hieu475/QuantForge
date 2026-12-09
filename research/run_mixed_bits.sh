#!/usr/bin/env bash
# Mixed 3/4-bit GPTQ perplexity study, one model, six configurations in sequence (resumable: finished ones are skipped).
#   MODEL=Qwen/Qwen2.5-7B-Instruct CUDA_VISIBLE_DEVICES=0 bash research/run_mixed_bits.sh [extra gptq_bits.py args]
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
PY=${PY:-python}
tag=$(echo "$MODEL" | tr '/' '_')
out=$here/research/results_mixed_bits_$tag.txt
export PYTHONPATH=$here/python${PYTHONPATH:+:$PYTHONPATH}
run() {
    key="$*"
    if grep -qF "== $key" "$out" 2>/dev/null && grep -A1 -F "== $key" "$out" | grep -q "^PPL"; then
        echo "skip: $key"
        return
    fi
    echo "== $key" >> "$out"
    start=$(date +%s)
    "$PY" "$here/research/gptq_bits.py" "$MODEL" --clip "$@" $EXTRA 2>&1 | grep -E "^PPL|Error:|Traceback|out of memory" >> "$out"
    echo "   $(( $(date +%s) - start )) s" >> "$out"
}
EXTRA="${*:-}"
run --bits 4
run --bits 3
run --bits 4 --lo-bits 3 --lo-names down_proj
run --bits 4 --lo-bits 3 --lo-names gate_proj,up_proj
run --bits 4 --lo-bits 3 --lo-names gate_proj,up_proj,down_proj
run --bits 4 --lo-bits 3 --lo-names q_proj,k_proj,v_proj,o_proj
echo "DONE" >> "$out"

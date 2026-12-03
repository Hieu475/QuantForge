# usage: bash vllm.sh <model> <tag> <requests> <side_round>...
. ../env.sh
export QF_GPU_UTIL=0.75
MODEL=$1; TAG=$2; REQ=$3; shift 3
for spec in "$@"; do
  side=${spec%_*}; B=$HOME/.cache/quantforge/build; [ $side = old ] && B=$HOME/.cache/quantforge/build_old
  QUANTFORGE_BUILD_DIR=$B QUANTFORGE_TUNE_CACHE=$PWD/vllm05_$side.json timeout 500 $PY /home/nguyen_quoc_hieu/QuantForge/benchmarks/vllm_batch_sweep.py $MODEL quantforge $REQ > vllm_${TAG}_$spec.log 2>&1
  echo "$spec: $(grep ^RESULT vllm_${TAG}_$spec.log || echo "LOI, xem vllm_${TAG}_$spec.log")"
done

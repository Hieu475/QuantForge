. ../env.sh
KN="--kn 8960x1536 --kn 8192x2048 --kn 4864x896 --kn 1536x1536 --kn 2048x2048 --kn 896x896"
for spec in "$@"; do
  side=${spec%_*}; B=$HOME/.cache/quantforge/build; [ $side = old ] && B=$HOME/.cache/quantforge/build_old
  QUANTFORGE_BUILD_DIR=$B QUANTFORGE_TUNE_CACHE=$PWD/cmp_$side.json $PY /home/nguyen_quoc_hieu/QuantForge/benchmarks/compare_marlin_ops.py $KN --rows 1 16 32 64 2>&1 | grep -E '^ *[0-9]+x|Error' > cmp_$spec.txt
  echo "$spec: $(grep -c x cmp_$spec.txt) dong"
done

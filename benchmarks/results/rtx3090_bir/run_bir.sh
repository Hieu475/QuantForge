(
cd ~/QuantForge || exit 1
if [ -z "$QF_DRY" ]; then
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate qf || { echo "DUNG: khong kich hoat duoc env qf"; exit 1; }
  export CUDA_HOME=/usr/local/cuda
  export PATH=$CONDA_PREFIX/bin:$CUDA_HOME/bin:$PATH
  export QUANTFORGE_LLVM_BIN=$CONDA_PREFIX/bin
  export QUANTFORGE_BUILD_DIR=$HOME/.cache/quantforge/build
  export PYTHONPATH=$PWD/python CUDA_DEVICE_ORDER=PCI_BUS_ID
  PY=python
else
  export PYTHONPATH=$PWD/python
  PY=/home/nguyen_quoc_hieu/miniconda3/envs/ai/bin/python
fi
[ -x $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt ] || { echo "DUNG: khong thay quantforge-opt"; exit 1; }
[ -f python/quantforge/ops/bir.py ] && [ -f benchmarks/ops/bir_ab.py ] || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
$PY -c 'import torch, quantforge.ops.torch_ops as q; assert q.CPP_RUNTIME' || { echo "DUNG: loi moi truong"; exit 1; }
while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
O=results/bir2; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
{ date; uptime; nvidia-smi -i $GPU --query-gpu=index,name,utilization.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader
  md5sum python/quantforge/*/*.py benchmarks/*/*.py; } >> $O/env.txt
busy() { nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | grep -q . ; }
run() {   # run <file> <regex that ends a good run> cmd...
  f=$1; ok=$2; shift 2
  [ -f $f ] && grep -q "$ok" $f && { echo "co san: $f"; return 0; }
  for t in 1 2 3; do
    while busy; do echo "$(date +%T) GPU $GPU dang bi dung, doi..."; sleep 30; done
    : > $f.mon
    "$@" > $f 2>&1 &
    p=$!
    while kill -0 $p 2>/dev/null; do
      nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | tr -d ' ' >> $f.mon; sleep 3
    done
    wait $p; rc=$?
    foreign=$(grep -v -x -e "$p" -e '' $f.mon | sort -u | tr '\n' ' ')
    if grep -q "$ok" $f && [ -z "$foreign" ]; then echo "xong: $f"; return 0; fi
    mv $f $f.bad$t; echo "$(date +%T) lan $t: rc=$rc, tien trinh la tren GPU: ${foreign:-khong}, thu lai sau 60 giay"; sleep 60
  done
  echo "DUNG: $f that bai 3 lan"; return 1
}
MODEL=Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4
run $O/test.txt ' passed' $PY -m pytest test/E2E/test_bir_decode.py -q || exit 1
echo "== 2/3 op: kernel B-trong-thanh-ghi so voi Marlin va W4A16 ($(date +%T))"
for kn in 3584x3584 3584x4608 18944x3584 3584x37888 1536x2048 8960x1536; do
  run $O/ab_$kn.txt '^ *[0-9]*x *[0-9]* rows= *16: cold' $PY benchmarks/ops/bir_ab.py --kn $kn --rows 1 8 16 --variants 0 1 2 --splits 1 2 4 5 7 10 14 28 37 74 || exit 1
done
echo "== 3/3 vLLM $MODEL, 1/4/8/16 yeu cau, 3 vong xen ke ($(date +%T))"
for i in 1 2 3; do
  run $O/vllm_off_$i.txt '^RESULT' env QUANTFORGE_BIR=0 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16 || exit 1
  run $O/vllm_on_$i.txt '^RESULT' env QUANTFORGE_BIR=1 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16 || exit 1
  run $O/vllm_marlin_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq_marlin 1,4,8,16 || exit 1
done
echo XONG
)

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
[ -f benchmarks/proto/bir_warm.cu ] || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
command -v nvcc >/dev/null || { echo "DUNG: khong thay nvcc"; exit 1; }
while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
O=results/proto3090; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
{ date; uptime; nvidia-smi -i $GPU --query-gpu=index,name,utilization.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader
  md5sum python/quantforge/*.py benchmarks/*.py; } >> $O/env.txt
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
O=results/proto3090; mkdir -p $O
for w in 1 2; do
  [ -x $O/bir$w ] || nvcc -arch=sm_86 -O3 -std=c++17 -DWARPS_=$w benchmarks/proto/bir_warm.cu -o $O/bir$w || { echo "DUNG: nvcc loi"; exit 1; }
done
echo "== kernel B-trong-thanh-ghi (prototype CUDA), 3090 ($(date +%T))"
for kn in "3584 3584" "3584 4608" "18944 3584" "3584 18944"; do
  for r in 16 32 64; do
    for w in 1 2; do
      f=$O/bir_${kn// /x}_r${r}_w$w.txt
      run $f '^  KS=[0-9 ]*warm:' $O/bir$w $kn $r || exit 1
    done
  done
done
echo XONG
)

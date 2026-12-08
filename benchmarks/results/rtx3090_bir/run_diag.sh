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
  PY=/home/user/miniconda3/envs/ai/bin/python
fi
[ -x $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt ] || { echo "DUNG: khong thay quantforge-opt"; exit 1; }
[ -f python/quantforge/ops/bir.py ] && [ -f benchmarks/ops/bir_ab.py ] && grep -q bir_gemm_pf python/quantforge/runtime/bir/prefill.cuh && [ -f python/quantforge/planners/bir_plan.py ] || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
$PY -c 'import torch, quantforge.ops.torch_ops as q; assert q.CPP_RUNTIME' || { echo "DUNG: loi moi truong"; exit 1; }
while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
O=${QF_OUT:-results/diag}; mkdir -p $O          # chay lai se bo qua cac lan da xong
{ date; uptime; nvidia-smi -i $GPU --query-gpu=index,name,utilization.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader
  md5sum python/quantforge/*/*.py benchmarks/*/*.py; } >> $O/env.txt
busy() { nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | grep -q . ; }
mine() {  # mine <pid> <root>: true if pid is root or one of its descendants (or has already exited)
  local a=$1
  kill -0 $a 2>/dev/null || ps -p $a >/dev/null || return 0   # already gone (a child that just exited): cannot tell, not counted
  while [ -n "$a" ] && [ "$a" -gt 1 ]; do
    [ "$a" = "$2" ] && return 0
    a=$(ps -o ppid= -p $a 2>/dev/null | tr -d ' ')
  done
  return 1
}
run() {   # run <file> <regex that ends a good run> cmd...
  local f=$1 ok=$2 t p rc foreign; shift 2
  [ -f $f ] && grep -q "$ok" $f && { echo "co san: $f"; return 0; }
  for t in 1 2 3; do
    while busy; do echo "$(date +%T) GPU $GPU dang bi dung, doi..."; sleep 30; done
    : > $f.mon
    "$@" > $f 2>&1 &
    p=$!
    while kill -0 $p 2>/dev/null; do
      for q in $(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
        mine $q $p || echo $q >> $f.mon    # vLLM runs its engine in a child process: descendants of $p are ours
      done; sleep 3
    done
    wait $p; rc=$?
    foreign=$(grep -v -x -e '' $f.mon | sort -u | tr '\n' ' ')
    if grep -q "$ok" $f && [ -z "$foreign" ]; then echo "xong: $f"; return 0; fi
    mv $f $f.bad$t; echo "$(date +%T) lan $t: rc=$rc, tien trinh la tren GPU: ${foreign:-khong}, thu lai sau 60 giay"; sleep 60
  done
  echo "DUNG: $f that bai 3 lan"; return 1
}
MODEL=${QF_MODEL:-Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4}
B=1,4,8,16,32,64          # dung day da gap loi (phan 8 va 10); chi 16,32 thi khong tai hien duoc
{ nproc; uptime; free -g; nvidia-smi --query-gpu=index,name,pstate,clocks.max.sm,power.limit,temperature.gpu --format=csv; ps -eo user,pcpu,pmem,comm --sort=-pcpu | head -12; } > $O/host.txt
snap() { { date +%T; uptime; ps -eo user,pcpu,comm --sort=-pcpu | head -6; nvidia-smi --query-gpu=index,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader; } > $1; }
echo "== A. tung lan lap: mac dinh / BIR=0 / Marlin, 4 vong xen ke ($(date +%T))"
for i in $(seq 1 ${QF_ROUNDS:-4}); do
  for c in default bir0 marlin; do
    q=quantforge; e=QUANTFORGE_BIR=1
    [ $c = bir0 ] && e=QUANTFORGE_BIR=0
    [ $c = marlin ] && q=gptq_marlin
    [ -f $O/probe_${c}_$i.txt ] || snap $O/snap_${c}_$i.txt
    run $O/probe_${c}_$i.txt '^RESULT' env $e QF_PROBE_GPU=$GPU $PY benchmarks/vllm/vllm_stall_probe.py $MODEL $q --batches $B --reps 8 || exit 1
  done
done
awk '/^REP/ {c=FILENAME; sub(/.*probe_/,"",c); sub(/_[0-9]+.txt$/,"",c); split($3,b,"="); split($5,t,"="); v=t[2]+0; k=sprintf("%-8s batch=%02d",c,b[2]); n[k]++; s[k]+=v; if (!(k in lo)||v<lo[k]) lo[k]=v; if (v>hi[k]) hi[k]=v} END {for (k in n) printf "%s n=%d min=%d mean=%d max=%d\n", k, n[k], lo[k], s[k]/n[k], hi[k]}' $O/probe_*.txt | sort | tee $O/probe_summary.txt
echo "== lan cham (< 80% muc cao nhat cung cau hinh, cung batch):"
awk 'FNR==NR {split($2,b,"="); split($6,h,"="); max[$1" "b[2]+0]=h[2]; next} /^REP/ {c=FILENAME; sub(/.*probe_/,"",c); sub(/_[0-9]+.txt$/,"",c); split($3,b,"="); split($5,t,"="); if (t[2] < 0.8*max[c" "b[2]+0]) print FILENAME": "$0}' $O/probe_summary.txt $O/probe_*.txt | tee $O/slow_reps.txt
echo "== B. Humming so voi Marlin va mac dinh ($(date +%T))"
HC=${HUMMING_CUDA_HOME:-/usr/local/cuda}
for i in 1 2; do
  run $O/h_marlin_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq_marlin $B || break
  run $O/h_default_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge $B || break
done
# Humming chay sau cung va chi thu mot lan moi vong: neu khong bien dich duoc thi khong lam mat cac so tren
for i in 1 2; do
  f=$O/h_humming_$i.txt
  grep -q ^RESULT $f 2>/dev/null || env QF_BACKEND=humming HUMMING_COMPILER=nvcc CUDA_HOME=$HC PATH=$HC/bin:$PATH $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq $B > $f 2>&1
  grep -q ^RESULT $f || { echo "Humming khong chay duoc:"; grep -hE "catastrophic|rror:" $f | head -5; break; }
done
for f in $O/h_*.txt; do echo "$(basename $f) $(grep -h ^RESULT $f)"; done
echo XONG
)

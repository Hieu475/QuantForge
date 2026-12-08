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
O=results/bir2; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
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
echo "== 4/4 nguyen mau 32/64 hang: chia K giua cac warp trong block (benchmarks/proto/bir_m64.cu) so voi Marlin ($(date +%T))"
nvcc -arch=sm_86 -O3 -std=c++17 benchmarks/proto/bir_m64.cu -o $O/bir_m64 || { echo "DUNG: nvcc bir_m64"; exit 1; }
for i in 1 2 3; do
  for kn in "4096 4096" "18944 3584" "3584 18944"; do
    t=${kn// /x}
    for m in 64 32; do
      run $O/m64_${t}_${m}_$i.txt 'WN=4 WK=2 stages=3 PF=4 KS=1' $O/bir_m64 $kn $m || exit 1
    done
    run $O/marlin_${t}_$i.txt "M=32 K=" $PY benchmarks/proto/marlin_time.py $kn 64 32 || exit 1
  done
done
echo "== 5/5 kernel medium-batch (bir_gemm_mk, 17..64 hang) so voi Marlin va W4A16; vLLM 16/32/64 yeu cau voi QUANTFORGE_BIR_MAX_ROWS 8 / 64 ($(date +%T))"
for kn in 3584x3584 3584x4608 18944x3584 3584x37888; do
  run $O/mk_$kn.txt '^ *[0-9]*x *[0-9]* rows= *64: cold' $PY benchmarks/ops/bir_ab.py --kn $kn --rows 16 24 32 48 64 --variants 2 3 --splits 1 2 4 8 16 || exit 1
done
for i in 1 2 3; do
  run $O/vllm_mk8_$i.txt '^RESULT' env QUANTFORGE_BIR=1 QUANTFORGE_BIR_MAX_ROWS=8 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32,64 || exit 1
  run $O/vllm_mk64_$i.txt '^RESULT' env QUANTFORGE_BIR=1 QUANTFORGE_BIR_MAX_ROWS=64 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32,64 || exit 1
  run $O/vllm_mkmarlin_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq_marlin 16,32,64 || exit 1
done
echo "== 6/6 vLLM 16/32/64 yeu cau, so lat K cua kernel 9..64 hang do planner do (planners/bir_plan.py), MAX_ROWS 64 / 32 / 8 ($(date +%T))"
for i in 1 2 3; do
  run $O/vllm_plan64_$i.txt '^RESULT' env QUANTFORGE_BIR=1 QUANTFORGE_BIR_MAX_ROWS=64 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32,64 || exit 1
  run $O/vllm_plan32_$i.txt '^RESULT' env QUANTFORGE_BIR=1 QUANTFORGE_BIR_MAX_ROWS=32 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32,64 || exit 1
  run $O/vllm_plan8_$i.txt '^RESULT' env QUANTFORGE_BIR=1 QUANTFORGE_BIR_MAX_ROWS=8 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32,64 || exit 1
done
$PY -c "import json,os;d=json.load(open(os.path.expanduser('~/.cache/quantforge/tune.json')));print('\n'.join(k+' '+str(v) for k,v in d.items() if k.startswith('birmk')))" > $O/birmk_plans.txt
echo "== 7/7 BIR bat mac dinh (sau ban sua bo dem split-K khi capture CUDA graph): token greedy dung chua, roi vLLM 1..64 yeu cau mac dinh / QUANTFORGE_BIR=0 / Marlin ($(date +%T))"
run $O/greedy_default.txt '^TEXT' $PY benchmarks/vllm/vllm_greedy_check.py $MODEL quantforge $O/greedy_default.json || exit 1
run $O/greedy_bir0.txt '^TEXT' env QUANTFORGE_BIR=0 $PY benchmarks/vllm/vllm_greedy_check.py $MODEL quantforge $O/greedy_bir0.json || exit 1
run $O/greedy_marlin.txt '^TEXT' $PY benchmarks/vllm/vllm_greedy_check.py $MODEL gptq_marlin $O/greedy_marlin.json || exit 1
{ $PY benchmarks/vllm/vllm_greedy_check.py --compare $O/greedy_default.json $O/greedy_bir0.json; $PY benchmarks/vllm/vllm_greedy_check.py --compare $O/greedy_bir0.json $O/greedy_marlin.json; } > $O/greedy_compare.txt
cat $O/greedy_compare.txt
for i in 1 2 3; do
  run $O/vllm_default_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || exit 1
  run $O/vllm_bir0_$i.txt '^RESULT' env QUANTFORGE_BIR=0 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || exit 1
  run $O/vllm_marlin64_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq_marlin 1,4,8,16,32,64 || exit 1
done
grep -h "KV cache size" $O/vllm_default_1.txt $O/vllm_bir0_1.txt > $O/kv_cache.txt
echo "== 8/8 mot ban trong so (QUANTFORGE_BIR_ONE_COPY=1): token greedy, prefill, decode, KV cache ($(date +%T))"
run $O/greedy_onecopy.txt '^TEXT' env QUANTFORGE_BIR_ONE_COPY=1 $PY benchmarks/vllm/vllm_greedy_check.py $MODEL quantforge $O/greedy_onecopy.json || exit 1
$PY benchmarks/vllm/vllm_greedy_check.py --compare $O/greedy_onecopy.json $O/greedy_bir0.json > $O/greedy_onecopy_compare.txt; cat $O/greedy_onecopy_compare.txt
for i in 1 2 3; do
  run $O/prefill_onecopy_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 $PY benchmarks/vllm/vllm_prefill.py $MODEL quantforge || exit 1
  run $O/prefill_twocopy_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_prefill.py $MODEL quantforge || exit 1
  run $O/prefill_marlin_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_prefill.py $MODEL gptq_marlin || exit 1
  run $O/vllm_onecopy_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || exit 1
done
grep -h "KV cache size" $O/vllm_onecopy_1.txt > $O/kv_cache_onecopy.txt
echo "== 9/9 vi sao mot ban cham o 16/32 yeu cau: lap lai xen ke, doi QF_GPU_UTIL (KV cache), bo planner chia K ($(date +%T))"
for i in 1 2; do
  run $O/d9_one_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32 || exit 1
  run $O/d9_two_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32 || exit 1
  run $O/d9_one_smallkv_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 QF_GPU_UTIL=0.4 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32 || exit 1
  run $O/d9_one_noplan_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 QUANTFORGE_NO_BIR_PLAN=1 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 16,32 || exit 1
done
for f in $O/d9_*.txt; do echo "$(basename $f) $(grep -h ^RESULT $f)"; done
echo "== 10/10 lap lai dung day 1..64 cua phan 8, xen ke mot ban / hai ban ($(date +%T))"
for i in 1 2 3; do
  run $O/d10_one_$i.txt '^RESULT' env QUANTFORGE_BIR_ONE_COPY=1 $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || exit 1
  run $O/d10_two_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || exit 1
done
for f in $O/d10_*.txt; do echo "$(basename $f) $(grep -h ^RESULT $f)"; done
echo "== 11/11 soi cho cham chap chon o 16/32 yeu cau: tung lan lap, xung/cong suat GPU, tai CPU; mac dinh / BIR=0 / Marlin ($(date +%T))"
{ nproc; uptime; ps -eo user,pcpu,comm --sort=-pcpu | head -8; } > $O/host.txt
for i in 1 2 3; do
  run $O/probe_default_$i.txt '^RESULT' env QF_PROBE_GPU=$GPU $PY benchmarks/vllm/vllm_stall_probe.py $MODEL quantforge || exit 1
  run $O/probe_bir0_$i.txt '^RESULT' env QF_PROBE_GPU=$GPU QUANTFORGE_BIR=0 $PY benchmarks/vllm/vllm_stall_probe.py $MODEL quantforge || exit 1
  run $O/probe_marlin_$i.txt '^RESULT' env QF_PROBE_GPU=$GPU $PY benchmarks/vllm/vllm_stall_probe.py $MODEL gptq_marlin || exit 1
done
awk '/^REP/ {c=FILENAME; sub(/.*probe_/,"",c); sub(/_[0-9]+.txt$/,"",c); split($5,t,"="); v=t[2]+0; k=c" "$3; n[k]++; if (!(k in lo)||v<lo[k]) lo[k]=v; if (v>hi[k]) hi[k]=v} END {for (k in n) print k, "n="n[k], "min="lo[k], "max="hi[k]}' $O/probe_*.txt | sort | tee $O/probe_summary.txt
echo "== 12/12 Humming (kernel moi cua vLLM) so voi Marlin va mac dinh ($(date +%T))"
HC=${HUMMING_CUDA_HOME:-/usr/local/cuda}      # neu loi header cuda/std: dat HUMMING_CUDA_HOME toi ban CUDA cung so chinh voi torch
for i in 1 2; do
  run $O/h12_humming_$i.txt '^RESULT' env QF_BACKEND=humming HUMMING_COMPILER=nvcc CUDA_HOME=$HC PATH=$HC/bin:$PATH $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq 1,4,8,16,32,64 || { echo "Humming khong chay duoc, xem $O/h12_humming_$i.txt"; break; }
  run $O/h12_marlin_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL gptq_marlin 1,4,8,16,32,64 || break
  run $O/h12_default_$i.txt '^RESULT' $PY benchmarks/vllm/vllm_batch_sweep.py $MODEL quantforge 1,4,8,16,32,64 || break
done
for f in $O/h12_*.txt; do echo "$(basename $f) $(grep -h ^RESULT $f)"; done
echo XONG
)

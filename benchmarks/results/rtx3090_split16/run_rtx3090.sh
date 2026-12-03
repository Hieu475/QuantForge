(
cd ~/QuantForge || exit 1
source ~/miniforge3/etc/profile.d/conda.sh && conda activate qf || { echo "DUNG: khong kich hoat duoc env qf"; exit 1; }
export CUDA_HOME=/usr/local/cuda
export PATH=$CONDA_PREFIX/bin:$CUDA_HOME/bin:$PATH
export QUANTFORGE_LLVM_BIN=$CONDA_PREFIX/bin
export QUANTFORGE_BUILD_DIR=$HOME/.cache/quantforge/build
export PYTHONPATH=$PWD/python CUDA_DEVICE_ORDER=PCI_BUS_ID
export QF_GPU_UTIL=0.8
MODEL=Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4
REQ=1,8,16,32,64
#--- kiem tra
command -v nvcc >/dev/null || { echo "DUNG: khong thay nvcc"; exit 1; }
[ -x $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt ] || { echo "DUNG: khong thay quantforge-opt"; exit 1; }
grep -q 'def narrow_decode' python/quantforge/atomic_plan.py && [ -f benchmarks/split16_ab.py ] && grep -q needs_idle_sms test/E2E/test_tile_plan_narrow.py || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
python -c 'import torch, vllm, quantforge.torch_ops as q; assert q.CPP_RUNTIME, "C++ runtime khong nap duoc"' || { echo "DUNG: loi moi truong (xem loi phia tren)"; exit 1; }

while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU

O=results/split16; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
{ date; nvidia-smi -i $GPU --query-gpu=index,name,driver_version --format=csv,noheader
  md5sum python/quantforge/*.py python/quantforge/runtime/*.c* benchmarks/*.py; } >> $O/env.txt

wait_gpu() {
  while true; do
    used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt 1000 ] && break
    echo "$(date +%T) GPU $GPU dang bi dung ${used} MiB, doi..."; sleep 30
  done
  # tien trinh co san phai dang nam yen thi moi bat dau do
  while true; do
    busy=$(nvidia-smi pmon -i $GPU -c 1 -s u | awk '$3 ~ /C/ && $4+0 > 0 {print $2}')
    [ -z "$busy" ] && break
    echo "$(date +%T) GPU $GPU: tien trinh $(echo $busy) dang chay, doi..."; sleep 30
  done
  nvidia-smi -i $GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits > $O/mon.base
}

# theo doi GPU, tien trinh khong thuoc cay tien trinh cua khoi lenh (goc $1):
#   NEN  = co san tu truoc luc do, khong chay gi (sm "-" hoac 0) va khong chiem them bo nho -> khong anh huong so do
#   KHAC = moi xuat hien, hoac dang chay, hoac chiem them hon 64 MiB -> bo so va do lai
monitor() {
  seen=" "
  while true; do
    apps=$(nvidia-smi -i $GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    util=$(nvidia-smi pmon -i $GPU -c 1 -s u)
    tree=$(ps -e -o pid=,ppid= | awk -v root=$1 '{p[$1]=$2} END{for(i in p){j=i; for(n=0; n<100 && (j in p); n++){if(j==root){print i; break} j=p[j]}}}')
    seen="$seen$(echo $tree) "
    echo "== $(date +%T)"
    while IFS=', ' read -r pid mem; do
      [ -z "$pid" ] && continue
      case "$seen" in *" $pid "*) echo "$pid, $mem MiB"; continue ;; esac
      base=$(awk -F', *' -v p=$pid '$1==p{print $2}' $O/mon.base)
      sm=$(awk -v p=$pid '$2==p{print $4}' <<< "$util")
      if [ -n "$base" ] && [ "$mem" -le $((base+64)) ] && { [ "$sm" = - ] || [ "$sm" = 0 ]; }; then tag=NEN; else tag=KHAC; fi
      echo "$pid, $mem MiB sm=$sm $tag"
    done <<< "$apps"
    sleep ${MON_EVERY:-2}
  done
}

ROOT=$BASHPID            # goc cua cay tien trinh cua khoi lenh nay
MON=
trap '[ -n "$MON" ] && kill $MON 2>/dev/null' EXIT

# run_clean <file ket qua> <chuoi bat buoc co> <lenh...>: chi giu ket qua khi khong co tien trinh khac chen vao GPU
run_clean() {
  out=$1; need=$2; shift 2
  [ -f "$out" ] && return 0
  for try in 1 2 3; do
    wait_gpu
    : > $O/mon.tmp
    monitor $ROOT > $O/mon.tmp &
    MON=$!
    "$@" > "$out.tmp" 2>&1; rc=$?
    kill $MON 2>/dev/null; wait $MON 2>/dev/null; MON=
    { echo "### $out lan $try rc=$rc"; cat $O/mon.tmp; } >> $O/gpu_procs.txt
    chen=$(grep -c ' KHAC$' $O/mon.tmp)
    if [ "$chen" -gt 0 ]; then
      echo "   $out: GPU bi tien trinh khac chen vao, bo so va do lai (lan $try)"; grep ' KHAC$' $O/mon.tmp | head -3 | sed 's/^/      /'; mv "$out.tmp" "$out.chen$try"; sleep 60; continue
    fi
    if [ $rc -eq 0 ] && grep -qE "$need" "$out.tmp"; then mv "$out.tmp" "$out"; return 0; fi
    grep -E 'Error|out of memory' "$out.tmp" | cut -c1-300 | sort | uniq -c | tail
    echo "DUNG: lenh loi, gui minh $out.tmp"; exit 1
  done
  echo "DUNG: GPU bi chen ca 3 lan. Doi GPU ranh roi dan lai khoi lenh (phan da xong duoc giu)"; exit 1
}

# A/B tren CUNG mot cache ke hoach: ben off an cac plan split-K 16 hang moi bang bien moi truong
side_env() { if [ $1 = off ]; then echo "QUANTFORGE_NO_NARROW_SPLIT=1"; else echo ""; fi; }

echo "== 1/4 test ($(date +%T))"
if [ ! -f $O/test.txt ]; then
  python -m pytest test/E2E/test_tile_plan_narrow.py test/E2E/test_torch_op.py -q -p no:warnings 2>&1 | tee $O/test.tmp | tail -8
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "DUNG: test loi, gui minh $O/test.tmp"; exit 1; }
  if grep -qE 'quantforge-opt not found|[0-9]{2,} skipped' $O/test.tmp; then echo "DUNG: test bi bo qua hang loat, gui minh $O/test.tmp"; exit 1; fi
  mv $O/test.tmp $O/test.txt
fi
tail -1 $O/test.txt

echo "== 2/4 lap lich bang vLLM roi A/B qua op ($(date +%T))"
run_clean $O/prime.txt '^RESULT' bash -c "rm -f $O/tune.json && exec env QUANTFORGE_TUNE_CACHE=$PWD/$O/tune.json QUANTFORGE_PLAN_VERBOSE=1 python benchmarks/vllm_batch_sweep.py $MODEL quantforge 1"
grep -E 'atomic plan rows=16 ' $O/prime.txt | sed -E 's/^.*(atomic plan)/\1/' | sort -u
run_clean $O/ops.txt '^DONE ' env QUANTFORGE_TUNE_CACHE=$PWD/$O/tune.json python benchmarks/split16_ab.py --kn 3584x3584 --kn 3584x4608 --kn 18944x3584 --kn 3584x37888
sed -n '/SMs; us per call/,/^DONE /p' $O/ops.txt | grep -E '^K=|cells|^DONE'

echo "== 3/4 vLLM 7B A/B ($(date +%T))"
for i in 1 2 3; do
  if [ $i -eq 2 ]; then order="on off"; else order="off on"; fi
  for s in $order; do
    run_clean $O/sweep_${s}_$i.txt '^RESULT' env $(side_env $s) QUANTFORGE_TUNE_CACHE=$PWD/$O/tune.json python benchmarks/vllm_batch_sweep.py $MODEL quantforge $REQ
    echo "$(date +%T) $s vong $i: $(grep ^RESULT $O/sweep_${s}_$i.txt)"
  done
done
echo "== 4/4 tung phep nhan so voi Marlin, cong cu da sua ($(date +%T))"
run_clean $O/marlin_ops.txt '^ *256x *3584x *37888' env QUANTFORGE_TUNE_CACHE=$PWD/$O/tune.json python benchmarks/compare_marlin_ops.py --kn 3584x3584 --kn 3584x4608 --kn 18944x3584 --kn 3584x37888 --rows 1 16 32 64 128 256
grep -E 'Marlin|^ *[0-9]+x' $O/marlin_ops.txt
rm -f $O/mon.tmp $O/mon.base
echo XONG
)

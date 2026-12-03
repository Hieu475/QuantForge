(
cd ~/QuantForge || exit 1
export CUDA_HOME=/usr/local/cuda
export PATH=/home/nguyen_quoc_hieu/miniconda3/envs/ai/bin:$CUDA_HOME/bin:$PATH
export QUANTFORGE_BUILD_DIR=$HOME/.cache/quantforge/build
export PYTHONPATH=$PWD/python CUDA_DEVICE_ORDER=PCI_BUS_ID
export QF_GPU_UTIL=0.75
MODEL=Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4
REQ=1,16
OLDB=/tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/build_old
LT=test/Transforms/simplify_index_math_split_offset.mlir
#--- kiem tra
command -v nvcc >/dev/null || { echo "DUNG: khong thay nvcc"; exit 1; }
[ -x $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt ] || { echo "DUNG: khong thay quantforge-opt"; exit 1; }
grep -q 'knownDivisor(AffineExpr' lib/Transforms/VectorizeGlobalLoadsPass.cpp && [ -f benchmarks/compiler_ab.py ] && [ -f $LT ] || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
[ -f /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/base.json ] || { echo "DUNG: khong thay /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/base.json (cache cua luot do split16)"; exit 1; }
python -c 'import torch, vllm, quantforge.torch_ops as q; assert q.CPP_RUNTIME, "C++ runtime khong nap duoc"' || { echo "DUNG: loi moi truong (xem loi phia tren)"; exit 1; }
# so lenh nap scale cua test split-K: ban cu = 2 (moi hang nap lai), ban da sua = 1
loads() { $1/tools/quantforge-opt/quantforge-opt --quantforge-simplify-index-math=tile-k=128 --quantforge-vectorize-global-loads --canonicalize --cse $LT | grep -c 'vector.load.*28x3584xf16'; }

echo "== 0/4 build lai trinh bien dich, giu ban cu ($(date +%T))"
if [ ! -x $OLDB/tools/quantforge-opt/quantforge-opt ]; then
  mkdir -p $OLDB/tools/quantforge-opt && cp $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt $OLDB/tools/quantforge-opt/ || { echo "DUNG: khong chep duoc ban cu"; exit 1; }
fi
[ "$(loads $OLDB)" = 2 ] || { echo "DUNG: ban 'cu' trong $OLDB khong co hanh vi cu (so lenh nap: $(loads $OLDB))"; exit 1; }
if [ "$(loads $QUANTFORGE_BUILD_DIR)" != 1 ]; then
  find lib include tools -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.td' \) -exec touch {} +
  cmake --build $QUANTFORGE_BUILD_DIR --target quantforge-opt -j 8 > /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/build.log 2>&1 || { tail -30 /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/build.log; echo "DUNG: build loi, gui minh /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/build.log"; exit 1; }
fi
[ "$(loads $QUANTFORGE_BUILD_DIR)" = 1 ] || { echo "DUNG: build xong nhung ban moi van chua co ban sua"; exit 1; }
echo "ban cu: 2 lenh nap, ban moi: 1 lenh nap (dung)"

while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU

O=/tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/out; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
{ date; nvidia-smi -i $GPU --query-gpu=index,name,driver_version --format=csv,noheader
  md5sum lib/Transforms/VectorizeGlobalLoadsPass.cpp python/quantforge/*.py python/quantforge/runtime/*.c* benchmarks/*.py; } >> $O/env.txt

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

echo "== 1/4 toan bo test voi ban moi, 10-20 phut ($(date +%T))"
if [ ! -f $O/test.txt ]; then
  python -m pytest test/E2E -q -p no:warnings -p no:cacheprovider 2>&1 | tee $O/test.tmp | tail -8
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "DUNG: test loi, gui minh $O/test.tmp"; exit 1; }
  grep -q 'quantforge-opt not found' $O/test.tmp && { echo "DUNG: test khong thay quantforge-opt"; exit 1; }
  tail -1 $O/test.tmp | grep -qE '[0-9]{3} passed' || { echo "DUNG: qua it test chay, gui minh $O/test.tmp"; exit 1; }
  mv $O/test.tmp $O/test.txt
fi
tail -1 $O/test.txt

echo "== 2/4 trinh bien dich cu va moi, qua op, cung ke hoach ($(date +%T))"
run_clean $O/ab.txt '^DONE ' env QUANTFORGE_TUNE_CACHE=$PWD//tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/base.json python benchmarks/compiler_ab.py --old $OLDB --new $QUANTFORGE_BUILD_DIR --kn 18944x3584 --kn 3584x3584 --kn 3584x4608 --kn 8960x1536 --rows 1 16 32 64 128
grep -E '^ *[0-9]+x|^DONE' $O/ab.txt

echo "== 3/4 vLLM 7B: cu / moi cung ke hoach / moi lap lich lai ($(date +%T))"
[ -f $O/tune_old.json ] || cp /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/base.json $O/tune_old.json
[ -f $O/tune_same.json ] || cp /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/loadfix_dry/base.json $O/tune_same.json
run_clean $O/prime_new.txt '^RESULT' bash -c "rm -f $O/tune_new.json && exec env QUANTFORGE_TUNE_CACHE=$O/tune_new.json QUANTFORGE_PLAN_VERBOSE=1 python benchmarks/vllm_batch_sweep.py $MODEL quantforge 1"
python - $O/tune_old.json $O/tune_new.json <<'PY'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:])
d = [k for k in sorted(set(a) | set(b)) if k.startswith("atomic") and bool(a.get(k)) != bool(b.get(k))]
print(f"split-K: {sum(bool(v) for k, v in a.items() if k.startswith('atomic'))} ke hoach cu, {sum(bool(v) for k, v in b.items() if k.startswith('atomic'))} moi; doi quyet dinh:")
for k in d:
    print("  ", k.split("g128|")[-1], "->", "split " + b[k].split("|")[0] if b.get(k) else "bo split")
PY
side() { case $1 in old) echo "QUANTFORGE_BUILD_DIR=$OLDB QUANTFORGE_TUNE_CACHE=$O/tune_old.json";; same) echo "QUANTFORGE_TUNE_CACHE=$O/tune_same.json";; new) echo "QUANTFORGE_TUNE_CACHE=$O/tune_new.json";; esac; }
for i in 1 2 3; do
  case $i in 1) order="old same new";; 2) order="new same old";; 3) order="same old new";; esac
  for s in $order; do
    run_clean $O/sweep_${s}_$i.txt '^RESULT' env $(side $s) python benchmarks/vllm_batch_sweep.py $MODEL quantforge $REQ
    echo "$(date +%T) $s vong $i: $(grep ^RESULT $O/sweep_${s}_$i.txt)"
  done
done

echo "== 4/4 tung phep nhan so voi Marlin, ban moi + ke hoach moi ($(date +%T))"
run_clean $O/marlin_ops.txt '^ *256x *3584x *37888' env QUANTFORGE_TUNE_CACHE=$O/tune_new.json python benchmarks/compare_marlin_ops.py --kn 3584x3584 --kn 3584x4608 --kn 18944x3584 --kn 3584x37888 --rows 1 16 32 64 128 256
grep -E 'Marlin|^ *[0-9]+x' $O/marlin_ops.txt
rm -f $O/mon.tmp $O/mon.base
echo XONG
)

(
cd ~/QuantForge || exit 1
export CUDA_HOME=/usr/local/cuda
export PATH=/home/nguyen_quoc_hieu/miniconda3/envs/ai/bin:$CUDA_HOME/bin:$PATH
export QUANTFORGE_BUILD_DIR=$HOME/.cache/quantforge/build
export PYTHONPATH=$PWD/python CUDA_DEVICE_ORDER=PCI_BUS_ID
MODEL=Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4
#--- kiem tra
command -v nvcc >/dev/null || { echo "DUNG: khong thay nvcc"; exit 1; }
[ -x $QUANTFORGE_BUILD_DIR/tools/quantforge-opt/quantforge-opt ] || { echo "DUNG: khong thay quantforge-opt"; exit 1; }
[ -f benchmarks/decision_probe.py ] && ! grep -q 'def narrow_decode' python/quantforge/atomic_plan.py || { echo "CODE CU: chay rsync tren laptop truoc"; exit 1; }
[ -f /tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/stab/base.json ] || { echo "DUNG: khong thay results/split16/tune.json (cache cua luot do truoc)"; exit 1; }
python -c 'import torch, vllm, quantforge.torch_ops as q; assert q.CPP_RUNTIME, "C++ runtime khong nap duoc"' || { echo "DUNG: loi moi truong (xem loi phia tren)"; exit 1; }

while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
  [ -n "$GPU" ] && break
  echo "$(date +%T) chua co GPU trong, doi..."; sleep 60
done
echo "dung GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU

O=/tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/stab/dry; mkdir -p $O          # chay lai khoi nay se bo qua cac phan da xong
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

BASE=/tmp/claude-1000/-home-nguyen-quoc-hieu-QuantForge/4997748a-557c-4279-846e-90318a1f0383/scratchpad/stab/base.json      # cac kernel thuong da duoc lap lich (khong bi ghi de: cong cu chi doc)

# lan 1: ca 3 shape. Lan 2 va 3: tien trinh moi, chi qkv (quyet dinh tung doi giua cac phien)
echo "== 1/3 ($(date +%T))"
run_clean $O/probe_1.txt '^DONE ' python benchmarks/decision_probe.py --base $BASE --kn 8960x1536 --kn 3584x2048 --rows 32 --trials 3
grep -E '^==|SUMMARY|THROUGH' $O/probe_1.txt
for i in 2 3; do
  echo "== $i/3 ($(date +%T))"
  run_clean $O/probe_$i.txt '^DONE ' python benchmarks/decision_probe.py --base $BASE --kn 3584x2048 --rows 32 --trials 3
  grep -E '^==|SUMMARY|THROUGH' $O/probe_$i.txt
done
rm -f $O/mon.tmp $O/mon.base
echo XONG
)

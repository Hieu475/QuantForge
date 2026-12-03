. ./env.sh
K=${K:-8192}; N=${N:-896}
for side in "ours 4 64 16 128" marlin; do
  set -- $side
  [ $1 = marlin ] && { re='regex:Marlin'; args="marlin $K $N"; } || { re='regex:w4a16'; args="ours $K $N $2 $3 $4 $5"; }
  rm -f $1.ncu-rep
  ncu --replay-mode application --cache-control none --clock-control none -k "$re" --launch-skip 6 --launch-count 1 --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section LaunchStats --section Occupancy --section WarpStateStats --section SourceCounters -o $1 $PY ncu_one.py $args 2>&1 | grep -iE 'error|profil' | head -5
  ncu --import $1.ncu-rep --page details > $1_details.txt
  ncu --import $1.ncu-rep --page source --csv > $1_source.csv
done

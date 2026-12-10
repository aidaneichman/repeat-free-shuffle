#!/bin/sh
# Run the first batch of experiments in parallel. Each script writes to ../results.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
mkdir -p logs
for e in exp1_real_stats exp2_small_fairness exp4_real_cost exp5_real_bias; do
  $PY -I shuffle/$e.py > logs/$e.log 2>&1 &
done
wait

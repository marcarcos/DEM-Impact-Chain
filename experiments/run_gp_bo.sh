#!/bin/bash
# 3 seeds x 3 categories of GP-BO, two runs at a time.
cd "$(dirname "$0")/.."
for c in homo hetero hetero_excl; do for s in 2026 2027 2028; do echo "$c $s"; done; done |
  xargs -P ${JOBS:-2} -n 2 sh -c 'python3 -u experiments/gp_bo.py --category $0 --seed $1'

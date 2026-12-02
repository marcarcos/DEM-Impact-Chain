#!/bin/bash
# Multi-start SLSQP for all three categories, then the Fig. 1d robustness test.
# Resumable: rerunning skips seeds already in experiments/results/fig1d_optima_*.jsonl.
cd "$(dirname "$0")/.."
N=${1:-300}
for c in homo hetero hetero_excl; do
  python3 -u experiments/fig1d_optimized.py optimize --category $c --starts $N --report 25
done
python3 -u experiments/fig1d_optimized.py summary
python3 -u experiments/fig1d_optimized.py robust

#!/bin/bash
# Train and evaluate HDS-MAP3D with several seeds on one backbone (one GPU), then print mean +- std.
# Usage: bash scripts/run_seeds.sh <qwen|video|ov> [seeds...]          (default seeds: 0 1 2)
# Benchmarks: BENCHES="lvbench videomme mlvu" by default. The baselines do not train and are deterministic: evaluate
# them once (scripts/run_paper.sh runs everything on two GPUs).
source scripts/common.sh
M=$1; shift; SEEDS=${@:-0 1 2}; BENCHES=${BENCHES:-lvbench videomme mlvu}
case $M in qwen) NAME=qwen25vl;; video) NAME=llava_video;; ov) NAME=llava_ov;; *) echo "usage: $0 <qwen|video|ov> [seeds]"; exit 1;; esac
for s in $SEEDS; do
  bash scripts/train.sh $M $s || exit 1
  for b in $BENCHES; do
    if [ $M = qwen ]; then bash scripts/eval_qwen.sh $b hdsmap3d $CKPT/${NAME}_s$s.pt $RESULTS/${NAME}_s$s/$b
    else bash scripts/eval_llava.sh $M $b hdsmap3d $CKPT/${NAME}_s$s.pt $RESULTS/${NAME}_s$s/$b; fi
  done
done
python3 tools/score.py $(for s in $SEEDS; do echo $RESULTS/${NAME}_s$s; done) --seeds

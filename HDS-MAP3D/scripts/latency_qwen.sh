#!/bin/bash
# Efficiency table: Qwen2.5-VL-7B, 16K tokens, 10% retention, one A100-40GB, 10 Video-MME videos x 3 runs.
source scripts/common.sh
C=${1:-$CKPT/qwen25vl_s0.pt}
V="--variant dense=dense"
for m in uniform holitom vidcom2 fastvid unicomp vselector; do V="$V --variant ${m}_r010=$m@0.10"; done
$PY_QWEN -m eval.latency_qwen --model_path $QWEN --gt_file data/questions/videomme.json --video_dir $DATA/Video-MME/videos \
  --out $RESULTS/latency_qwen.json --n_videos 10 --reps 3 $V --variant hdsmap3d_r010=ckpt:$C@0.10

#!/bin/bash
# Train HDS-MAP3D. Usage: bash scripts/train.sh <qwen|video|ov> [seed] [max_videos]      (paper: seeds 0 1 2)
# max_videos > 0: training-data ablation, checkpoint <name>_nv<N>_s<seed>.pt
# W_DPP=0.05 (env): DPP-hinge ablation, checkpoint <name>_dpp_s<seed>.pt (default 0 = off, as in the paper)
# One checkpoint serves every ratio: r is drawn from {2,5,10,25,40}% at every step. --retention / --val_retentions only
# set the validation ratios that are logged (as in the paper runs); they do not change training.
source scripts/common.sh
M=$1; SEED=${2:-0}; NV=${3:-0}
case $M in
  qwen)  PY=$PY_QWEN;  NAME=qwen25vl;    ARGS="--backend qwen --model_path $QWEN --geo_ref 252 --max_frames 128 --max_pixels_units 16384 --val_retentions 0.10,0.40";;
  video) PY=$PY_LLAVA; NAME=llava_video; ARGS="--backend llava --model_path $LLAVA_VIDEO_PATH --geo_ref 0 --max_frames 64 --val_retentions 0.02,0.10,0.40"
         export LLAVA_MODEL=vid LLAVA_NL=row;;     # one newline after each kept row, as in the paper run
  ov)    PY=$PY_LLAVA; NAME=llava_ov;    ARGS="--backend llava --model_path $LLAVA_OV_PATH --geo_ref 0 --max_frames 32 --val_retentions 0.10,0.40"
         export LLAVA_MODEL=ov;;
  *) echo "usage: $0 <qwen|video|ov> [seed]"; exit 1;;
esac
mkdir -p $CKPT
EXTRA=""; [ "$NV" -gt 0 ] && { NAME=${NAME}_nv$NV; EXTRA="--max_videos $NV"; }
W_DPP=${W_DPP:-0}; [ "$W_DPP" != 0 ] && NAME=${NAME}_dpp
$PY -m hdsmap3d.train $ARGS --out $CKPT/${NAME}_s$SEED.pt --seed $SEED $EXTRA --retention 0.10 \
  --retention_set 0.02,0.05,0.10,0.25,0.40 \
  --window 3 --s2_start 2000 --s1_lr_after 0.1 --num_steps 4000 --lr 1e-4 --warmup 100 --accum 2 \
  --w_ce 1 --vis_ce 1 --vis_lo 0 --vis_hi 5 --w_kd 3.5 --w_dpp $W_DPP --max_caption_tokens 384 \
  --video_root $TRAIN_ROOT --video_list data/LLaVA-Video-178K-probe.files.txt \
  --val_extra_root $VALX_ROOT --val_extra_list data/LLaVA-Video-178K-x2.files.txt

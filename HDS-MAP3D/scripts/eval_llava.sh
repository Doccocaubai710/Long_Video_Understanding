#!/bin/bash
# LLaVA-Video-7B (64 frames) or LLaVA-OneVision-7B (32 frames), 2/5/10/25/40%.
# Usage: bash scripts/eval_llava.sh <video|ov> <benchmark> <method[,method...]> [checkpoint] [output dir]
#   methods: hdsmap3d (needs the checkpoint), dense (Vanilla), uniform, unicomp     -> eval/eval_llava.py
#            holitom, fastvid, vidcom2 (official code of each method, run alone)    -> eval/eval_llava_native.py
source scripts/common.sh
M=$1; B=$2; METHODS=$3; C=$4; bench $B || exit 1
if [ $M = ov ]; then
  export LLAVA_MODEL=ov; MP=$LLAVA_OV_PATH; NL=""; UNL="#txt"; OUT=${5:-$RESULTS/llava_ov/$B}
else
  export LLAVA_MODEL=vid; MP=$LLAVA_VIDEO_PATH; NL="#row"; UNL="#framek"; OUT=${5:-$RESULTS/llava_video/$B}
fi
case $METHODS in
  holitom|fastvid|vidcom2)
    PY=$PY_LLAVA; PP=$PYTHONPATH; MPA=""; [ $M = ov ] && MPA="--model_path $LLAVA_OV_PATH"
    case $METHODS in
      holitom) PP=$HOLITOM_ROOT/LLaVA-NeXT:$PP;;                              # LLaVA-NeXT bundled with HoliTom
      fastvid) PY=$FASTVID_PYTHON                                             # FastVID's fork of LLaVA-NeXT
               [ $M = ov ] && PP=$FASTVID_ROOT/fastvid_llavaonevision/LLaVA-NeXT:$PP || PP=$FASTVID_ROOT/fastvid_llavavideo/LLaVA-NeXT:$PP;;
    esac
    PYTHONPATH=$PP exec $PY -m eval.eval_llava_native --method $METHODS --rets 0.02,0.05,0.10,0.25,0.40 \
      --gt_file $GT --video_dir $VD --prompt $PR --output_dir $OUT $MPA;;
esac
V=""
for m in ${METHODS//,/ }; do
  case $m in
    dense)    V="$V --variant dense=dense";;
    hdsmap3d) [ -f "$C" ] || { echo "checkpoint not found: $C"; exit 1; }
              for r in $R5; do V="$V --variant hdsmap3d_r$(r3 $r)=ckpt:$C$(rscale $r)@$r$NL"; done;;
    uniform)  for r in $R5; do V="$V --variant uniform_r$(r3 $r)=uniform@$r$NL"; done;;
    # UniComp with the ViT keys and the SigLIP global vector of the original method (weights/siglip_head_so400m.pt)
    unicomp)  for r in $R5; do V="$V --variant unicomp_r$(r3 $r)=unicomp:full@$r$UNL"; done;;
    *) echo "unknown method $m"; exit 1;;
  esac
done
$PY_LLAVA -m eval.eval_llava --model_path $MP --gt_file $GT --video_dir $VD --prompt $PR --output_dir $OUT $V

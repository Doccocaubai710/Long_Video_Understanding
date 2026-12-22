#!/bin/bash
# Qwen2.5-VL-7B, 128 frames (~16K tokens), 2/5/10/25/40%.
# Usage: bash scripts/eval_qwen.sh <benchmark> <method[,method...]> [checkpoint] [output dir]
#   methods: hdsmap3d (needs the checkpoint), dense (Vanilla), uniform, dycoke, vidcom2, fastvid, holitom, unicomp, vselector
#   Several methods in one call share the decoded video. HoliTom replaces the vision features of every variant in its
#   call with its own (attention-map) vision pass, so it always runs alone.
source scripts/common.sh
B=$1; METHODS=$2; C=$3; OUT=${4:-$RESULTS/qwen25vl/$B}
bench $B || exit 1
case $B in egoschema|mvbench) export PROMPT_STYLE=lmms_ego;; *) unset PROMPT_STYLE;; esac   # letter-answer prompt
V=""
for m in ${METHODS//,/ }; do
  case $m in
    dense)    V="$V --variant dense=dense";;
    hdsmap3d) [ -f "$C" ] || { echo "checkpoint not found: $C"; exit 1; }
              for r in $R5; do V="$V --variant hdsmap3d_r$(r3 $r)=ckpt:$C$(rscale $r)@$r"; done;;
    holitom)  [ "$METHODS" = holitom ] || { echo "run holitom alone"; exit 1; }
              for r in $R5; do V="$V --variant holitom_r$(r3 $r)=holitom@$r"; done;;
    *)        for r in $R5; do V="$V --variant ${m}_r$(r3 $r)=$m@$r"; done;;
  esac
done
$PY_QWEN -m eval.eval_qwen --model_path $QWEN --gt_file $GT --video_dir $VD --output_dir $OUT $V

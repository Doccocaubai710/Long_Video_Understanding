# Paths used by all scripts (edit, export, or put them in scripts/paths.local.sh). Run every script from the repository root.
[ -f scripts/paths.local.sh ] && source scripts/paths.local.sh
[ -n "$DRYRUN" ] && export PY_QWEN=echo PY_LLAVA=echo FASTVID_PYTHON=echo
export DATA=${DATA:-data}                                   # benchmarks and training videos, see README
export CKPT=${CKPT:-checkpoints}                            # trained compressors
export RESULTS=${RESULTS:-results}
export QWEN=${QWEN:-Qwen/Qwen2.5-VL-7B-Instruct}            # local directory or HF id
export LLAVA_VIDEO_PATH=${LLAVA_VIDEO_PATH:-lmms-lab/LLaVA-Video-7B-Qwen2}
export LLAVA_OV_PATH=${LLAVA_OV_PATH:-lmms-lab/llava-onevision-qwen2-7b-ov}
export TRAIN_ROOT=${TRAIN_ROOT:-$DATA/LLaVA-Video-178K}     # training videos + caption files (list: data/LLaVA-Video-178K-probe.files.txt)
export VALX_ROOT=${VALX_ROOT:-$DATA/LLaVA-Video-178K}       # extra validation videos (list: data/LLaVA-Video-178K-x2.files.txt)
export PY_QWEN=${PY_QWEN:-python}                           # environment of requirements_qwen.txt
export PY_LLAVA=${PY_LLAVA:-python}                         # environment of requirements_llava.txt
export FASTVID_PYTHON=${FASTVID_PYTHON:-$PY_LLAVA}          # FastVID on LLaVA needs its own environment (README)
export HOLITOM_ROOT=${HOLITOM_ROOT:-third_party/HoliTom} VIDCOM2_ROOT=${VIDCOM2_ROOT:-third_party/VidCom2}
export FASTVID_ROOT=${FASTVID_ROOT:-third_party/FastVID}
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
export DECORD_EOF_RETRY_MAX=${DECORD_EOF_RETRY_MAX:-131072}             # same settings as the experiments
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
R5="0.02 0.05 0.10 0.25 0.40"
r3() { printf "%03d" "$(python3 -c "print(round($1*100))")"; }
# s(r) = 1 - r up to 10% and 0.25 (1 - r) at 25/40% (paper, Sec. 3.3)
rscale() { case $(r3 $1) in 025|040) echo "#rscale=0.25";; esac; }

# benchmark -> question file, video dir, LLaVA prompt style
bench() {
  case $1 in
    videomme)  VD=$DATA/Video-MME/videos;   PR=videomme;;
    lvbench)   VD=$DATA/LVBench/videos;     PR=videomme;;
    mlvu)      VD=$DATA/MLVU/video;         PR=mlvu;;       # MLVU dev, multiple-choice part
    egoschema) VD=$DATA/EgoSchema/videos;   PR=ego;;        # 500-question subset with public answers
    mvbench)   VD=$DATA/MVBench/videos;     PR=ego;;        # 19 tasks (fine_grained_pose and NTU removed)
    *) echo "unknown benchmark $1"; return 1;;
  esac
  GT=data/questions/$1.json
}

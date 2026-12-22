#!/bin/bash
# Every number of the paper (LVBench, Video-MME, MLVU dev; Qwen2.5-VL, LLaVA-Video, LLaVA-OV; 2/5/10/25/40%) on two GPUs:
# HDS-MAP3D trained and evaluated with seeds 0 1 2, every baseline evaluated once.
# Usage: bash scripts/run_paper.sh            (resumable: finished jobs are skipped, unfinished ones continue)
# Logs (logs/):  progress.log  one line per job start/end;   gpu0.log, gpu1.log  full output of the jobs of each GPU;
#                results.md    accuracy tables, rewritten after every evaluation job.
source scripts/common.sh
mkdir -p logs logs/.state
J=logs/.state/jobs.txt
BENCHES=${BENCHES:-lvbench videomme mlvu}
# job list: <name> <dependency or -> <command>. Workers take the first job whose dependency is done, so the evaluation of a
# seed starts as soon as its checkpoint is trained.
{
  # DPP ablation trains first (user request 2026-12-22): they start on the next free GPU
  for s in 1 2; do echo "train_qwen_dpp_s$s - W_DPP=0.05 bash scripts/train.sh qwen $s"; done
  for s in 0 1 2; do for b in $BENCHES; do
    echo "qwen25vl_hdsmap3d_s${s}_$b train_qwen_s$s bash scripts/eval_qwen.sh $b hdsmap3d $CKPT/qwen25vl_s$s.pt $RESULTS/qwen25vl_s$s/$b"
    echo "llava_video_hdsmap3d_s${s}_$b train_video_s$s bash scripts/eval_llava.sh video $b hdsmap3d $CKPT/llava_video_s$s.pt $RESULTS/llava_video_s$s/$b"
    echo "llava_ov_hdsmap3d_s${s}_$b train_ov_s$s bash scripts/eval_llava.sh ov $b hdsmap3d $CKPT/llava_ov_s$s.pt $RESULTS/llava_ov_s$s/$b"
  done; done
  for s in 0 1 2; do for m in qwen video ov; do echo "train_${m}_s$s - bash scripts/train.sh $m $s"; done; done
  # DPP ablation (Qwen, seeds 1 2): same recipe plus the DPP hinge (w_dpp 0.05), paired with qwen25vl_s1/s2
  for s in 1 2; do
    for b in $BENCHES; do
      echo "qwen25vl_dpp_s${s}_$b train_qwen_dpp_s$s bash scripts/eval_qwen.sh $b hdsmap3d $CKPT/qwen25vl_dpp_s$s.pt $RESULTS/ablation_dpp/qwen25vl_dpp_s$s/$b"
    done
  done
  # training-data ablation (Qwen, seed 0): 1/4 and 1/2 of the 2,569 training videos; 1x = qwen25vl_s0
  for nv in 640 1280; do
    echo "train_qwen_nv${nv}_s0 - bash scripts/train.sh qwen 0 $nv"
    for b in $BENCHES; do
      echo "qwen25vl_nv${nv}_s0_$b train_qwen_nv${nv}_s0 bash scripts/eval_qwen.sh $b hdsmap3d $CKPT/qwen25vl_nv${nv}_s0.pt $RESULTS/ablation_data/qwen25vl_nv${nv}_s0/$b"
    done
  done
  for b in $BENCHES; do
    for g in dense,uniform dycoke,vidcom2 fastvid holitom unicomp,vselector; do
      echo "qwen25vl_${g//,/+}_$b - bash scripts/eval_qwen.sh $b $g"; done
    for m in video ov; do for g in dense,uniform unicomp holitom fastvid vidcom2; do
      echo "llava_${m}_${g//,/+}_$b - bash scripts/eval_llava.sh $m $b $g"; done; done
  done
} > $J
# A job can be marked as already running elsewhere with logs/.state/<name>.ext; it counts as done once <name>.done exists.

log() { echo "$(date '+%F %T') [gpu$1] $2" >> logs/progress.log; }
results() {
  local tmp=logs/.state/results.$BASHPID; { echo "# Results ($(date '+%F %T'))"; echo
    for bk in qwen25vl llava_video llava_ov; do
      echo "## $bk: baselines (one run)"; echo '```'; python3 tools/score.py $RESULTS/$bk 2>/dev/null; echo '```'
      echo "## $bk: HDS-MAP3D, seeds 0 1 2 (mean +- std)"; echo '```'
      python3 tools/score.py $(ls -d $RESULTS/${bk}_s? 2>/dev/null) --seeds 2>/dev/null; echo '```'; echo
    done
    echo "## qwen25vl: DPP ablation (w_dpp 0.05), seeds 1 2 vs. the same seeds without DPP (mean +- std)"; echo '```'
    echo "### with DPP"; python3 tools/score.py $(ls -d $RESULTS/ablation_dpp/qwen25vl_dpp_s? 2>/dev/null) --seeds 2>/dev/null
    echo "### without DPP"; python3 tools/score.py $(ls -d $RESULTS/qwen25vl_s[12] 2>/dev/null) --seeds 2>/dev/null; echo '```'
    echo "## qwen25vl: training-data ablation, seed 0 (1x = qwen25vl_s0)"; echo '```'
    for d in $(ls -d $RESULTS/ablation_data/* 2>/dev/null); do echo "### $(basename $d)"; python3 tools/score.py $d 2>/dev/null; done
    echo '```'; } > $tmp && mv $tmp logs/results.md
}
worker() {
  local g=$1
  while true; do
    local pick=""
    exec 9>logs/.state/lock; flock 9
    while read -r name dep cmd; do
      for x in done run failed ext; do [ -e logs/.state/$name.$x ] && continue 2; done
      [ "$dep" = - ] || [ -e logs/.state/$dep.done ] || continue
      pick="$name"; touch logs/.state/$name.run; echo "$cmd" > logs/.state/$name.run; break
    done < $J
    flock -u 9
    if [ -z "$pick" ]; then
      local left; left=$(while read -r n d c; do [ -e logs/.state/$n.done ] || [ -e logs/.state/$n.failed ] || echo $n; done < $J)
      [ -z "$left" ] && { log $g "no job left"; return; }
      sleep 60; continue
    fi
    local cmd; cmd=$(cat logs/.state/$pick.run)
    log $g "START $pick: $cmd"
    echo -e "\n===== $(date '+%F %T') START $pick: $cmd" >> logs/gpu$g.log
    local t0=$SECONDS
    CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" >> logs/gpu$g.log 2>&1; local rc=$?
    echo "===== $(date '+%F %T') END $pick rc=$rc ($(( (SECONDS-t0)/60 )) min)" >> logs/gpu$g.log
    if [ $rc = 0 ]; then mv logs/.state/$pick.run logs/.state/$pick.done; log $g "END   $pick rc=0 ($(( (SECONDS-t0)/60 )) min)"
    else
      local n=$(( $(cat logs/.state/$pick.fail 2>/dev/null || echo 0) + 1 )); echo $n > logs/.state/$pick.fail
      log $g "FAIL  $pick rc=$rc (attempt $n)"; rm -f logs/.state/$pick.run
      [ $n -ge 3 ] && touch logs/.state/$pick.failed && log $g "GIVE UP $pick after 3 attempts (jobs that need it wait)"
      sleep 30
    fi
    case $pick in train_*) ;; *) results;; esac
  done
}
rm -f logs/.state/*.run
for g in ${GPUS:-0 1}; do worker $g & done
wait
results

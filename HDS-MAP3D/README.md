# HDS-MAP3D: Hierarchical Dynamic Selection and 3D Map-Anchored Pooling for Visual Token Compression in Long-Video LLMs

Code for the paper (anonymous submission). HDS-MAP3D compresses the visual tokens of a frozen video LLM before the
language model. **Stage 1** splits the video into spatio-temporal cuboids and selects one anchor token per cuboid with a
learned scorer (straight-through estimator). **Stage 2** refines each anchor with a few layers of 3D-local
cross-attention over the tokens around it: `z = u + (1 - r) * Delta` (r: retention ratio). A single checkpoint serves every retention ratio.

```
hdsmap3d/        model (Stage 1, Stage 2), training, LLaVA backend, rule-based selection (Supplementary D)
eval/            evaluation on Qwen2.5-VL and LLaVA, official LLaVA code of HoliTom / FastVID / VidCom2, latency
baselines/       ports of HoliTom, FastVID, VidCom2, DyCoke, UniComp and VisionSelector to our Qwen2.5-VL pipeline
common/          Qwen2.5-VL input helpers (lmms-eval prompts, pruned sequences with original M-RoPE positions)
scripts/         training, evaluation, three-seed runs, latency
tools/           scoring, baseline weight extraction, MVBench preparation
data/            question files of the five benchmarks, list of training / validation videos
```

## Installation

Two environments, as in the paper (FastVID on LLaVA needs a third one, see below).

**Qwen2.5-VL** (training and evaluation, all Qwen baselines):
```bash
conda create -n hds-qwen python=3.10 -y && conda activate hds-qwen
pip install -r requirements_qwen.txt
```
**LLaVA-Video / LLaVA-OneVision** (training and evaluation on LLaVA):
```bash
conda create -n hds-llava python=3.10 -y && conda activate hds-llava
git clone https://github.com/LLaVA-VL/LLaVA-NeXT && cd LLaVA-NeXT && git checkout bce12e4 && pip install -e . && cd ..
pip install -r requirements_llava.txt
```

Models (local paths can be given through `QWEN`, `LLAVA_VIDEO_PATH`, `LLAVA_OV_PATH`, see `scripts/common.sh`):
`Qwen/Qwen2.5-VL-7B-Instruct`, `lmms-lab/LLaVA-Video-7B-Qwen2`, `lmms-lab/llava-onevision-qwen2-7b-ov`.

## Data

All paths are relative to `DATA` (default `data/`).

| Benchmark | Videos | Questions (shipped) |
|---|---|---|
| Video-MME (w/o subtitles) | `Video-MME/videos` | `data/questions/videomme.json` (2,700) |
| LVBench | `LVBench/videos` | `data/questions/lvbench.json` (1,549) |
| MLVU (dev, multiple choice) | `MLVU/video` | `data/questions/mlvu.json` (2,174) |
| EgoSchema (subset) | `EgoSchema/videos` | `data/questions/egoschema.json` (500) |
| MVBench (19 tasks) | `MVBench/videos`, built by `python tools/mvbench_prep.py` | `data/questions/mvbench.json` (3,800) |

**Training data.** Detailed captions of LLaVA-Video-178K (academic subsets `0_30_s`, `1_2_m`, `2_3_m`; ego4d excluded).
Put the caption files `*_academic_v0_1_cap_processed.json` and the videos under `$DATA/LLaVA-Video-178K`
(`academic_source/...`). The paper uses the 2,577 videos listed in `data/LLaVA-Video-178K-probe.files.txt`
(8 for validation, 2,569 for training) and 48 held-out validation videos drawn from
`data/LLaVA-Video-178K-x2.files.txt`; the training scripts pass these lists, so the data order is the same as in the paper.

## Training

One A100-40GB per run, 4,000 steps (Stage 1 alone for the first 2,000); the training steps take about 6 h on
Qwen2.5-VL, 5 h on LLaVA-Video and 3 h on LLaVA-OneVision, plus validation.
```bash
bash scripts/train.sh qwen  [seed]    # checkpoints/qwen25vl_s<seed>.pt
bash scripts/train.sh video [seed]    # checkpoints/llava_video_s<seed>.pt
bash scripts/train.sh ov    [seed]    # checkpoints/llava_ov_s<seed>.pt
```
Loss: caption cross-entropy + 3.5 KL to the uncompressed model (see `hdsmap3d/train.py`).

Hyperparameters: `--num_steps 4000 --s2_start 2000 --lr 1e-4 --warmup 100 --accum 2 --window 3 --s1_lr_after 0.1`,
`--w_ce 1 --w_kd 3.5`, `--retention_set 0.02,0.05,0.10,0.25,0.40`, `--max_caption_tokens 384`; model defaults
`d_model 1024`, 2 layers, `gamma 1.0`, `lambda_init 0.5`. The paper reports the mean over seeds 0, 1, 2; `bash scripts/run_seeds.sh <qwen|video|ov>`
trains and evaluates them on one GPU and prints mean +- std.

## Evaluation

```bash
# benchmark: lvbench | videomme | mlvu | egoschema | mvbench;  all methods at 2/5/10/25/40%
bash scripts/eval_qwen.sh <benchmark> <method[,method]> [checkpoint] [output dir]
#   methods: hdsmap3d dense uniform dycoke vidcom2 fastvid holitom unicomp vselector
bash scripts/eval_llava.sh <video|ov> <benchmark> <method[,method]> [checkpoint] [output dir]
#   methods: hdsmap3d dense uniform unicomp, and holitom fastvid vidcom2 (official code of each method)
bash scripts/latency_qwen.sh [checkpoint]                       # Efficiency table
python tools/score.py results/qwen25vl                          # accuracy table
python tools/score.py results/qwen25vl_s{0,1,2} --seeds         # HDS-MAP3D, mean +- std over seeds
```
Everything in the paper (3 backbones x LVBench, Video-MME, MLVU; HDS-MAP3D with 3 seeds, every baseline once) runs on
two GPUs with `bash scripts/run_paper.sh`. It is resumable and writes `logs/progress.log` (one line per job),
`logs/gpu0.log`, `logs/gpu1.log` (full output) and `logs/results.md` (tables, updated after every evaluation).
Machine-specific paths and Python environments go in `scripts/paths.local.sh` (see `scripts/common.sh`).
`ckpts1:PATH@R` switches Stage 2 off. Every variant writes one JSON line per question and resumes when restarted.
Accuracy: the predicted option (letter, or option text) must equal the answer (`eval/compute_accuracy.py`).

## Baselines

All baselines use their authors' default hyperparameters and the same frames, resolution, prompts and decoding as our
method. Each file states its source commit and every line that differs from the original.

* **Qwen2.5-VL** (`baselines/`): HoliTom (w/o M), FastVID, VidCom2, DyCoke (TTM), UniComp and VisionSelector are ported to
  our pipeline. Their selection code is copied verbatim; only the interface to Qwen2.5-VL (attention maps of the vision
  tower, M-RoPE positions of the kept tokens) is rewritten. VisionSelector uses the released scorer
  (`python tools/extract_baseline_weights.py` writes `weights/visionselector/scorer_qwen25vl7b.pt`).
* **LLaVA-Video / LLaVA-OneVision**: HoliTom, FastVID and VidCom2 run with their official code
  (`eval/eval_llava_native.py`), from these repositories:
  ```bash
  git clone https://github.com/cokeshao/HoliTom third_party/HoliTom && git -C third_party/HoliTom checkout e9b2972
  git clone https://github.com/xuyang-liu16/VidCom2 third_party/VidCom2 && git -C third_party/VidCom2 checkout 0e0159a
  git clone https://github.com/LunarShen/FastVID third_party/FastVID && git -C third_party/FastVID checkout a40a109
  ```
  FastVID needs its own environment with its fork of LLaVA-NeXT (`FASTVID_PYTHON`, transformers 4.47.1, see the FastVID
  README). UniComp on LLaVA uses the ViT keys and the SigLIP global vector of the original method
  (`weights/siglip_head_so400m.pt`, also written by `tools/extract_baseline_weights.py`).
* **SCORE** numbers are taken from its paper (no public code).

## Checkpoints

The checkpoints of the paper (Qwen2.5-VL, LLaVA-Video, LLaVA-OneVision; 0.67 GB each) will be released with the code.

## License

The code in `hdsmap3d/`, `eval/`, `scripts/` and `tools/` is released under the MIT license. Files in `baselines/` and
`common/qwen_vision_process.py` contain code from the cited repositories and keep their licenses.

"""Evaluate token compressors on Qwen2.5-VL-7B (multiple-choice video QA).

The video is decoded and encoded once; every variant then only runs its token selection and the LLM.
Setting: 128 frames, max_pixels_units = 16384 (about 16K visual tokens), greedy decoding, 16 new tokens.

--variant NAME=SPEC (repeatable), SPEC is one of
  dense                      all tokens
  uniform@R                  uniform sampling
  ckpt:PATH@R                HDS-MAP3D checkpoint; PATH#rscale=S damps Stage 2 (S = 0.25 at 25/40% in the paper)
  ckpts1:PATH@R              HDS-MAP3D checkpoint with Stage 2 switched off (Stage 1 only)
  rule:center|var|norm|medoid@R   one token per cuboid chosen by a fixed rule (Supplementary D)
  holitom@R | vidcom2@R | fastvid@R | dycoke@R | unicomp@R | vselector@R   baselines (see baselines/)
Each variant writes <output_dir>/<NAME>.json (one JSON line per question) and resumes from it.

Example:
  python -m eval.eval_qwen --gt_file data/VideoMME/val_qa.json --video_dir data/VideoMME/videos \
      --output_dir results/videomme --variant hds_r010=ckpt:checkpoints/qwen25vl.pt@0.10
"""

import argparse
import ast
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import qwen_io as dm
from common.qwen_vision_process import process_vision_info
from common.qwen_io import build_pruned_sequence
from hdsmap3d.model import load_policy, uniform_indices
from hdsmap3d.rules import rule_select


def parse_variant(s):
    name, spec = s.split("=", 1)
    ret = None
    if "@" in spec:
        spec, r = spec.rsplit("@", 1)
        ret = float(r)
    kind, _, arg = spec.partition(":")
    return {"name": name, "kind": kind, "arg": arg, "ret": ret}


def norm_sample(s):
    """Normalise question files of all benchmarks to the Video-MME format (list of candidates, int answer)."""
    c = s["candidates"]
    if isinstance(c, str):
        c = ast.literal_eval(c)
    s["candidates"] = list(c)
    s["answer_number"] = int(s["answer_number"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--gt_file", default="playground/gt_qa_files/VideoMME/val_qa.json")
    ap.add_argument("--video_dir", default="Datasets/Video-MME/data/data")
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--max_frames", type=int, default=128)
    ap.add_argument("--max_pixels_units", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--shard", default="", help="i/n: only videos i, i+n, ... (split the work over several GPUs)")
    args = ap.parse_args()
    device = "cuda"
    max_pixels = args.max_pixels_units * 28 * 28
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=max_pixels, min_pixels=dm.MIN_PIXELS)
    llm, vid = model.model, model.config.video_token_id

    variants = [parse_variant(v) for v in args.variant]
    for v in variants:
        if v["kind"] in ("ckpt", "ckpts1"):
            v["policy"], ck = load_policy(v["arg"], device)
            v["policy"].eval()
            print(f"[eval_qwen] {v['name']}: {v['arg']} step={ck.get('step')} config={ck['config']}", flush=True)
    need_attn = any(v["kind"] == "holitom" for v in variants)
    if need_attn:
        from baselines import holitom_port as ht
    kinds = {v["kind"] for v in variants}
    if "vidcom2" in kinds:
        from baselines import vidcom2_port as vc
    if "dycoke" in kinds:
        from baselines import dycoke_port as dk
    if "fastvid" in kinds:
        from baselines import fastvid_port as fv
    if "unicomp" in kinds:
        from baselines import unicomp_port as uc
    if "vselector" in kinds:
        from baselines import visionselector_port as vsl
        vs_scorer = vsl.load_scorer(device=device)
    os.makedirs(args.output_dir, exist_ok=True)
    for v in variants:
        v["out"] = os.path.join(args.output_dir, f"{v['name']}.json")
        v["seen"] = dm.load_answered_ids(v["out"])
        v["fo"] = open(v["out"], "a", encoding="utf-8")
        v["fs"] = open(os.path.join(args.output_dir, f"{v['name']}.stats.jsonl"), "a", encoding="utf-8")

    gt = [norm_sample(s) for s in json.load(open(args.gt_file))]
    if args.limit > 0:
        gt = gt[: args.limit]
    gt.sort(key=lambda s: s["video_name"])   # group questions by video: one vision pass per video
    aid_of = lambda s: str(s.get("id", s.get("question_id")))  # noqa: E731
    todo_q = [s for s in gt if any(aid_of(s) not in v["seen"] for v in variants)]
    vids = []
    for s in (gt if args.shard else todo_q):   # shards are fixed over ALL videos, not over the remaining ones
        vp = os.path.join(args.video_dir, s["video_name"])
        if os.path.exists(vp) and (not vids or vids[-1] != vp):
            vids.append(vp)
    if args.shard:
        si, sn = map(int, args.shard.split("/"))
        vids = vids[si::sn]
        keep = set(vids)
        todo_q = [s for s in todo_q if os.path.join(args.video_dir, s["video_name"]) in keep]
        vids = [v for v in dict.fromkeys(os.path.join(args.video_dir, s["video_name"]) for s in todo_q)]
    print(f"[eval_qwen] {len(todo_q)} questions left / {len(gt)}, {len(vids)} videos, {len(variants)} variants", flush=True)

    def decode(vp):
        msgs = dm.build_messages(vp, "", [], max_pixels)
        msgs[1]["content"][0]["max_frames"] = args.max_frames
        return process_vision_info(msgs, return_video_kwargs=True)[1]
    pool = ThreadPoolExecutor(max(1, args.prefetch)) if args.prefetch > 0 else None
    pending, nxt = {}, 0

    def fill(cur):
        nonlocal nxt
        while pool is not None and nxt < len(vids) and len(pending) < args.prefetch:
            if vids[nxt] != cur and vids[nxt] not in pending:
                pending[vids[nxt]] = pool.submit(decode, vids[nxt])
            nxt += 1

    cache = {}
    for sample in tqdm(todo_q):
        aid = aid_of(sample)
        vp = os.path.join(args.video_dir, sample["video_name"])
        if not os.path.exists(vp):
            continue
        try:
            messages = dm.build_messages(vp, sample["question"], sample["candidates"], max_pixels)
            messages[1]["content"][0]["max_frames"] = args.max_frames
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if cache.get("vp") != vp:
                cache.clear()
                fut = pending.pop(vp, None)
                fill(vp)
                video_inputs = fut.result() if fut is not None else process_vision_info(messages, return_video_kwargs=True)[1]
                cache["vp"], cache["video_inputs"] = vp, video_inputs
            inputs = processor(text=[text], images=None, videos=cache["video_inputs"], padding=True, return_tensors="pt").to(device)
            inputs["second_per_grid_ts"] = torch.full_like(inputs["second_per_grid_ts"], 1.0)
            with torch.inference_mode():
                full_embeds = model.get_input_embeddings()(inputs["input_ids"])
                thw = inputs["video_grid_thw"][0]
                T, H, W = int(thw[0]), int(thw[1]) // 2, int(thw[2]) // 2
                N = H * W
                if "kept" not in cache:
                    # NOTE: when HoliTom is among the variants, the features come from its own pass over the vision
                    # tower (which also returns the attention it needs); this is how all reported numbers were run.
                    if need_attn:
                        feat, attn = ht.holitom_frame_attn(llm, inputs["pixel_values_videos"], inputs["video_grid_thw"])
                    else:
                        feat = llm.get_video_features(inputs["pixel_values_videos"], video_grid_thw=inputs["video_grid_thw"]).pooler_output
                        attn = None
                    if isinstance(feat, (list, tuple)):
                        feat = torch.cat(feat, dim=0)
                    feat = feat.to(full_embeds.dtype).to(full_embeds.device)
                    assert feat.shape[0] == T * N
                    X = feat.float().view(T, N, -1)
                    cache["kept"] = {}
                    for v in variants:
                        st = {}
                        if v["kind"] == "dense":
                            ki, ke = torch.arange(T * N, device=device), feat
                        elif v["kind"] == "uniform":
                            ki = uniform_indices(T * N, v["ret"], device)
                            ke = feat[ki]
                        elif v["kind"] == "rule":
                            ki, st = rule_select(X, H, W, v["ret"], v["arg"])
                            ke = feat[ki]
                        elif v["kind"] == "holitom":
                            ki, ke, _ = ht.holitom_select(feat, attn.to(feat.device), inputs["video_grid_thw"],
                                                          ht.holitom_params(SimpleNamespace(retention=v["ret"])))
                        elif v["kind"] == "vidcom2":
                            ki, ke, _ = vc.vidcom2_select(feat, inputs["video_grid_thw"], v["ret"])
                        elif v["kind"] == "dycoke":
                            ki, ke, _ = dk.dycoke_ttm_select(feat, inputs["video_grid_thw"], dk.k_for_retention(v["ret"]))
                        elif v["kind"] == "fastvid":
                            if "fv" not in cache:   # FastVID needs the attention of the last vision block
                                fvf, fva = fv.fastvid_frame_attn(llm, inputs["pixel_values_videos"], inputs["video_grid_thw"])
                                cache["fv"] = (fvf.to(feat.dtype).to(feat.device), fva)
                            torch.manual_seed(0)   # the original adds torch.rand * 1e-6 to the density
                            ki, ke, _ = fv.fastvid_select(cache["fv"][0], cache["fv"][1], inputs["video_grid_thw"],
                                                          fv.fastvid_params(SimpleNamespace(retention=v["ret"])))
                        elif v["kind"] == "unicomp":   # UniComp (CVPR'26); T = number of temporal units (2 frames each)
                            ki, ke = uc.unicomp_select(feat, T, N, v["ret"])
                        elif v["kind"] == "vselector":   # VisionSelector, released scorer
                            ki, ke = vsl.visionselector_select(vs_scorer, feat, v["ret"])
                        elif v["kind"] in ("ckpt", "ckpts1"):
                            Z, lay, st = v["policy"](X, H, W, v["ret"], use_stage2=v["kind"] == "ckpt")
                            ki = lay["kept_idx"]
                            ke = Z.to(feat.dtype)
                        else:
                            raise ValueError(v["kind"])
                        cache["kept"][v["name"]] = (ki, ke)
                        st = {k: x for k, x in st.items() if isinstance(x, (int, float, str))}
                        v["fs"].write(json.dumps({"video_name": sample["video_name"], "T": T, "N": N,
                                                  "n_kept": int(ki.numel()), **st}) + "\n")
                        v["fs"].flush()
                vpos = (inputs["input_ids"][0] == vid).nonzero(as_tuple=True)[0]
                position_ids, _ = llm.get_rope_index(
                    input_ids=inputs["input_ids"], image_grid_thw=None, video_grid_thw=inputs["video_grid_thw"],
                    second_per_grid_ts=inputs.get("second_per_grid_ts"), attention_mask=inputs["attention_mask"],
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                )
                for v in variants:
                    if aid in v["seen"]:
                        continue
                    ki, ke = cache["kept"][v["name"]]
                    fe, pid, am, _ = build_pruned_sequence(full_embeds, inputs, vid, vpos, position_ids, ki, ke)
                    gen = model.generate(inputs_embeds=fe, position_ids=pid, attention_mask=am,
                                         eos_token_id=processor.tokenizer.eos_token_id,
                                         pad_token_id=processor.tokenizer.pad_token_id,
                                         do_sample=False, num_beams=1, max_new_tokens=16)
                    out = processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
                    v["fo"].write(json.dumps({
                        "task_name": sample.get("task_name", "unknown"), "question": sample["question"],
                        "question_id": str(sample.get("question_id", aid)), "id": aid,
                        "answer_number": sample["answer_number"], "candidates": sample["candidates"],
                        "answer": sample["answer"], "pred": out, "bucket": sample.get("bucket"),
                    }) + "\n")
                    v["fo"].flush()
                    v["seen"].add(aid)
        except Exception as e:
            print(f"SKIP {aid} ({vp}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            import traceback as _tb
            print("TB " + " | ".join(f"{fr.name}:{fr.lineno}" for fr in _tb.extract_tb(e.__traceback__)[-8:]), flush=True)
            cache.clear()
            torch.cuda.empty_cache()
    print("[eval_qwen] done", flush=True)


if __name__ == "__main__":
    main()

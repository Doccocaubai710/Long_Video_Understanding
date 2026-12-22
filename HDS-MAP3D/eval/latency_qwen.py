"""Latency and memory of each compressor on Qwen2.5-VL-7B (Table "Efficiency" of the paper).

Same harness as eval/eval_qwen.py (128 frames, max_pixels_units = 16384, 16 greedy tokens, batch 1). For each video the
video is decoded and encoded once, then for each variant we time
  - compress: token selection / construction (HDS-MAP3D: both stages)
  - prefill : one LLM forward on the compressed sequence
  - generate: 16 new tokens
and record the KV-cache size. One warm-up run, then the median of --reps runs; the summary is the mean over videos.

Paper setting (one A100-40GB):
  python -m eval.latency_qwen --out results/latency_qwen.json --n_videos 10 --reps 3 \
      --gt_file data/questions/videomme.json --video_dir data/Video-MME/videos \
      --variant dense=dense --variant hds_r010=ckpt:checkpoints/qwen25vl_s0.pt@0.10 --variant holitom_r010=holitom@0.10 ...
"""

import argparse
import json
import os
import statistics
import time
from types import SimpleNamespace

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import qwen_io as dm
from common.qwen_vision_process import process_vision_info
from common.qwen_io import build_pruned_sequence
from eval.eval_qwen import norm_sample, parse_variant
from hdsmap3d.model import HDSPolicy, load_policy, uniform_indices


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


def cache_bytes(pkv):
    n = 0
    layers = getattr(pkv, "layers", None)
    if layers is not None:
        for layer in layers:
            for name in ("keys", "values"):
                x = getattr(layer, name, None)
                if torch.is_tensor(x):
                    n += x.numel() * x.element_size()
        return n
    for kv in pkv:
        for x in kv:
            n += x.numel() * x.element_size()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt_file", default="data/questions/videomme.json")
    ap.add_argument("--video_dir", default="data/Video-MME/videos")
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--max_frames", type=int, default=128)
    ap.add_argument("--max_pixels_units", type=int, default=16384)
    ap.add_argument("--n_videos", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--question_ids", default="", help="e.g. 001-1,301-1,601-1; empty = evenly spaced videos")
    args = ap.parse_args()
    device = "cuda"
    max_pixels = args.max_pixels_units * 28 * 28
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=max_pixels, min_pixels=dm.MIN_PIXELS)
    llm, vid = model.model, model.config.video_token_id
    variants = [parse_variant(v) for v in args.variant]
    for v in variants:
        if v["kind"] == "ckpt":
            v["policy"], _ = load_policy(v["arg"], device)
            v["policy"].eval()
    kinds = {v["kind"] for v in variants}
    need_attn = "holitom" in kinds
    if need_attn:
        from baselines import holitom_port as ht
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

    # evenly spaced videos of the question file, one question per video
    gt = [norm_sample(s) for s in json.load(open(args.gt_file))]
    seen, pool = set(), []
    for s in gt:
        if s["video_name"] not in seen and os.path.exists(os.path.join(args.video_dir, s["video_name"])):
            seen.add(s["video_name"]); pool.append(s)
    if args.question_ids:
        by = {str(s["question_id"]): s for s in gt}
        samples = [by[q] for q in args.question_ids.split(",")]
    else:
        step = max(1, len(pool) // args.n_videos)
        samples = pool[step // 2:: step][: args.n_videos]

    R = {v["name"]: {"total": [], "total_gpu": [], "compress": [], "prefill": [], "generate": [], "kv_mb": [], "peak_mb": [], "n_visual": [], "seq": []} for v in variants}
    R["_vision"] = {"vision": [], "vision_holitom": [], "vision_fastvid": [], "decode": []}
    for si, sample in enumerate(samples):
        vp = os.path.join(args.video_dir, sample["video_name"])
        messages = dm.build_messages(vp, sample["question"], sample["candidates"], max_pixels)
        messages[1]["content"][0]["max_frames"] = args.max_frames
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        t = time.perf_counter()
        video_inputs = process_vision_info(messages, return_video_kwargs=True)[1]
        R["_vision"]["decode"].append(time.perf_counter() - t)
        inputs = processor(text=[text], images=None, videos=video_inputs, padding=True, return_tensors="pt").to(device)
        inputs["second_per_grid_ts"] = torch.full_like(inputs["second_per_grid_ts"], 1.0)
        with torch.inference_mode():
            full_embeds = model.get_input_embeddings()(inputs["input_ids"])
            thw = inputs["video_grid_thw"][0]
            T, H, W = int(thw[0]), int(thw[1]) // 2, int(thw[2]) // 2
            N = H * W

            def vis():
                f = llm.get_video_features(inputs["pixel_values_videos"], video_grid_thw=inputs["video_grid_thw"]).pooler_output
                return torch.cat(f, 0) if isinstance(f, (list, tuple)) else f
            feat, tv = timed(vis)
            torch.cuda.reset_peak_memory_stats()
            feat, tv = timed(vis)   # the first call warms up; time the second one
            R["_vision"].setdefault("vision_peak_abs_mb", []).append(torch.cuda.max_memory_allocated() / 2**20)
            R["_vision"]["vision"].append(tv)
            feat = feat.to(full_embeds.dtype)
            X = feat.float().view(T, N, -1)
            attn = None
            if need_attn:
                (hf, attn), th = timed(lambda: ht.holitom_frame_attn(llm, inputs["pixel_values_videos"], inputs["video_grid_thw"]))
                R["_vision"]["vision_holitom"].append(th)
            fvc = None
            if "fastvid" in kinds:   # FastVID needs the attention of the last vision block (as in eval_qwen)
                (fvf, fva), tf = timed(lambda: fv.fastvid_frame_attn(llm, inputs["pixel_values_videos"], inputs["video_grid_thw"]))
                fvc = (fvf.to(feat.dtype).to(feat.device), fva)
                R["_vision"]["vision_fastvid"].append(tf)
            vpos = (inputs["input_ids"][0] == vid).nonzero(as_tuple=True)[0]
            position_ids, _ = llm.get_rope_index(
                input_ids=inputs["input_ids"], image_grid_thw=None, video_grid_thw=inputs["video_grid_thw"],
                second_per_grid_ts=inputs.get("second_per_grid_ts"), attention_mask=inputs["attention_mask"],
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
            )
            for v in variants:
                def compress():
                    if v["kind"] == "dense":
                        return torch.arange(T * N, device=device), feat
                    if v["kind"] == "uniform":
                        ki = uniform_indices(T * N, v["ret"], device)
                        return ki, feat[ki]
                    if v["kind"] == "holitom":
                        ki, ke, _ = ht.holitom_select(feat, attn.to(feat.device), inputs["video_grid_thw"],
                                                      ht.holitom_params(SimpleNamespace(retention=v["ret"])))
                        return ki, ke
                    if v["kind"] == "vidcom2":
                        ki, ke, _ = vc.vidcom2_select(feat, inputs["video_grid_thw"], v["ret"])
                        return ki, ke
                    if v["kind"] == "dycoke":
                        ki, ke, _ = dk.dycoke_ttm_select(feat, inputs["video_grid_thw"], dk.k_for_retention(v["ret"]))
                        return ki, ke
                    if v["kind"] == "fastvid":
                        torch.manual_seed(0)
                        ki, ke, _ = fv.fastvid_select(fvc[0], fvc[1], inputs["video_grid_thw"],
                                                      fv.fastvid_params(SimpleNamespace(retention=v["ret"])))
                        return ki, ke
                    if v["kind"] == "unicomp":
                        return uc.unicomp_select(feat, T, N, v["ret"])
                    if v["kind"] == "vselector":
                        return vsl.visionselector_select(vs_scorer, feat, v["ret"])
                    if v["kind"] == "ckpt" and isinstance(v["policy"], HDSPolicy):
                        T2, lay, _ = v["policy"](X, H, W, v["ret"])
                        return lay["kept_idx"], T2.to(feat.dtype)
                    raise ValueError(v["kind"])
                cs, ps, gs, kv, pk = [], [], [], [], []
                for rep in range(args.reps + 1):
                    (ki, ke), tc = timed(compress)
                    fe, pid, am, _ = build_pruned_sequence(full_embeds, inputs, vid, vpos, position_ids, ki, ke)
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    out, tp = timed(lambda: model(inputs_embeds=fe, position_ids=pid, attention_mask=am, use_cache=True))
                    peak = torch.cuda.max_memory_allocated() - base
                    pabs = torch.cuda.max_memory_allocated() / 2**20   # absolute peak (weights + KV + activations)
                    kvb = cache_bytes(out.past_key_values)
                    del out
                    _, tg = timed(lambda: model.generate(inputs_embeds=fe, position_ids=pid, attention_mask=am,
                                                         eos_token_id=None, pad_token_id=processor.tokenizer.pad_token_id,
                                                         do_sample=False, num_beams=1, max_new_tokens=16, min_new_tokens=16))
                    if rep == 0:
                        continue   # warm-up
                    cs.append(tc); ps.append(tp); gs.append(tg); kv.append(kvb / 2**20); pk.append(peak / 2**20)
                    r_ = R[v["name"]]; r_.setdefault("prefill_peak_abs_mb", []).append(pabs)
                r = R[v["name"]]
                r["compress"].append(statistics.median(cs)); r["prefill"].append(statistics.median(ps))
                r["generate"].append(statistics.median(gs)); r["kv_mb"].append(statistics.median(kv))
                r["peak_mb"].append(statistics.median(pk)); r["n_visual"].append(int(ki.numel())); r["seq"].append(int(fe.shape[1]))
                tvis = {"holitom": (R["_vision"]["vision_holitom"] or [tv])[-1],
                        "fastvid": (R["_vision"]["vision_fastvid"] or [tv])[-1]}.get(v["kind"], tv)
                r.setdefault("total", []).append(R["_vision"]["decode"][-1] + tvis + statistics.median(cs) + statistics.median(gs))
                r.setdefault("total_gpu", []).append(tvis + statistics.median(cs) + statistics.median(gs))
                print(f"[bench] video {si} {v['name']}: n_visual={ki.numel()} seq={fe.shape[1]} compress={statistics.median(cs)*1e3:.1f}ms "
                      f"prefill={statistics.median(ps)*1e3:.1f}ms gen16={statistics.median(gs)*1e3:.1f}ms kv={statistics.median(kv):.1f}MB "
                      f"peak={statistics.median(pk):.0f}MB vision={tvis*1e3:.0f}ms decode={R['_vision']['decode'][-1]:.2f}s "
                      f"TOTAL={r['total'][-1]:.2f}s (without decoding: {r['total_gpu'][-1]:.2f}s)", flush=True)
        del inputs, full_embeds, feat, X, attn
        torch.cuda.empty_cache()

    summ = {"gpu": torch.cuda.get_device_name(0), "videos": [s["video_name"] for s in samples], "reps": args.reps,
            "vision_s": statistics.mean(R["_vision"]["vision"]), "decode_s": statistics.mean(R["_vision"]["decode"]),
            "vision_holitom_s": statistics.mean(R["_vision"]["vision_holitom"]) if R["_vision"]["vision_holitom"] else None,
            "vision_peak_abs_mb": statistics.mean(R["_vision"]["vision_peak_abs_mb"]),
            "vision_fastvid_s": statistics.mean(R["_vision"]["vision_fastvid"]) if R["_vision"]["vision_fastvid"] else None,
            "variants": {}}
    for v in variants:
        r = R[v["name"]]
        summ["variants"][v["name"]] = {k: statistics.mean(x) for k, x in r.items() if x}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summ, open(args.out, "w"), indent=1)
    d = summ["variants"].get("dense")
    print(f"\nGPU {summ['gpu']}, {len(samples)} videos, decoding {summ['decode_s']:.2f}s, vision {summ['vision_s']*1e3:.0f}ms")
    print("end-to-end per video (decoding + vision + compression + 16 generated tokens), s:")
    for i, sm in enumerate(samples):
        print(f"  {sm['question_id']:8s} " + "  ".join(f"{v['name']}={R[v['name']]['total'][i]:.2f}" for v in variants)
              + (f"   (decoding {R['_vision']['decode'][i]:.2f}s)"))
    print(f"{'variant':16s} {'token':>6s} {'comp ms':>7s} {'prefill ms':>10s} {'x':>5s} {'gen16 ms':>9s} {'x':>5s} {'KV MB':>7s} {'x':>5s} {'peak MB':>8s}")
    for name, s in summ["variants"].items():
        f = (lambda a: f"{d[a] / s[a]:5.1f}") if d else (lambda a: "    -")
        print(f"{name:16s} {s['n_visual']:6.0f} {s['compress']*1e3:7.1f} {s['prefill']*1e3:10.1f} {f('prefill')} {s['generate']*1e3:9.1f} {f('generate')} "
              f"{s['kv_mb']:7.1f} {f('kv_mb')} {s['peak_mb']:8.0f}")


if __name__ == "__main__":
    main()

"""Evaluate token compressors on LLaVA-Video-7B-Qwen2 and LLaVA-OneVision-7B (setting of lmms-eval).

LLaVA-Video: 64 frames, 2x2 average pooling (13x13 tokens per frame). LLaVA-OneVision (--model_path
lmms-lab/llava-onevision-qwen2-7b-ov): 32 frames, bilinear pooling (14x14 tokens per frame), one newline at the end.
Greedy decoding, 16 new tokens. Prompts follow the lmms-eval tasks: --prompt videomme (Video-MME, LVBench, MVBench),
mlvu (MLVU dev) or ego (EgoSchema).

--variant NAME=SPEC[#row|#frame|#framek|#txt], SPEC one of
  dense | uniform@R | ckpt:PATH@R | ckpts1:PATH@R | vidcom2@R | unicomp:full@R
The suffix sets the newline tokens of the compressed sequence: #row (one per kept row, as FastVID / HoliTom),
#frame (one per frame), #framek (one per frame that keeps a token, image_newline) or #txt (same with the text "\n"
token, as the original UniComp); without suffix the model default is used.
HoliTom and FastVID run with their official LLaVA code, see eval/eval_llava_native.py.
"""
import argparse
import ast
import json
import os

import torch
from tqdm import tqdm

from baselines import dycoke_port as dk
from baselines import unicomp_port as uc
from baselines import vidcom2_port as vc
from hdsmap3d import llava_backend as lb
from hdsmap3d.model import load_policy, uniform_indices

VIDEOMME_PRE = ("Select the best answer to the following multiple-choice question based on the video. "
                "Respond with only the letter (A, B, C, or D) of the correct option.")
VIDEOMME_POST = "Answer with the option's letter from the given choices directly."


def build_prompt(style, question, candidates):
    if style == "ego":    # lmms-eval egoschema: five options "A. ...", answer with the letter
        return f"{question}\n" + "\n".join(candidates) + "\nAnswer with the option's letter from the given choices directly."
    if style == "mlvu":   # lmms-eval mlvu_dev: question + "(A) ..." + "Best option: ("
        opts = "".join(f"({'ABCDEFGH'[i]}) {c.split('. ', 1)[1] if c[1:3] == '. ' else c}\n" for i, c in enumerate(candidates))
        return "\n" + f"{question}\n{opts}" + "\nOnly give the best option.\n" + "\n" + "Best option: ("
    return f"{VIDEOMME_PRE}\n{question}\n" + "\n".join(candidates) + f"\n{VIDEOMME_POST}"


def parse_variant(s):
    name, spec = s.split("=", 1)
    nl = ""   # "" = model default
    while True:
        if spec.endswith("#row"):
            spec, nl = spec[:-4], "row"
        elif spec.endswith("#frame"):
            spec, nl = spec[:-6], "frame"
        elif spec.endswith("#txt"):
            spec, nl = spec[:-4], "txt"
        elif spec.endswith("#framek"):
            spec, nl = spec[:-7], "framek"
        else:
            break
    ret = None
    if "@" in spec:
        spec, r = spec.rsplit("@", 1)
        ret = float(r)
    kind, _, arg = spec.partition(":")
    return {"name": name, "kind": kind, "arg": arg, "ret": ret, "nl": nl}


def records(path):
    """id -> record of a result file (broken lines are skipped)."""
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    out[str(r["id"])] = r
                except Exception:
                    pass
    return out


def answered(path):
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.add(str(json.loads(line)["id"]))
                except Exception:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--gt_file", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--prompt", default="videomme", choices=["videomme", "mlvu", "ego"])
    ap.add_argument("--model_path", default=None, help="default: LLaVA-Video (LLaVA-OneVision if LLAVA_MODEL=ov)")
    ap.add_argument("--n_frames", type=int, default=0, help="0 = model default (Video 64, OneVision 32)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: only videos i, i+n, ... (output files get the suffix .sI)")
    args = ap.parse_args()
    device = "cuda"
    model, proc = lb.load(args.model_path, device)
    variants = [parse_variant(v) for v in args.variant]
    if any(v["kind"] == "unicomp" and v["arg"] == "full" for v in variants):
        lb.unicomp_extras_enable(model)   # full UniComp: ViT keys and the original SigLIP head
    suffix = "" if not args.shard else ".s" + args.shard.split("/")[0]
    os.makedirs(args.output_dir, exist_ok=True)
    for v in variants:
        if v["kind"] in ("ckpt", "ckpts1"):
            v["policy"], ck = load_policy(v["arg"], device)
            v["policy"].eval()
            print(f"[eval_llava] {v['name']}: {v['arg']} step={ck.get('step')}", flush=True)
        base = os.path.join(args.output_dir, f"{v['name']}.json")
        v["out"] = base + suffix
        recs = records(base)   # with --shard, questions already in the unsharded file are skipped too
        if suffix:
            recs.update(records(v["out"]))
        v["seen"] = set(recs)
        v["fo"] = open(v["out"], "a", encoding="utf-8")

    gt = json.load(open(args.gt_file))
    for s in gt:
        c = s["candidates"]
        s["candidates"] = list(ast.literal_eval(c) if isinstance(c, str) else c)
        s["answer_number"] = int(s["answer_number"])
    if args.limit > 0:
        gt = gt[: args.limit]
    gt.sort(key=lambda s: s["video_name"])
    aid = lambda s: str(s.get("id", s.get("question_id")))  # noqa: E731
    vids = sorted({s["video_name"] for s in gt})
    if args.shard:
        si, sn = map(int, args.shard.split("/"))
        vids = set(vids[si::sn])
        gt = [s for s in gt if s["video_name"] in vids]
    todo = [s for s in gt if any(aid(s) not in v["seen"] for v in variants)]
    print(f"[eval_llava] {len(todo)} questions left / {len(gt)}, {len(variants)} variants", flush=True)
    _loop(args, todo, variants, model, proc, device, {}, aid)
    print("[eval_llava] done", flush=True)


def _loop(args, todo, variants, model, proc, device, cache, aid):
    for s in tqdm(todo):
        vp = os.path.join(args.video_dir, s["video_name"])
        if not os.path.exists(vp):
            continue
        try:
            if cache.get("vp") != vp:
                cache.clear()
                feat, T, H, W = lb.video_feats(model, proc, vp, args.n_frames or None)
                ucx = lb.unicomp_extras(model) if lb._UC else None
                N = H * W
                X = feat.float().view(T, N, -1)
                kept = {}
                with torch.no_grad():
                    for v in variants:
                        if v["kind"] == "dense":
                            ki, ke = torch.arange(T * N, device=device), feat
                        elif v["kind"] == "uniform":
                            ki = uniform_indices(T * N, v["ret"], device)
                            ke = feat[ki]
                        elif v["kind"] in ("ckpt", "ckpts1"):
                            Z, lay, _ = v["policy"](X, H, W, v["ret"], use_stage2=v["kind"] == "ckpt")
                            ki, ke = lay["kept_idx"], Z.to(feat.dtype)
                        elif v["kind"] in ("vidcom2", "dycoke"):   # same port as for Qwen, with grid [T, 2H, 2W] (2x2 merge)
                            g = torch.tensor([[T, 2 * H, 2 * W]])
                            if v["kind"] == "vidcom2":
                                ki, ke, _ = vc.vidcom2_select(feat, g, v["ret"])
                            else:
                                ki, ke, _ = dk.dycoke_ttm_select(feat, g, dk.k_for_retention(v["ret"]))
                        elif v["kind"] == "unicomp":   # UniComp (CVPR'26), original hyperparameters Uf=0.005, Uc=0.2
                            if v["arg"] == "full":
                                ki, ke = uc.unicomp_select(feat, T, N, v["ret"], key=ucx[0], glob=ucx[1])
                            else:
                                ki, ke = uc.unicomp_select(feat, T, N, v["ret"])
                        else:
                            raise ValueError(v["kind"])
                        kept[v["name"]] = (ki, ke)
                cache.update(vp=vp, feat=feat, T=T, H=H, W=W, kept=kept)
            ctx = lb.make_ctx(model, proc, cache["feat"], cache["T"], cache["H"], cache["W"],
                              build_prompt(args.prompt, s["question"], s["candidates"]))
            for v in variants:
                if aid(s) in v["seen"]:
                    continue
                ki, ke = cache["kept"][v["name"]]
                ctx["nl"] = v["nl"] or ("" if lb.SPEC["nl"] == "one" else "frame")
                out = lb.generate(model, proc, ctx, ki, ke, max_new_tokens=16)
                v["fo"].write(json.dumps({
                    "task_name": s.get("task_name", "unknown"), "question": s["question"],
                    "question_id": str(s.get("question_id", aid(s))), "id": aid(s),
                    "answer_number": s["answer_number"], "candidates": s["candidates"], "answer": s["answer"],
                    "pred": out, "bucket": s.get("bucket"), "n_vis": int(ki.numel()),
                    "n_in": int(lb.visual_sequence(ctx, ki, ke).shape[1])}) + "\n")
                v["fo"].flush()
                v["seen"].add(aid(s))
        except Exception as e:
            print(f"SKIP {aid(s)} ({vp}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            cache.clear()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

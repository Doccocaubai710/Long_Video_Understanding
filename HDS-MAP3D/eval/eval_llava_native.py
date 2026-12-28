"""Evaluate HoliTom / VidCom2 / FastVID on LLaVA-Video and LLaVA-OneVision with their OFFICIAL code.

model.generate(input_ids, images=[video], modalities="video") exactly as lmms-eval llava_vid. Video loading, prompt
and output format are those of eval/eval_llava.py, so the result files are directly comparable.

  --method dense    original LLaVA-NeXT
  --method holitom  official HoliTom (HOLITOM_ROOT/holitom/llava_arch.py, w/o M as in the Qwen table;
                    RETAIN_RATIO=--rets, T=0.65 up to 10% and 0.80 above); LLaVA-NeXT bundled with HoliTom (HOLITOM_ROOT/LLaVA-NeXT) on PYTHONPATH
  --method vidcom2  official VidCom2 (VIDCOM2_ROOT/token_compressor, R_RATIO=--rets)
  --method fastvid  FastVID fork of LLaVA-NeXT on PYTHONPATH (FASTVID_ROOT/fastvid_llavavideo/LLaVA-NeXT or
                    FASTVID_ROOT/fastvid_llavaonevision/LLaVA-NeXT), default eval.sh parameters
                    (c=8, tau=0.9, d=0.4, p=4, beta=0.6)
See scripts/eval_llava.sh (holitom / fastvid / vidcom2) for the exact environment of each method.
"""
import argparse
import ast
import json
import os
import sys
import types

import torch
from tqdm import tqdm

from eval.eval_llava import answered, build_prompt
from hdsmap3d import llava_backend as lb

DT = {m: ("bfloat16", torch.bfloat16) for m in ("dense", "vidcom2", "fastvid")}
DT["holitom"] = DT["fastvid"] = ("float16", torch.float16)   # the HoliTom / FastVID code casts to .half() (lmms-eval default)
HOLITOM_ROOT = os.environ.get("HOLITOM_ROOT", "third_party/HoliTom")
VIDCOM2_ROOT = os.environ.get("VIDCOM2_ROOT", "third_party/VidCom2")


def load(method, ret, model_path=None):
    from llava.model.builder import load_pretrained_model
    model_path = model_path or lb.default_path()
    kind = lb.model_kind(model_path)
    lb.SPEC.clear()
    lb.SPEC.update(lb.SPECS[kind], kind=kind)
    ow = dict(lb.SPEC["overwrite"], mm_vision_tower=lb.SIGLIP_PATH)
    if method == "fastvid":
        ow.update(fastvid_retention_ratio=ret, fastvid_DySeg_c=8, fastvid_DySeg_tau=0.9, fastvid_STPrune_d=0.4,
                  fastvid_DTM_p=4, fastvid_DTM_beta=0.6)
    print(f"[native] model={model_path} kind={kind} n_frames={lb.SPEC['n_frames']} overwrite={ow}", flush=True)
    tok, model, ip, _ = load_pretrained_model(model_path, None, "llava_qwen", device_map="cuda",
                                              torch_dtype=DT[method][0], attn_implementation="sdpa", overwrite_config=ow)
    if method == "holitom":
        os.environ.update(RETAIN_RATIO=str(ret), T="0.80", WRAPPER="holitom")
        os.environ.pop("HOLITOM_k", None)   # w/o M (no merging inside the LLM), as in the Qwen table
        # load holitom/llava_arch.py directly (its __init__ imports modeling_qwen2, only needed for the "with M" version)
        import importlib.util
        from llava.model.llava_arch import LlavaMetaForCausalLM
        sp = importlib.util.spec_from_file_location("holitom_arch", os.path.join(HOLITOM_ROOT, "holitom/llava_arch.py"))
        ha = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(ha)
        H = ha.LlavaMetaForCausalLM_holitom
        for fn in ("prepare_inputs_labels_for_multimodal", "encode_images", "encode_images_multi", "holitom",
                   "cluster_dpc_knn", "select_static_windows", "get_static_dynamic_features",
                   "merge_tokens_by_attention_density", "merge_tokens_by_density", "merge_tokens_by_clustering",
                   "add_newline_token"):
            setattr(LlavaMetaForCausalLM, fn, getattr(H, fn))
    elif method == "vidcom2":
        os.environ["R_RATIO"] = str(ret)
        sys.path.insert(0, VIDCOM2_ROOT)
        from token_compressor.vidcom2.models.llava import cus_prepare_inputs_labels_for_multimodal
        model.prepare_inputs_labels_for_multimodal = types.MethodType(cus_prepare_inputs_labels_for_multimodal, model)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = 151643
    # count the visual tokens (newlines included) that reach the LLM
    stat = {}
    orig = model.prepare_inputs_labels_for_multimodal

    def wrapped(input_ids, *a, **k):
        out = orig(input_ids, *a, **k)
        emb = out[4]
        if emb is not None:
            stat["n_vis"] = int(emb.shape[1] - (input_ids.shape[1] - 1))
        return out
    model.prepare_inputs_labels_for_multimodal = wrapped
    return tok, model, ip, stat


def set_ret(model, method, r):
    """The ratio is read at every call: HoliTom / VidCom2 through env variables, FastVID through a Qwen2Model attribute."""
    if method == "holitom":
        os.environ["RETAIN_RATIO"] = str(r)
        # authors' scripts: T=0.65 at 10%, T=0.80 above; 5% / 2% follow the 10% setting (same rule as the Qwen port)
        os.environ["T"] = "0.65" if r <= 0.10 + 1e-9 else "0.80"
    elif method == "vidcom2":
        os.environ["R_RATIO"] = str(r)
    elif method == "fastvid":
        for m in model.modules():
            if hasattr(m, "fastvid_retention_ratio"):
                m.fastvid_retention_ratio = r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["dense", "holitom", "vidcom2", "fastvid"])
    ap.add_argument("--rets", default="1.0", help="e.g. 0.10,0.25,0.40: several ratios per video read")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--gt_file", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--prompt", default="videomme", choices=["videomme", "mlvu", "ego"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model_path", default=None, help="default: LLaVA-Video (LLaVA-OneVision if LLAVA_MODEL=ov)")
    ap.add_argument("--n_frames", type=int, default=0, help="0 = model default (Video 64, OneVision 32)")
    args = ap.parse_args()
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    import llava
    rets = [float(r) for r in args.rets.split(",")]
    print(f"[native] method={args.method} rets={rets} llava={os.path.dirname(llava.__file__)}", flush=True)
    tok, model, ip, stat = load(args.method, rets[0], args.model_path)
    os.makedirs(args.output_dir, exist_ok=True)
    V = []
    for r in rets:
        name = "dense_native" if args.method == "dense" else f"{args.method}_r{round(r * 100):03d}"
        out = os.path.join(args.output_dir, f"{name}.json")
        V.append({"ret": r, "seen": answered(out), "fo": open(out, "a", encoding="utf-8")})
    gt = json.load(open(args.gt_file))
    for s in gt:
        c = s["candidates"]
        s["candidates"] = list(ast.literal_eval(c) if isinstance(c, str) else c)
        s["answer_number"] = int(s["answer_number"])
    if args.limit > 0:
        gt = gt[: args.limit]
    gt.sort(key=lambda s: s["video_name"])
    aid = lambda s: str(s.get("id", s.get("question_id")))  # noqa: E731
    todo = [s for s in gt if any(aid(s) not in v["seen"] for v in V)]
    print(f"[native] {len(todo)} questions left / {len(gt)}", flush=True)
    cache = {}
    for s in tqdm(todo):
        vp = os.path.join(args.video_dir, s["video_name"])
        if not os.path.exists(vp):
            continue
        try:
            if cache.get("vp") != vp:
                frames = lb.load_video(vp, args.n_frames or None)
                video = ip.preprocess(frames, return_tensors="pt")["pixel_values"].cuda().to(DT[args.method][1])
                cache = {"vp": vp, "video": video}
            qs = DEFAULT_IMAGE_TOKEN + "\n" + build_prompt(args.prompt, s["question"], s["candidates"])
            conv = conv_templates["qwen_1_5"].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            ids = tokenizer_image_token(conv.get_prompt(), tok, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
            for v in V:
                if aid(s) in v["seen"]:
                    continue
                set_ret(model, args.method, v["ret"])
                with torch.inference_mode():
                    o = model.generate(inputs=ids, images=[cache["video"]], attention_mask=ids.ne(tok.pad_token_id).long(),
                                       modalities=["video"], do_sample=False, num_beams=1, max_new_tokens=16, use_cache=True)
                pred = tok.batch_decode(o, skip_special_tokens=True)[0].strip()
                v["fo"].write(json.dumps({
                    "task_name": s.get("task_name", "unknown"), "question": s["question"],
                    "question_id": str(s.get("question_id", aid(s))), "id": aid(s),
                    "answer_number": s["answer_number"], "candidates": s["candidates"], "answer": s["answer"],
                    "pred": pred, "bucket": s.get("bucket"), "n_vis": stat.get("n_vis", -1)}) + "\n")
                v["fo"].flush()
                v["seen"].add(aid(s))
        except Exception as e:
            import traceback; traceback.print_exc() if os.environ.get("NATIVE_TB") else None
            print(f"SKIP {aid(s)} ({vp}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            cache = {}
            torch.cuda.empty_cache()
    print("[native] done", flush=True)


if __name__ == "__main__":
    main()

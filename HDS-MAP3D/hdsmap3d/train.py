"""Train HDS-MAP3D (one checkpoint for every retention ratio) with a frozen video LLM.

Loss (Eq. loss of the paper):
    L = L_vCE + w_kd * KL(dense || compressed)   [+ w_dpp * DPP_hinge, optional, off by default]
  L_vCE     : caption cross-entropy, each token weighted by clamp(log p(c|video) - log p(c|no video), vis_lo, vis_hi)
              under the dense model, so that only tokens the video helps to predict are learned (--vis_ce 1).
  KL        : next-token distribution of the frozen LLM with all visual tokens vs. with the compressed tokens.
  DPP_hinge : the output tokens of a unit must not be less diverse than its Stage-1 anchors (--w_dpp; 0 = off, as in the paper).
Stage 1 is trained alone for the first --s2_start steps; Stage 2 is then switched on and Stage 1 continues with
its learning rate scaled by --s1_lr_after. At every step a retention ratio is drawn from --retention_set.

Run from the repository root, see scripts/train_*.sh for the exact settings of the paper.
"""

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")

import torch
import torch.nn.functional as F

try:   # the LLaVA environment ships an older transformers without Qwen2.5-VL
    from common.qwen_vision_process import process_vision_info
    from common.qwen_io import build_pruned_sequence
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
except ImportError:
    process_vision_info = build_pruned_sequence = AutoProcessor = Qwen2_5_VLForConditionalGeneration = None

from hdsmap3d.model import HDSPolicy, dpp_hinge_loss, load_policy, uniform_indices

MIN_PIXELS = 16 * 28 * 28
SYSTEM_PROMPT = "You are a helpful assistant."


# ----------------------------------------------------------------------------------------------------------------
# Data: LLaVA-Video-178K captions (academic subsets, ego4d removed)
# ----------------------------------------------------------------------------------------------------------------

def load_real_rows(captions_files, video_root, video_list=""):
    """Caption rows whose video exists under video_root (optionally also listed in video_list). The row order is that
    of the caption files, so the same set of videos gives the same data order."""
    existing = set()
    src_root = os.path.join(video_root, "academic_source")
    for dirpath, _dirs, files in os.walk(src_root):
        rel = os.path.relpath(dirpath, video_root)
        for fn in files:
            existing.add(os.path.join(rel, fn))
    if video_list:
        existing &= {l.strip() for l in open(video_list) if l.strip()}
    rows = []
    for cf in captions_files:
        for item in json.load(open(cf, "r", encoding="utf-8")):
            if item["video"] in existing and "ego4d" not in item["video"]:
                conv = item["conversations"]
                rows.append({"video": os.path.join(video_root, item["video"]), "caption": conv[1]["value"].strip(),
                             "prompt": conv[0]["value"].replace("<image>\n", "").strip()})
    return rows


def make_real_sample(row, max_pixels, max_frames):
    video_ele = {"type": "video", "video": row["video"], "max_pixels": max_pixels, "min_pixels": MIN_PIXELS,
                 "max_frames": max_frames}
    return video_ele, row["prompt"], row["caption"]


# ----------------------------------------------------------------------------------------------------------------
# Qwen2.5-VL backend (the LLaVA backend in hdsmap3d/llava_backend.py has the same three functions)
# ----------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def encode(model, processor, video_ele, prompt, device):
    """Vision encoder and prompt sequence, exactly as in evaluation (time_mode = lmms)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [video_ele, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    _, video_inputs, _ = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(text=[text], images=None, videos=video_inputs, padding=True, return_tensors="pt").to(device)
    inputs["second_per_grid_ts"] = torch.full_like(inputs["second_per_grid_ts"], 1.0)
    llm = model.model
    full_embeds = model.get_input_embeddings()(inputs["input_ids"])
    feat = llm.get_video_features(inputs["pixel_values_videos"], video_grid_thw=inputs["video_grid_thw"]).pooler_output
    if isinstance(feat, (list, tuple)):
        feat = torch.cat(feat, dim=0)
    feat = feat.to(full_embeds.dtype)
    vid = model.config.video_token_id
    vpos = (inputs["input_ids"][0] == vid).nonzero(as_tuple=True)[0]
    position_ids, _ = llm.get_rope_index(
        input_ids=inputs["input_ids"], image_grid_thw=None, video_grid_thw=inputs["video_grid_thw"],
        second_per_grid_ts=inputs.get("second_per_grid_ts"), attention_mask=inputs["attention_mask"],
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )
    thw = inputs["video_grid_thw"][0]
    T, H, W = int(thw[0]), int(thw[1]) // 2, int(thw[2]) // 2
    assert feat.shape[0] == T * H * W, f"layout: {feat.shape[0]} != {T}*{H}*{W}"
    return {"inputs": inputs, "full_embeds": full_embeds, "feat": feat, "vid": vid, "vpos": vpos,
            "position_ids": position_ids, "T": T, "H": H, "W": W}


def caption_logits(model, ctx, kept_idx, kept_embeds, cap_ids, cap_embeds):
    """Logits at the caption positions given the kept visual tokens ([L, vocab]; lm_head only on those positions)."""
    fe, pid, am, _ = build_pruned_sequence(ctx["full_embeds"], ctx["inputs"], ctx["vid"], ctx["vpos"],
                                           ctx["position_ids"], kept_idx, kept_embeds)
    L = cap_ids.shape[1]
    P = fe.shape[1]
    fe = torch.cat([fe, cap_embeds], dim=1)
    cap_pos = pid[:, :, -1:] + torch.arange(1, L + 1, device=fe.device).view(1, 1, L)
    pid = torch.cat([pid, cap_pos], dim=-1)
    am = torch.cat([am, am.new_ones((1, L))], dim=1)
    hs = model.model(inputs_embeds=fe, position_ids=pid, attention_mask=am, return_dict=True).last_hidden_state
    return model.lm_head(hs[0, P - 1: P - 1 + L]).float()


def text_only_logp(model, processor, prompt, cap_ids):
    """log p(c_i | prompt, no video, c_<i) of the frozen LLM (used by the visual weighting of L_vCE)."""
    tok = processor.tokenizer
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p_ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(cap_ids.device)
    P, L = p_ids.shape[1], cap_ids.shape[1]
    hs = model.model(input_ids=torch.cat([p_ids, cap_ids], dim=1), return_dict=True).last_hidden_state
    return F.log_softmax(model.lm_head(hs[0, P - 1: P - 1 + L]).float(), -1).gather(1, cap_ids[0].unsqueeze(1)).squeeze(1)


# ----------------------------------------------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------------------------------------------

def hds_tau(args, step):
    """Temperature of the straight-through estimator: cosine from tau0 to tau1 over training (tau1 at validation)."""
    if step is None:
        return args.tau1
    p = min(1.0, step / max(1, args.num_steps))
    return args.tau1 + (args.tau0 - args.tau1) * 0.5 * (1 + math.cos(math.pi * p))


def step_losses(model, processor, policy, sample, args, device, train=True, retention=None, step=None):
    video_ele, prompt, caption = sample
    retention = args.retention if retention is None else retention
    ctx = encode(model, processor, video_ele, prompt, device)
    tok = processor.tokenizer
    cap_ids = tok(caption, add_special_tokens=False, return_tensors="pt").input_ids[:, : args.max_caption_tokens]
    cap_ids = torch.cat([cap_ids, torch.tensor([[tok.eos_token_id]])], dim=1).to(device)
    with torch.no_grad():
        cap_embeds = model.get_input_embeddings()(cap_ids)
    T, H, W = ctx["T"], ctx["H"], ctx["W"]
    N = H * W
    X = ctx["feat"].float().view(T, N, -1)
    use_s2 = step is None or step >= args.s2_start
    Z, layout, stats = policy(X, H, W, retention, tau=hds_tau(args, step), use_stage2=use_s2)
    kept_idx = layout["kept_idx"]
    out = {"T": T, "N": N, "n_kept": int(kept_idx.numel()), "cap_len": int(cap_ids.shape[1]), "ret": retention}
    out.update({k: v for k, v in stats.items() if isinstance(v, float)})
    all_idx = torch.arange(T * N, device=device)

    if not train:   # validation: CE / KL of HDS-MAP3D, of uniform sampling and of the dense model
        with torch.no_grad():
            u_idx = uniform_indices(T * N, retention, device)
            lg_uni = caption_logits(model, ctx, u_idx, X.reshape(T * N, -1)[u_idx], cap_ids, cap_embeds)
            lg_hds = caption_logits(model, ctx, kept_idx, Z, cap_ids, cap_embeds)
            t_logp = F.log_softmax(caption_logits(model, ctx, all_idx, ctx["feat"], cap_ids, cap_embeds), dim=-1)
            out["ce_hds"] = float(F.cross_entropy(lg_hds, cap_ids[0]))
            out["ce_uniform"] = float(F.cross_entropy(lg_uni, cap_ids[0]))
            out["ce_dense"] = float(F.nll_loss(t_logp, cap_ids[0]))
            out["kl_hds"] = float(F.kl_div(F.log_softmax(lg_hds, dim=-1), t_logp, log_target=True, reduction="batchmean"))
            out["kl_uniform"] = float(F.kl_div(F.log_softmax(lg_uni, dim=-1), t_logp, log_target=True, reduction="batchmean"))
        return None, out

    logits = caption_logits(model, ctx, kept_idx, Z, cap_ids, cap_embeds)
    t_logp = None
    if args.w_kd > 0 or args.vis_ce:
        with torch.no_grad():
            t_logp = F.log_softmax(caption_logits(model, ctx, all_idx, ctx["feat"], cap_ids, cap_embeds), dim=-1)
    if args.vis_ce:   # L_vCE
        with torch.no_grad():
            lp_v = t_logp.gather(1, cap_ids[0].unsqueeze(1)).squeeze(1)
            wv = (lp_v - text_only_logp(model, processor, prompt, cap_ids)).clamp(args.vis_lo, args.vis_hi)
        ce_tok = F.cross_entropy(logits, cap_ids[0], reduction="none")
        ce = (ce_tok * wv).sum() / wv.sum().clamp(min=1e-6)
        out["ce_plain"], out["vis_w"] = float(ce_tok.mean()), float(wv.mean())
    else:
        ce = F.cross_entropy(logits, cap_ids[0])
    loss = args.w_ce * ce
    out["ce"] = float(ce)
    if args.w_dpp > 0:
        dpp = dpp_hinge_loss(Z, layout, T)
        loss = loss + args.w_dpp * dpp
        out["dpp"] = float(dpp)
    if args.w_kd > 0:
        kd = F.kl_div(F.log_softmax(logits, dim=-1), t_logp, log_target=True, reduction="batchmean")
        loss = loss + args.w_kd * kd
        out["kd"] = float(kd)
    out["loss"] = float(loss)
    return loss, out


# ----------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="checkpoint path (.pt); metrics go to <out>.metrics.jsonl")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "llava"])
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-VL-7B-Instruct",
                    help="Qwen2.5-VL path; for --backend llava: LLaVA path, default LLaVA-Video (LLAVA_MODEL=ov: OneVision)")
    ap.add_argument("--resume", default="", help="continue this run (weights, optimizer, step)")
    # compressor
    ap.add_argument("--retention", type=float, default=0.25)
    ap.add_argument("--retention_set", default="0.02,0.05,0.10,0.25,0.40", help="one ratio drawn per step")
    ap.add_argument("--val_retentions", default="")
    ap.add_argument("--lambda_init", type=float, default=0.5)
    ap.add_argument("--geo_ref", type=int, default=0, help="Qwen: 252 (k = round(N / geo_ref) tokens per cuboid)")
    ap.add_argument("--d_model", type=int, default=1024)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--s2_start", type=int, default=2000)
    ap.add_argument("--s1_lr_after", type=float, default=0.1)
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--tau1", type=float, default=0.1)
    # data
    ap.add_argument("--video_root", default="data/LLaVA-Video-178K")
    ap.add_argument("--captions_files", default="0_30_s_academic_v0_1_cap_processed.json,"
                                                "1_2_m_academic_v0_1_cap_processed.json,2_3_m_academic_v0_1_cap_processed.json")
    ap.add_argument("--video_list", default="", help="restrict to these videos (data/LLaVA-Video-178K-probe.files.txt = paper)")
    ap.add_argument("--val_extra_root", default="", help="extra held-out videos for validation (not in the train set)")
    ap.add_argument("--val_extra_list", default="", help="data/LLaVA-Video-178K-x2.files.txt = paper")
    ap.add_argument("--n_val", type=int, default=8)
    ap.add_argument("--n_val_extra", type=int, default=48)
    ap.add_argument("--max_frames", type=int, default=128)
    ap.add_argument("--max_pixels_units", type=int, default=16384)
    ap.add_argument("--max_caption_tokens", type=int, default=384)
    # optimisation
    ap.add_argument("--num_steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--w_ce", type=float, default=1.0)
    ap.add_argument("--vis_ce", type=int, default=1)
    ap.add_argument("--vis_lo", type=float, default=0.0)
    ap.add_argument("--vis_hi", type=float, default=5.0)
    ap.add_argument("--w_kd", type=float, default=3.5)
    ap.add_argument("--w_dpp", type=float, default=0.0)   # optional diversity hinge (model.dpp_hinge_loss); not used in the paper
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_videos", type=int, default=0,
                    help="training-data ablation: keep only the first N training videos (nested subsets, same validation)")
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--val_extra_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=250)
    args = ap.parse_args()

    device = "cuda"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    max_pixels = args.max_pixels_units * 28 * 28
    print(f"[train] args={vars(args)}", flush=True)

    global encode, caption_logits, text_only_logp
    if args.backend == "llava":
        from hdsmap3d import llava_backend as lb
        model, processor = lb.load(None if args.model_path.startswith("Qwen/") else args.model_path, device)
        encode, caption_logits, text_only_logp = lb.encode, lb.caption_logits, lb.text_only_logp
        model.gradient_checkpointing_enable()
        model.get_model().train()   # gradient checkpointing needs train mode; Qwen2 has no dropout
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="auto")
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.model.language_model.train()   # gradient checkpointing needs train mode; Qwen2 has no dropout
        processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=max_pixels, min_pixels=MIN_PIXELS)

    cap_files = [os.path.join(args.video_root, c) for c in args.captions_files.split(",")]
    real_rows = load_real_rows(cap_files, args.video_root, args.video_list)
    random.Random(1234).shuffle(real_rows)
    val_real, real_rows = real_rows[: args.n_val], real_rows[args.n_val:]
    val_x = []
    if args.val_extra_root:
        held = {os.path.basename(r["video"]) for r in val_real + real_rows}
        cand = [r for r in load_real_rows(cap_files, args.val_extra_root, args.val_extra_list) if os.path.basename(r["video"]) not in held]
        random.Random(4242).shuffle(cand)
        val_x = cand[: args.n_val_extra]
    if args.max_videos > 0:
        real_rows = real_rows[: args.max_videos]
    print(f"[train] train videos={len(real_rows)} val={len(val_real)} val_extra={len(val_x)}", flush=True)

    dim = model.config.hidden_size if args.backend == "llava" else model.config.vision_config.out_hidden_size
    step, ckpt = 0, {}
    if args.resume and os.path.exists(args.resume):
        policy, ckpt = load_policy(args.resume, device)
        step = int(ckpt["step"])
    else:
        s2 = dict(dim=dim, d_model=args.d_model, num_layers=args.num_layers, window=args.window, gamma=args.gamma,
                  geo_ref=args.geo_ref)
        policy = HDSPolicy(dim, lambda_init=args.lambda_init, stage2=s2, geo_ref=args.geo_ref).to(device).float()
    groups = [{"params": list(policy.slider.parameters()), "name": "s1"},
              {"params": list(policy.stage2.parameters()), "name": "s2"}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    if "optimizer" in ckpt:
        opt.load_state_dict(ckpt["optimizer"])
    print(f"[train] policy params={sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M start_step={step}", flush=True)
    for _ in range(step * 3):   # advance the data rng on resume
        rng.random()
    ret_set = [float(x) for x in args.retention_set.split(",") if x.strip()]
    val_rets = [float(x) for x in args.val_retentions.split(",") if x.strip()] or [args.retention]
    ret_rng = random.Random(args.seed + 99)
    for _ in range(step):
        ret_rng.random()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mf = open(args.out + ".metrics.jsonl", "a", encoding="utf-8")

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, args.num_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    def validate(s):
        policy.eval()
        agg = {}
        samples = [("val", make_real_sample(r, max_pixels, args.max_frames)) for r in val_real]
        if val_x and (s % args.val_extra_every == 0 or s >= args.num_steps):
            samples += [("val_extra", make_real_sample(r, max_pixels, args.max_frames)) for r in val_x]
        for vr in val_rets:
            sfx = "" if len(val_rets) == 1 else f"@{int(round(vr * 100)):02d}"
            for kind, smp in samples:
                try:
                    _, o = step_losses(model, processor, policy, smp, args, device, train=False, retention=vr)
                except Exception as e:
                    print(f"[val] SKIP {kind}{sfx}: {type(e).__name__}: {e}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                for k in ("ce_hds", "ce_uniform", "ce_dense", "kl_hds", "kl_uniform"):
                    agg.setdefault(f"{kind}{sfx}/{k}", []).append(o[k])
        res = {k: sum(v) / len(v) for k, v in agg.items()}
        mf.write(json.dumps({"step": s, "val": res}) + "\n")
        mf.flush()
        print(f"[val] step={s} " + " ".join(f"{k}={v:.4f}" for k, v in sorted(res.items())), flush=True)
        policy.train()

    def save(s):
        tmp = args.out + ".tmp"
        torch.save({"state_dict": policy.state_dict(), "config": policy.config(), "step": s,
                    "optimizer": opt.state_dict(), "args": vars(args)}, tmp)
        os.replace(tmp, args.out)

    validate(step)
    policy.train()
    opt.zero_grad()
    t_last, skips, skip_at, same_step_skips = time.time(), 0, -1, 0
    while step < args.num_steps:
        rng.random()   # kept so that the data order matches the runs of the paper (a disabled sampling branch drew here)
        try:
            sample = make_real_sample(rng.choice(real_rows), max_pixels, args.max_frames)
            r_step = ret_rng.choice(ret_set) if ret_set else None
            loss, o = step_losses(model, processor, policy, sample, args, device, train=True, retention=r_step, step=step)
            (loss / args.accum).backward()
        except Exception as e:   # e.g. an undecodable video: skip it
            skips += 1
            print(f"SKIP step {step}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            opt.zero_grad()
            torch.cuda.empty_cache()
            same_step_skips = same_step_skips + 1 if skip_at == step else 1
            skip_at = step
            if (skips > 200 and skips > step) or same_step_skips > 30:
                raise RuntimeError("too many failed steps")
            continue
        step += 1
        if step % args.accum == 0:
            for g in opt.param_groups:
                mult = args.s1_lr_after if (g["name"] == "s1" and step >= args.s2_start > 0) else 1.0
                g["lr"] = lr_at(step) * mult
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        o.update({"step": step, "sec": round(time.time() - t_last, 2),
                  "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        t_last = time.time()
        mf.write(json.dumps(o) + "\n")
        mf.flush()
        if step % 10 == 0:
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items()), flush=True)
        if step % 20 == 0:
            torch.cuda.empty_cache()
        if step % args.ckpt_every == 0:
            save(step)
        if step % args.val_every == 0:
            validate(step)
    save(step)
    validate(step)
    print(f"[train] done step={step} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

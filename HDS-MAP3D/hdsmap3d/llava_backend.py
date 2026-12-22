"""LLaVA-Video-7B-Qwen2 and LLaVA-OneVision-7B backends, in the lmms-eval settings used by FastVID / HoliTom / VidCom2.

LLaVA-Video (`llava_vid`): 64 uniformly sampled frames, SigLIP-384 -> mm_projector -> 2x2 average pooling -> 13x13 tokens
  per frame; the dense input uses the "grid" layout (one newline after each row of 13 tokens), template qwen_1_5.
  Compressed input: kept tokens in their original order plus newlines, either one per frame ("frame") or one after
  every row that keeps a token ("row", as FastVID / HoliTom); set by ctx["nl"] or the env variable LLAVA_NL.
LLaVA-OneVision (`llava_onevision`): 32 frames, bilinear pooling 27x27 -> 14x14 = 196 tokens per frame, a single
  newline at the end of the video ("one_token"), template qwen_1_5. Selected by a path containing "onevision" or LLAVA_MODEL=ov.
Positions are sequential (standard 1D RoPE of LLaVA).

Interface (same as the Qwen2.5-VL functions in hdsmap3d/train.py):
  load(model_path)                                      -> model, proc (proc.tokenizer, proc.image_processor)
  video_feats(model, proc, path)                        -> feat [T*N, D], T, H, W
  make_ctx(model, proc, feat, T, H, W, prompt)          -> ctx
  encode(model, proc, video_ele, prompt, device)        -> ctx
  caption_logits(model, ctx, kept_idx, kept_embeds, cap_ids, cap_embeds) -> [L, vocab]
  text_only_logp(model, proc, prompt, cap_ids)          -> [L]
  generate(model, proc, ctx, kept_idx, kept_embeds, max_new_tokens)      -> str
"""
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu

MODEL_PATH = os.environ.get("LLAVA_VIDEO_PATH", "lmms-lab/LLaVA-Video-7B-Qwen2")          # local dir or HF id
MODEL_PATH_OV = os.environ.get("LLAVA_OV_PATH", "lmms-lab/llava-onevision-qwen2-7b-ov")
SIGLIP_PATH = "google/siglip-so400m-patch14-384"   # keep the HF id: LLaVA-NeXT treats a local path as a CLIP tower
# per model: number of frames, overwrite_config of load_pretrained_model, default newline mode of the compressed input
SPECS = {
    "vid": {"n_frames": 64, "nl": "frame",
            "overwrite": {"mm_spatial_pool_stride": 2, "mm_spatial_pool_mode": "average", "mm_newline_position": "grid",
                          "mm_pooling_position": "before", "delay_load": False}},
    "ov": {"n_frames": 32, "nl": "one",
           "overwrite": {"mm_spatial_pool_stride": 2, "mm_spatial_pool_mode": "bilinear",
                         "mm_newline_position": "one_token", "delay_load": False}},
}


def model_kind(model_path=None):
    k = os.environ.get("LLAVA_MODEL", "")
    if k:
        return k
    return "ov" if model_path and "onevision" in model_path.lower() else "vid"


SPEC = dict(SPECS[model_kind()], kind=model_kind())   # updated by load()


def default_path(kind=None):
    return MODEL_PATH_OV if (kind or model_kind()) == "ov" else MODEL_PATH


PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def load(model_path=None, device="cuda"):
    from llava.model.builder import load_pretrained_model
    model_path = model_path or default_path()
    kind = model_kind(model_path)
    SPEC.clear()
    SPEC.update(SPECS[kind], kind=kind)
    overwrite = dict(SPEC["overwrite"], mm_vision_tower=SIGLIP_PATH)
    print(f"[llava_backend] model={model_path} kind={kind} n_frames={SPEC['n_frames']} overwrite={overwrite}", flush=True)
    tok, model, image_processor, _ = load_pretrained_model(
        model_path, None, "llava_qwen", device_map=device, torch_dtype="bfloat16", attn_implementation="sdpa",
        overwrite_config=overwrite)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    return model, SimpleNamespace(tokenizer=tok, image_processor=image_processor)


def load_video(path, n=None):
    """= lmms-eval llava_vid.load_video(force_sample=True) / llava_onevision.load_video: n uniformly spaced frames."""
    n = n or SPEC["n_frames"]
    vr = VideoReader(path, ctx=cpu(0), num_threads=8)
    idx = np.linspace(0, len(vr) - 1, n, dtype=int).tolist()
    return vr.get_batch(idx).asnumpy()


@torch.no_grad()
def video_feats(model, proc, path, n_frames=None):
    frames = load_video(path, n_frames)
    pix = proc.image_processor.preprocess(frames, return_tensors="pt")["pixel_values"]
    m = model.get_model()
    pix = pix.to(model.device, dtype=torch.bfloat16)
    f = m.get_vision_tower()(pix)            # [T, 729, 1152]
    f = m.mm_projector(f)                    # [T, 729, D]
    f = model.get_2dPool(f, 2)               # [T, 169, D] average 2x2 (Video) | [T, 196, D] bilinear 27->14 (OV)
    T, N, D = f.shape
    H = W = int(round(N ** 0.5))
    assert H * W == N
    return f.reshape(T * N, D), T, H, W


def _embed_text(model, proc, text):
    ids = proc.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    return model.get_model().embed_tokens(ids)


def make_ctx(model, proc, feat, T, H, W, prompt):
    ctx = {"feat": feat, "T": T, "H": H, "W": W, "pre": _embed_text(model, proc, PREFIX),
           "newline": model.get_model().image_newline}
    ctx["txtnl"] = model.get_model().embed_tokens(torch.tensor([198], device=model.device))[0]   # text "\n" (UniComp)
    ctx["suf"] = _embed_text(model, proc, "\n" + prompt + SUFFIX)
    return ctx


def encode(model, proc, video_ele, prompt, device=None):
    feat, T, H, W = video_feats(model, proc, video_ele["video"], video_ele.get("max_frames") or SPEC["n_frames"])
    return make_ctx(model, proc, feat, T, H, W, prompt)


def visual_sequence(ctx, kept_idx, kept_embeds, return_pos=False):
    """Visual part of the LLM input: the "grid" layout when every token is kept, otherwise the kept tokens in their
    original order with the newline mode of ctx["nl"]. return_pos=True also returns the key of each entry (its
    position in the dense sequence), used only for ordering."""
    T, H, W = ctx["T"], ctx["H"], ctx["W"]
    N = H * W
    nl = ctx["newline"].to(kept_embeds.dtype)
    D = kept_embeds.shape[-1]
    nl_mode = ctx.get("nl") or (SPEC["nl"] if SPEC["nl"] == "one" else os.environ.get("LLAVA_NL", "frame"))
    if nl_mode == "one":
        # OneVision one_token: kept tokens in original order + one newline at the end (dense: 6272 + 1)
        order = torch.argsort(kept_idx)
        emb = torch.cat([kept_embeds[order], nl.view(1, D)], dim=0).unsqueeze(0)
        if return_pos:
            return emb, torch.cat([kept_idx[order], torch.tensor([T * N], device=kept_idx.device)])
        return emb
    if kept_idx.numel() == T * N:
        g = kept_embeds.view(T, H, W, D)
        g = torch.cat([g, nl.view(1, 1, 1, D).expand(T, H, 1, D)], dim=2)
        emb = g.reshape(1, T * H * (W + 1), D)
        if return_pos:
            return emb, torch.arange(T * H * (W + 1), device=kept_idx.device)
        return emb
    t = torch.div(kept_idx, N, rounding_mode="floor")
    if nl_mode == "row":
        # one newline after every row that keeps >= 1 token (rule of FastVID / HoliTom)
        # key_tok / key_nl = exact position in the dense grid sequence (N + H = H * (W + 1) per frame)
        r, c = torch.div(kept_idx % N, W, rounding_mode="floor"), kept_idx % W
        key_tok = t * (N + H) + r * (W + 1) + c
        rows = torch.unique(t * H + r)
        key_nl = torch.div(rows, H, rounding_mode="floor") * (N + H) + (rows % H) * (W + 1) + W
        emb = torch.cat([kept_embeds, nl.view(1, D).expand(rows.numel(), D)], dim=0)
        all_keys = torch.cat([key_tok, key_nl])
        order = torch.argsort(all_keys)
        if return_pos:
            return emb[order].unsqueeze(0), all_keys[order]
        return emb[order].unsqueeze(0)
    key_tok = t * (N + 1) + (kept_idx % N)
    key_nl = torch.arange(T, device=kept_idx.device) * (N + 1) + N
    if nl_mode in ("txt", "framek"):   # as the original UniComp: one newline after each frame that keeps a token
        if nl_mode == "txt":   # text token "\n" (id 198); framek: image_newline
            nl = ctx["txtnl"].to(kept_embeds.dtype)
        key_nl = torch.unique(t) * (N + 1) + N
    keys = torch.cat([key_tok, key_nl])
    emb = torch.cat([kept_embeds, nl.view(1, D).expand(key_nl.numel(), D)], dim=0)
    order = torch.argsort(keys)
    if return_pos:
        return emb[order].unsqueeze(0), keys[order]
    return emb[order].unsqueeze(0)


def caption_logits(model, ctx, kept_idx, kept_embeds, cap_ids, cap_embeds):
    """Logits at the caption positions (teacher forcing); lm_head only on the caption part."""
    vis = visual_sequence(ctx, kept_idx, kept_embeds)
    dt = ctx["pre"].dtype
    fe = torch.cat([ctx["pre"], vis.to(dt), ctx["suf"]], dim=1)
    P = fe.shape[1]
    L = cap_ids.shape[1]
    fe = torch.cat([fe, cap_embeds.to(dt)], dim=1)
    hs = model.get_model()(inputs_embeds=fe, return_dict=True).last_hidden_state
    return model.lm_head(hs[0, P - 1: P - 1 + L]).float()


def text_only_logp(model, proc, prompt, cap_ids):
    """log p(c_i | prompt, no video, c_<i): same chat frame as caption_logits without the visual part."""
    pre = _embed_text(model, proc, PREFIX)
    suf = _embed_text(model, proc, "\n" + prompt + SUFFIX)
    cap = model.get_model().embed_tokens(cap_ids).to(pre.dtype)
    P, L = pre.shape[1] + suf.shape[1], cap_ids.shape[1]
    hs = model.get_model()(inputs_embeds=torch.cat([pre, suf, cap], dim=1), return_dict=True).last_hidden_state
    return F.log_softmax(model.lm_head(hs[0, P - 1: P - 1 + L]).float(), -1).gather(1, cap_ids[0].unsqueeze(1)).squeeze(1)


LONG_SEQ = 16000   # longer inputs use the manual greedy loop below (64 frames ~ 11.6K tokens stay below)


@torch.no_grad()
def _greedy_last_logits(model, tok, fe, max_new_tokens):
    """Greedy decoding identical to generate(do_sample=False, num_beams=1), lm_head only on the last token."""
    base = model.get_model()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    out = base(inputs_embeds=fe, use_cache=True, return_dict=True)
    past = out.past_key_values
    # prefill: lm_head on the whole sequence in bf16 (same GEMM, hence same rounding, as generate()), then the last token
    try:
        lg = model.lm_head(out.last_hidden_state)[:, -1:].float()
    except torch.cuda.OutOfMemoryError:   # rare: not enough memory for full logits, use the last token only
        torch.cuda.empty_cache()
        lg = model.lm_head(out.last_hidden_state[:, -1:]).float()
    del out
    ids = []
    for _ in range(max_new_tokens):
        nxt = lg.argmax(-1)                                  # [1, 1]
        t = int(nxt)
        ids.append(t)
        if t == eos:
            break
        out = base(inputs_embeds=base.embed_tokens(nxt), past_key_values=past, use_cache=True, return_dict=True)
        past, lg = out.past_key_values, model.lm_head(out.last_hidden_state[:, -1:]).float()
    return tok.decode(ids, skip_special_tokens=True).strip()


@torch.no_grad()
def generate(model, proc, ctx, kept_idx, kept_embeds, max_new_tokens=16):
    vis = visual_sequence(ctx, kept_idx, kept_embeds)
    dt = ctx["pre"].dtype
    fe = torch.cat([ctx["pre"], vis.to(dt), ctx["suf"]], dim=1)
    am = torch.ones(fe.shape[:2], dtype=torch.long, device=fe.device)
    tok = proc.tokenizer
    if fe.shape[1] > LONG_SEQ:
        return _greedy_last_logits(model, tok, fe, max_new_tokens)
    from transformers import Qwen2ForCausalLM
    out = Qwen2ForCausalLM.generate(model, inputs_embeds=fe, attention_mask=am, max_new_tokens=max_new_tokens,
                                    do_sample=False, num_beams=1, use_cache=True,
                                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                                    eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.batch_decode(out, skip_special_tokens=True)[0].strip()


# ---- full UniComp on LLaVA: keys of the last ViT attention layer + global vector from the original SigLIP MAP head ----
_UC = {}


def unicomp_extras_enable(model, head_path=None):
    """Register hooks once: key = head-mean of k_proj in the last remaining self-attention [T, 729, 72]; hid = output of
    that layer (= hidden_states[-1] used by LLaVA). Head: post_layernorm + MAP head of the original SigLIP, removed by
    LLaVA and loaded from weights/siglip_head_so400m.pt (tools/extract_baseline_weights.py)."""
    if _UC:
        return
    vm = model.get_model().get_vision_tower().vision_tower.vision_model
    att = vm.encoder.layers[-1].self_attn

    def _hk(mod, args, kwargs, out):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        k = mod.k_proj(hs)
        B, L, _ = k.shape
        _UC["key"] = k.view(B, L, mod.num_heads, mod.head_dim).mean(2)

    att.register_forward_hook(_hk, with_kwargs=True)
    vm.encoder.layers[-1].register_forward_hook(lambda m, a, o: _UC.__setitem__("hid", o[0] if isinstance(o, tuple) else o))
    sd = torch.load(head_path or "weights/siglip_head_so400m.pt", map_location="cpu")
    D = 1152
    h = torch.nn.ModuleDict({"post_ln": torch.nn.LayerNorm(D, eps=1e-6), "ln": torch.nn.LayerNorm(D, eps=1e-6),
                             "att": torch.nn.MultiheadAttention(D, 16, batch_first=True),
                             "fc1": torch.nn.Linear(D, 4304), "fc2": torch.nn.Linear(4304, D)})
    h["post_ln"].load_state_dict({"weight": sd["post_layernorm.weight"], "bias": sd["post_layernorm.bias"]})
    h["ln"].load_state_dict({"weight": sd["head.layernorm.weight"], "bias": sd["head.layernorm.bias"]})
    h["att"].load_state_dict({k[len("head.attention."):]: v for k, v in sd.items() if k.startswith("head.attention.")})
    h["fc1"].load_state_dict({"weight": sd["head.mlp.fc1.weight"], "bias": sd["head.mlp.fc1.bias"]})
    h["fc2"].load_state_dict({"weight": sd["head.mlp.fc2.weight"], "bias": sd["head.mlp.fc2.bias"]})
    _UC["head"] = h.to(model.device).float().eval()
    _UC["probe"] = sd["head.probe"].to(model.device).float()


@torch.no_grad()
def unicomp_extras(model):
    """Call right after video_feats. Returns (key [T, N, 72] pooled like the features, global [T, 1152])."""
    key = model.get_2dPool(_UC["key"], 2)
    h = _UC["head"]
    x = h["post_ln"](_UC["hid"].float())
    p = _UC["probe"].expand(x.shape[0], -1, -1)
    y = h["att"](p, x, x, need_weights=False)[0]
    y = y + h["fc2"](F.gelu(h["fc1"](h["ln"](y)), approximate="tanh"))
    return key, y[:, 0]

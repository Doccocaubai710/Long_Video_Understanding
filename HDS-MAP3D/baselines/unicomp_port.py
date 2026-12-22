"""
UniComp (CVPR'26) in our evaluation setting.

Source: github.com/TimeMarker-LLM/UniComp, unicomp/llava_arch.py.
The three functions frame_group_fusion / token_allocation / spatial_dynamic_compression are copied VERBATIM (only
`self` removed); default hyperparameters of the authors: Uf=0.005, Uc=0.2, min_interval=int(1/r), fixed per ratio.

Differences from the original (stated in the paper):
 1. metric of SDC = features after the projector (the original uses the KEYS of the last ViT attention layer by
    default; their Table 9: "Last layer feats" VMME 58.4 vs keys 58.7). On LLaVA, key= / glob= give the full version.
 2. without glob, token_allocation has no global_metric (attention-pooling head of SigLIP, not part of LLaVA-OV)
    -> the fallback branch of the original code itself (feat.mean(dim=-1)).
 3. No text "\n" token after each frame: newlines follow the standard format of each backbone
    (handled by the evaluation scripts), as for every other baseline.
Returns (kept_idx [K] long, sorted, indices into T*N; kept_emb [K, D]) as the other ports.
Tokens of a fused frame group (FGF) take the position of the first frame of the group.
"""
import torch
import torch.nn as nn


# ====== BEGIN verbatim copy (unicomp/llava_arch.py), only `self` removed ======
def frame_group_fusion(feat, uniqueness=0.005, metric=None, min_interval=10000):
    dtype = feat.dtype
    feat = feat.to(torch.float32)
    metric = feat.mean(1)
    metric = nn.functional.normalize(metric, dim=-1)
    u = 1 - torch.cosine_similarity(metric[:, None, :], metric[None, :, :], dim=-1)
    new_feat = []
    num = 1
    selected_ids = [0]
    for i in range(1, feat.shape[0]):
        if u[i, selected_ids[-1]] <= uniqueness and num <= min_interval:
            num += 1
        else:
            new_feat.append(feat[i - num:i].sum(0) / num)
            num = 1
            selected_ids.append(i)

    new_feat.append(feat[feat.shape[0] - num:feat.shape[0]].sum(0) / num)
    feat = torch.stack(new_feat).to(dtype)
    selected_ids = torch.tensor(selected_ids)

    return feat, selected_ids


def token_allocation(feat, max_tokens=10000, max_token_per_item=256, global_metric=None):
    if global_metric is not None:
        num_frames = global_metric.shape[0]
        global_metric = torch.nn.functional.normalize(global_metric, p=2, dim=-1)
        sims = torch.cosine_similarity(global_metric[:, None, :], global_metric[None, :, :], dim=-1)
    else:
        feat = feat.clone().detach().to(torch.float32)
        num_frames = feat.shape[0]
        global_feat = feat.mean(dim=-1)  # b, dim
        global_feat = torch.nn.functional.normalize(global_feat, p=2, dim=-1)
        sims = torch.cosine_similarity(global_feat[:, None, :], global_feat[None, :, :], dim=-1)
        del feat

    sims = sims.mean(dim=-1)
    uniques = sims.mean() - sims
    uniques = uniques * (num_frames ** 0.5)

    max_token_per_item = min(max_token_per_item, max(1, int((max_tokens // num_frames) * 2)))

    tokens_per_frame = torch.tensor([max_token_per_item] * len(uniques)).to(uniques.device)
    if len(uniques) > max_tokens // max_token_per_item:
        normalized_similarities = torch.softmax(uniques, dim=-1)
        tokens_per_frame = torch.floor(normalized_similarities * max_tokens).int()
        mask = tokens_per_frame > max_token_per_item
        tokens_per_frame[mask] = max_token_per_item
        extra_tokens = max_tokens - tokens_per_frame.sum()
        extra_tokens = max(0, extra_tokens)
        pad_num = (~mask).sum()
        avg_pad_tokens = extra_tokens // pad_num
        while mask.sum() > 0 and avg_pad_tokens > 0:
            tokens_per_frame[~mask] += avg_pad_tokens
            mask = tokens_per_frame > max_token_per_item
            tokens_per_frame[mask] = max_token_per_item
            extra_tokens = max_tokens - tokens_per_frame.sum()
            extra_tokens = max(0, extra_tokens)
            pad_num = (~mask).sum()
            avg_pad_tokens = extra_tokens // pad_num
    return tokens_per_frame


def spatial_dynamic_compression_ids(feats, metric=None, tokens_per_frame=None, uniqueness=0.2):
    """= original spatial_dynamic_compression, but returns (merged feats, list of kept indices per frame)
    instead of inserting newline tokens (newlines are handled by the pipeline)."""
    all_selected_ids = []
    num_frames, num_tokens, feat_dim = feats.shape

    feats_copy = feats.clone().to(torch.float32)

    if metric is None:
        metric = feats
    feats_norm = torch.nn.functional.normalize(metric.detach().float(), p=2, dim=-1)
    sim_all = torch.matmul(feats_norm, feats_norm.transpose(1, 2))

    all_sim_avg = sim_all.mean(dim=-1)
    col_mask_all = 1 - sim_all < uniqueness

    unique_sorted_indices = torch.argsort(all_sim_avg, dim=-1, descending=False).to('cpu')

    for num in range(num_frames):
        sorted_indices = unique_sorted_indices[num]
        col_mask = col_mask_all[num].cpu()

        device = sorted_indices.device
        N = feats[num].shape[0]

        sorted_indices = sorted_indices.to(torch.long)
        col_mask_tensor = col_mask[sorted_indices][:, sorted_indices]
        col_mask_tensor = col_mask_tensor.to(torch.long)
        all_indices = torch.arange(N, device=device)

        causal_mask = (col_mask_tensor.bool() & torch.triu(torch.ones_like(col_mask_tensor), diagonal=1).bool())
        causal_mask_bool = causal_mask > 0
        mask = torch.ones_like(all_indices, dtype=torch.bool)

        keep_indices = torch.arange(N, device=device)
        while keep_indices.shape[0] != 0:
            mask[keep_indices] = True
            remove_indices = torch.where(causal_mask_bool[keep_indices].any(dim=0))[0]
            mask[remove_indices] = False
            rest_indices = all_indices[mask]
            rest_indices = torch.where(causal_mask_bool[rest_indices].any(dim=0))[0]
            remove_indices = torch.where(causal_mask_bool[remove_indices].any(dim=0))[0]
            keep_indices = remove_indices[~torch.isin(remove_indices, rest_indices)]

        all_indices = all_indices[mask]
        select_indices = sorted_indices[all_indices]

        mask_valid = (col_mask == 1).to(feats.device)
        gathered = feats_copy[num]
        if gathered.shape[0] ** 2 * gathered.shape[-1] * 4 <= 4 * 1024 ** 3:
            sum_feat = (gathered * mask_valid.unsqueeze(-1)).sum(1)
        else:  # high-resolution frame: the [N, N, D] tensor is too large; equivalent mask @ feat
            sum_feat = mask_valid.to(gathered.dtype) @ gathered
        counts = mask_valid.sum(1).clamp(min=1).unsqueeze(-1)
        fused_all = (sum_feat / counts).to(torch.float32)
        sel = select_indices.to(feats.device)
        feats[num][sel] = ((fused_all[sel] + feats_copy[num][sel]) / 2).to(feats.dtype)
        all_selected_ids.append(select_indices.tolist())
    selected_nums = torch.tensor([len(x) for x in all_selected_ids]).to(tokens_per_frame.device)

    if tokens_per_frame is not None:
        tokens_per_frame_tmp = tokens_per_frame.clone()
        if sum(selected_nums) > sum(tokens_per_frame):
            mask = selected_nums < tokens_per_frame_tmp
            remain_tokens = sum(tokens_per_frame) - sum(tokens_per_frame_tmp)
            remain_tokens += sum(tokens_per_frame_tmp[mask]) - sum(selected_nums[mask])
            if remain_tokens > 0:
                avg_tokens = remain_tokens // (~mask).sum()
                tokens_per_frame_tmp[~mask] += avg_tokens
        tokens_per_frame = tokens_per_frame_tmp

    out_ids = []
    for i in range(len(selected_nums)):
        select_indices = all_selected_ids[i]
        select_indices = select_indices[:int(tokens_per_frame[i])]
        select_indices.sort()
        out_ids.append(select_indices)
    del feats_copy
    return feats, out_ids
# ====== END verbatim copy ======


@torch.no_grad()
def unicomp_select(feat, T, N, ret, Uf=0.005, Uc=0.2, key=None, glob=None):
    """feat [T*N, D] (features after the projector + pooling of the backbone). Returns (kept_idx, kept_emb).
    key [T, N, dk] (last-layer ViT keys, pooled) and glob [T, Dg] (SigLIP MAP head): full version as the original;
    None = reduced port (metric = features, allocation by the fallback branch of the original code)."""
    x = feat.view(T, N, -1)
    min_interval = int(1 / ret)
    xg, starts = frame_group_fusion(x, uniqueness=Uf, min_interval=min_interval)
    if key is not None:   # as the original: key = key[selected_ids], frame_global_features[selected_ids]
        key = key[starts.to(key.device)]
    if glob is not None:
        glob = glob[starts.to(glob.device)]
    max_tokens = int(ret * T * N)
    if xg.shape[0] * N > max_tokens:
        tpf = token_allocation(xg, max_tokens=max_tokens, max_token_per_item=N, global_metric=glob)
        xg, ids = spatial_dynamic_compression_ids(xg.clone(), key, tpf, uniqueness=Uc)
    else:   # as the original: within budget, keep every token of the fused frames
        ids = [list(range(N)) for _ in range(xg.shape[0])]
    ki, ke = [], []
    for g, idx in enumerate(ids):
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=feat.device, dtype=torch.long)
        ki.append(int(starts[g]) * N + idx_t)
        ke.append(xg[g, idx_t])
    ki = torch.cat(ki)
    ke = torch.cat(ke).to(feat.dtype)
    o = torch.argsort(ki)   # positional order (ids order, the UniComp default)
    return ki[o], ke[o]

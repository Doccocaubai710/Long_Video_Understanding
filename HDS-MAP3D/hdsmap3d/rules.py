"""Training-free selection rules inside the same cuboids as Stage 1 (Supplementary Material, Section D)."""

import torch
import torch.nn.functional as F

from hdsmap3d.model import cuboid_layout, slide_stats


def rule_scores(X, H, W, rule):
    """Per-token score [T*N] of a fixed rule: 'norm' (largest norm) or 'var' (largest 3D variation)."""
    T, N, D = X.shape
    if rule == "norm":
        return X.norm(dim=-1).reshape(-1)
    if rule == "var":
        G = X.view(T, H, W, D)
        dt = torch.zeros(T, H, W, device=X.device)
        if T > 1:
            d = (G[1:] - G[:-1]).pow(2).sum(-1)
            dt[1:] += d
            dt[:-1] += d
            dt[1:-1] /= 2
        ds = torch.zeros(T, H, W, device=X.device)
        ds[:, :, :-1] += (G[:, :, 1:] - G[:, :, :-1]).pow(2).sum(-1)
        ds[:, :-1, :] += (G[:, 1:] - G[:, :-1]).pow(2).sum(-1)
        return (dt + ds).reshape(-1)
    raise ValueError(rule)


@torch.no_grad()
def rule_select(X, H, W, retention, rule):
    """One token per cuboid by a rule: center | medoid | norm | var. Returns sorted kept indices and stats."""
    T, N, D = X.shape
    box_idx, center, loc, box = cuboid_layout(T, H, W, max(1, int(retention * T * H * W)), X.device)
    valid = box_idx >= 0
    if rule == "center":
        j = center
    elif rule == "medoid":
        flat = F.normalize(X.reshape(T * N, D), dim=-1)
        Hb = flat[box_idx.clamp(min=0)] * valid.unsqueeze(-1)
        s = (Hb @ Hb.transpose(1, 2)).sum(-1)
        j = s.masked_fill(~valid, -1e9).argmax(-1)
    else:
        s = rule_scores(X, H, W, rule)[box_idx.clamp(min=0)]
        j = s.masked_fill(~valid, -1e9).argmax(-1)
    kept = box_idx.gather(1, j.unsqueeze(1)).squeeze(1)
    kept, _ = kept.sort()
    return kept, slide_stats(j, center, loc, box)

"""HDS-MAP3D compressor.

Stage 1, HDS (Hierarchical 3D Discrete Sliding): the token grid [T, H, W] is tiled with K non-overlapping
cuboids and one native token is kept per cuboid. A learned scorer, minus a learned centre penalty, picks the
token; the forward pass takes the hard arg-max and the backward pass uses a straight-through softmax.

Stage 2, MAP (Manifold-Anchored Perceiver): each kept token (anchor) reads its 3D neighbourhood, kept and
dropped tokens alike, through biased cross-attention, and adds a scaled correction:
    z_k = u_k + s(r) * Delta_k,   s(r) = (1 - r) * alpha   (alpha: one learned scalar, ~1.00 after training).
At inference the correction can be damped further with `res_scale` (0.25 for r >= 25% in the paper).

Parameter names follow the released checkpoints, so `load_policy` loads them unchanged.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_GRID = 64            # max rows / columns of the token grid in one temporal unit
_CHUNK_EL = 1 << 29      # max attention-mask elements per chunk at inference (see AnchoredResampler.forward)


def uniform_indices(n_total, retention, device):
    """Uniform sampling baseline: K = int(r * n_total) evenly spaced indices."""
    K = max(1, int(retention * n_total))
    idx = torch.linspace(0, n_total - 1, K, device=device).round().long()
    return torch.unique(idx, sorted=True)


# ----------------------------------------------------------------------------------------------------------------
# Stage 1: cuboid partition and learned selection
# ----------------------------------------------------------------------------------------------------------------

def choose_box(T, H, W, K):
    """Smallest cuboid (st, sy, sx) that yields at least K cuboids; ties favour balanced cuboids."""
    best = None
    for st in range(1, min(T, 16) + 1):
        for sy in range(1, min(H, 8) + 1):
            for sx in range(1, min(W, 8) + 1):
                kb = math.ceil(T / st) * math.ceil(H / sy) * math.ceil(W / sx)
                if kb < K:
                    continue
                key = (kb, max(st, sy, sx), abs(sy - sx))
                if best is None or key < best[0]:
                    best = (key, (st, sy, sx))
    return best[1] if best else (1, 1, 1)


def cuboid_layout(T, H, W, K, device):
    """K cuboids over the grid.

    Returns box_idx [K, S] (flat token index in T*H*W, -1 outside the video), center [K] (index of the cuboid
    centre among its S candidates), loc [S, 3] (local offsets) and the cuboid size (st, sy, sx).
    Surplus cuboids are dropped at evenly spaced indices.
    """
    N = H * W
    st, sy, sx = choose_box(T, H, W, K)
    Kt, Ky, Kx = math.ceil(T / st), math.ceil(H / sy), math.ceil(W / sx)
    lt, ly, lx = torch.meshgrid(torch.arange(0, st, device=device), torch.arange(0, sy, device=device),
                                torch.arange(0, sx, device=device), indexing="ij")
    loc = torch.stack([lt.reshape(-1), ly.reshape(-1), lx.reshape(-1)], 1)                  # [S, 3]
    bt, by, bx = torch.meshgrid(torch.arange(Kt, device=device), torch.arange(Ky, device=device),
                                torch.arange(Kx, device=device), indexing="ij")
    base = torch.stack([bt.reshape(-1) * st, by.reshape(-1) * sy, bx.reshape(-1) * sx], 1)  # [Kb, 3]
    pos = base.unsqueeze(1) + loc.unsqueeze(0)                                              # [Kb, S, 3]
    valid = (pos >= 0).all(-1) & (pos[..., 0] < T) & (pos[..., 1] < H) & (pos[..., 2] < W)
    box_idx = torch.where(valid, pos[..., 0] * N + pos[..., 1] * W + pos[..., 2],
                          torch.full_like(valid, -1, dtype=torch.long))
    ext = torch.stack([(T - base[:, 0]).clamp(max=st), (H - base[:, 1]).clamp(max=sy), (W - base[:, 2]).clamp(max=sx)], 1)
    c = ext // 2                                                                             # centre of the clipped cuboid
    center = c[:, 0] * (sy * sx) + c[:, 1] * sx + c[:, 2]
    if box_idx.shape[0] > K:
        keep = torch.unique(torch.linspace(0, box_idx.shape[0] - 1, K, device=device).round().long())
        box_idx, center = box_idx[keep], center[keep]
    return box_idx, center, loc, (st, sy, sx)


def slide_stats(j, center, loc, box):
    """Diagnostics: fraction of cuboids whose pick left the centre, and the mean temporal / spatial move."""
    lj, lc = loc[j].float(), loc[center].float()
    return {"hop_rate": float((j != center).float().mean()), "move_t": float((lj[:, 0] - lc[:, 0]).abs().mean()),
            "move_s": float(((lj[:, 1:] - lc[:, 1:]) ** 2).sum(-1).sqrt().mean()), "box": "x".join(map(str, box))}


def _inv_softplus(v):
    return math.log(math.expm1(v))


class CuboidSlider(nn.Module):
    """Stage 1: one token per cuboid, chosen by a learned score minus a learned centre penalty (Eq. 2-3)."""

    def __init__(self, dim, mid_ratio=0.25, lambda_init=0.5, geo_ref=0):
        super().__init__()
        # geo_ref > 0: reference grid of geo_ref tokens per unit. A video with N tokens per unit keeps
        # round(N / geo_ref) tokens per (proportionally larger) cuboid, so a cuboid covers the same image area
        # at any resolution (Qwen2.5-VL: geo_ref = 252 = 12 x 21, i.e. one token per cuboid at 16K tokens).
        self.geo_ref = geo_ref
        self.last_box = None
        mid = int(dim * mid_ratio)
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, mid, bias=False)
        self.conv = nn.Conv3d(mid, mid, 3, padding=1, groups=mid)
        self.score = nn.Sequential(nn.Linear(mid + dim, mid), nn.GELU(), nn.Linear(mid, 1))
        nn.init.zeros_(self.score[-1].weight)       # step 0 picks the centre of every cuboid
        nn.init.zeros_(self.score[-1].bias)
        self.lam_t = nn.Parameter(torch.tensor(_inv_softplus(lambda_init)))   # temporal centre penalty
        self.lam_s = nn.Parameter(torch.tensor(_inv_softplus(lambda_init)))   # spatial centre penalty

    def k_for(self, N):
        return max(1, round(N / self.geo_ref)) if self.geo_ref else 1

    def _lams(self):
        return F.softplus(self.lam_t), F.softplus(self.lam_s)

    def _features(self, X, H, W):
        T, N, D = X.shape
        flat = X.reshape(T * N, D)
        hn = self.norm(flat)
        g = self.down(hn).view(T, H, W, -1).permute(3, 0, 1, 2).unsqueeze(0)
        g = F.gelu(self.conv(g))[0].permute(1, 2, 3, 0).reshape(T * N, -1)                  # 3D context feature
        return flat, hn, g

    def _choose(self, flat, hn, g, box_idx, center, loc, box, tau, k=1):
        """Straight-through choice inside each cuboid. Returns kept [K'] (unsorted), anchors [K', D], j, probs."""
        valid = box_idx >= 0
        bi = box_idx.clamp(min=0)
        ci = box_idx.gather(1, center.unsqueeze(1)).squeeze(1)
        hc = hn[ci]                                                                          # centre tokens [K, D]
        # score(cat[g, hn - hc]) with the first layer split, so that no [K, S, mid + D] tensor is built
        lin, mid = self.score[0], g.shape[-1]
        a = g @ lin.weight[:, :mid].t() + hn @ lin.weight[:, mid:].t() + lin.bias            # [T*N, mid]
        h1 = a[bi] - (hc @ lin.weight[:, mid:].t()).unsqueeze(1)                             # [K, S, mid]
        raw = self.score[2](self.score[1](h1)).squeeze(-1)                                   # [K, S]
        st, sy, sx = box
        lc = loc[center].float()
        lf = loc.float().unsqueeze(0)
        pt = ((lf[..., 0] - lc[:, :1]) / max(1, st)) ** 2
        ps = ((lf[..., 1] - lc[:, 1:2]) ** 2 + (lf[..., 2] - lc[:, 2:3]) ** 2) / max(1, sy * sy + sx * sx)
        lam_t, lam_s = self._lams()
        logits = raw - lam_t * pt - lam_s * ps
        logits = logits.masked_fill(~valid, -1e9)
        probs = F.softmax(logits / tau, dim=-1)
        j = logits.argmax(-1)
        hard = F.one_hot(j, probs.shape[-1]).to(probs.dtype)
        w = hard + probs - probs.detach()                    # forward: one-hot, backward: softmax
        anchors = (w.unsqueeze(-1) * flat[bi]).sum(1)        # [K, D], equal to the selected native tokens
        kept = box_idx.gather(1, j.unsqueeze(1)).squeeze(1)
        if k > 1:   # geo_ref at higher resolution: pick k distinct tokens per (larger) cuboid
            ks, an, lg, taken = [kept], [anchors], logits, hard.bool()
            for _ in range(k - 1):
                lg = lg.masked_fill(taken, -1e9)
                ok = lg.max(-1).values > -1e8
                p2 = F.softmax(lg / tau, dim=-1)
                j2 = lg.argmax(-1)
                h2 = F.one_hot(j2, p2.shape[-1]).to(p2.dtype)
                w2 = h2 + p2 - p2.detach()
                ks.append(box_idx.gather(1, j2.unsqueeze(1)).squeeze(1)[ok])
                an.append((w2.unsqueeze(-1) * flat[bi]).sum(1)[ok])
                taken = taken | h2.bool()
            kept, anchors = torch.cat(ks), torch.cat(an)
        return kept, anchors, j, probs

    def forward(self, X, H, W, retention, tau=1.0):
        T, N, D = X.shape
        K = max(1, int(retention * T * H * W))
        k = self.k_for(N)
        box_idx, center, loc, box = cuboid_layout(T, H, W, math.ceil(K / k), X.device)
        self.last_box = (box, k)
        flat, hn, g = self._features(X, H, W)
        kept, anchors, j, probs = self._choose(flat, hn, g, box_idx, center, loc, box, tau, k)
        if kept.numel() > K:
            kept, anchors = kept[:K], anchors[:K]
        order = kept.argsort()
        st_ = slide_stats(j, center, loc, box)
        st_["entropy"] = float(-(probs.detach() * (probs.detach() + 1e-12).log()).sum(-1).mean())
        lt, ls = self._lams()
        st_["lam_t"], st_["lam_s"] = float(lt.detach()), float(ls.detach())
        return kept[order], anchors[order], st_


# ----------------------------------------------------------------------------------------------------------------
# Stage 2: Manifold-Anchored Perceiver
# ----------------------------------------------------------------------------------------------------------------

class AnchoredResampler(nn.Module):
    """Stage 2 (MAP). Each anchor attends to all tokens of the 2w+1 temporal units around it, with an additive
    ellipsoidal bias (Eq. 4) whose centre and widths are predicted per anchor by a small 3D adapter."""

    def __init__(self, dim, d_model=1024, num_layers=2, num_heads=8, window=3, ffn_mult=4, gamma=1.0,
                 deform_ratio=0.25, geo_ref=0, **unused):
        super().__init__()
        # Keys of older configs (bias3d, deform, self_mask, gate, view, anchor_skip, ...) are accepted and ignored:
        # the released checkpoints all use the setting implemented here.
        self.dim, self.d_model, self.num_layers, self.num_heads, self.window = dim, d_model, num_layers, num_heads, window
        self.gamma, self.deform_ratio, self.geo_ref = gamma, deform_ratio, geo_ref
        self.gate_scale = nn.Parameter(torch.ones(1))        # alpha in s(r) = (1 - r) * alpha
        mid = int(dim * deform_ratio)                        # 3D adapter: offset o_k, widths sigma_k and a query update
        self.ad_norm = nn.LayerNorm(dim)
        self.ad_down = nn.Linear(dim, mid)
        self.ad_conv = nn.Conv3d(mid, mid, 3, padding=1, groups=mid)
        self.ad_geo = nn.Linear(mid, 5)
        self.ad_dq = nn.Linear(mid, d_model)
        for m in (self.ad_geo, self.ad_dq):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.ln_in = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, d_model)
        self.kv_proj = nn.Linear(dim, d_model)
        self.row_emb = nn.Embedding(MAX_GRID, d_model)
        self.col_emb = nn.Embedding(MAX_GRID, d_model)
        self.dt_emb = nn.Embedding(2 * window + 1, d_model)
        for emb in (self.row_emb, self.col_emb, self.dt_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.self_attns = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, batch_first=True) for _ in range(num_layers)])
        self.cross_attns = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, batch_first=True) for _ in range(num_layers)])
        self.ln_s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ln_c = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ln_f = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model * ffn_mult), nn.GELU(), nn.Linear(d_model * ffn_mult, d_model))
            for _ in range(num_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, dim)
        nn.init.zeros_(self.out.weight)                      # Delta = 0 at initialisation: Stage 2 starts as the identity
        nn.init.zeros_(self.out.bias)

    def config(self):
        return {"dim": self.dim, "d_model": self.d_model, "num_layers": self.num_layers, "num_heads": self.num_heads,
                "window": self.window, "gamma": self.gamma, "deform_ratio": self.deform_ratio, "geo_ref": self.geo_ref}

    def forward(self, X, kept_idx, H, W, anchors, retention):
        """X [T, N, D] (float32), kept_idx sorted flat indices, anchors [K, D] from Stage 1.
        Returns (Z [K, D], layout)."""
        T, N, D = X.shape
        dev = X.device
        flat = X.reshape(T * N, D)
        q_src = anchors.detach()                             # queries do not back-propagate into Stage 1
        t_of = kept_idx // N
        n_of = kept_idx % N
        r_of = (n_of // W).clamp(max=MAX_GRID - 1)
        c_of = (n_of % W).clamp(max=MAX_GRID - 1)
        counts = torch.bincount(t_of, minlength=T)           # queries laid out per temporal unit: [T, Qmax]
        first = torch.cumsum(counts, 0) - counts
        pos = torch.arange(kept_idx.numel(), device=dev) - first[t_of]
        Qmax = int(counts.max().item())
        q_valid = torch.zeros(T, Qmax, dtype=torch.bool, device=dev)
        q_valid[t_of, pos] = True

        w = self.window
        rows = (torch.arange(N, device=dev) // W).clamp(max=MAX_GRID - 1)
        cols = (torch.arange(N, device=dev) % W).clamp(max=MAX_GRID - 1)
        kv = self.kv_proj(self.ln_in(flat)).view(T, N, -1) + (self.row_emb(rows) + self.col_emb(cols)).unsqueeze(0)
        kv_parts, mask_parts = [], []
        for k, dt in enumerate(range(-w, w + 1)):
            src = torch.arange(T, device=dev) + dt
            ok = (src >= 0) & (src < T)
            kv_parts.append(kv[src.clamp(0, T - 1)] + self.dt_emb.weight[k])
            mask_parts.append((~ok).unsqueeze(1).expand(T, N))
        kvw = torch.cat(kv_parts, dim=1)                     # [T, (2w+1)N, d]
        kpm = torch.cat(mask_parts, dim=1)                   # True = outside the video

        q_flat = self.q_proj(self.ln_in(q_src)) + self.row_emb(r_of) + self.col_emb(c_of) + self.dt_emb.weight[w]
        # 3D adapter: offset (dt, dy, dx) of the ellipsoid centre and log-scales (temporal, spatial)
        g = self.ad_down(self.ad_norm(flat)).view(T, H, W, -1).permute(3, 0, 1, 2).unsqueeze(0)
        g = F.gelu(self.ad_conv(g))[0].permute(1, 2, 3, 0).reshape(T * N, -1)[kept_idx]
        geo = self.ad_geo(g)
        off = torch.stack([w * torch.tanh(geo[:, 0]), 3.0 * torch.tanh(geo[:, 1]), 3.0 * torch.tanh(geo[:, 2])], 1)
        lsc = geo[:, 3:5].clamp(-2.0, 2.0)
        q_flat = q_flat + self.ad_dq(g)
        # ellipsoid bias b_k (Eq. 4); base radius (1/r)^(1/3) per axis, distances in units of the reference grid
        S1 = (float(T * N) / kept_idx.numel()) ** (1.0 / 3.0)
        sg = (self.geo_ref / N) ** 0.5 if self.geo_ref else 1.0
        kdt = torch.arange(-w, w + 1, device=dev).float().repeat_interleave(N)
        krow = (torch.arange(N, device=dev) // W).float().repeat(2 * w + 1) * sg
        kcol = (torch.arange(N, device=dev) % W).float().repeat(2 * w + 1) * sg
        qr, qc = (n_of // W).float() * sg, (n_of % W).float() * sg
        dy = krow.unsqueeze(0) - qr.unsqueeze(1) - off[:, 1:2]
        dx = kcol.unsqueeze(0) - qc.unsqueeze(1) - off[:, 2:3]
        st, ss = S1 * torch.exp(lsc[:, 0]), S1 * torch.exp(lsc[:, 1])
        bs = (dy ** 2 + dx ** 2) / ss.unsqueeze(1) ** 2
        bt = ((kdt.unsqueeze(0) - off[:, :1]) / st.unsqueeze(1)) ** 2
        b = -self.gamma * (bt + bs)                                                          # [K, L]
        bias = b.new_zeros(T, Qmax, b.shape[1])
        bias[t_of, pos] = b
        bias = bias.masked_fill(kpm.unsqueeze(1), float("-inf"))
        bias[t_of, pos, w * N + n_of] = float("-inf")       # an anchor does not attend to itself
        q = q_flat.new_zeros(T, Qmax, q_flat.shape[-1])
        q[t_of, pos] = q_flat
        q_pad = ~q_valid
        # Temporal units are independent (self-attention within a unit, cross-attention per unit), so splitting
        # along T is exact. We split only without gradients and when the mask is very large.
        L = kvw.shape[1]
        n_el = T * self.num_heads * Qmax * L
        if torch.is_grad_enabled() or n_el <= _CHUNK_EL:
            chunks = [(0, T)]
        else:
            step = max(1, int(T * _CHUNK_EL // n_el))
            chunks = [(a, min(T, a + step)) for a in range(0, T, step)]
        outs = [self._layers(q[a:b_], kvw[a:b_], q_pad[a:b_], bias[a:b_]) for a, b_ in chunks]
        q = outs[0] if len(outs) == 1 else torch.cat(outs, 0)
        delta = self.out(self.ln_out(q))[t_of, pos]
        r = 0.0 if retention is None else float(retention)
        delta = delta * ((1.0 - r) * self.gate_scale)       # s(r) = (1 - r) * alpha
        Z = anchors + delta
        layout = {"t_of": t_of, "pos": pos, "Qmax": Qmax, "q_valid": q_valid, "anchors": anchors}
        return Z, layout

    def _layers(self, q, kvw, q_pad, bias):
        attn_mask = bias.repeat_interleave(self.num_heads, dim=0)                            # [t*heads, Qmax, L]
        for sa, ca, ln_s, ln_c, ln_f, ffn in zip(self.self_attns, self.cross_attns, self.ln_s, self.ln_c, self.ln_f, self.ffns):
            h = ln_s(q)
            q = q + sa(h, h, h, key_padding_mask=q_pad, need_weights=False)[0]
            h = ln_c(q)
            q = q + ca(h, kvw, kvw, attn_mask=attn_mask, need_weights=False, average_attn_weights=True)[0]
            q = q + ffn(ln_f(q))
        return q


# ----------------------------------------------------------------------------------------------------------------
# Full compressor
# ----------------------------------------------------------------------------------------------------------------

def unit_layout(kept_idx, anchors, T, N):
    """Layout of AnchoredResampler.forward, for the Stage-1-only path."""
    t_of = kept_idx // N
    counts = torch.bincount(t_of, minlength=T)
    first = torch.cumsum(counts, 0) - counts
    pos = torch.arange(kept_idx.numel(), device=kept_idx.device) - first[t_of]
    Qmax = int(counts.max().item())
    q_valid = torch.zeros(T, Qmax, dtype=torch.bool, device=kept_idx.device)
    q_valid[t_of, pos] = True
    return {"t_of": t_of, "pos": pos, "Qmax": Qmax, "q_valid": q_valid, "anchors": anchors}


class HDSPolicy(nn.Module):
    """Stage 1 (`slider`) followed by Stage 2 (`stage2`). One instance serves every retention ratio."""

    def __init__(self, dim, mid_ratio=0.25, lambda_init=0.5, stage2=None, geo_ref=0, **unused):
        super().__init__()
        self.dim, self.mid_ratio, self.lambda_init, self.geo_ref = dim, mid_ratio, lambda_init, geo_ref
        self.slider = CuboidSlider(dim, mid_ratio, lambda_init, geo_ref)
        self.stage2 = AnchoredResampler(**stage2) if stage2 else None
        self.res_scale = 1.0     # inference-time damping of the Stage-2 correction (0 = Stage 1 only)

    def config(self):
        return {"hds": True, "dim": self.dim, "mid_ratio": self.mid_ratio, "lambda_init": self.lambda_init,
                "stage2": self.stage2.config() if self.stage2 is not None else None, "geo_ref": self.geo_ref}

    def forward(self, X, H, W, retention, tau=1.0, use_stage2=True):
        """X [T, N, D] float32 (N = H * W). Returns (Z [K, D], layout with 'kept_idx', stats).
        The kept tokens are in their original (sorted) order."""
        T, N, D = X.shape
        kept, anchors, stats = self.slider(X, H, W, retention, tau)
        if self.stage2 is not None and use_stage2:
            Z, layout = self.stage2(X, kept, H, W, anchors=anchors, retention=retention)
            rs = self.res_scale
            if rs != 1.0:
                Z = anchors + rs * (Z - anchors)
            stats["raer"] = float((Z - anchors).norm(dim=-1).mean() / anchors.norm(dim=-1).mean())
        else:
            Z, layout = anchors, unit_layout(kept, anchors, T, N)
        layout["kept_idx"] = kept
        return Z, layout, stats


def load_policy(path, device):
    """Load a checkpoint. `path#rscale=S` sets the inference damping of Stage 2 (S = 0: Stage 1 only)."""
    path, _, opt = path.partition("#")
    ckpt = torch.load(path, map_location=device)
    cfg = dict(ckpt["config"])
    cfg.pop("hds", None)
    m = HDSPolicy(**cfg).to(device).float()
    m.load_state_dict(ckpt["state_dict"])
    if opt:
        key, _, val = opt.partition("=")
        assert key == "rscale", f"unknown option {opt!r}"
        m.res_scale = float(val)
    return m, ckpt


# ----------------------------------------------------------------------------------------------------------------
# Optional auxiliary term (--w_dpp, off by default and not used in the paper): output tokens of a unit no less diverse than its anchors
# ----------------------------------------------------------------------------------------------------------------

def _pad_units(tok, layout, T):
    out = tok.new_zeros(T, layout["Qmax"], tok.shape[-1])
    out[layout["t_of"], layout["pos"]] = tok
    return out


def _logdet_units(tok, layout, T, delta=1e-3):
    P = F.normalize(_pad_units(tok, layout, T), dim=-1)
    G = P @ P.transpose(1, 2)
    valid = layout["q_valid"]
    eye = torch.eye(G.shape[-1], device=G.device).unsqueeze(0)
    pair = (valid.unsqueeze(1) & valid.unsqueeze(2)).float()
    G = G * pair + eye * (1.0 - valid.float()).unsqueeze(-1)
    L = torch.linalg.cholesky(G.double() + delta * eye.double())
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1).float()             # [T]


def dpp_hinge_loss(Z, layout, T):
    """Hinge on the log-determinant of the per-unit Gram matrix: penalise only when the output tokens are less
    diverse than the anchors they start from."""
    with torch.no_grad():
        ref = _logdet_units(layout["anchors"], layout, T)
    cur = _logdet_units(Z, layout, T)
    return F.relu(ref - cur).mean() / layout["Qmax"]

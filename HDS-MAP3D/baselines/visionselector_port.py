"""
VisionSelector for Qwen2.5-VL-7B in our evaluation setting.

Source: github.com/JulietChoo/VisionSelector,
  qwen-vl-finetune/compression_method/selector_scorer.py (TransformerScorer)
  qwen-evaluation/token_compression/selector_model.py (inference: hard top-k on the score, re-sorted, original M-RoPE
  positions kept).
Scorer weights: the released checkpoint JulietChoo/VisionSelector-Qwen2.5-VL-7B (frozen backbone; only
visual.importance_scorer.* is extracted to weights/visionselector/scorer_qwen25vl7b.pt by
tools/extract_baseline_weights.py). Trained by the authors on images with a 20% budget.

score_i = mean_j (q_i . k_j) / sqrt(d)  ==  q_i . mean_j(k_j) / sqrt(d)  (exact identity, avoids the N x N matrix).
Input = features after the merger (as the authors' vision tower with the scorer, after the reverse window index).
"""
import torch
import torch.nn as nn

_DEF = "weights/visionselector/scorer_qwen25vl7b.pt"


class TransformerScorer(nn.Module):
    def __init__(self, in_features=3584, hidden_dim=1792):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

    def forward(self, x):   # x [N, D] -> [N]
        k = self.k_proj(x)
        q = self.q_proj(x)
        return (q @ k.mean(0)) / (self.hidden_dim ** 0.5)


def load_scorer(path=_DEF, device="cuda"):
    sc = TransformerScorer()
    sc.load_state_dict(torch.load(path, map_location="cpu"))
    return sc.to(device=device, dtype=torch.float32).eval()


@torch.no_grad()
def visionselector_select(scorer, feat, ret):
    """feat [M, D]. As the original: dominant_num = max(1, int(M * budget)), top-k, sorted."""
    s = scorer(feat.float())
    k = max(1, int(feat.shape[0] * ret))
    ki = s.topk(k).indices.sort().values
    return ki, feat[ki]

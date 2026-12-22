"""
DyCoke, TTM stage only (Temporal Token Merging, before the LLM), for Qwen2.5-VL.

Source: github.com/KD-TAO/DyCoke (commit dd74634), llava/model/llava_arch.py::dycole_ttm (lines 35-91).
The official code supports LLaVA-OneVision only. The function below follows dycole_ttm and carries a parallel list of
indices so that the kept tokens are known (the original returns features only). Differences: cosine similarities in
float32; with <= 4 units the "odd" loop is skipped (the original fails on torch.stack([])).
The second stage of DyCoke (dynamic KV-cache pruning at LLM layer 3) is NOT run: it depends on the attention while
answering, hence on the question, and does not share the token-budget definition of the other methods.
TTM: each group of 4 units keeps one full unit + 3 units with (1-k) of their tokens -> retention ~ (1 + 3(1-k))/4,
at least ~25% (k = 1).
"""
import torch


def k_for_retention(r):
    """dycoke_k giving a retention ratio ~ r (r >= 0.25)."""
    return min(1.0, max(0.0, 1.0 - (4.0 * r - 1.0) / 3.0))


@torch.no_grad()
def dycoke_ttm_select(video_embeds, video_grid_thw, merging_ratio):
    num_frames = int(video_grid_thw[0, 0])
    num_tokens_per_frame = video_embeds.shape[0] // num_frames
    image_feature = video_embeds.float()
    all_idx = torch.arange(video_embeds.shape[0], device=video_embeds.device)
    merging_ratio = 1 - merging_ratio
    # Calculate similarities between adjacent even frames
    similarities = []
    for i in range(0, num_frames - 1, 2):
        frame1_tokens = image_feature[i * num_tokens_per_frame: (i + 1) * num_tokens_per_frame]
        frame2_tokens = image_feature[(i + 1) * num_tokens_per_frame: (i + 2) * num_tokens_per_frame]
        frame1_norm = torch.nn.functional.normalize(frame1_tokens, p=2, dim=1)
        frame2_norm = torch.nn.functional.normalize(frame2_tokens, p=2, dim=1)
        similarity = torch.nn.functional.cosine_similarity(frame1_norm, frame2_norm, dim=1)
        similarities.append(similarity)
    similarities = torch.stack(similarities)

    # Process even frames
    modified_idx = []
    for i in range(0, num_frames - 1, 2):
        avg_similarity = similarities[i // 2]
        num_tokens_to_keep = int(merging_ratio * num_tokens_per_frame)
        tokens_to_keep = avg_similarity.topk(num_tokens_to_keep, largest=False).indices
        modified_idx.append(all_idx[i * num_tokens_per_frame: (i + 1) * num_tokens_per_frame])
        modified_idx.append(all_idx[(i + 1) * num_tokens_per_frame: (i + 2) * num_tokens_per_frame][tokens_to_keep])

    # Process odd frames
    odd_similarities = []
    for i in range(0, num_frames - 4, 4):
        frame1_tokens = image_feature[i * num_tokens_per_frame: (i + 1) * num_tokens_per_frame]
        frame2_tokens = image_feature[(i + 2) * num_tokens_per_frame: (i + 3) * num_tokens_per_frame]
        similarity = torch.nn.functional.cosine_similarity(frame1_tokens, frame2_tokens, dim=1)
        odd_similarities.append(similarity)
    for i in range(0, num_frames - 4, 4):
        avg_similarity = odd_similarities[i // 4]
        num_tokens_to_keep = int(merging_ratio * num_tokens_per_frame)
        tokens_to_keep = avg_similarity.topk(num_tokens_to_keep, largest=False).indices
        modified_idx[i] = all_idx[i * num_tokens_per_frame: (i + 1) * num_tokens_per_frame]
        modified_idx[i + 2] = all_idx[(i + 2) * num_tokens_per_frame: (i + 3) * num_tokens_per_frame][tokens_to_keep]

    keep = torch.sort(torch.cat(modified_idx, dim=0)).values
    return keep, video_embeds[keep], {"mode": "dycoke_ttm", "dycoke_k": 1 - merging_ratio,
                                      "frames_used": 2 * len(similarities), "num_frames": num_frames}

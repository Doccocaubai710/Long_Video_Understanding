"""Qwen2.5-VL input helpers shared by evaluation and training (lmms-eval prompts, pruned input sequences)."""
import json
import os

MIN_PIXELS = 16 * 28 * 28
SYSTEM_PROMPT = "You are a helpful assistant."

VIDEOMME_OPTION_PROMPT = (
    "Select the best answer to the following multiple-choice question "
    "based on the video and the subtitles. Respond with only the letter "
    "(A, B, C, or D) of the correct option."
)
VIDEOMME_POST_PROMPT = "\nAnswer with the option's letter from the given choices directly."


def load_answered_ids(output_path):
    answered_ids = set()
    if not os.path.exists(output_path):
        return answered_ids
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            answer_id = data.get("id", data.get("question_id"))
            if answer_id is not None:
                answered_ids.add(str(answer_id))
    return answered_ids


def build_messages(video_path, question, candidates, max_pixels):
    option_block = "\n".join(candidates)
    text = f"{VIDEOMME_OPTION_PROMPT}\n{question}\n{option_block}\n{VIDEOMME_POST_PROMPT}"
    if os.environ.get("PROMPT_STYLE") == "lmms_mlvu" and candidates:
        # prompt of lmms-eval mlvu_dev (utils.mlvu_doc_to_text): question + "(A) ..." + "Best option: ("
        opts = "".join(f"({'ABCD'[i]}) {c.split('. ', 1)[1] if c[1:3] == '. ' else c}\n" for i, c in enumerate(candidates))
        text = "\n" + f"{question}\n{opts}" + "\nOnly give the best option.\n" + "\n" + "Best option: ("
    if os.environ.get("PROMPT_STYLE") == "lmms_ego" and candidates:   # EgoSchema / MVBench: answer with the letter
        text = f"{question}\n" + "\n".join(candidates) + "\nAnswer with the option's letter from the given choices directly."
    content = [
        {"type": "video", "video": video_path, "max_pixels": max_pixels, "min_pixels": MIN_PIXELS},
        {"type": "text", "text": text},
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_pruned_sequence(full_embeds, inputs, video_token_id, video_positions_in_seq,
                           position_ids, kept_indices, kept_embeds):
    """Input sequence with only the kept visual tokens: the model computes the M-RoPE position ids of the FULL sequence
    (get_rope_index) and the rows of the kept video tokens are gathered, so every kept token keeps its original
    (t, h, w) position. kept_embeds replace the video embeddings in their original order. Also returns the positions of
    the kept video tokens within the pruned sequence."""
    video_mask = (inputs["input_ids"][0] == video_token_id)
    keep_seq_pos = video_positions_in_seq[kept_indices]
    drop_mask = video_mask.clone()
    drop_mask[keep_seq_pos] = False
    final_seq_mask = ~drop_mask

    final_embeds = full_embeds[0][final_seq_mask].unsqueeze(0)
    final_embeds = final_embeds.masked_scatter(
        (inputs["input_ids"][0][final_seq_mask] == video_token_id).unsqueeze(0).unsqueeze(-1),
        kept_embeds.to(final_embeds.dtype),
    )
    final_position_ids = position_ids[:, :, final_seq_mask]
    final_attention_mask = inputs["attention_mask"][0][final_seq_mask].unsqueeze(0)
    video_positions_in_pruned = (
        inputs["input_ids"][0][final_seq_mask] == video_token_id
    ).nonzero(as_tuple=True)[0]
    return final_embeds, final_position_ids, final_attention_mask, video_positions_in_pruned


import re

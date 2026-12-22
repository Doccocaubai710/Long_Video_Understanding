"""Extract the small weight files used by two baselines from public checkpoints.

  weights/visionselector/scorer_qwen25vl7b.pt : VisionSelector importance scorer (visual.importance_scorer.*) from
                                                JulietChoo/VisionSelector-Qwen2.5-VL-7B (the backbone is the frozen
                                                Qwen2.5-VL-7B, only the scorer is used)
  weights/siglip_head_so400m.pt               : post-layernorm and attention-pooling head of
                                                google/siglip-so400m-patch14-384, removed by LLaVA and needed by the
                                                full UniComp on LLaVA (global frame vector)
Usage: python tools/extract_baseline_weights.py [--check]   (--check compares with existing files)
"""
import argparse
import glob
import os

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def collect(repo, prefix, strip):
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    out[k[len(strip):]] = sf.get_tensor(k)
    assert out, f"no {prefix}* in {repo}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    jobs = [
        ("weights/visionselector/scorer_qwen25vl7b.pt",
         lambda: collect("JulietChoo/VisionSelector-Qwen2.5-VL-7B", "visual.importance_scorer.", "visual.importance_scorer.")),
        ("weights/siglip_head_so400m.pt",
         lambda: {k: v for k, v in collect("google/siglip-so400m-patch14-384", "vision_model.", "vision_model.").items()
                  if k.startswith(("post_layernorm.", "head."))}),
    ]
    for path, fn in jobs:
        sd = fn()
        if args.check and os.path.exists(path):
            old = torch.load(path, map_location="cpu")
            same = set(old) == set(sd) and all(torch.equal(old[k], sd[k]) for k in sd)
            print(f"{path}: {'identical' if same else 'DIFFERENT'} ({len(sd)} tensors)")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(sd, path)
        print(f"wrote {path}: {len(sd)} tensors")


if __name__ == "__main__":
    main()

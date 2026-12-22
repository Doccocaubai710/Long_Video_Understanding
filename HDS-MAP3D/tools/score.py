"""Accuracy tables from the result files of eval/*.py.

  python tools/score.py results/qwen25vl                       # every <benchmark>/<variant>.json under the folder
  python tools/score.py results/qwen25vl_s{0,1,2} --seeds      # mean +- std over seed folders (same variant names)

A question counts as correct when the predicted option (letter, or option text) equals answer_number, as in
eval/compute_accuracy.py; repeated question ids keep the last answer. Avg is over the benchmarks present for
every row. A file with fewer answers than the benchmark has questions is marked with '*'.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.compute_accuracy import load_jsonl, prediction_to_index  # noqa: E402

NQ = {"videomme": 2700, "lvbench": 1549, "mlvu": 2174, "egoschema": 500, "mvbench": 3800}
ORDER = list(NQ)


def score(path):
    d = {}
    for r in load_jsonl(path):
        idx = prediction_to_index(r.get("pred"), r.get("candidates", []))
        d[str(r.get("question_id"))] = idx is not None and idx == int(r.get("answer_number"))
    return 100.0 * sum(d.values()) / len(d) if d else float("nan"), len(d)


def collect(root):
    """{variant: {benchmark: (acc, n)}}"""
    out = {}
    for b in ORDER:
        for f in sorted(glob.glob(os.path.join(root, b, "*.json"))):
            if f.endswith(".stats.jsonl"):
                continue
            out.setdefault(os.path.basename(f)[:-5], {})[b] = score(f)
    return out


def sort_key(v):
    m = re.match(r"(.*)_r(\d{3})(.*)$", v)
    return (m.group(1) + m.group(3), int(m.group(2))) if m else (v, 999)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--seeds", action="store_true", help="treat the folders as seeds and report mean +- std")
    args = ap.parse_args()
    tabs = [collect(r) for r in args.roots]
    if not args.seeds:
        tabs = [{f"{os.path.basename(os.path.normpath(r))}/{v}" if len(args.roots) > 1 else v: x for v, x in t.items()}
                for r, t in zip(args.roots, tabs)]
        tabs = [{k: v for t in tabs for k, v in t.items()}]
    variants = sorted({v for t in tabs for v in t}, key=sort_key)
    benches = [b for b in ORDER if any(b in t.get(v, {}) for t in tabs for v in variants)]
    print(f"{'variant':32s}" + "".join(f"{b:>14s}" for b in benches) + f"{'Avg':>14s}")
    for v in variants:
        cells, avgs = [], []
        for b in benches:
            xs = [t[v][b] for t in tabs if b in t.get(v, {})]
            if not xs:
                cells.append(f"{'-':>14s}")
                continue
            accs = [a for a, _ in xs]
            flag = "*" if any(n < NQ[b] for _, n in xs) else " "
            cells.append(f"{statistics.mean(accs):9.2f}" + (f"±{statistics.stdev(accs):.2f}" if len(accs) > 1 else "     ") + flag)
        per_seed = [[t[v][b][0] for b in benches] for t in tabs if all(b in t.get(v, {}) for b in benches)]
        avg = [statistics.mean(x) for x in per_seed]
        a = (f"{statistics.mean(avg):9.2f}" + (f"±{statistics.stdev(avg):.2f}" if len(avg) > 1 else "     ")) if avg else f"{'-':>14s}"
        print(f"{v:32s}" + "".join(cells) + f"{a:>14s}")


if __name__ == "__main__":
    main()

"""Prepare MVBench (OpenGVLab/MVBench) for eval/*.py: one flat video per question.

  data/MVBench/video/*.zip are extracted in place; each question gets data/MVBench/videos/<task>__<i>.mp4:
    * tasks with start/end: the [start, end] segment is cut (OpenCV, mp4v)
    * episodic_reasoning (TVQA frames at 3 fps): the frames in [start, end] are written as a 3 fps mp4
    * other non-mp4 files are converted to mp4; mp4 files are symlinked
  fine_grained_pose is skipped (NTU RGB+D needs a license). The question file is written to --gt (it is also shipped
  as data/questions/mvbench.json).
Usage: python tools/mvbench_prep.py [--root data/MVBench] [--gt data/questions/mvbench.json]
"""
import argparse, json, os, zipfile, glob
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/MVBench")
ap.add_argument("--gt", default="data/questions/mvbench.json")
_a = ap.parse_args()
R = _a.root
V = f"{R}/video"; OUT = f"{R}/videos"; GT = _a.gt
MAP = {  # task -> source folder (as in lmms-eval / the original MVBench)
    "action_sequence": "star/Charades_v1_480", "action_prediction": "star/Charades_v1_480",
    "action_antonym": "ssv2_video", "fine_grained_action": "Moments_in_Time_Raw/videos",
    "unexpected_action": "FunQA_test/test", "object_existence": "clevrer/video_validation",
    "object_interaction": "star/Charades_v1_480", "object_shuffle": "perception/videos",
    "moving_direction": "clevrer/video_validation", "action_localization": "sta/sta_video",
    "scene_transition": "scene_qa/video", "action_count": "perception/videos",
    "moving_count": "clevrer/video_validation", "moving_attribute": "clevrer/video_validation",
    "state_change": "perception/videos", "character_order": "perception/videos",
    "egocentric_navigation": "vlnqa", "episodic_reasoning": "tvqa/frames_fps3_hq",
    "counterfactual_inference": "clevrer/video_validation",
}
L = "ABCDE"


def unzip_all():
    for z in sorted(glob.glob(f"{V}/*.zip")):
        flag = z + ".extracted"
        if os.path.exists(flag): continue
        print("extracting", z, flush=True)
        zipfile.ZipFile(z).extractall(V)
        open(flag, "w").close()


def find(task, name):
    for root in (MAP[task], "data0613/" + MAP[task]):
        p = f"{V}/{root}/{name}"
        if os.path.exists(p): return p
    return None


def write_clip(frames_iter, fps, dst):
    w = None; n = 0
    for f in frames_iter:
        if w is None:
            h, wd = f.shape[:2]
            w = cv2.VideoWriter(dst + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
        w.write(f); n += 1
    if w is None: return 0
    w.release(); os.replace(dst + ".tmp.mp4", dst); return n


def cap_frames(src, s=None, e=None):
    cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if s is not None: cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, s) * 1000)
    def it():
        while True:
            ok, f = cap.read()
            if not ok: break
            if e is not None and cap.get(cv2.CAP_PROP_POS_MSEC) > e * 1000 + 1: break
            yield f
        cap.release()
    return it(), fps


def main():
    unzip_all()
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(GT) or ".", exist_ok=True)
    out, miss, nfr0 = [], [], []
    for task in MAP:
        d = json.load(open(f"{R}/json/{task}.json"))
        for i, q in enumerate(d):
            vn = f"{task}__{i:03d}.mp4"; dst = f"{OUT}/{vn}"
            src = find(task, q["video"])
            if src is None: miss.append((task, q["video"])); continue
            bound = "start" in q and "end" in q
            if not os.path.exists(dst):
                if task == "episodic_reasoning":
                    fr = sorted(glob.glob(f"{src}/*.jpg") + glob.glob(f"{src}/*.png"))
                    a, b = (int(q["start"] * 3), int(q["end"] * 3) + 1) if bound else (0, len(fr))
                    sel = fr[max(0, a):max(a + 1, min(b, len(fr)))] or fr
                    n = write_clip((cv2.imread(x) for x in sel), 3, dst)
                elif bound or not src.endswith(".mp4"):
                    it, fps = cap_frames(src, q.get("start") if bound else None, q.get("end") if bound else None)
                    n = write_clip(it, fps, dst)
                    if n == 0 and bound:   # invalid bounds: use the whole video
                        it, fps = cap_frames(src); n = write_clip(it, fps, dst)
                else:
                    os.symlink(os.path.abspath(src), dst); n = 1
                if n == 0: nfr0.append((task, q["video"])); continue
            cands = q["candidates"]
            out.append({"task_name": task, "video_name": vn, "question_id": f"{task}_{i:03d}",
                        "question": q["question"],
                        "candidates": [f"{L[j]}. {c}" for j, c in enumerate(cands)],
                        "answer_number": cands.index(q["answer"]),
                        "answer": f"{L[cands.index(q['answer'])]}. {q['answer']}"})
        print(task, "done", len(out), flush=True)
    json.dump(out, open(GT, "w"), ensure_ascii=False)
    print(f"{len(out)} questions, {len(miss)} missing videos, {len(nfr0)} empty videos", miss[:5], nfr0[:5], flush=True)


if __name__ == "__main__":
    main()

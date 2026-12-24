"""Download raw datasets from HuggingFace into data/raw (local machine has HF login)."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
os.makedirs(ROOT, exist_ok=True)

JOBS = [
    # (repo_id, repo_type, filename_or_patterns, subdir)
    ("deepghs/anime_head_detection", "dataset", ["v2.0.yolov8.zip"], "anime_head"),
    ("CUHK-CSE/wider_face", "dataset", ["data/WIDER_train.zip", "data/wider_face_split.zip"], "wider"),
    ("4eJIoBek/Old-GIFs-22k", "dataset", ["22000gifs.7z"], "oldgifs"),
    ("robb-0/kawaii_chibi_avatar_dataset", "dataset", ["kawaii_chibi_avatar_illustrious_dataset.zip"], "chibi_avatar"),
    ("glickko/zenlesszonezero_chibi", "dataset", ["*.png"], "zzz_chibi"),
    ("bstdev/touhou_portraits", "dataset", ["train/*"], "touhou_portraits"),
    ("bstdev/touhou_portraits_more", "dataset", ["train/*"], "touhou_portraits_more"),
    ("purplehaze1/CrowdHuman", "dataset", ["Images/*"], "crowdhuman_sub"),
]


def run(job):
    repo, rtype, patterns, sub = job
    dst = os.path.join(ROOT, sub)
    os.makedirs(dst, exist_ok=True)
    try:
        if len(patterns) == 1 and "*" not in patterns[0]:
            fn = patterns[0]
            p = hf_hub_download(repo, fn, repo_type=rtype, local_dir=dst)
            print("OK", sub, p, flush=True)
        else:
            p = snapshot_download(repo, repo_type=rtype, allow_patterns=patterns, local_dir=dst)
            print("OK", sub, p, flush=True)
    except Exception as e:
        print("FAIL", sub, repr(e), flush=True)
        return False
    return True


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run, JOBS))
    print("done", results)

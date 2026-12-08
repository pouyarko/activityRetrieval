"""W9: select and download MS-COCO 2017 distractors with no person annotation.

Selection: every train2017 image with no annotation of category "person" (id 1), sorted by image id,
permuted with a fixed seed; the first 50,000 are the 50k set and the first 10,000 the 10k set.
Only the selected images are downloaded (by their coco_url), not the 18 GB archive.
The download is resumable: existing, decodable files are skipped.

Usage
  python distractors.py C:/data/coco_distractors            # select + download
  python distractors.py C:/data/coco_distractors --select-only
"""
import argparse
import csv
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image

SEED = 20261124
N_DISTRACTORS = 50_000
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_train2017.json"


def fetch_annotations(root):
    ann_json = root / "instances_train2017.json"
    if ann_json.exists():
        return ann_json
    zip_path = root / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print(f"downloading {ANN_URL}", flush=True)
        with requests.get(ANN_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = zip_path.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(zip_path)
    with zipfile.ZipFile(zip_path) as z, z.open(ANN_MEMBER) as src, ann_json.open("wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    return ann_json


def select(root):
    out = root / "selection.csv"
    if out.exists():
        with out.open(newline="") as f:
            return list(csv.DictReader(f))
    ann = json.loads(fetch_annotations(root).read_text())
    person = {c["id"] for c in ann["categories"] if c["name"] == "person"}
    assert person == {1}
    with_person = {a["image_id"] for a in ann["annotations"] if a["category_id"] in person}
    images = sorted((im for im in ann["images"] if im["id"] not in with_person), key=lambda im: im["id"])
    print(f"train2017 images: {len(ann['images'])}, with person: {len(with_person)}, without: {len(images)}")
    order = np.random.default_rng(SEED).permutation(len(images))[:N_DISTRACTORS]
    rows = [{"rank": i, "image_id": images[j]["id"], "file_name": images[j]["file_name"],
             "coco_url": images[j]["coco_url"], "in_10k": i < 10_000} for i, j in enumerate(order)]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"seed": SEED, "n_train2017": len(ann["images"]), "n_with_person": len(with_person),
            "n_without_person": len(images), "n_selected": len(rows), "source": ANN_URL}
    (root / "selection_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return rows


def ok(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def download_one(session, row, img_dir, retries=4):
    path = img_dir / row["file_name"]
    if path.exists() and ok(path):
        return "skip"
    for attempt in range(retries):
        try:
            r = session.get(row["coco_url"], timeout=30)
            r.raise_for_status()
            Image.open(io.BytesIO(r.content)).verify()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return "ok"
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** attempt)
    return f"fail: {err}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--select-only", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    rows = select(args.root)
    print(f"selected {len(rows)} distractors", flush=True)
    if args.select_only:
        return
    img_dir = args.root / "images"
    img_dir.mkdir(exist_ok=True)
    session = requests.Session()
    session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=args.workers))
    counts, failed, start = {"ok": 0, "skip": 0, "fail": 0}, [], time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download_one, session, r, img_dir): r for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            key = res if res in ("ok", "skip") else "fail"
            counts[key] += 1
            if key == "fail":
                failed.append({**futures[fut], "error": res})
            if i % 1000 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} {counts} ({time.time() - start:.0f}s)", flush=True)
    if failed:
        with (args.root / "failed.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(failed[0]))
            w.writeheader()
            w.writerows(failed)
    print(f"done: {counts}; rerun to retry failures" if failed else f"done: {counts}")


if __name__ == "__main__":
    main()

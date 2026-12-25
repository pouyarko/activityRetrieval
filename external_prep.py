"""W18: external many-class test data (protocol F): BU101 and Stanford-40.

fetch-bu101  BU101.zip (Ma et al. 2015; research use) is 42.6 GB of PNGs (deflated, but barely smaller). We read
             its central directory over HTTP and fetch each image with a range request, then resize it to a
             256-pixel short side (bicubic) -- exactly the first step of the DINOv2/CLIP preprocessing, so
             features are unchanged -- and store it as lossless PNG (~3-4 GB instead of 42.6 GB). Resumable.
             Writes images/<class>/<name>.png and bu101_fetch.csv (original size per image).
manifest     One CSV per dataset (dataset, class, source, path) in results_ext/.
templates    Blank A/B sheets originally intended for two mappers. For scoring, an AI assistant filled
             both sheets and the authors checked the mapping by hand. The merge marks disagreements
             as "ambiguous" and keeps matching labels.
features     Frozen DINOv2 CLS features + 64-bit pHash of every external image (same preprocessing as HAR).
screen       Near-duplicate screen (pHash Hamming <= 8 or DINOv2 cosine >= 0.95): each external set vs all
             HAR training-derived images (leakage), and BU101 vs Stanford-40 (BU101 includes 2,769 Stanford-40
             images). Writes pairs, contact sheets and a review CSV.
sanity       V0 only (frozen DINOv2), the one model the PRD allows on external data before the scoring run:
             leave-one-out mAP per dataset, to check loading and metrics.

Usage
  python external_prep.py fetch-bu101 C:/data/bu101
  python external_prep.py manifest   --bu101 C:/data/bu101 --stanford C:/data/stanford40 results_ext
  python external_prep.py templates  results_ext
  python external_prep.py merge      results_ext
  python external_prep.py features   results_ext C:/data/external --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
  python external_prep.py screen     results_ext C:/data/external dataset.zip results_w1 --dino-source ... --dino-checkpoint ...
  python external_prep.py sanity     results_ext C:/data/external
"""
import argparse
import csv
import io
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

BU101_URL = "http://csr.bu.edu/BUaction-datasets/BU101.zip"
SHORT_SIDE = 256
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP range requests (for reading the zip directory)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=30).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = session().get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60).content
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def get_range(url, start, end, retries=5):
    for attempt in range(retries):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            err = f"status {r.status_code}, {len(r.content)} bytes"
        except Exception as e:  # noqa: BLE001
            err = str(e)
        time.sleep(2 ** attempt)
    raise IOError(f"range {start}-{end}: {err}")


def fetch_member(url, info, out_dir):
    cls, name = info.filename.split("/")[-2:]
    dst = out_dir / "images" / cls / (Path(name).stem + ".png")
    if dst.exists():
        return {"path": f"{cls}/{dst.name}", "class": cls, "status": "skip"}
    head = get_range(url, info.header_offset, info.header_offset + 29)
    sig, *_rest = struct.unpack("<IHHHHHIIIHH", head)
    assert sig == 0x04034B50
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + n_name + n_extra
    data = get_range(url, start, start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) != info.CRC:
        raise IOError("CRC mismatch")
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = SHORT_SIDE / min(w, h)
        small = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if min(w, h) != SHORT_SIDE else im
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    small.save(tmp, format="PNG")
    tmp.replace(dst)
    return {"path": f"{cls}/{dst.name}", "class": cls, "status": "ok", "orig_w": w, "orig_h": h,
            "orig_bytes": info.file_size}


def fetch_bu101(args):
    args.out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(BU101_URL), buffer_size=1 << 20))
    members = [i for i in z.infolist() if i.filename.lower().endswith(".png")]
    print(f"{len(members)} images, {sum(i.file_size for i in members) / 1e9:.1f} GB in the archive", flush=True)
    log_path = args.out / "bu101_fetch.csv"
    fields = ["path", "class", "status", "orig_w", "orig_h", "orig_bytes", "error"]
    new = not log_path.exists()
    counts, start = {"ok": 0, "skip": 0, "fail": 0}, time.time()
    with log_path.open("a", newline="") as f, ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        futures = {pool.submit(fetch_member, BU101_URL, i, args.out): i for i in members}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                info = futures[fut]
                row = {"path": info.filename, "class": info.filename.split("/")[-2], "status": "fail", "error": str(e)}
            counts[row["status"]] += 1
            if row["status"] != "skip":
                w.writerow(row)
                f.flush()
            if k % 500 == 0 or k == len(members):
                print(f"  {k}/{len(members)} {counts} ({time.time() - start:.0f}s)", flush=True)
    print(f"done: {counts}" + ("; rerun to retry failures" if counts["fail"] else ""))


HAR_ACTIVITIES = ("calling", "clapping", "cycling", "dancing", "drinking", "eating", "fighting", "hugging",
                  "laughing", "listening_to_music", "running", "sitting", "sleeping", "texting", "using_laptop")
DATASETS = ("bu101", "stanford40")


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def manifest(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.bu101:
        root = args.bu101 / "images"
        rows = [{"dataset": "bu101", "class": p.parent.name, "source": str(root), "path": f"{p.parent.name}/{p.name}"}
                for p in sorted(root.glob("*/*.png"))]
        write_csv(args.out / "manifest_bu101.csv", rows)
        print(f"bu101: {len(rows)} images, {len({r['class'] for r in rows})} classes")
    if args.stanford:
        zp = args.stanford / "Stanford40_JPEGImages.zip"
        with zipfile.ZipFile(zp) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
        rows = [{"dataset": "stanford40", "class": Path(n).stem.rsplit("_", 1)[0], "source": str(zp), "path": n}
                for n in names]
        write_csv(args.out / "manifest_stanford40.csv", rows)
        print(f"stanford40: {len(rows)} images, {len({r['class'] for r in rows})} classes")


def templates(args):
    for mapper in ("A", "B"):
        rows = []
        for ds in DATASETS:
            mp = args.out / f"manifest_{ds}.csv"
            if mp.exists():
                rows += [{"dataset": ds, "class": c, "har_activity": ""} for c in sorted({r["class"] for r in read_csv(mp)})]
        path = args.out / f"class_mapping_mapper{mapper}.csv"
        if path.exists():
            print(f"{path} exists; not overwritten")
            continue
        write_csv(path, rows)
        print(f"wrote {path}: {len(rows)} classes. Fill har_activity with one of {', '.join(HAR_ACTIVITIES)} or 'novel'.")


def merge(args):
    a = {(r["dataset"], r["class"]): r["har_activity"].strip() for r in read_csv(args.out / "class_mapping_mapperA.csv")}
    b = {(r["dataset"], r["class"]): r["har_activity"].strip() for r in read_csv(args.out / "class_mapping_mapperB.csv")}
    valid = set(HAR_ACTIVITIES) | {"novel"}
    bad = [(k, v) for m in (a, b) for k, v in m.items() if v not in valid]
    if bad or a.keys() != b.keys():
        raise SystemExit(f"invalid or missing entries, e.g. {bad[:5]}")
    rows = []
    for k in sorted(a):
        final = a[k] if a[k] == b[k] else "ambiguous"
        group = "novel" if final == "novel" else "ambiguous" if final == "ambiguous" else "overlapping"
        rows.append({"dataset": k[0], "class": k[1], "mapper_A": a[k], "mapper_B": b[k], "final": final, "group": group})
    write_csv(args.out / "class_mapping_final.csv", rows)
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        print(ds, {g: sum(r["group"] == g for r in sub) for g in ("novel", "overlapping", "ambiguous")})


class ExtImages:
    """(DINOv2 center-crop tensor, 64 pHash bits) for manifest rows from a zip or a folder."""

    def __init__(self, rows):
        self.rows, self.zips, self.pre = rows, {}, None

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        return {**self.__dict__, "zips": {}}

    def __getitem__(self, i):
        import imagehash
        import numpy as np
        import torch
        from PIL import ImageOps
        from extract_features import build_transforms
        if self.pre is None:
            self.pre = build_transforms()[0]
        r = self.rows[i]
        if r["source"].lower().endswith(".zip"):
            z = self.zips.setdefault(r["source"], zipfile.ZipFile(r["source"]))
            data = z.read(r["path"])
        else:
            data = (Path(r["source"]) / r["path"]).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        return self.pre(im), torch.as_tensor(imagehash.phash(im).hash.ravel().astype(np.uint8))


def features(args):
    import numpy as np
    import torch
    from near_dup_audit import encode
    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds in DATASETS:
        out = args.cache / f"features_{ds}.npz"
        if out.exists():
            print(f"{out} exists")
            continue
        rows = read_csv(args.out / f"manifest_{ds}.csv")
        f, h = encode(ExtImages(rows), args, device)  # L2-normalized features, uint64 pHash
        np.savez_compressed(out, x=f.astype(np.float32), phash=h, paths=np.array([r["path"] for r in rows]),
                            classes=np.array([r["class"] for r in rows]))
        print(f"saved {out}: {f.shape}")


def screen(args):
    import numpy as np
    import torch
    from near_dup_audit import COS_MIN, PHASH_MAX, ZipCleanPhash, compare, encode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    har_cache = args.cache / "har_train_phash_features.npz"
    har = read_csv(args.manifest_dir / "manifest.csv")
    if har_cache.exists():
        z = np.load(har_cache)
        hf, hh = z["x"], z["phash"]
    else:
        hf, hh = encode(ZipCleanPhash(args.dataset_zip, [r["archive_path"] for r in har]), args, device)
        np.savez_compressed(har_cache, x=hf, phash=hh)
    ext = {ds: np.load(args.cache / f"features_{ds}.npz") for ds in DATASETS}
    rows = []
    for ds, e in ext.items():
        for i, j, ham, c in compare(e["x"], e["phash"], hf, hh):
            rows.append({"kind": f"{ds}_vs_har", "a_dataset": ds, "a_class": str(e["classes"][i]), "a_path": str(e["paths"][i]),
                         "b_dataset": "har_" + har[j]["role"], "b_class": har[j]["activity"], "b_path": har[j]["archive_path"],
                         "hamming": ham, "cosine": round(c, 5)})
    b, s = ext["bu101"], ext["stanford40"]
    for i, j, ham, c in compare(b["x"], b["phash"], s["x"], s["phash"]):
        rows.append({"kind": "bu101_vs_stanford40", "a_dataset": "bu101", "a_class": str(b["classes"][i]), "a_path": str(b["paths"][i]),
                     "b_dataset": "stanford40", "b_class": str(s["classes"][j]), "b_path": str(s["paths"][j]),
                     "hamming": ham, "cosine": round(c, 5)})
    rows.sort(key=lambda r: (r["kind"], -r["cosine"]))
    for k, r in enumerate(rows):
        r["pair_id"] = k
        r["confirmed"] = ""
    fields = ["pair_id", "kind", "a_dataset", "a_class", "a_path", "b_dataset", "b_class", "b_path", "hamming", "cosine", "confirmed"]
    out = args.out / "near_dup_external"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "review.csv", rows, fields)
    from collections import Counter
    summary = {"thresholds": {"phash_hamming_max": PHASH_MAX, "dinov2_cosine_min": COS_MIN},
               "flagged_pairs": dict(Counter(r["kind"] for r in rows)),
               "unique_external_images_flagged_vs_har": {ds: len({r["a_path"] for r in rows if r["kind"] == f"{ds}_vs_har"})
                                                        for ds in DATASETS}}
    import json
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def sheets(args):
    """Side-by-side contact sheets of the flagged external pairs, for the by-eye review."""
    from PIL import ImageDraw, ImageFont, ImageOps
    srcs = {}
    for ds in DATASETS:
        rows = read_csv(args.out / f"manifest_{ds}.csv")
        srcs[ds] = {r["path"]: r["source"] for r in rows}
    har_zip = zipfile.ZipFile(args.dataset_zip)
    zips = {}

    def load(dataset, path):
        if dataset.startswith("har"):
            data = har_zip.read(path)
        else:
            src = srcs[dataset][path]
            data = zips.setdefault(src, zipfile.ZipFile(src)).read(path) if src.lower().endswith(".zip") else (Path(src) / path).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            return ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), (240, 190), color="#eceff3")

    rows = read_csv(args.out / "near_dup_external" / "review.csv")
    out = args.out / "near_dup_external" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=14)
    for kind in sorted({r["kind"] for r in rows if r["kind"].endswith("_vs_har")}):  # BU101-vs-Stanford overlap is expected
        sub = [r for r in rows if r["kind"] == kind]
        for page in range(0, len(sub), 10):
            part = sub[page:page + 10]
            canvas = Image.new("RGB", (900, 210 * len(part) + 10), "white")
            draw = ImageDraw.Draw(canvas)
            for k, r in enumerate(part):
                y = 10 + 210 * k
                canvas.paste(load(r["a_dataset"], r["a_path"]), (10, y))
                canvas.paste(load(r["b_dataset"], r["b_path"]), (260, y))
                draw.multiline_text((520, y + 5), f"#{r['pair_id']}\n{r['a_dataset']}: {r['a_class']}\n{Path(r['a_path']).name}\n"
                                    f"{r['b_dataset']}: {r['b_class']}\n{Path(r['b_path']).name}\n"
                                    f"pHash {r['hamming']}  cos {float(r['cosine']):.3f}", fill="black", font=font, spacing=6)
            canvas.save(out / f"{kind}_{page // 10 + 1:03d}.png")
    print(f"wrote sheets to {out}")


def sanity(args):
    import json
    import numpy as np
    from open_set import ap_from_scores
    report = {}
    for ds in DATASETS:
        z = np.load(args.cache / f"features_{ds}.npz")
        x, cls = z["x"], z["classes"]
        labels = np.unique(cls, return_inverse=True)[1]
        aps = []
        for s in range(0, len(x), 1024):  # chunked leave-one-out
            sc = x[s:s + 1024] @ x.T
            sc[np.arange(len(sc)), np.arange(s, s + len(sc))] = -np.inf
            o = np.argsort(-sc, axis=1, kind="stable")[:, :-1]
            hits = labels[o] == labels[s:s + 1024, None]
            aps.append((hits * (hits.cumsum(1) / np.arange(1, hits.shape[1] + 1))).sum(1) / hits.sum(1))
        ap = np.concatenate(aps)
        per_class = {c: float(ap[cls == c].mean()) for c in np.unique(cls)}
        report[ds] = {"n": int(len(x)), "classes": int(len(per_class)), "V0_frozen_loo_mAP": float(ap.mean()),
                      "chance_approx": float(np.mean([(np.sum(cls == c) - 1) / (len(x) - 1) for c in cls])),
                      "per_class_AP": per_class}
        print(f"{ds}: {len(x)} images, {len(per_class)} classes, frozen DINOv2 LOO mAP {100 * ap.mean():.2f}% "
              f"(chance ~{100 * report[ds]['chance_approx']:.2f}%)")
    (args.out / "sanity_frozen_only.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("fetch-bu101")
    b.add_argument("out", type=Path)
    b.add_argument("--workers", type=int, default=12)
    m = sub.add_parser("manifest")
    m.add_argument("out", type=Path)
    m.add_argument("--bu101", type=Path)
    m.add_argument("--stanford", type=Path)
    for name in ("templates", "merge"):
        sub.add_parser(name).add_argument("out", type=Path)
    sh = sub.add_parser("sheets")
    sh.add_argument("out", type=Path)
    sh.add_argument("dataset_zip", type=Path)
    for name in ("features", "screen", "sanity"):
        q = sub.add_parser(name)
        q.add_argument("out", type=Path)
        q.add_argument("cache", type=Path)
        if name == "screen":
            q.add_argument("dataset_zip", type=Path)
            q.add_argument("manifest_dir", type=Path)
        if name != "sanity":
            q.add_argument("--dino-source", type=Path)
            q.add_argument("--dino-checkpoint", type=Path)
            q.add_argument("--batch-size", type=int, default=128)
            q.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    {"fetch-bu101": fetch_bu101, "manifest": manifest, "templates": templates, "merge": merge,
     "features": features, "screen": screen, "sanity": sanity, "sheets": sheets}[args.cmd](args)


if __name__ == "__main__":
    main()

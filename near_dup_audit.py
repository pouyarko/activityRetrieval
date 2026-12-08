"""W1: near-duplicate audit of training-derived images against the official test images.

Step 1 (scan): every manifest image (fit, reserved validation, pilot) is compared with every official
query and gallery image. A pair is flagged if the 64-bit perceptual-hash Hamming distance is <= 8 or
the frozen DINOv2 cosine similarity is >= 0.95 (PRD, "Near-duplicate audit"). Official queries are
also compared with the official gallery, for the protocol A/C/E sensitivity check.
Writes pairs.csv, review.csv (fill in `confirmed` with y/n), contact sheets and scan_summary.json.

Step 2 (apply): after checking the sheets by eye, confirmed copies are removed from the fit and
reserved-validation partitions and a new manifest is written. Pilot images are kept (the pilot
split is fixed) and only reported.

Usage
  python near_dup_audit.py scan  dataset.zip results results/near_dup --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
  python near_dup_audit.py apply results results/near_dup/review.csv results_w1
"""
import argparse
import csv
import io
import json
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from extract_features import build_transforms, load_dino

PHASH_MAX = 8
COS_MIN = 0.95
OFFICIAL_DIRS = {"gallery": "official_gallery", "query_images": "official_query"}


class ZipCleanPhash:
    """Returns (center-crop tensor, 64 pHash bits) for one image, same preprocessing as the pilot."""

    def __init__(self, zip_path, paths):
        self.zip_path, self.paths, self.archive, self.pre = str(zip_path), list(paths), None, None

    def __len__(self):
        return len(self.paths)

    def __getstate__(self):
        return {**self.__dict__, "archive": None}

    def __getitem__(self, i):
        import imagehash
        import torch
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
            self.pre = build_transforms()[0]
        with Image.open(io.BytesIO(self.archive.read(self.paths[i]))) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        bits = torch.as_tensor(imagehash.phash(image).hash.ravel().astype(np.uint8))
        return self.pre(image), bits


def official_items(archive):
    names = sorted(archive.namelist())
    info = next(json.loads(archive.read(n)) for n in names if PurePosixPath(n).name == "test_image_info.json")
    items = []
    for n in names:
        p = PurePosixPath(n)
        if p.suffix.lower() == ".jpg" and p.parent.name in OFFICIAL_DIRS:
            items.append({"role": OFFICIAL_DIRS[p.parent.name], "activity": info[p.name], "archive_path": n})
    return items


def encode(dataset, args, device):
    import torch
    model = load_dino(args).to(device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                                         pin_memory=device.type == "cuda")
    feats, bits = [], []
    with torch.inference_mode():
        for k, (x, b) in enumerate(loader):
            feats.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
            bits.append(b.numpy())
            if k % 40 == 0:
                print(f"  encoded {sum(map(len, bits))}/{len(dataset)}", flush=True)
    f = np.concatenate(feats)
    return f / np.linalg.norm(f, axis=1, keepdims=True), np.packbits(np.concatenate(bits), axis=1).view(">u8").ravel().astype(np.uint64)


def compare(fa, ha, fb, hb, chunk=2048):
    """All pairs (i in a, j in b) with Hamming <= PHASH_MAX or cosine >= COS_MIN."""
    out = []
    for s in range(0, len(fa), chunk):
        cos = fa[s:s + chunk] @ fb.T
        ham = np.bitwise_count(ha[s:s + chunk, None] ^ hb[None, :])
        for i, j in zip(*np.nonzero((ham <= PHASH_MAX) | (cos >= COS_MIN))):
            out.append((s + i, j, int(ham[i, j]), float(cos[i, j])))
    return out


def thumb(archive, path, size=(240, 190)):
    with Image.open(io.BytesIO(archive.read(path))) as im:
        return ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), size, color="#eceff3")


def sheets(archive, pairs, out_dir, per_page=10):
    font = ImageFont.load_default(size=15)
    for page in range(0, len(pairs), per_page):
        rows = pairs[page:page + per_page]
        canvas = Image.new("RGB", (900, 210 * len(rows) + 10), "white")
        draw = ImageDraw.Draw(canvas)
        for k, p in enumerate(rows):
            y = 10 + 210 * k
            canvas.paste(thumb(archive, p["a_path"]), (10, y))
            canvas.paste(thumb(archive, p["b_path"]), (260, y))
            color = "#117444" if p["same_label"] else "#8d4234"
            text = (f"#{p['pair_id']}\n{p['a_role']}: {p['a_activity']}\n{PurePosixPath(p['a_path']).name}\n"
                    f"{p['b_role']}: {p['b_activity']}\n{PurePosixPath(p['b_path']).name}\n"
                    f"pHash {p['hamming']}  cos {p['cosine']:.3f}")
            draw.multiline_text((520, y + 5), text, fill=color, font=font, spacing=6)
        canvas.save(out_dir / f"sheet_{page // per_page + 1:03d}.png")


def scan(args):
    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with (args.pilot_results / "manifest.csv").open(newline="") as f:
        train = list(csv.DictReader(f))
    with ZipFile(args.dataset_zip) as archive:
        official = official_items(archive)
    assert len(official) == 1150, len(official)
    items = train + official
    print(f"{len(train)} training-derived images, {len(official)} official images, device {device}")
    feats, hashes = encode(ZipCleanPhash(args.dataset_zip, [r["archive_path"] for r in items]), args, device)
    nt = len(train)
    oq = np.array([i for i, r in enumerate(official) if r["role"] == "official_query"])
    og = np.array([i for i, r in enumerate(official) if r["role"] == "official_gallery"])

    raw = [(items[i], official[j], h, c, "train_vs_official")
           for i, j, h, c in compare(feats[:nt], hashes[:nt], feats[nt:], hashes[nt:])]
    raw += [(official[oq[i]], official[og[j]], h, c, "official_query_vs_gallery")
            for i, j, h, c in compare(feats[nt:][oq], hashes[nt:][oq], feats[nt:][og], hashes[nt:][og])]
    raw.sort(key=lambda t: (t[4] != "train_vs_official", -t[3], t[2]))
    pairs = [{"pair_id": k, "kind": kind, "a_role": a["role"], "a_activity": a["activity"], "a_path": a["archive_path"],
              "b_role": b["role"], "b_activity": b["activity"], "b_path": b["archive_path"],
              "hamming": h, "cosine": round(c, 5), "same_label": a["activity"] == b["activity"],
              "by_phash": h <= PHASH_MAX, "by_cosine": c >= COS_MIN}
             for k, (a, b, h, c, kind) in enumerate(raw)]

    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(pairs[0]) if pairs else ["pair_id"]
    for name, extra in (("pairs.csv", {}), ("review.csv", {"confirmed": ""})):
        with (args.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields + list(extra))
            w.writeheader()
            w.writerows({**p, **extra} for p in pairs)
    (args.out / "sheets").mkdir(exist_ok=True)
    with ZipFile(args.dataset_zip) as archive:
        sheets(archive, pairs, args.out / "sheets")
    summary = {
        "thresholds": {"phash_hamming_max": PHASH_MAX, "dinov2_cosine_min": COS_MIN, "phash": "imagehash.phash 64-bit"},
        "images": {"training_derived": nt, "official": len(official)},
        "flagged_pairs": dict(Counter(p["kind"] for p in pairs)),
        "flagged_by_role": dict(Counter(f"{p['a_role']}->{p['b_role']}" for p in pairs)),
        "flagged_by": dict(Counter(("phash+cos" if p["by_phash"] and p["by_cosine"] else "phash" if p["by_phash"] else "cos")
                                   for p in pairs)),
        "flagged_label_mismatch": sum(not p["same_label"] for p in pairs),
        "unique_training_images_flagged": len({p["a_path"] for p in pairs if p["kind"] == "train_vs_official"}),
    }
    (args.out / "scan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"review: {args.out / 'sheets'} ; mark confirmed=y/n in {args.out / 'review.csv'}")


def apply(args):
    with args.review.open(newline="") as f:
        review = [r for r in csv.DictReader(f) if r["kind"] == "train_vs_official"]
    undecided = [r["pair_id"] for r in review if r["confirmed"].strip().lower() not in ("y", "n")]
    if undecided:
        raise SystemExit(f"{len(undecided)} pairs have no y/n decision, e.g. {undecided[:10]}")
    confirmed = [r for r in review if r["confirmed"].strip().lower() == "y"]
    drop = {r["a_path"] for r in confirmed if r["a_role"] in ("fit", "reserved_validation")}
    kept_pilot = sorted({r["a_path"] for r in confirmed if r["a_role"].startswith("pilot")})
    with (args.pilot_results / "manifest.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    new = [r for r in manifest if r["archive_path"] not in drop]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(new)
    shutil.copy(args.review, args.out / "near_dup_review.csv")
    report = {
        "pairs_reviewed": len(review), "pairs_confirmed": len(confirmed),
        "removed_by_role": dict(Counter(r["role"] for r in manifest if r["archive_path"] in drop)),
        "confirmed_pilot_images_kept": kept_pilot,
        "role_counts_before": dict(Counter(r["role"] for r in manifest)),
        "role_counts_after": dict(Counter(r["role"] for r in new)),
    }
    (args.out / "near_dup_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("dataset_zip", type=Path)
    s.add_argument("pilot_results", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--batch-size", type=int, default=128)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--device")
    s.add_argument("--dino-source", type=Path)
    s.add_argument("--dino-checkpoint", type=Path)
    a = sub.add_parser("apply")
    a.add_argument("pilot_results", type=Path)
    a.add_argument("review", type=Path)
    a.add_argument("out", type=Path)
    args = p.parse_args()
    scan(args) if args.cmd == "scan" else apply(args)


if __name__ == "__main__":
    main()

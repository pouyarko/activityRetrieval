"""W4: the deterministic query-degradation suite (6 types x 3 severities) and its calibration.

Every degradation is applied to the 224 x 224 center crop (resize 256 bicubic, center crop 224),
before ImageNet normalization, so a parameter means the same thing for every image. Random parts
(noise, motion direction) are seeded by the image path, type and severity, so a degraded query is
identical across runs and machines. The pilot condition (Gaussian blur radius 3 at native resolution,
before resizing) is kept as a 19th condition, "pilot_blur3".

Calibration (PRD, once, then freeze): frozen DINOv2 on the reserved validation images. Each image,
degraded, queries all other validation images, clean (leave-one-out mAP). A type whose severity 1
moves mAP by < 1 point is too weak; a type whose severity 3 drops mAP below 15% is too strong.

Usage
  python degrade.py calibrate dataset.zip results_w1 results/degrade_calibration --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
  python degrade.py preview dataset.zip results_w1 results/degrade_preview      # one image, all 19 conditions
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# type -> (severity parameters, role). FROZEN on 2026-12-08 after the single calibration pass; do not change.
# The PRD's initial table (blur 1/2/3, JPEG 30/15/5, gamma 1.5/2.2/3.0, noise .04/.08/.12) moved validation
# mAP by < 1 point at severity 1 for those four types, so they were strengthened per the PRD rule, using a
# sweep on reserved validation only (results/degrade_calibration/sweep.json). Motion blur and low resolution
# passed and are unchanged.
SUITE = {
    "gaussian_blur": ((2.5, 4.0, 6.0), "train"),     # sigma, px
    "jpeg": ((12, 6, 3), "train"),                   # quality
    "low_light": ((3.5, 6.0, 10.0), "train"),        # gamma on [0, 1]
    "motion_blur": ((9, 15, 21), "held_out"),        # line kernel length, px
    "gaussian_noise": ((0.10, 0.20, 0.30), "held_out"),  # sigma on [0, 1]
    "low_resolution": ((64, 48, 32), "held_out"),    # short side, px, then upsampled back
}
INITIAL_SUITE = {
    "gaussian_blur": (1.0, 2.0, 3.0), "jpeg": (30, 15, 5), "low_light": (1.5, 2.2, 3.0),
    "motion_blur": (9, 15, 21), "gaussian_noise": (0.04, 0.08, 0.12), "low_resolution": (64, 48, 32),
}
PILOT_BLUR = 3.0
CONDITIONS = [(t, s) for t in SUITE for s in (1, 2, 3)]  # 18 suite conditions
TRAIN_TYPES = [t for t, (_, role) in SUITE.items() if role == "train"]
HELD_OUT_TYPES = [t for t, (_, role) in SUITE.items() if role == "held_out"]


def condition_name(kind, severity):
    return f"{kind}_s{severity}"


def seed_for(key, kind, severity):
    return int.from_bytes(hashlib.sha256(f"{key}|{kind}|{severity}".encode()).digest()[:8], "little")


def center_crop(image):
    """Exactly the pilot/extract_features geometry: torchvision Resize(256, bicubic) + CenterCrop(224)."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F
    return F.center_crop(F.resize(image, 256, interpolation=InterpolationMode.BICUBIC), 224)


def _motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length), flags=cv2.INTER_LINEAR)
    return k / k.sum()


def degrade(crop, kind, severity, key):
    """crop: 224 x 224 RGB PIL image. Returns a degraded 224 x 224 RGB PIL image."""
    p = SUITE[kind][0][severity - 1]
    rng = np.random.default_rng(seed_for(key, kind, severity))
    if kind == "jpeg":
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=int(p))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    x = np.asarray(crop, dtype=np.float32) / 255.0
    if kind == "gaussian_blur":
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=p, sigmaY=p, borderType=cv2.BORDER_REFLECT)
    elif kind == "low_light":
        x = x ** p
    elif kind == "motion_blur":
        x = cv2.filter2D(x, -1, _motion_kernel(int(p), rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT)
    elif kind == "gaussian_noise":
        x = x + rng.normal(0.0, p, size=x.shape).astype(np.float32)
    elif kind == "low_resolution":
        small = cv2.resize(x, (int(p), int(p)), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (224, 224), interpolation=cv2.INTER_CUBIC)
    else:
        raise ValueError(kind)
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def all_conditions(image, key):
    """image: oriented RGB PIL at native resolution. Returns {name: 224 crop} for clean + 18 + pilot blur."""
    crop = center_crop(image)
    out = {"clean": crop}
    for kind, sev in CONDITIONS:
        out[condition_name(kind, sev)] = degrade(crop, kind, sev, key)
    out["pilot_blur3"] = center_crop(image.filter(ImageFilter.GaussianBlur(PILOT_BLUR)))
    return out


CONDITION_NAMES = ["clean"] + [condition_name(k, s) for k, s in CONDITIONS] + ["pilot_blur3"]


class ZipConditions:
    def __init__(self, zip_path, paths):
        self.zip_path, self.paths, self.archive = str(zip_path), list(paths), None

    def __len__(self):
        return len(self.paths)

    def __getstate__(self):
        return {**self.__dict__, "archive": None}

    def __getitem__(self, i):
        import torch
        from torchvision.transforms import functional as F
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
        with Image.open(io.BytesIO(self.archive.read(self.paths[i]))) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        views = all_conditions(image, self.paths[i])
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        return torch.stack([F.normalize(F.to_tensor(views[n]), mean, std) for n in CONDITION_NAMES])


def loo_map_degraded(q, g, labels):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    s = q @ g.T
    np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :-1]
    hits = labels[order] == labels[:, None]
    ap = (hits * (hits.cumsum(1) / np.arange(1, hits.shape[1] + 1))).sum(1) / hits.sum(1)
    return float(ap.mean())


def calibrate(args):
    import torch
    from extract_features import load_dino
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with (args.manifest_dir / "manifest.csv").open(newline="") as f:
        val = [r for r in csv.DictReader(f) if r["role"] == "reserved_validation"]
    classes = sorted({r["activity"] for r in val})
    labels = np.array([classes.index(r["activity"]) for r in val])
    model = load_dino(args).to(device)
    loader = torch.utils.data.DataLoader(ZipConditions(args.dataset_zip, [r["archive_path"] for r in val]),
                                         batch_size=args.batch_size, num_workers=args.workers)
    chunks = []
    with torch.inference_mode():
        for k, batch in enumerate(loader):
            b, v = batch.shape[:2]
            chunks.append(model(batch.flatten(0, 1).to(device)).float().cpu().numpy().reshape(b, v, -1))
            if k % 10 == 0:
                print(f"  {sum(map(len, chunks))}/{len(val)}", flush=True)
    feats = np.concatenate(chunks)
    clean = feats[:, 0]
    maps = {n: loo_map_degraded(feats[:, i], clean, labels) for i, n in enumerate(CONDITION_NAMES)}
    base = maps["clean"]
    rows, flags = [], []
    for kind, (params, role) in SUITE.items():
        row = {"type": kind, "role": role}
        for sev in (1, 2, 3):
            m = maps[condition_name(kind, sev)]
            row[f"s{sev}_param"] = params[sev - 1]
            row[f"s{sev}_mAP"] = round(100 * m, 2)
            row[f"s{sev}_drop_pp"] = round(100 * (base - m), 2)
        if base - maps[condition_name(kind, 1)] < 0.01:
            flags.append(f"{kind}: severity 1 drops mAP by < 1 point -> make it stronger")
        if maps[condition_name(kind, 3)] < 0.15:
            flags.append(f"{kind}: severity 3 gives mAP < 15% -> make it milder")
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "calibration.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = {"n_validation": len(val), "clean_loo_mAP": 100 * base, "pilot_blur3_mAP": 100 * maps["pilot_blur3"],
              "suite": {k: {"params": list(v[0]), "role": v[1]} for k, v in SUITE.items()},
              "mAP_by_condition": {k: 100 * v for k, v in maps.items()}, "flags": flags}
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"clean LOO mAP {100 * base:.2f}%, pilot blur3 {100 * maps['pilot_blur3']:.2f}%")
    for r in rows:
        print(f"{r['type']:>15} ({r['role']:>8}): " + "  ".join(
            f"s{s}={r[f's{s}_param']}: {r[f's{s}_mAP']:.2f} (-{r[f's{s}_drop_pp']:.2f})" for s in (1, 2, 3)))
    print("flags:", flags or "none")


def preview(args):
    with (args.manifest_dir / "manifest.csv").open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["role"] == "reserved_validation")
    with ZipFile(args.dataset_zip) as z, Image.open(io.BytesIO(z.read(row["archive_path"]))) as im:
        views = all_conditions(ImageOps.exif_transpose(im).convert("RGB"), row["archive_path"])
    font = ImageFont.load_default(size=14)
    canvas = Image.new("RGB", (4 * 234 + 10, 5 * 254 + 10), "white")
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(CONDITION_NAMES):
        x, y = 10 + 234 * (i % 4), 10 + 254 * (i // 4)
        canvas.paste(views[name], (x, y))
        draw.text((x, y + 228), name, fill="black", font=font)
    args.out.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out / "preview.png")
    print(f"wrote {args.out / 'preview.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["calibrate", "preview"])
    p.add_argument("dataset_zip", type=Path)
    p.add_argument("manifest_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch-size", type=int, default=16, help="images per batch (19 conditions each)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device")
    p.add_argument("--dino-source", type=Path)
    p.add_argument("--dino-checkpoint", type=Path)
    args = p.parse_args()
    calibrate(args) if args.cmd == "calibrate" else preview(args)


if __name__ == "__main__":
    main()

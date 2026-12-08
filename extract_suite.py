"""W5: cache DINOv2 features for the frozen degradation suite (feature cache v2, companion to features.npz).

  fit images (9 views each):   the 3 training degradation types x 3 severities, applied to the center crop
                               (used by the degradation-aware head, W6)
  pilot queries (19 each):     the 18 suite conditions + the pilot blur (radius 3, native resolution)

Degradations come from degrade.py (frozen table) and are seeded by image path, so the cache is reproducible.
The output records the suite table and the manifest hash; run_heads.py refuses a mismatched pair of caches.

Usage
  python extract_suite.py dataset.zip results_w1 features_suite_w1.npz --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
"""
import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import degrade
from extract_features import load_dino

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FIT_CONDITIONS = [(t, s) for t in degrade.TRAIN_TYPES for s in (1, 2, 3)]
QUERY_CONDITIONS = [(t, s) for t, s in degrade.CONDITIONS] + [("pilot_blur3", 0)]


def view_names(conditions):
    return [k if s == 0 else degrade.condition_name(k, s) for k, s in conditions]


class ZipSuite:
    def __init__(self, zip_path, paths, conditions):
        self.zip_path, self.paths, self.conditions, self.archive = str(zip_path), list(paths), conditions, None

    def __len__(self):
        return len(self.paths)

    def __getstate__(self):
        return {**self.__dict__, "archive": None}

    def __getitem__(self, i):
        import torch
        from torchvision.transforms import functional as F
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
        key = self.paths[i]
        with Image.open(io.BytesIO(self.archive.read(key))) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        crop = degrade.center_crop(image)
        views = []
        for kind, sev in self.conditions:
            if kind == "pilot_blur3":
                views.append(degrade.center_crop(image.filter(ImageFilter.GaussianBlur(degrade.PILOT_BLUR))))
            else:
                views.append(degrade.degrade(crop, kind, sev, key))
        return torch.stack([F.normalize(F.to_tensor(v), MEAN, STD) for v in views])


def encode(model, dataset, args, device, name):
    import torch
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                                         pin_memory=device.type == "cuda")
    chunks, start = [], time.time()
    with torch.inference_mode():
        for k, batch in enumerate(loader):
            b, v = batch.shape[:2]
            chunks.append(model(batch.flatten(0, 1).to(device, non_blocking=True)).float().cpu().numpy().reshape(b, v, -1))
            if k % 50 == 0:
                print(f"  {name}: {sum(map(len, chunks))}/{len(dataset)} ({time.time() - start:.0f}s)", flush=True)
    return np.concatenate(chunks).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_zip", type=Path)
    p.add_argument("manifest_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device")
    p.add_argument("--dino-source", type=Path)
    p.add_argument("--dino-checkpoint", type=Path)
    args = p.parse_args()

    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_bytes = (args.manifest_dir / "manifest.csv").read_bytes()
    manifest = list(csv.DictReader(io.StringIO(manifest_bytes.decode())))
    fit = [r["archive_path"] for r in manifest if r["role"] == "fit"]
    queries = [r["archive_path"] for r in manifest if r["role"] == "pilot_query"]
    print(f"device {device}; fit {len(fit)} x {len(FIT_CONDITIONS)} views, pilot queries {len(queries)} x {len(QUERY_CONDITIONS)}")
    model = load_dino(args).to(device)
    fit_deg = encode(model, ZipSuite(args.dataset_zip, fit, FIT_CONDITIONS), args, device, "fit")
    q_suite = encode(model, ZipSuite(args.dataset_zip, queries, QUERY_CONDITIONS), args, device, "pilot_query")
    meta = {"backbone": "dinov2_vits14 CLS", "preprocessing": "resize 256 bicubic, center crop 224, degrade, ImageNet norm",
            "suite": {k: {"params": list(v[0]), "role": v[1]} for k, v in degrade.SUITE.items()},
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "n_fit": len(fit), "n_pilot_query": len(queries)}
    np.savez_compressed(args.out, fit_deg=fit_deg, fit_deg_names=np.array(view_names(FIT_CONDITIONS)),
                        q_suite=q_suite, q_suite_names=np.array(view_names(QUERY_CONDITIONS)),
                        q_paths=np.array(queries), meta=np.array(json.dumps(meta)))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

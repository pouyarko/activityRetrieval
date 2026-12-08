"""W2: CLIP ViT-B/16 (OpenAI weights, open_clip) image-encoder baseline on the pilot split.

CLIP sees exactly the same 224 x 224 pixels as DINOv2: resize 256 (bicubic), center crop 224, then the frozen
degradation suite; only the normalization is CLIP's own. (CLIP's stock preprocessing resizes to 224 instead;
we keep one geometry for every method so the degraded queries are identical.) Ranking is exact cosine.

Encodes: reserved validation (clean, for LOO mAP), pilot gallery (clean), pilot queries (clean + 19 conditions).
Writes clip_metrics.csv (per query and condition), clip_summary.json, and a features .npz.

Usage
  python clip_features.py dataset.zip results_w1 heads_results_w6 clip_results
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import degrade
from run_heads import BLUR, CLEAN, Stats, loo_map, retrieve

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
COND = ["clean"] + [degrade.condition_name(k, s) for k, s in degrade.CONDITIONS] + ["pilot_blur3"]


class ZipClip:
    def __init__(self, zip_path, paths, with_suite):
        self.zip_path, self.paths, self.with_suite, self.archive = str(zip_path), list(paths), with_suite, None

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
        views = [crop]
        if self.with_suite:
            views += [degrade.degrade(crop, k, s, key) for k, s in degrade.CONDITIONS]
            views.append(degrade.center_crop(image.filter(ImageFilter.GaussianBlur(degrade.PILOT_BLUR))))
        return torch.stack([F.normalize(F.to_tensor(v), CLIP_MEAN, CLIP_STD) for v in views])


def encode(model, dataset, args, device):
    import torch
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    out = []
    with torch.inference_mode():
        for batch in loader:
            b, v = batch.shape[:2]
            out.append(model.encode_image(batch.flatten(0, 1).to(device)).float().cpu().numpy().reshape(b, v, -1))
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_zip", type=Path)
    p.add_argument("manifest_dir", type=Path)
    p.add_argument("heads_results", type=Path, help="run_heads output with frozen DINOv2 per-query AP (heads_metrics.csv)")
    p.add_argument("out", type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device")
    args = p.parse_args()

    import open_clip
    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    model = model.to(device).eval()
    with (args.manifest_dir / "manifest.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    classes = sorted({r["activity"] for r in manifest})
    rows = {role: [r for r in manifest if r["role"] == role] for role in ("reserved_validation", "pilot_gallery", "pilot_query")}
    lab = {k: np.array([classes.index(r["activity"]) for r in v]) for k, v in rows.items()}
    feats = {k: encode(model, ZipClip(args.dataset_zip, [r["archive_path"] for r in v], k == "pilot_query"), args, device)
             for k, v in rows.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "clip_features.npz", val_x=feats["reserved_validation"][:, 0],
                        gal_x=feats["pilot_gallery"][:, 0], q_suite=feats["pilot_query"], q_suite_names=np.array(COND))

    val_map = loo_map(feats["reserved_validation"][:, 0], lab["reserved_validation"])
    g = feats["pilot_gallery"][:, 0]
    groups = {"train": [c for c in COND if c.rsplit("_s", 1)[0] in degrade.TRAIN_TYPES],
              "held_out": [c for c in COND if c.rsplit("_s", 1)[0] in degrade.HELD_OUT_TYPES]}
    ap, metric_rows = {}, []
    for i, c in enumerate(COND):
        a, p5, p10 = retrieve(feats["pilot_query"][:, i], g, lab["pilot_query"], lab["pilot_gallery"])
        cond = {"clean": CLEAN, "pilot_blur3": BLUR}.get(c, c)
        ap[cond] = a
        for j, r in enumerate(rows["pilot_query"]):
            metric_rows.append({"method": "clip_vitb16", "condition": cond, "query": r["archive_path"],
                                "activity": r["activity"], "AP": float(a[j]), "P@5": float(p5[j]), "P@10": float(p10[j])})
    for grp, conds in groups.items():
        ap[f"suite_{grp}"] = np.mean([ap[c] for c in conds], 0)
    with (args.out / "clip_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        w.writeheader()
        w.writerows(metric_rows)

    # paired comparison with frozen DINOv2 (same queries, same gallery, same pixels)
    with (args.heads_results / "heads_metrics.csv").open(newline="") as f:
        frozen = {}
        for r in csv.DictReader(f):
            if r["method"] == "frozen":
                frozen.setdefault(r["condition"], []).append(float(r["AP"]))
    frozen = {k: np.array(v) for k, v in frozen.items()}
    for grp, conds in groups.items():
        frozen[f"suite_{grp}"] = np.mean([frozen[c] for c in conds], 0)
    st = Stats(lab["pilot_query"])
    summary = {
        "model": "open_clip ViT-B-16, pretrained=openai, image encoder only",
        "val_loo_map": val_map,
        "mAP": {k: float(v.mean()) for k, v in ap.items()},
        "clean_P@5": float(np.mean([r["P@5"] for r in metric_rows if r["condition"] == CLEAN])),
        "vs_frozen_dinov2": {k: st.paired(ap[k], frozen[k]) for k in (CLEAN, BLUR, "suite_train", "suite_held_out")},
    }
    (args.out / "clip_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"CLIP ViT-B/16: val {100 * val_map:.2f} | clean {100 * ap[CLEAN].mean():.2f} | blur {100 * ap[BLUR].mean():.2f} "
          f"| suite train {100 * ap['suite_train'].mean():.2f} held-out {100 * ap['suite_held_out'].mean():.2f}")
    for k, v in summary["vs_frozen_dinov2"].items():
        print(f"  CLIP - DINOv2 [{k}]: {v['delta_pp']:+.2f} pp, 95% CI [{v['ci95_pp'][0]:.2f}, {v['ci95_pp'][1]:.2f}], p={v['p']:.4f}")


if __name__ == "__main__":
    main()

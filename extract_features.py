"""Stage 2, step 1: cache DINOv2 ViT-S/14 CLS features for every view the head experiments need.

Reuses the pilot's manifest.csv, preprocessing and blur so that the cached frozen features
reproduce the pilot numbers (42.71% clean mAP, 31.43% blurred-query mAP).

Views
  fit images (role=fit, 9,063):            clean, aug x2, blur x2   (blur radius ~ U[1, 4], native resolution)
  reserved validation (role=reserved_validation, 1,130): clean       (used only for model selection)
  pilot gallery (990):                       clean
  pilot queries (150):                       clean, blur radius 3    (identical to the pilot)

Usage
  python extract_features.py dataset.zip ../results features.npz
  python extract_features.py dataset.zip ../results features.npz --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
"""
import argparse
import csv
import io
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SEED = 20261124
PILOT_BLUR = 3.0
FIT_VIEWS = ("clean", "aug", "aug", "blur", "blur")


def build_transforms():
    from torchvision import transforms as T
    norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    pre = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), norm])
    aug = T.Compose([
        T.RandomResizedCrop(224, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2, 0.05),
        T.ToTensor(), norm,
    ])
    return pre, aug


class ZipViews:
    """Map-style dataset: returns a (V, 3, 224, 224) stack of views for one image."""

    def __init__(self, zip_path, paths, views, seed):
        self.zip_path, self.paths, self.views, self.seed = str(zip_path), list(paths), tuple(views), seed
        self.archive = None
        self.pre, self.aug = None, None

    def __len__(self):
        return len(self.paths)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["archive"] = None
        return state

    def __getitem__(self, i):
        import torch
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
            self.pre, self.aug = build_transforms()
        with Image.open(io.BytesIO(self.archive.read(self.paths[i]))) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        out = []
        for v, kind in enumerate(self.views):
            item_seed = (self.seed * 1_000_003 + i * 97 + v) % (2**31)
            if kind == "clean":
                out.append(self.pre(image))
            elif kind == "aug":
                torch.manual_seed(item_seed)
                out.append(self.aug(image))
            elif kind == "blur":
                radius = float(np.random.default_rng(item_seed).uniform(1.0, 4.0))
                out.append(self.pre(image.filter(ImageFilter.GaussianBlur(radius))))
            elif kind == "blur3":
                out.append(self.pre(image.filter(ImageFilter.GaussianBlur(PILOT_BLUR))))
            else:
                raise ValueError(kind)
        return torch.stack(out)


def load_dino(args):
    import torch
    if args.dino_source:
        model = torch.hub.load(str(args.dino_source.resolve()), "dinov2_vits14", source="local", pretrained=False)
        model.load_state_dict(torch.load(args.dino_checkpoint, map_location="cpu", weights_only=True))
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
    return model.eval()


def encode(model, dataset, args, device, name):
    import torch
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.workers, pin_memory=device.type == "cuda",
                                         persistent_workers=False)
    chunks, done, start = [], 0, time.time()
    with torch.inference_mode():
        for batch in loader:
            b, v = batch.shape[:2]
            feats = model(batch.flatten(0, 1).to(device, non_blocking=True)).float().cpu().numpy()
            chunks.append(feats.reshape(b, v, -1))
            done += b
            if len(chunks) % 20 == 1 or done == len(dataset):
                print(f"  {name}: {done}/{len(dataset)} images ({time.time() - start:.0f}s)", flush=True)
    return np.concatenate(chunks)


def pilot_map(query, gallery, q_labels, g_labels):
    q = query / np.linalg.norm(query, axis=1, keepdims=True)
    g = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    order = np.argsort(-(q @ g.T), axis=1, kind="stable")
    hits = g_labels[order] == q_labels[:, None]
    ap = (hits * (hits.cumsum(1) / np.arange(1, hits.shape[1] + 1))).sum(1) / hits.sum(1)
    return float(ap.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_zip", type=Path)
    parser.add_argument("pilot_results", type=Path, help="folder with the pilot's manifest.csv")
    parser.add_argument("out", type=Path, help="output .npz")
    parser.add_argument("--batch-size", type=int, default=48, help="images per batch (each fit image has 5 views)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dino-source", type=Path)
    parser.add_argument("--dino-checkpoint", type=Path)
    args = parser.parse_args()

    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with (args.pilot_results / "manifest.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    classes = sorted({row["activity"] for row in manifest})
    cid = {c: i for i, c in enumerate(classes)}
    groups = {role: [r for r in manifest if r["role"] == role]
              for role in ("fit", "reserved_validation", "pilot_gallery", "pilot_query")}
    assert len(groups["pilot_query"]) == 150 and len(groups["pilot_gallery"]) == 990
    print({k: len(v) for k, v in groups.items()})

    model = load_dino(args).to(device)
    plan = {
        "fit": FIT_VIEWS,
        "reserved_validation": ("clean",),
        "pilot_gallery": ("clean",),
        "pilot_query": ("clean", "blur3"),
    }
    feats = {}
    for role, views in plan.items():
        paths = [r["archive_path"] for r in groups[role]]
        feats[role] = encode(model, ZipViews(args.dataset_zip, paths, views, SEED), args, device, role)

    labels = {role: np.array([cid[r["activity"]] for r in groups[role]]) for role in plan}
    clean_map = pilot_map(feats["pilot_query"][:, 0], feats["pilot_gallery"][:, 0], labels["pilot_query"], labels["pilot_gallery"])
    blur_map = pilot_map(feats["pilot_query"][:, 1], feats["pilot_gallery"][:, 0], labels["pilot_query"], labels["pilot_gallery"])
    print(f"reproduction check: frozen DINOv2 clean mAP {100 * clean_map:.2f}% (pilot 42.71%), "
          f"blurred {100 * blur_map:.2f}% (pilot 31.43%)")
    if abs(clean_map - 0.42712) > 0.001 or abs(blur_map - 0.31432) > 0.001:
        print("WARNING: differs from the pilot by more than 0.1 pp. Check the DINOv2 weights and preprocessing.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        classes=np.array(classes),
        fit_views=feats["fit"].astype(np.float32), fit_view_names=np.array(FIT_VIEWS), fit_labels=labels["fit"],
        val_x=feats["reserved_validation"][:, 0].astype(np.float32), val_labels=labels["reserved_validation"],
        gal_x=feats["pilot_gallery"][:, 0].astype(np.float32), gal_labels=labels["pilot_gallery"],
        gal_paths=np.array([r["archive_path"] for r in groups["pilot_gallery"]]),
        q_clean=feats["pilot_query"][:, 0].astype(np.float32), q_blur=feats["pilot_query"][:, 1].astype(np.float32),
        q_labels=labels["pilot_query"], q_paths=np.array([r["archive_path"] for r in groups["pilot_query"]]),
        q_activity=np.array([r["activity"] for r in groups["pilot_query"]]),
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

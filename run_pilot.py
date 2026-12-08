import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps


SEED = 20261124
QUERY_COUNT = 10
GALLERY_COUNT = 66
BLUR_RADIUS = 3.0


def image_from_zip(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def inspect_image(archive, name):
    try:
        image = image_from_zip(archive, name)
        digest = hashlib.sha256()
        digest.update(f"{image.width}:{image.height}:".encode())
        digest.update(image.tobytes())
        return name, digest.hexdigest(), None
    except (OSError, ValueError, SyntaxError) as error:
        return name, None, str(error)


def pilot_manifest(archive, archive_path, out):
    paths = defaultdict(list)
    index = {}
    for name in sorted(archive.namelist()):
        entry = PurePosixPath(name)
        if entry.suffix.lower() == ".jpg":
            paths[entry.parent.name].append(name)
        elif entry.name in {"train_image_info.json", "test_image_info.json"}:
            index[entry.name] = json.loads(archive.read(name))
    train_labels = index["train_image_info.json"]
    assert set(train_labels) == {PurePosixPath(name).name for name in paths["train"]}
    official = paths["gallery"] + paths["query_images"]
    assert set(index["test_image_info.json"]) == {PurePosixPath(name).name for name in official}
    assert len({PurePosixPath(name).name for names in paths.values() for name in names}) == sum(map(len, paths.values()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        inspected = list(pool.map(lambda name: inspect_image(archive, name), paths["train"] + official))
    hashes = {name: digest for name, digest, error in inspected if error is None}
    by_hash = defaultdict(list)
    for name in paths["train"]:
        if name in hashes:
            by_hash[hashes[name]].append(name)
    official_hashes = {hashes[name] for name in official if name in hashes}
    label = lambda name: train_labels[PurePosixPath(name).name]
    usable = defaultdict(list)
    overlaps = []
    conflicts = []
    duplicate_redundant = 0
    for digest, group in by_hash.items():
        if digest in official_hashes:
            overlaps.extend(group)
        elif len({label(name) for name in group}) > 1:
            conflicts.extend(group)
        else:
            usable[label(group[0])].append(group[0])
            duplicate_redundant += len(group) - 1
    rng = np.random.default_rng(SEED)
    rows = []
    for cls, eligible in sorted(usable.items()):
        order = rng.permutation(sorted(eligible))
        val_size = round(0.20 * len(order))
        assert val_size >= QUERY_COUNT + GALLERY_COUNT
        for i, name in enumerate(order):
            if i < QUERY_COUNT:
                role = "pilot_query"
            elif i < QUERY_COUNT + GALLERY_COUNT:
                role = "pilot_gallery"
            elif i < val_size:
                role = "reserved_validation"
            else:
                role = "fit"
            rows.append({"role": role, "activity": cls, "archive_path": name})
    audit = {
        "dataset_zip_bytes": archive_path.stat().st_size,
        "original_partition_counts": {k: len(v) for k, v in paths.items()},
        "annotated_classes": len(usable),
        "filename_overlaps": 0,
        "unreadable_images": [{"path": name, "error": error} for name, _, error in inspected if error],
        "exact_pixel_train_images_matching_official_partitions": len(overlaps),
        "exact_pixel_train_images_in_conflicting_label_groups_after_overlap_removal": len(conflicts),
        "redundant_exact_pixel_copies_removed_after_other_exclusions": duplicate_redundant,
        "exact_pixel_official_gallery_images_matching_official_queries": sum(
            hashes.get(name) in {hashes[q] for q in paths["query_images"] if q in hashes}
            for name in paths["gallery"]
        ),
        "retained_training_by_activity": {cls: len(names) for cls, names in sorted(usable.items())},
        "manifest_role_counts": dict(Counter(row["role"] for row in rows)),
        "seed": SEED,
        "hash_method": "SHA-256 of oriented RGB dimensions and pixel bytes",
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    save_csv(out / "manifest.csv", rows)
    return rows


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def histogram(image):
    rgb = np.asarray(image, dtype=np.int32) // 32
    codes = rgb[:, :, 0] * 64 + rgb[:, :, 1] * 8 + rgb[:, :, 2]
    hist = np.bincount(codes.ravel(), minlength=512).astype(np.float32)
    return np.sqrt(hist / hist.sum())


def normalize(features):
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def load_model(name, args):
    import torch
    from torchvision import transforms
    from torchvision.models import ResNet50_Weights, resnet50

    torch.set_num_threads(args.threads)
    if name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=None if args.resnet_checkpoint else weights)
        if args.resnet_checkpoint:
            model.load_state_dict(torch.load(args.resnet_checkpoint, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        preprocess = weights.transforms()
    elif name == "dinov2":
        if args.dino_source:
            model = torch.hub.load(str(args.dino_source.resolve()), "dinov2_vits14", source="local", pretrained=False)
            model.load_state_dict(torch.load(args.dino_checkpoint, map_location="cpu", weights_only=True))
        else:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
        preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    else:
        raise ValueError(f"Unknown encoder: {name}")
    return torch, model.eval(), preprocess


def extract(method, images, args):
    if method == "rgb_histogram":
        return normalize(np.stack([histogram(image) for image in images]))
    torch, model, preprocess = load_model(method, args)
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(images), args.batch_size):
            batch = torch.stack([preprocess(image) for image in images[i:i + args.batch_size]])
            chunks.append(model(batch).cpu().numpy())
            if i == 0 or (i // args.batch_size) % 8 == 7:
                print(f"{method} embeddings: {min(i + args.batch_size, len(images))}/{len(images)}", flush=True)
    return normalize(np.concatenate(chunks))


def compute_scores(method, condition, rankings, queries, gallery, example_rows):
    gallery_labels = np.array([item["activity"] for item in gallery])
    true_labels = np.array([item["activity"] for item in queries])
    hits = gallery_labels[rankings] == true_labels[:, None]
    positions = np.arange(1, len(gallery) + 1)
    ap = (hits * (hits.cumsum(axis=1) / positions)).sum(axis=1) / hits.sum(axis=1)
    rows = []
    for i, query in enumerate(queries):
        rows.append({
            "method": method, "condition": condition, "query": query["archive_path"],
            "activity": query["activity"], "AP": float(ap[i]),
            "P@5": float(hits[i, :5].mean()), "P@10": float(hits[i, :10].mean()),
        })
        if condition == "clean" and i in example_rows:
            for rank, idx in enumerate(rankings[i, :5], 1):
                example_rows[i].append({
                    "method": method, "rank": rank, "query": query["archive_path"],
                    "query_activity": query["activity"], "retrieved": gallery[idx]["archive_path"],
                    "retrieved_activity": gallery[idx]["activity"], "relevant": bool(hits[i, rank - 1]),
                })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_zip", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=["rgb_histogram", "resnet50", "dinov2"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dino-source", type=Path)
    parser.add_argument("--dino-checkpoint", type=Path)
    parser.add_argument("--resnet-checkpoint", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.dataset_zip) as archive:
        manifest_path = args.out / "manifest.csv"
        if manifest_path.exists():
            with manifest_path.open(newline="") as file:
                manifest = list(csv.DictReader(file))
        else:
            manifest = pilot_manifest(archive, args.dataset_zip, args.out)
        queries = [row for row in manifest if row["role"] == "pilot_query"]
        gallery = [row for row in manifest if row["role"] == "pilot_gallery"]
        assert len(queries) == 150 and len(gallery) == 990
        clean = [image_from_zip(archive, row["archive_path"]) for row in queries]
        blurred = [image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS)) for image in clean]
        gallery_images = [image_from_zip(archive, row["archive_path"]) for row in gallery]

    all_features = extract(args.method, gallery_images + clean + blurred, args)
    database = all_features[:len(gallery)]
    examples = {next(i for i, row in enumerate(queries) if row["activity"] == cls): []
                for cls in ("cycling", "texting")}
    rows = []
    for j, condition in enumerate(("clean", "blur_radius_3")):
        start = len(gallery) + j * len(queries)
        embeddings = all_features[start:start + len(queries)]
        rankings = np.argsort(-(embeddings @ database.T), axis=1, kind="stable")
        rows.extend(compute_scores(args.method, condition, rankings, queries, gallery, examples))

    save_csv(args.out / f"{args.method}_metrics.csv", rows)
    save_csv(args.out / f"{args.method}_examples.csv", [row for items in examples.values() for row in items])
    for condition in ("clean", "blur_radius_3"):
        selected = [row for row in rows if row["condition"] == condition]
        print(args.method, condition, {m: float(np.mean([r[m] for r in selected])) for m in ("AP", "P@5", "P@10")})


if __name__ == "__main__":
    main()

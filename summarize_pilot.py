import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


METHODS = ("rgb_histogram", "resnet50", "dinov2")
LABELS = dict(zip(METHODS, ("RGB histogram", "ResNet-50", "DINOv2 ViT-S/14")))
CLEAN, BLUR = "clean", "blur_radius_3"


def rows_from(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def mean_scores(rows):
    return {metric: float(np.mean([float(row[metric]) for row in rows]))
            for metric in ("AP", "P@5", "P@10")}


def panel(archive, out, methods, activity):
    def font(size, bold=False):
        suffix = "-Bold" if bold else ""
        return ImageFont.truetype(f"DejaVuSans{suffix}.ttf", size)

    def thumb(path):
        with Image.open(io.BytesIO(archive.read(path))) as image:
            return ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"),
                                (215, 175), color="#edf0f3")

    data = {method: [row for row in rows_from(out / f"{method}_examples.csv")
                     if row["query_activity"] == activity] for method in methods}
    query = data[methods[0]][0]["query"]
    assert all(len(rows) == 5 and rows[0]["query"] == query for rows in data.values())
    height = 170 + 230 * len(methods)
    canvas = Image.new("RGB", (1540, height), color="white")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 25), f"{activity.capitalize()} query: top five retrievals",
              fill="#152b45", font=font(38, True))
    draw.text((40, 83), "Same query and gallery for every method. Green marks a matching activity label.",
              fill="#38495d", font=font(22))
    for i in range(6):
        x = 40 + i * 245
        draw.text((x, 128), "Query / method" if i == 0 else f"Rank {i}", fill="#38495d", font=font(19, True))
    for i, (method, rows) in enumerate(data.items()):
        y = 162 + 230 * i
        canvas.paste(thumb(query), (40, y))
        draw.text((40, y + 183), LABELS[method], fill="#152b45", font=font(21, True))
        for j, row in enumerate(rows, 1):
            x = 40 + 245 * j
            canvas.paste(thumb(row["retrieved"]), (x, y))
            color = "#117444" if row["relevant"] == "True" else "#8d4234"
            draw.rectangle((x, y, x + 214, y + 174), outline=color, width=4)
            label = row["retrieved_activity"].replace("_", " ")
            draw.text((x, y + 183), label, fill=color, font=font(18, True))
    canvas.save(out / f"{activity}_top5.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_zip", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    methods = [method for method in METHODS if (out / f"{method}_metrics.csv").exists()]
    manifest = rows_from(out / "manifest.csv")
    classes = sorted({row["activity"] for row in manifest})
    query_ids = [(row["activity"], row["archive_path"]) for row in manifest if row["role"] == "pilot_query"]
    assert len(query_ids) == 150
    blocks = [[i for i, (label, _) in enumerate(query_ids) if label == cls] for cls in classes]
    rng = np.random.default_rng(20261124)
    iterations = 10000
    bootstrap = np.concatenate([rng.choice(block, size=(iterations, len(block)), replace=True)
                                for block in blocks], axis=1)
    signs = rng.choice((-1, 1), size=(iterations, len(query_ids)))
    N, R = 990, 66
    harmonic_mean = np.sum(1 / np.arange(1, N + 1)) / N
    random_ap = harmonic_mean + (R - 1) / (N - 1) * (1 - harmonic_mean)
    report = {"random_expected": {"AP": random_ap, "P@5": R / N, "P@10": R / N},
              "methods": {}, "paired_clean": {}}
    points = {}
    for method in methods:
        rows = rows_from(out / f"{method}_metrics.csv")
        clean = [row for row in rows if row["condition"] == CLEAN]
        blur = [row for row in rows if row["condition"] == BLUR]
        for group in (clean, blur):
            assert [(row["activity"], row["query"]) for row in group] == query_ids
            assert all(0 <= float(row[metric]) <= 1 for row in group for metric in ("AP", "P@5", "P@10"))
        clean_ap = np.array([float(row["AP"]) for row in clean])
        blur_ap = np.array([float(row["AP"]) for row in blur])
        points[method] = clean_ap
        report["methods"][method] = {
            "clean": mean_scores(clean),
            "blur": mean_scores(blur),
            "blur_delta_AP_95pct_interval": np.quantile((blur_ap-clean_ap)[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
            "clean_per_activity_AP": {cls: float(clean_ap[block].mean()) for cls, block in zip(classes, blocks)},
        }

    if "dinov2" in points:
        paired = []
        for baseline in ("rgb_histogram", "resnet50"):
            if baseline not in points:
                continue
            delta = points["dinov2"] - points[baseline]
            observed = float(delta.mean())
            p = (1 + np.sum(np.abs((delta * signs).mean(axis=1)) >= abs(observed))) / (iterations + 1)
            paired.append((baseline, observed, float(p),
                           np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()))
        adjusted = 0.0
        for i, (baseline, observed, p, interval) in enumerate(sorted(paired, key=lambda row: row[2])):
            adjusted = max(adjusted, min(1.0, (len(paired) - i) * p))
            report["paired_clean"][baseline] = {"dinov2_minus_baseline_AP": observed,
                                                  "bootstrap_95pct_interval": interval,
                                                  "randomization_p_holm": adjusted}

    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with ZipFile(args.dataset_zip) as archive:
        for cls in ("cycling", "texting"):
            panel(archive, out, methods, cls)


if __name__ == "__main__":
    main()

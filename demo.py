"""W12: Gradio demo (CPU). Choose or upload a query, pick a degradation and severity, and switch between frozen
DINOv2, the trained SupCon-256 head, and the blends (V2 alpha = 0.5, V6 novelty-adaptive). Shows the top 10 with
labels, scores and whether each matches the query's activity.

Evaluation discipline: before the Dec 19 scoring run, the gallery is the pilot gallery (development data) and no
external images are shown. Once results_final/run_record.json exists, --gallery official and --external N (N
Stanford-40 images per class, research use) become available, so queries from activities outside the 15 can be
shown in the presentation.

Usage
  python demo.py build                     # precompute gallery features (GPU if available), once per gallery
  python demo.py run                       # launch on CPU at http://127.0.0.1:7860
  python demo.py build --gallery official --external 5     # after the final run
  python demo.py run   --gallery official --external 5
"""
import argparse
import csv
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import degrade
import open_set as osr

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "demo_cache"
FINAL_RECORD = ROOT / "results_final" / "run_record.json"
STANFORD_ZIP = Path(os.environ.get("IRS_DATA", "C:/data")) / "stanford40" / "Stanford40_JPEGImages.zip"
DEG_TYPES = ["none"] + list(degrade.SUITE)
METHODS = ["Frozen DINOv2", "Trained head (SupCon-256)", "Blend, alpha = 0.5 (V2)", "Adaptive blend (V6)"]


def gallery_items(args):
    if (args.gallery == "official" or args.external) and not FINAL_RECORD.exists():
        raise SystemExit("the official gallery and external images unlock after the final scoring run")
    items = []
    if args.gallery == "official":
        from near_dup_audit import official_items
        with ZipFile(ROOT / "dataset.zip") as z:
            items = [{"source": str(ROOT / "dataset.zip"), "path": r["archive_path"], "label": r["activity"], "set": "HAR"}
                     for r in official_items(z) if r["role"] == "official_gallery"]
    else:
        man = csv.DictReader((ROOT / "results_w1" / "manifest.csv").open(newline=""))
        items = [{"source": str(ROOT / "dataset.zip"), "path": r["archive_path"], "label": r["activity"], "set": "HAR"}
                 for r in man if r["role"] == "pilot_gallery"]
    if args.external:
        rows = list(csv.DictReader((ROOT / "results_ext" / "manifest_stanford40.csv").open(newline="")))
        rng = np.random.default_rng(20261222)
        for c in sorted({r["class"] for r in rows}):
            cls = [r for r in rows if r["class"] == c]
            for i in rng.choice(len(cls), min(args.external, len(cls)), replace=False):
                items.append({"source": cls[i]["source"], "path": cls[i]["path"], "label": c, "set": "Stanford-40"})
    return items


_zips = {}


def read_image(source, path):
    if source.lower().endswith(".zip"):
        data = _zips.setdefault(source, ZipFile(source)).read(path)
    else:
        data = (Path(source) / path).read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def cache_name(args):
    return CACHE / f"gallery_{args.gallery}_ext{args.external}.npz"


def build(args):
    import torch
    from extract_features import build_transforms, load_dino
    items = gallery_items(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_dino(argparse.Namespace(dino_source=ROOT / "dinov2-source", dino_checkpoint=ROOT / "dinov2_vits14_pretrain.pth")).to(device)
    pre = build_transforms()[0]
    feats = []
    with torch.inference_mode():
        for s in range(0, len(items), 64):
            x = torch.stack([pre(read_image(it["source"], it["path"])) for it in items[s:s + 64]]).to(device)
            feats.append(model(x).float().cpu().numpy())
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cache_name(args), x=np.concatenate(feats), items=np.array([json.dumps(i) for i in items]))
    print(f"saved {cache_name(args)}: {len(items)} images")


def run(args):
    import gradio as gr
    import torch
    from extract_features import load_dino
    from heads_store import get_head
    from run_heads import load
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    z = np.load(cache_name(args))
    gx, items = z["x"], [json.loads(s) for s in z["items"]]
    model = load_dino(argparse.Namespace(dino_source=ROOT / "dinov2-source", dino_checkpoint=ROOT / "dinov2_vits14_pretrain.pth")).eval()
    d = load(ROOT / "features_w1.npz")
    head = get_head(d, "supcon_256", 0, cpu, ROOT / "models", ROOT / "heads_results_w6" / "summary_heads.json")  # trains it once if missing
    f_fit = d["fit_views"][:, d["fit_view_names"].index("clean")]
    h_fit = head(f_fit)
    s_h, s_f = osr.sigma(h_fit), osr.sigma(f_fit)
    cents = osr.centroids(h_fit, d["fit_labels"])
    v6 = json.loads((ROOT / "adaptive_results" / "summary_supcon.json").read_text())["chosen"]
    thr = float(np.percentile(osr.familiarity(h_fit, cents), v6["pct"]))
    gh = head(gx)
    from torchvision.transforms import functional as F

    # example queries: 2 pilot queries per activity (development data); external examples after the final run
    man = list(csv.DictReader((ROOT / "results_w1" / "manifest.csv").open(newline="")))
    ex = {}
    for r in man:
        if r["role"] == "pilot_query" and sum(k.startswith(r["activity"] + " #") for k in ex) < 2:
            ex[f"{r['activity']} #{sum(k.startswith(r['activity'] + ' #') for k in ex) + 1}"] = (str(ROOT / "dataset.zip"), r["archive_path"], r["activity"])
    if args.external:
        gal_paths = {it["path"] for it in items}
        rows = [r for r in csv.DictReader((ROOT / "results_ext" / "manifest_stanford40.csv").open(newline=""))
                if r["path"] not in gal_paths]
        for c in ("fishing", "playing_violin", "riding_a_horse", "cooking", "shooting_an_arrow", "brushing_teeth"):
            r = next(r for r in rows if r["class"] == c)
            ex[f"[Stanford-40, novel] {c}"] = (r["source"], r["path"], c)

    def search(example, upload, deg, sev, method):
        if upload is not None:
            img, qlabel = upload.convert("RGB"), None
        elif example:
            src, path, qlabel = ex[example]
            img = read_image(src, path)
        else:
            return None, [], "Choose an example or upload a photo."
        crop = degrade.center_crop(img)
        if deg != "none":
            crop = degrade.degrade(crop, deg, int(sev), "demo")
        x = F.normalize(F.to_tensor(crop), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))[None]
        with torch.inference_mode():
            qf = model(x).numpy()
        qh = head(qf)
        fam = float(osr.familiarity(qh, cents)[0])
        if method == METHODS[0]:
            s = osr.cos(qf, gx)[0]
            note = "frozen DINOv2 cosine"
        elif method == METHODS[1]:
            s = osr.cos(qh, gh)[0]
            note = "SupCon-256 head cosine"
        else:
            a = 0.5 if method == METHODS[2] else float(osr.adaptive_alpha(np.array([fam]), thr, v6["alpha_hi"], v6["alpha_lo"])[0])
            s = (a * osr.cos(qh, gh) / s_h + (1 - a) * osr.cos(qf, gx) / s_f)[0]
            note = f"blend with alpha = {a:.1f}"
        top = np.argsort(-s)[:10]
        out = []
        for i in top:
            it = items[i]
            ok = "" if qlabel is None else (" ✓" if it["label"] == qlabel else " ✗")
            out.append((read_image(it["source"], it["path"]), f"{it['label']} ({it['set']}) {s[i]:.2f}{ok}"))
        hits = "" if qlabel is None else f" | {sum(items[i]['label'] == qlabel for i in top)}/10 match '{qlabel}'"
        known = "looks like a known activity" if fam >= thr else "looks unfamiliar (novel?)"
        return crop, out, f"{note} | familiarity {fam:.2f} (threshold {thr:.2f}): {known}{hits}"

    with gr.Blocks(title="Same Activity, Different Look") as ui:
        gr.Markdown(f"## Same Activity, Different Look: query-by-example activity retrieval\n"
                    f"Gallery: {len(items)} images ({args.gallery} HAR gallery"
                    f"{f' + {args.external} Stanford-40 images per class' if args.external else ''}). CPU inference.")
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(list(ex), label="Example query", value=list(ex)[0])
                upload = gr.Image(type="pil", label="...or upload a photo (overrides the example)")
                deg = gr.Dropdown(DEG_TYPES, value="none", label="Degradation")
                sev = gr.Slider(1, 3, value=2, step=1, label="Severity")
                method = gr.Radio(METHODS, value=METHODS[3], label="Model")
                go = gr.Button("Search", variant="primary")
                shown = gr.Image(label="Query as the model sees it (224 x 224)")
            with gr.Column(scale=3):
                info = gr.Markdown()
                results = gr.Gallery(label="Top 10", columns=5, height="auto")
        go.click(search, [example, upload, deg, sev, method], [shown, results, info])
    ui.launch(server_name="127.0.0.1", server_port=args.port)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "run"])
    p.add_argument("--gallery", choices=["pilot", "official"], default="pilot")
    p.add_argument("--external", type=int, default=0, help="Stanford-40 images per class in the gallery (after the final run)")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()

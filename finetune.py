"""W8: partial fine-tuning of DINOv2 ViT-S/14 (last 2 blocks + final norm) with a SupCon-256 head.

PRD: backbone lr 1e-5; head = the selected SupCon setting at d = 256 (lr 3e-4, tau 0.2, read from run_heads'
summary); 20 epochs with image-level augmentation on the GPU (same augmentation as the cached views: random
resized crop 0.35-1, flip, color jitter 0.3/0.3/0.2/0.05); class-balanced batches (15 x 16 images, 2 views each);
AdamW, weight decay 1e-4; checkpoint chosen by leave-one-out mAP on the reserved validation images (every 2
epochs); seeds 0, 1, 2. The head's input standardization uses the frozen fit-set statistics. bf16 autocast.
GPU training is not bit-for-bit deterministic; the seed spread is reported.

Saves models/finetune_256_seed<s>.pt (trainable backbone parameters + head + standardization) and evaluates
on the pilot split (clean, pilot blur) against frozen DINOv2 and the SupCon-256 head.

Usage
  python finetune.py dataset.zip results_w1 features_w1.npz finetune_results
"""
import argparse
import csv
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from extract_features import build_transforms, load_dino
from run_heads import BLUR, CLEAN, SEEDS, Stats, load, loo_map, retrieve, supcon_loss

EPOCHS = 20
EVAL_EVERY = 2
BACKBONE_LR = 1e-5
PER_CLASS = 16
DINO = argparse.Namespace(dino_source=Path("dinov2-source"), dino_checkpoint=Path("dinov2_vits14_pretrain.pth"))


class ZipImages:
    def __init__(self, zip_path, paths, mode, labels=None):
        self.zip_path, self.paths, self.mode, self.z, self.t = str(zip_path), list(paths), mode, None, None
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getstate__(self):
        return {**self.__dict__, "z": None}

    def __getitem__(self, i):
        import torch
        if self.z is None:
            self.z = ZipFile(self.zip_path)
            self.t = build_transforms()
        with Image.open(io.BytesIO(self.z.read(self.paths[i]))) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        if self.mode == "train":
            return torch.stack([self.t[1](im), self.t[1](im)]), int(self.labels[i])
        if self.mode == "blur":
            im = im.filter(ImageFilter.GaussianBlur(3.0))
        return self.t[0](im)


class BalancedBatches:
    def __init__(self, labels, steps, seed):
        self.by_class = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        self.steps, self.rng = steps, np.random.default_rng(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield np.concatenate([self.rng.choice(b, PER_CLASS, replace=False) for b in self.by_class]).tolist()


def build_model(head_dim, device):
    import torch.nn as nn
    dino = load_dino(DINO)
    for p in dino.parameters():
        p.requires_grad = False
    trainable = list(dino.blocks[-2:].parameters()) + list(dino.norm.parameters())
    for p in trainable:
        p.requires_grad = True
    head = nn.Sequential(nn.Linear(384, 512), nn.GELU(), nn.Linear(512, head_dim))
    return dino.to(device), head.to(device), trainable


def forward_ft(dino, x):
    """DINOv2 CLS feature with the frozen blocks run without autograd (same output as dino(x))."""
    import torch
    with torch.no_grad():  # chunked to keep the transient attention memory small on an 8 GB laptop GPU
        parts = []
        for c in x.split(120):
            t = dino.prepare_tokens_with_masks(c)
            for blk in dino.blocks[:-2]:
                t = blk(t)
            parts.append(t)
        t = torch.cat(parts)
    from torch.utils.checkpoint import checkpoint
    for blk in dino.blocks[-2:]:  # gradient checkpointing: recompute in backward instead of storing activations
        t = checkpoint(blk, t, use_reentrant=False) if torch.is_grad_enabled() else blk(t)
    return dino.norm(t)[:, 0]


def set_train(dino, head):
    dino.eval()  # frozen part stays in eval mode
    dino.blocks[-2:].train()
    dino.norm.train()
    head.train()


class FineTuned:
    """Embedding function of a fine-tuned checkpoint: images (normalized tensors) -> head output."""

    def __init__(self, path, device):
        import torch
        ck = torch.load(path, map_location=device, weights_only=False)
        self.dino, self.head, _ = build_model(ck["head_dim"], device)
        self.dino.load_state_dict(ck["backbone_trainable"], strict=False)
        self.head.load_state_dict(ck["head"])
        self.mu = torch.as_tensor(ck["mu"], device=device)
        self.sd = torch.as_tensor(ck["sd"], device=device)
        self.dino.eval(), self.head.eval()
        self.device = device

    def __call__(self, x):
        import torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.head((self.dino(x.to(self.device)).float() - self.mu) / self.sd).float().cpu().numpy()


def embed_loader(fn, loader):
    return np.concatenate([fn(x) for x in loader])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_zip", type=Path)
    p.add_argument("manifest_dir", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    cfg = json.loads(Path("heads_results_w6/summary_heads.json").read_text())["methods"]["supcon_256"]["config"]
    d = load(args.features)
    clean = d["fit_view_names"].index("clean")
    mu, sd = d["fit_views"][:, clean].mean(0), d["fit_views"][:, clean].std(0) + 1e-6
    man = list(csv.DictReader((args.manifest_dir / "manifest.csv").open(newline="")))
    classes = sorted({r["activity"] for r in man})
    rows = {k: [r for r in man if r["role"] == k] for k in ("fit", "reserved_validation", "pilot_query", "pilot_gallery")}
    lab = {k: np.array([classes.index(r["activity"]) for r in v]) for k, v in rows.items()}
    paths = {k: [r["archive_path"] for r in v] for k, v in rows.items()}
    eval_loader = lambda k, mode="clean": torch.utils.data.DataLoader(  # noqa: E731
        ZipImages(args.dataset_zip, paths[k], mode), batch_size=128, num_workers=args.workers)
    steps = len(lab["fit"]) // (len(classes) * PER_CLASS)
    log_f = (args.out / "log.txt").open("a")

    def log(m):
        print(m, flush=True)
        log_f.write(m + "\n")
        log_f.flush()

    log(f"config: head {cfg}, backbone lr {BACKBONE_LR}, epochs {EPOCHS}, steps/epoch {steps}")
    results = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        dino, head, trainable = build_model(cfg["dim"], device)
        opt = torch.optim.AdamW([{"params": trainable, "lr": BACKBONE_LR}, {"params": head.parameters(), "lr": cfg["lr"]}],
                                weight_decay=1e-4)
        mu_t, sd_t = torch.as_tensor(mu, device=device), torch.as_tensor(sd, device=device)
        train_ds = ZipImages(args.dataset_zip, paths["fit"], "train", lab["fit"])
        best, t0 = (-1.0, None, 0, None), time.time()
        for epoch in range(1, EPOCHS + 1):
            set_train(dino, head)
            loader = torch.utils.data.DataLoader(
                train_ds, batch_sampler=BalancedBatches(lab["fit"], steps, seed * 100 + epoch), num_workers=args.workers)
            for x, y in loader:
                x = x.to(device, non_blocking=True).flatten(0, 1)
                y = y.to(device).repeat_interleave(2)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = head((forward_ft(dino, x).float() - mu_t) / sd_t)
                loss = supcon_loss(F.normalize(z.float(), dim=1), y, cfg["tau"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch % EVAL_EVERY == 0 or epoch == EPOCHS:
                dino.eval(), head.eval()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    v = np.concatenate([head((dino(x.to(device)).float() - mu_t) / sd_t).float().cpu().numpy()
                                        for x in eval_loader("reserved_validation")])
                m = loo_map(v, lab["reserved_validation"])
                log(f"seed {seed} epoch {epoch}: loss {loss.item():.4f}, val {m:.4f} ({time.time() - t0:.0f}s)")
                if m > best[0]:
                    best = (m, {k: t.detach().clone() for k, t in dino.state_dict().items()
                                if k.startswith(("blocks.10.", "blocks.11.", "norm."))},
                            epoch, {k: t.detach().clone() for k, t in head.state_dict().items()})
        path = Path("models") / f"finetune_256_seed{seed}.pt"
        torch.save({"backbone_trainable": best[1], "head": best[3], "head_dim": cfg["dim"], "mu": mu, "sd": sd,
                    "val_loo_map": best[0], "best_epoch": best[2], "config": {**cfg, "backbone_lr": BACKBONE_LR,
                    "epochs": EPOCHS, "trainable": "blocks 10-11 + norm"}, "seed": seed}, path)
        log(f"seed {seed}: best val {best[0]:.4f} at epoch {best[2]}; saved {path}")
        fn = FineTuned(path, device)
        g = embed_loader(fn, eval_loader("pilot_gallery"))
        results[seed] = {c: retrieve(embed_loader(fn, eval_loader("pilot_query", mode)), g, lab["pilot_query"], lab["pilot_gallery"])[0]
                         for c, mode in ((CLEAN, "clean"), (BLUR, "blur"))}
        results[seed]["val"] = best[0]
        del dino, head, opt, fn
        torch.cuda.empty_cache()

    # summary vs frozen and SupCon-256 (per-query AP from the W6 run)
    ref = {}
    for r in csv.DictReader(Path("heads_results_w6/heads_metrics.csv").open(newline="")):
        if r["method"] in ("frozen", "supcon_256") and r["condition"] in (CLEAN, BLUR):
            ref.setdefault((r["method"], r["condition"]), []).append(float(r["AP"]))
    st = Stats(lab["pilot_query"])
    summ = {"seeds": {s: {"val": float(v["val"]), CLEAN: float(v[CLEAN].mean()), BLUR: float(v[BLUR].mean())} for s, v in results.items()}}
    for c in (CLEAN, BLUR):
        ap = np.mean([v[c] for v in results.values()], 0)
        summ[c] = {"mAP": float(ap.mean()), "vs_frozen": st.paired(ap, np.array(ref[("frozen", c)])),
                   "vs_supcon256": st.paired(ap, np.array(ref[("supcon_256", c)]))}
        log(f"finetune_256 {c}: mAP {100 * ap.mean():.2f} | vs SupCon-256 head {summ[c]['vs_supcon256']['delta_pp']:+.2f} "
            f"[{summ[c]['vs_supcon256']['ci95_pp'][0]:.2f}, {summ[c]['vs_supcon256']['ci95_pp'][1]:.2f}]")
    (args.out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")


if __name__ == "__main__":
    main()

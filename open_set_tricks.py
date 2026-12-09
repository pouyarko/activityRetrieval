"""Open-set tricks on HAR development data (after the Dec 9 research review): four ideas for retrieving activities
outside the training classes, tuned on the reserved validation images and evaluated on the pilot split.
The official sets and the external datasets (BU101, Stanford-40) are not read.

  1. person focus    a COCO person detector (torchvision Faster R-CNN v2) finds people; two features:
                     person-crop CLS (union of person boxes, squared) and person-patch mean (DINOv2 patch tokens
                     whose centres fall in a person box); each blended with the whole-image CLS (weight on val)
  2. nuisance        directions along which a fit image's own augmented / blurred views differ (label-free) are
                     projected out (k) or down-weighted (whitening, lambda); centring alone as a control
  3. re-ranking      k-reciprocal re-ranking (Zhong et al. 2017) and alpha query expansion, on frozen features
  4. heads           per protocol D fold (10 seen activities, seeds 0-2): residual head z = l2n(f) + beta*g(x)
                     (g zero-initialised; beta scaled at test time, WiSE-style) and a SupCon head with a
                     keep-the-geometry loss (MSE between head and frozen cosine matrices in the batch)

Frozen-feature tricks (1-3) never see labels of any test class, so they are scored on the whole pilot split
(150 queries x 990 gallery, 15 activities) and on protocol D's restricted unseen subsets. Heads (4) are scored like
protocol D (restricted seen/unseen per fold, pooled) and on the mixed gallery (all 990 images, queries split into
seen/unseen for the fold), which is closer to an external dataset. Settings are chosen on reserved validation:
leave-one-out mAP on all 1,129 images (frozen tricks) or with each fold's head (heads; "val mixed").

Usage
  python open_set_tricks.py dataset.zip results_w1 features_w1.npz folds_results tricks_results --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
"""
import argparse
import copy
import csv
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import open_set as osr
from folds import fold_groups, subset
from run_heads import SEEDS, Stats, l2n, load, loo_map, supcon_loss

ALPHAS = [round(0.1 * i, 1) for i in range(11)]


# ============================================================================ metrics
def ap_scores(s, ql, gl, exclude_self=False):
    return osr.ap_from_scores(s, ql, gl, exclude_self=exclude_self)[0]


def loo_from_scores(s, labels):
    return float(ap_scores(s, labels, labels, exclude_self=True).mean())


# ============================================================================ 1. person-focused features
def extract_person_features(zip_path, paths, args, device):
    """Per image: whole CLS, mean patch, person-patch mean, person-crop CLS, has_person."""
    import torch
    import torchvision
    from torchvision import transforms as T
    from extract_features import load_dino

    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()
    dino = load_dino(args).to(device)
    norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    pre = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), norm])
    sq = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
    out = {k: [] for k in ("cls", "mean_patch", "person_patch", "person_crop", "has_person", "person_frac")}
    archive = ZipFile(zip_path)
    t0 = time.time()
    with torch.inference_mode():
        for i, p in enumerate(paths):
            with Image.open(io.BytesIO(archive.read(p))) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
            W, H = img.size
            r = det([T.functional.to_tensor(img).to(device)])[0]
            keep = (r["labels"] == 1) & (r["scores"] >= 0.5)
            boxes = r["boxes"][keep].cpu().numpy()
            ff = dino.forward_features(pre(img)[None].to(device))
            cls = ff["x_norm_clstoken"][0].float().cpu().numpy()
            patches = ff["x_norm_patchtokens"][0].float().cpu().numpy()  # 256 x 384, 16 x 16 grid of 14 px
            out["cls"].append(cls)
            out["mean_patch"].append(patches.mean(0))
            if len(boxes):
                s = 256 / min(W, H)
                ox, oy = (W * s - 224) / 2, (H * s - 224) / 2
                c = (np.arange(16) + 0.5) * 14
                cx, cy = np.meshgrid(c, c)  # patch centres in crop coordinates (row-major like the tokens)
                inside = np.zeros((16, 16), bool)
                for x1, y1, x2, y2 in boxes:
                    inside |= (cx >= x1 * s - ox) & (cx <= x2 * s - ox) & (cy >= y1 * s - oy) & (cy <= y2 * s - oy)
                inside = inside.ravel()
                out["person_patch"].append(patches[inside].mean(0) if inside.any() else patches.mean(0))
                out["person_frac"].append(float(inside.mean()))
                x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
                x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
                side = max(x2 - x1, y2 - y1) * 1.1
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                box = (max(0, mx - side / 2), max(0, my - side / 2), min(W, mx + side / 2), min(H, my + side / 2))
                crop = img.crop(tuple(int(round(v)) for v in box))
                out["person_crop"].append(dino(sq(crop)[None].to(device))[0].float().cpu().numpy())
                out["has_person"].append(True)
            else:
                out["person_patch"].append(patches.mean(0))
                out["person_crop"].append(cls)
                out["has_person"].append(False)
                out["person_frac"].append(0.0)
            if (i + 1) % 500 == 0 or i + 1 == len(paths):
                print(f"  person features {i + 1}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
    return {k: np.array(v) for k, v in out.items()}


# ============================================================================ 2. nuisance directions
def nuisance_basis(fit_views):
    """Eigen-decomposition of the covariance of differences between views of the same image (no labels)."""
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4)]
    diffs = np.concatenate([fit_views[:, a] - fit_views[:, b] for a, b in pairs]).astype(np.float64)
    cov = diffs.T @ diffs / len(diffs)
    evals, evecs = np.linalg.eigh(cov)
    return evals[::-1], evecs[:, ::-1]


def nuisance_project(x, mu, evecs, k):
    z = x - mu
    if k:
        v = evecs[:, :k]
        z = z - (z @ v) @ v.T
    return z


def nuisance_whiten(x, mu, evals, evecs, lam):
    scale = 1.0 / np.sqrt(evals + lam * evals.mean())
    return ((x - mu) @ evecs) * scale


# ============================================================================ 3. re-ranking
def k_reciprocal(sim, k1=20, k2=6, lam=0.3):
    """Zhong et al. (CVPR 2017) on one pool (queries are pool members). sim: cosine similarities (n x n).
    Returns a distance matrix (lower is closer)."""
    n = sim.shape[0]
    dist = np.clip(2 - 2 * sim, 0, None)
    dist = dist / dist.max(axis=0, keepdims=True)
    rank = np.argsort(dist, axis=1)
    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        fwd = rank[i, :k1 + 1]
        recip = fwd[np.any(rank[fwd, :k1 + 1] == i, axis=1)]
        exp = recip
        for c in recip:
            cf = rank[c, :int(round(k1 / 2)) + 1]
            cr = cf[np.any(rank[cf, :int(round(k1 / 2)) + 1] == c, axis=1)]
            if len(np.intersect1d(cr, recip)) > 2 / 3 * len(cr):
                exp = np.append(exp, cr)
        exp = np.unique(exp)
        w = np.exp(-dist[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    inter = np.minimum(V[:, None, :], V[None, :, :]).sum(-1) if n <= 600 else _min_sum(V)
    jac = 1 - inter / (2 - inter)
    return jac * (1 - lam) + dist * lam


def _min_sum(V):
    n = V.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    nz = [np.flatnonzero(V[:, j]) for j in range(n)]
    for j in range(n):
        rows = nz[j]
        if len(rows):
            out[np.ix_(rows, rows)] += np.minimum(V[rows, j][:, None], V[rows, j][None, :])
    return out


def aqe(q, g, k, alpha, exclude_self=False):
    """alpha query expansion: q' = q + sum of top-k gallery neighbours weighted by sim^alpha."""
    q, g = l2n(q), l2n(g)
    s = q @ g.T
    if exclude_self:
        np.fill_diagonal(s, -np.inf)
    idx = np.argsort(-s, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(s, idx, 1), 0, None) ** alpha
    q2 = q + (w[:, :, None] * g[idx]).sum(1)
    return l2n(q2) @ g.T


def pool_scores(q, g):
    """Cosine on the pool [q; g] (for k-reciprocal); returns (pool sim, nq)."""
    p = l2n(np.concatenate([q, g]))
    return p @ p.T, len(q)


# ============================================================================ 4. heads
def train_variant(dk, cfg, seed, kind, geo_lambda, args, device):
    """kind: 'residual' (z = l2n(f) + beta*g(x), g zero-init, 384-d) or 'geo' (384-512-256 head, SupCon + geometry)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = len(dk["classes"])
    clean = dk["fit_view_names"].index("clean")
    mu = dk["fit_views"][:, clean].mean(0)
    sd = dk["fit_views"][:, clean].std(0) + 1e-6
    pool = np.array([i for i, n in enumerate(dk["fit_view_names"]) if n in ("clean", "aug")])
    raw = torch.as_tensor(dk["fit_views"], dtype=torch.float32, device=device)
    feats = (raw - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
    labels = torch.as_tensor(dk["fit_labels"], dtype=torch.long, device=device)
    by_class = [np.flatnonzero(dk["fit_labels"] == c) for c in range(C)]
    per_class = min(args.per_class, min(len(b) for b in by_class))
    steps = max(1, len(dk["fit_labels"]) // (C * per_class))
    out_dim = 384 if kind == "residual" else 256
    g = nn.Sequential(nn.Linear(384, 512), nn.GELU(), nn.Linear(512, out_dim)).to(device)
    if kind == "residual":
        nn.init.zeros_(g[2].weight)
        nn.init.zeros_(g[2].bias)
    opt = torch.optim.AdamW(g.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    def forward(x_raw, x_std, beta=1.0):
        if kind == "residual":
            return F.normalize(x_raw, dim=1) + beta * g(x_std)
        return g(x_std)

    def make_embed(state, beta=1.0):
        net = copy.deepcopy(g)
        net.load_state_dict(state)
        net.eval()

        def embed(x):
            with torch.no_grad():
                xr = torch.as_tensor(x, dtype=torch.float32, device=device)
                xs = (xr - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
                z = F.normalize(xr, dim=1) + beta * net(xs) if kind == "residual" else net(xs)
            return z.cpu().numpy()
        return embed

    best = (-1.0, None, 0)
    for epoch in range(1, args.epochs + 1):
        for _ in range(steps):
            idx = np.concatenate([rng.choice(b, per_class, replace=False) for b in by_class])
            pick = pool[np.argsort(rng.random((len(idx), len(pool))), axis=1)[:, :2]]
            rows = torch.as_tensor(np.repeat(idx, 2), device=device)
            cols = torch.as_tensor(pick.ravel(), device=device)
            xr, xs, yb = raw[rows, cols], feats[rows, cols], labels[rows]
            z = F.normalize(forward(xr, xs), dim=1)
            loss = supcon_loss(z, yb, cfg["tau"])
            if kind == "geo" and geo_lambda > 0:
                fz = F.normalize(xr, dim=1)
                off = ~torch.eye(len(z), dtype=torch.bool, device=device)
                loss = loss + geo_lambda * ((z @ z.T - fz @ fz.T)[off] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = loo_map(make_embed(g.state_dict())(dk["val_x"]), dk["val_labels"])
            if m > best[0]:
                best = (m, copy.deepcopy(g.state_dict()), epoch)
    return (lambda beta=1.0: make_embed(best[1], beta)), best[0], best[2]


# ============================================================================ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_zip", type=Path)
    p.add_argument("manifest_dir", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("folds_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dino-source", type=Path)
    p.add_argument("--dino-checkpoint", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--per-class", type=int, default=16)
    p.add_argument("--skip", nargs="*", default=[])
    args = p.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    logf = (args.out / "log.txt").open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    d = load(args.features)
    classes = d["classes"]
    ql, gl, vl = d["q_labels"], d["gal_labels"], d["val_labels"]
    groups = fold_groups(classes)
    st_q = Stats(ql)
    summary = {"frozen": {}, "rerank": {}, "heads": {}}

    def report_frozen(name, q, g, v, scores_fn=None):
        """val LOO, pilot (150 x 990) and protocol D restricted unseen (pooled) for a frozen representation."""
        sc = scores_fn or (lambda a, b, ex=False: osr.cos(a, b))
        val = loo_from_scores(sc(v, v, True), vl)
        pilot = ap_scores(sc(q, g), ql, gl)
        pooled = np.full(len(ql), np.nan)
        for unseen in groups:
            qm, gm = np.isin(ql, unseen), np.isin(gl, unseen)
            pooled[qm] = ap_scores(sc(q[qm], g[gm]), ql[qm], gl[gm])
        return {"val_loo": val, "pilot": float(pilot.mean()), "unseen_restricted": float(pooled.mean()),
                "_pilot_ap": pilot, "_unseen_ap": pooled}

    # ---------------------------------------------------------------- frozen baseline and cheap pooling
    base = report_frozen("frozen_cls", d["q_clean"], d["gal_x"], d["val_x"])
    summary["frozen"]["CLS (baseline)"] = base

    # ---------------------------------------------------------------- 1. person focus
    cache = args.out / "person_features.npz"
    rows = list(csv.DictReader((args.manifest_dir / "manifest.csv").open(newline="")))
    paths = {role: [r["archive_path"] for r in rows if r["role"] == role]
             for role in ("reserved_validation", "pilot_gallery", "pilot_query")}
    if "person" not in args.skip:
        if cache.exists():
            pf = dict(np.load(cache))
        else:
            allp = paths["reserved_validation"] + paths["pilot_gallery"] + paths["pilot_query"]
            pf = extract_person_features(args.dataset_zip, allp, args, device)
            np.savez(cache, **pf)
        nv, ng = len(paths["reserved_validation"]), len(paths["pilot_gallery"])
        sl = {"v": slice(0, nv), "g": slice(nv, nv + ng), "q": slice(nv + ng, None)}
        drift = float(np.abs(l2n(pf["cls"][sl["q"]]) - l2n(d["q_clean"])).max())
        log(f"person features: {pf['has_person'].mean() * 100:.1f}% of images with a person (score >= 0.5); "
            f"mean person area {100 * pf['person_frac'][pf['has_person']].mean():.0f}% of patches; "
            f"CLS check vs cache max |diff| {drift:.2e}")
        summary["person_detection"] = {"with_person_pct": float(100 * pf["has_person"].mean())}
        for key, label in (("mean_patch", "mean patch"), ("person_patch", "person-patch mean"),
                           ("person_crop", "person-crop CLS")):
            r = report_frozen(key, pf[key][sl["q"]], pf[key][sl["g"]], pf[key][sl["v"]])
            summary["frozen"][f"{label} alone"] = r
            # blend with whole-image CLS: score = (1-w) cos(CLS) / s_c + w cos(P) / s_p; w on val
            s_p = float(np.std((l2n(pf[key][sl["v"]]) @ l2n(pf[key][sl["v"]]).T)[np.triu_indices(nv, 1)]))
            s_c = float(np.std((l2n(d["val_x"]) @ l2n(d["val_x"]).T)[np.triu_indices(nv, 1)]))
            best_w, best_val = 0.0, -1
            for w in ALPHAS:
                s = (1 - w) * osr.cos(d["val_x"], d["val_x"]) / s_c + w * osr.cos(pf[key][sl["v"]], pf[key][sl["v"]]) / s_p
                m = loo_from_scores(s, vl)
                if m > best_val + 1e-9:
                    best_w, best_val = w, m
            cat = lambda x, y, w=best_w: np.concatenate([l2n(x) * np.sqrt((1 - w) / s_c), l2n(y) * np.sqrt(w / s_p)], 1)
            r = report_frozen(key, cat(d["q_clean"], pf[key][sl["q"]]), cat(d["gal_x"], pf[key][sl["g"]]),
                              cat(d["val_x"], pf[key][sl["v"]]))
            r["w"] = best_w
            summary["frozen"][f"CLS + {label} (w={best_w})"] = r
        log("person focus done")

    # ---------------------------------------------------------------- 2. nuisance directions (label-free)
    mu = d["fit_views"][:, 0].mean(0)
    evals, evecs = nuisance_basis(d["fit_views"])
    summary["nuisance_spectrum_top10_share"] = float(evals[:10].sum() / evals.sum())
    r = report_frozen("centred", d["q_clean"] - mu, d["gal_x"] - mu, d["val_x"] - mu)
    summary["frozen"]["centred CLS"] = r
    best = None
    for k in (4, 8, 16, 32, 64, 96, 128):
        m = loo_map(nuisance_project(d["val_x"], mu, evecs, k), vl)
        best = max(best or (m, k), (m, k))
    k = best[1]
    summary["frozen"][f"nuisance projection (k={k})"] = {**report_frozen(
        "proj", *(nuisance_project(x, mu, evecs, k) for x in (d["q_clean"], d["gal_x"], d["val_x"]))), "k": k}
    best = None
    for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = loo_map(nuisance_whiten(d["val_x"], mu, evals, evecs, lam), vl)
        best = max(best or (m, lam), (m, lam))
    lam = best[1]
    summary["frozen"][f"nuisance whitening (lambda={lam})"] = {**report_frozen(
        "white", *(nuisance_whiten(x, mu, evals, evecs, lam) for x in (d["q_clean"], d["gal_x"], d["val_x"]))),
        "lambda": lam}
    log("nuisance done")
    for name, r in summary["frozen"].items():
        log(f"[frozen] {name:<42} val {100 * r['val_loo']:.2f} | pilot {100 * r['pilot']:.2f} | "
            f"unseen-restricted {100 * r['unseen_restricted']:.2f}")

    # best frozen representation on validation -> used for re-ranking and the heads' blends
    best_name = max((n for n in summary["frozen"] if "alone" not in n), key=lambda n: summary["frozen"][n]["val_loo"])
    log(f"best frozen representation on validation: {best_name}")

    # ---------------------------------------------------------------- 3. re-ranking (on CLS and on the best rep)
    def reps():
        out = {"CLS": (d["q_clean"], d["gal_x"], d["val_x"])}
        if best_name.startswith("CLS + "):
            key = {"mean patch": "mean_patch", "person-patch mean": "person_patch", "person-crop CLS": "person_crop"}[
                best_name.split("CLS + ")[1].split(" (w=")[0]]
            w = summary["frozen"][best_name]["w"]
            s_p = float(np.std((l2n(pf[key][sl["v"]]) @ l2n(pf[key][sl["v"]]).T)[np.triu_indices(nv, 1)]))
            s_c = float(np.std((l2n(d["val_x"]) @ l2n(d["val_x"]).T)[np.triu_indices(nv, 1)]))
            cat = lambda x, y: np.concatenate([l2n(x) * np.sqrt((1 - w) / s_c), l2n(y) * np.sqrt(w / s_p)], 1)
            out[best_name] = (cat(d["q_clean"], pf[key][sl["q"]]), cat(d["gal_x"], pf[key][sl["g"]]),
                              cat(d["val_x"], pf[key][sl["v"]]))
        elif best_name != "CLS (baseline)":
            r = summary["frozen"][best_name]
            f = (lambda x: nuisance_project(x, mu, evecs, r["k"])) if "k" in r else \
                (lambda x: nuisance_whiten(x, mu, evals, evecs, r["lambda"])) if "lambda" in r else (lambda x: x - mu)
            out[best_name] = (f(d["q_clean"]), f(d["gal_x"]), f(d["val_x"]))
        return out

    if "rerank" not in args.skip:
        for rname, (q, g, v) in reps().items():
            sim_v = osr.cos(v, v)
            # alpha-QE: grid on validation
            grid = [(k, a) for k in (1, 2, 3, 5, 10) for a in (0, 1, 3)]
            vals = {(k, a): loo_from_scores(aqe(v, v, k, a, exclude_self=True), vl) for k, a in grid}
            kq, aq = max(vals, key=vals.get)
            sc = lambda a_, b_, ex=False: aqe(a_, b_, kq, aq, exclude_self=ex)
            r = report_frozen("aqe", q, g, v, scores_fn=sc)
            summary["rerank"][f"{rname} + alpha-QE (k={kq}, alpha={aq})"] = r
            # k-reciprocal: grid on validation (pool = validation set)
            grid = [(k1, k2, lam) for k1 in (10, 20, 30, 50) for k2 in (3, 6) for lam in (0.1, 0.3, 0.6)]
            vals = {}
            for k1, k2, lam in grid:
                dist = k_reciprocal(sim_v, k1, k2, lam)
                vals[(k1, k2, lam)] = loo_from_scores(-dist, vl)
            k1, k2, lam = max(vals, key=vals.get)

            def kr(a_, b_, ex=False, k1=k1, k2=k2, lam=lam):
                if ex:
                    return -k_reciprocal(osr.cos(a_, a_), k1, k2, lam)
                s, nq = pool_scores(a_, b_)
                return -k_reciprocal(s, k1, k2, lam)[:nq, nq:]
            r = report_frozen("krecip", q, g, v, scores_fn=kr)
            summary["rerank"][f"{rname} + k-reciprocal (k1={k1}, k2={k2}, lambda={lam})"] = r
        for name, r in summary["rerank"].items():
            log(f"[rerank] {name:<58} val {100 * r['val_loo']:.2f} | pilot {100 * r['pilot']:.2f} | "
                f"unseen-restricted {100 * r['unseen_restricted']:.2f}")

    # ---------------------------------------------------------------- 4. heads per protocol D fold
    if "heads" not in args.skip:
        fsum = json.loads((args.folds_dir / "summary_folds.json").read_text())
        from adaptive_dev import load_head
        f_fit = d["fit_views"][:, 0]
        variants = {}   # name -> list over folds of list over seeds of embed(beta) factories
        chosen = {}
        # geometry lambda and residual beta chosen on "val mixed": LOO over all 1,129 val images, fold heads, seed 0
        geo_grid, beta_grid = (1.0, 3.0, 10.0, 30.0), (0.25, 0.5, 1.0)
        t0 = time.time()
        trained = {}
        for k, unseen in enumerate(groups):
            seen = [c for c in range(len(classes)) if c not in unseen]
            dk = subset(d, seen)
            cfg = fsum["folds"][f"fold{k}"]["config"]["supcon_256"]
            for s in SEEDS:
                trained[("residual", k, s)] = train_variant(dk, cfg, s, "residual", 0, args, device)[0]
            for lam_g in geo_grid:
                trained[(f"geo{lam_g}", k, 0)] = train_variant(dk, cfg, 0, "geo", lam_g, args, device)[0]
            log(f"fold {k}: residual x3, geometry grid trained ({time.time() - t0:.0f}s)")
        val_mixed = lambda emb: loo_map(emb(d["val_x"]), vl)
        beta_scores = {b: np.mean([val_mixed(trained[("residual", k, 0)](b)) for k in range(3)]) for b in beta_grid}
        chosen["residual_beta"] = max(beta_scores, key=beta_scores.get)
        geo_scores = {lg: np.mean([val_mixed(trained[(f"geo{lg}", k, 0)]()) for k in range(3)]) for lg in geo_grid}
        chosen["geo_lambda"] = max(geo_scores, key=geo_scores.get)
        log(f"val mixed: residual beta {beta_scores} -> {chosen['residual_beta']}; geometry lambda {geo_scores} -> "
            f"{chosen['geo_lambda']}")
        for k, unseen in enumerate(groups):
            seen = [c for c in range(len(classes)) if c not in unseen]
            dk = subset(d, seen)
            cfg = fsum["folds"][f"fold{k}"]["config"]["supcon_256"]
            for s in SEEDS:
                if s:
                    trained[(f"geo{chosen['geo_lambda']}", k, s)] = train_variant(dk, cfg, s, "geo", chosen["geo_lambda"],
                                                                                 args, device)[0]
        log(f"heads trained in {time.time() - t0:.0f}s")

        def heads_for(name, k):
            if name == "SupCon-256 (protocol D head)":
                return [load_head(args.folds_dir / "heads" / f"fold{k}_supcon_256_seed{s}.pt", device) for s in SEEDS]
            if name == "residual head":
                return [trained[("residual", k, s)](chosen["residual_beta"]) for s in SEEDS]
            if name == "residual head, beta=1":
                return [trained[("residual", k, s)](1.0) for s in SEEDS]
            return [trained[(f"geo{chosen['geo_lambda']}", k, s)]() for s in SEEDS]

        head_names = ["SupCon-256 (protocol D head)", "residual head", "residual head, beta=1",
                      f"keep-geometry head (lambda={chosen['geo_lambda']})"]
        # blend alpha per head variant chosen on val mixed (seed 0, mean over folds)
        alpha_of = {}
        for name in head_names:
            curve = {}
            for a in ALPHAS:
                ms = []
                for k in range(3):
                    e = heads_for(name, k)[0]
                    fit_k = f_fit[np.isin(d["fit_labels"], [c for c in range(15) if c not in groups[k]])]
                    s_h, s_f = osr.sigma(e(fit_k)), osr.sigma(fit_k)
                    ms.append(loo_map(osr.blend(e(d["val_x"]), d["val_x"], a, s_h, s_f), vl))
                curve[a] = float(np.mean(ms))
            alpha_of[name] = max(curve, key=curve.get)
            summary["heads"].setdefault("val_mixed_alpha_curve", {})[name] = curve
        log("blend alpha on val mixed: " + ", ".join(f"{n}: {a}" for n, a in alpha_of.items()))

        nq = len(ql)
        res = {}  # (method, eval) -> per-query AP over 150 pilot queries
        for name in head_names:
            for mode in ("alone", "blend"):
                tag = f"{name}{'' if mode == 'alone' else f' + blend (alpha={alpha_of[name]})'}"
                pooled = {e: np.full(nq, np.nan) for e in ("unseen_restricted", "mixed_unseen")}
                seen_acc = {e: np.zeros(nq) for e in ("seen_restricted", "mixed_seen")}
                seen_cnt = np.zeros(nq)
                for k, unseen in enumerate(groups):
                    seen = [c for c in range(15) if c not in unseen]
                    fit_k = f_fit[np.isin(d["fit_labels"], seen)]
                    s_f = osr.sigma(fit_k)
                    aps = {e: [] for e in ("unseen_restricted", "seen_restricted", "mixed")}
                    for e in heads_for(name, k):
                        if mode == "alone":
                            rep = lambda x, e=e: e(x)
                        else:
                            s_h = osr.sigma(e(fit_k))
                            rep = lambda x, e=e, s_h=s_h: osr.blend(e(x), x, alpha_of[name], s_h, s_f)
                        for sub, cls in (("unseen_restricted", unseen), ("seen_restricted", seen)):
                            qm, gm = np.isin(ql, cls), np.isin(gl, cls)
                            aps[sub].append(ap_scores(osr.cos(rep(d["q_clean"][qm]), rep(d["gal_x"][gm])), ql[qm], gl[gm]))
                        aps["mixed"].append(ap_scores(osr.cos(rep(d["q_clean"]), rep(d["gal_x"])), ql, gl))
                    um, sm = np.isin(ql, unseen), np.isin(ql, seen)
                    pooled["unseen_restricted"][um] = np.mean(aps["unseen_restricted"], 0)
                    seen_acc["seen_restricted"][sm] += np.mean(aps["seen_restricted"], 0)
                    mixed = np.mean(aps["mixed"], 0)
                    pooled["mixed_unseen"][um] = mixed[um]
                    seen_acc["mixed_seen"][sm] += mixed[sm]
                    seen_cnt[sm] += 1
                for e in ("seen_restricted", "mixed_seen"):
                    pooled[e] = seen_acc[e] / seen_cnt
                res[tag] = pooled
        # frozen references on the same evaluations
        fz = {"unseen_restricted": base["_unseen_ap"], "mixed_unseen": base["_pilot_ap"], "mixed_seen": base["_pilot_ap"]}
        sr = np.zeros(nq)
        cnt = np.zeros(nq)
        for unseen in groups:
            seen = [c for c in range(15) if c not in unseen]
            qm, gm = np.isin(ql, seen), np.isin(gl, seen)
            sr[qm] += ap_scores(osr.cos(d["q_clean"][qm], d["gal_x"][gm]), ql[qm], gl[gm])
            cnt[qm] += 1
        fz["seen_restricted"] = sr / cnt
        res = {"frozen DINOv2": fz, **res}
        ref = res["SupCon-256 (protocol D head)"]
        for name, ev in res.items():
            entry = {e: float(np.mean(v)) for e, v in ev.items()}
            entry["vs_frozen_unseen_restricted"] = st_q.paired(ev["unseen_restricted"], fz["unseen_restricted"])
            entry["vs_frozen_mixed_unseen"] = st_q.paired(ev["mixed_unseen"], fz["mixed_unseen"])
            if name != "SupCon-256 (protocol D head)" and name != "frozen DINOv2":
                entry["vs_supcon_mixed_seen"] = st_q.paired(ev["mixed_seen"], ref["mixed_seen"])
            summary["heads"][name] = entry
            log(f"[heads] {name:<58} unseen-restr {100 * entry['unseen_restricted']:.2f} | seen-restr "
                f"{100 * entry['seen_restricted']:.2f} | mixed unseen {100 * entry['mixed_unseen']:.2f} | "
                f"mixed seen {100 * entry['mixed_seen']:.2f}")
        summary["heads"]["chosen"] = {**chosen, "blend_alpha": alpha_of}

    # ---------------------------------------------------------------- tests vs frozen for frozen tricks
    for group in ("frozen", "rerank"):
        for name, r in summary[group].items():
            if name != "CLS (baseline)":
                r["vs_baseline_pilot"] = st_q.paired(r["_pilot_ap"], base["_pilot_ap"])
                r["vs_baseline_unseen_restricted"] = st_q.paired(r["_unseen_ap"], base["_unseen_ap"])
    for group in ("frozen", "rerank"):
        for r in summary[group].values():
            r.pop("_pilot_ap", None)
            r.pop("_unseen_ap", None)
    summary["seconds"] = round(time.time() - t_start)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(f"done in {time.time() - t_start:.0f}s; wrote {args.out}")


if __name__ == "__main__":
    main()

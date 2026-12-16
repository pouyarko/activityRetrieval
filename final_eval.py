"""W13 + W20: the single scoring run, protocols A-F (PRD v2.1).

Modes
  (default) rehearsal  Runs every protocol end to end with stand-ins and never reads the official images or the
                       external datasets: the pilot split stands in for the official query/gallery sets, and
                       HAR's reserved validation images (5 classes labelled "novel", 10 "overlapping", as a code
                       test only) stand in for BU101/Stanford-40. Repeatable. Output: final_rehearsal/.
  --final              The one official run (Dec 19). Refuses unless the git tree is clean, the external class
                       mapping and leakage review are complete, and no previous final run is recorded. Records the
                       commit, time and inputs in results_final/run_record.json and results/runs.jsonl (R2, R6).

Protocols
  A  official 150 queries -> 1,000 gallery: all methods; family A (H1-H3, Holm), H4, H8; sensitivity check without
     the one exact query-gallery match
  B  leave-one-out within the official gallery
  C  18 degraded conditions + the pilot blur, clean gallery; H5a, H5b, E-held
  D  protocol D folds (saved fold heads, fold-refit baselines): unseen and seen subsets, blends
  E  +10k / +50k COCO distractors: exact quality for frozen, SupCon-256, V2, V6; FAISS IVF/HNSW cost table
  F  BU101 (primary) and Stanford-40: leave-one-out, V0-V6 (+ CE versions, CLIP), novel/overlapping/all;
     family B (H6, H7 on BU101, Holm, gain >= 1 point); Stanford-40 exploratory
Every method's per-query metrics (AP, P@5, P@10, MAP@R) are written to per_query/<protocol>.csv (R3).

Usage
  python final_eval.py                       # rehearsal
  python final_eval.py --final               # the scoring run (once)
"""
import argparse
import csv
import datetime
import gc as gcmod
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import degrade
import open_set as osr
from run_heads import SEEDS, Stats, fit_baselines, holm, load

ROOT = Path(__file__).resolve().parent
DATASET_ZIP = ROOT / "dataset.zip"
MANIFEST_DIR = ROOT / "results_w1"
FEATURES = ROOT / "features_w1.npz"
SUITE = ROOT / "features_suite_w1.npz"
HEADS_SUMMARY = ROOT / "heads_results_w6" / "summary_heads.json"
FOLDS_DIR = ROOT / "folds_results"
ADAPTIVE = ROOT / "adaptive_results"
EXT_DIR = ROOT / "results_ext"
# data kept outside the repository (COCO distractors, external datasets, feature cache): set IRS_DATA to move it,
# IRS_CACHE to use a separate feature cache (e.g. for a fresh-clone check)
DATA = Path(os.environ.get("IRS_DATA", "C:/data"))
COCO_FEATURES = DATA / "coco_distractors" / "features_coco50k.npz"
CACHE = Path(os.environ.get("IRS_CACHE", DATA / "final_cache"))
DINO_SOURCE, DINO_CKPT = ROOT / "dinov2-source", ROOT / "dinov2_vits14_pretrain.pth"
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIPN = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
HEAD_NAMES = ("ce_128", "ce_256", "ce_512", "supcon_128", "supcon_256", "supcon_512", "supcon_blur_256", "robust_256")
QUERY_CONDS = ["clean"] + [degrade.condition_name(k, s) for k, s in degrade.CONDITIONS] + ["pilot_blur3"]
MIN_GAIN_PP = 1.0
NONINF_PP = -1.0


# ============================================================================ metrics and statistics
def metrics(scores, ql, gl, exclude_self=False, mask=None):
    """Per-query AP, P@5, P@10, MAP@R over the full ranking. mask: (nq, ng) bool of gallery items to drop."""
    s = scores.astype(np.float64)
    if exclude_self or mask is not None:
        s = s.copy()
        if exclude_self:
            np.fill_diagonal(s, -np.inf)
        if mask is not None:
            s[mask] = -np.inf
    order = np.argsort(-s, axis=1, kind="stable")
    n_drop = (np.isinf(s) & (s < 0)).sum(1)
    hits = gl[order] == ql[:, None]
    valid = np.arange(s.shape[1])[None, :] < (s.shape[1] - n_drop)[:, None]
    hits &= valid
    R = hits.sum(1)
    prec = hits.cumsum(1, dtype=np.int32) / np.arange(1, s.shape[1] + 1)  # int32 counts: exact, half the memory
    ap = (hits * prec).sum(1) / R
    mapr = np.array([(hits[i, :R[i]] * prec[i, :R[i]]).sum() / R[i] for i in range(len(R))])
    return {"AP": ap, "P@5": hits[:, :5].mean(1), "P@10": hits[:, :10].mean(1), "MAP@R": mapr}


class BigStats:
    """Stats for many queries: class-stratified bootstrap and sign flips in chunks (same scheme as Stats)."""

    def __init__(self, labels, iterations=10000, seed=20261124, chunk=250):
        self.labels, self.n, self.chunk, self.seed = np.asarray(labels), iterations, chunk, seed
        self.blocks = [np.flatnonzero(self.labels == c) for c in np.unique(self.labels)]

    def _boot_means(self, delta):
        rng = np.random.default_rng(self.seed)
        out = []
        for s in range(0, self.n, self.chunk):
            m = min(self.chunk, self.n - s)
            tot = sum(delta[rng.choice(b, size=(m, len(b)), replace=True)].sum(1) for b in self.blocks)
            out.append(tot / len(delta))
        return np.concatenate(out)

    def paired(self, a, b):
        delta = np.asarray(a) - np.asarray(b)
        obs = float(delta.mean())
        rng = np.random.default_rng(self.seed + 1)
        ge = 0
        for s in range(0, self.n, self.chunk):
            m = min(self.chunk, self.n - s)
            signs = rng.choice((-1, 1), size=(m, len(delta)))
            ge += int(np.sum(np.abs((signs * delta).mean(1)) >= abs(obs)))
        boot = self._boot_means(delta)
        return {"delta_pp": 100 * obs, "ci95_pp": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
                "ci90_lower_pp": float(100 * np.quantile(boot, 0.05)), "p": (1 + ge) / (self.n + 1)}


def stats_for(labels):
    return Stats(np.asarray(labels)) if len(labels) <= 3000 else BigStats(labels)


# ============================================================================ features
class Views:
    """Stack of normalized 224 crops (clean / suite conditions / pilot blur) for (source, path) items."""

    def __init__(self, items, conds, norm):
        self.items, self.conds, self.norm, self.zips = items, conds, norm, {}

    def __len__(self):
        return len(self.items)

    def __getstate__(self):
        return {**self.__dict__, "zips": {}}

    def __getitem__(self, i):
        import torch
        from torchvision.transforms import functional as F
        src, path = self.items[i]
        if src.lower().endswith(".zip"):
            data = self.zips.setdefault(src, ZipFile(src)).read(path)
        else:
            data = (Path(src) / path).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        crop = degrade.center_crop(im)
        views = []
        for c in self.conds:
            if c == "clean":
                views.append(crop)
            elif c == "pilot_blur3":
                views.append(degrade.center_crop(im.filter(ImageFilter.GaussianBlur(degrade.PILOT_BLUR))))
            else:
                kind, sev = c.rsplit("_s", 1)
                views.append(degrade.degrade(crop, kind, int(sev), path))
        return torch.stack([F.normalize(F.to_tensor(v), *self.norm) for v in views])


class Encoders:
    def __init__(self, device):
        self.device, self.dino, self.clip = device, None, None

    def encode(self, space, items, conds, batch=16, workers=2):
        import torch
        if space == "dino" and self.dino is None:
            from extract_features import load_dino
            self.dino = load_dino(argparse.Namespace(dino_source=DINO_SOURCE, dino_checkpoint=DINO_CKPT)).to(self.device)
        if space == "clip" and self.clip is None:
            import open_clip
            self.clip = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")[0].to(self.device).eval()
        fn = self.dino if space == "dino" else self.clip.encode_image
        loader = torch.utils.data.DataLoader(Views(items, conds, IMNET if space == "dino" else CLIPN),
                                             batch_size=batch, num_workers=workers)
        out = []
        with torch.inference_mode():
            for x in loader:
                b, v = x.shape[:2]
                out.append(fn(x.flatten(0, 1).to(self.device)).float().cpu().numpy().reshape(b, v, -1))
        return np.concatenate(out)


def cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    if path.exists():
        return np.load(path)["x"]
    x = fn()
    np.savez_compressed(path, x=x)
    return x


# ============================================================================ methods as scorers
# A scorer maps (Q, G) -> score matrix, where Q and G are dicts of raw features: {"dino": ..., "clip": ...}.
def simple(embed, space="dino"):
    return lambda Q, G: osr.cos(embed(Q[space]), embed(G[space]))


def rerank_scorer(rep_fn):
    """Exploratory (added Dec 9, chosen on HAR development data only): k-reciprocal re-ranking on top of a pool
    representation rep_fn(dino features) -> osr.Rep. Leave-one-out calls (Q carries "_rows") use the gallery as the
    pool and reuse its neighbour structure across chunks; otherwise the pool is queries + gallery."""
    cache = {}

    def f(Q, G):
        if "_rows" in Q:
            key = (id(G["dino"]), len(G["dino"]))
            if key not in cache:
                cache.clear()
                rep = rep_fn(G["dino"])
                cache[key] = (rep, osr.rerank_state(rep))
            rep, state = cache[key]
            return osr.rerank_scores(state, rep, np.asarray(Q["_rows"]), np.arange(len(G["dino"])))
        x = np.concatenate([Q["dino"], G["dino"]])
        rep, nq = rep_fn(x), len(Q["dino"])
        return osr.rerank_scores(osr.rerank_state(rep), rep, np.arange(nq), np.arange(nq, len(x)))
    f.cache = cache  # evaluate() clears it after the scorer is done (memory only; results unchanged)
    return f


class Blender:
    """Calibration for one head: sigma_h, sigma_f (HAR fit images), centroids and V6 threshold."""

    def __init__(self, head, f_fit, y_fit, alpha_star, v6):
        h_fit = head(f_fit)
        self.head, self.s_h, self.s_f = head, osr.sigma(h_fit), osr.sigma(f_fit)
        self.cents, self.alpha_star, self.v6 = osr.centroids(h_fit, y_fit), alpha_star, v6
        self.thr = float(np.percentile(osr.familiarity(h_fit, self.cents), v6["pct"]))

    def fixed(self, a):
        def f(Q, G):
            return a * osr.cos(self.head(Q["dino"]), self.head(G["dino"])) / self.s_h + \
                (1 - a) * osr.cos(Q["dino"], G["dino"]) / self.s_f
        return f

    def rrf(self):
        def f(Q, G):
            a, b = osr.cos(self.head(Q["dino"]), self.head(G["dino"])), osr.cos(Q["dino"], G["dino"])
            if "_rows" in Q:  # leave-one-out: drop each query's own gallery entry before ranking
                r = np.arange(len(a))
                a[r, Q["_rows"]] = -np.inf
                b[r, Q["_rows"]] = -np.inf
            return osr.rrf_scores(a, b)
        return f

    def hidden(self):
        return lambda Q, G: osr.cos(osr.hidden(self.head, Q["dino"]), osr.hidden(self.head, G["dino"]))

    def adaptive(self):
        def f(Q, G):
            hq = self.head(Q["dino"])
            aq = osr.adaptive_alpha(osr.familiarity(hq, self.cents), self.thr, self.v6["alpha_hi"], self.v6["alpha_lo"])
            return osr.adaptive_scores(hq, Q["dino"], self.head(G["dino"]), G["dino"], aq, self.s_h, self.s_f)
        return f

    def rerank_adaptive(self):
        """V6 + k-reciprocal re-ranking (exploratory)."""
        def rep_fn(x):
            h = self.head(x)
            a = osr.adaptive_alpha(osr.familiarity(h, self.cents), self.thr, self.v6["alpha_hi"], self.v6["alpha_lo"])
            return osr.rep_adaptive(h, x, a, self.s_h, self.s_f)
        return rerank_scorer(rep_fn)

    def variants(self, tag):
        return {f"V2_blend05{tag}": self.fixed(osr.ALPHA_FIXED), f"V3_blendstar{tag}": self.fixed(self.alpha_star),
                f"V4_rrf{tag}": self.rrf(), f"V5_hidden{tag}": self.hidden(), f"V6_adaptive{tag}": self.adaptive()}


def evaluate(methods, Q, G, ql, gl, exclude_self=False, mask=None, chunk=None):
    """methods: name -> list of scorers (one per seed). Returns name -> per-query metric dict (seed-averaged)
    and name -> per-seed mAP list."""
    out, seed_maps = {}, {}
    nq = len(ql)
    for name, scorers in methods.items():
        per_seed = []
        for sc in scorers:
            if chunk is None:
                Qx = {**Q, "_rows": np.arange(nq)} if exclude_self else Q
                per_seed.append(metrics(sc(Qx, G), ql, gl, exclude_self, mask))
            else:  # chunked leave-one-out (protocol F): rows are queries, gallery = all items
                parts = []
                for s in range(0, nq, chunk):
                    idx = slice(s, s + chunk)
                    Qx = {k: v[idx] for k, v in Q.items()}
                    Qx["_rows"] = np.arange(s, min(s + chunk, nq))
                    S = sc(Qx, G).astype(np.float64)
                    S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -np.inf
                    parts.append(metrics(S, ql[idx], gl))
                per_seed.append({m: np.concatenate([p[m] for p in parts]) for m in parts[0]})
            getattr(sc, "cache", {}).clear()  # free a re-ranking neighbour structure as soon as its scorer is done
            gcmod.collect()
        out[name] = {m: np.mean([p[m] for p in per_seed], 0) for m in per_seed[0]}
        seed_maps[name] = [float(p["AP"].mean()) for p in per_seed]
    return out, seed_maps


# ============================================================================ main
def git_state():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return commit, dirty


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true", help="score the official sets and external datasets (once)")
    p.add_argument("--skip", nargs="*", default=[], help="protocols to skip (rehearsal only)")
    args = p.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / ("results_final" if args.final else "final_rehearsal")
    commit, dirty = git_state()
    if args.final:
        if args.skip:
            raise SystemExit("--skip is not allowed in the final run")
        if (out / "run_record.json").exists():
            raise SystemExit(f"a final run is already recorded in {out}; the official sets are scored once")
        if dirty:
            raise SystemExit("git working tree has uncommitted changes; commit before the final run")
        for f in ("class_mapping_final.csv",):
            if not (EXT_DIR / f).exists():
                raise SystemExit(f"missing {EXT_DIR / f}: finish the class mapping (external_prep.py merge)")
        review = EXT_DIR / "near_dup_external" / "review.csv"
        if not review.exists() or any(r["confirmed"].strip().lower() not in ("y", "n")
                                      for r in csv.DictReader(review.open(newline="")) if r["kind"].endswith("_vs_har")):
            raise SystemExit("external near-duplicate review missing or incomplete")
    (out / "per_query").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log_f = (out / "log.txt").open("w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"{'FINAL' if args.final else 'REHEARSAL'} run, commit {commit}{' (dirty)' if dirty else ''}, "
        f"{datetime.datetime.now().isoformat(timespec='seconds')}, device {device}")
    d = load(FEATURES, SUITE)
    classes = d["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    f_fit = d["fit_views"][:, d["fit_view_names"].index("clean")]
    enc = Encoders(device)
    summary = {"mode": "final" if args.final else "rehearsal", "commit": commit, "protocols": {}}
    all_rows = {}

    def save_rows(protocol, res, ql_names, q_paths, extra=None):
        rows = all_rows.setdefault(protocol, [])
        for name, m in res.items():
            for i in range(len(q_paths)):
                rows.append({"protocol": protocol, **(extra or {}), "method": name, "query": q_paths[i], "class": ql_names[i],
                             **{k: float(v[i]) for k, v in m.items()}})

    # ---------------------------------------------------------------- query / gallery sets
    if args.final:
        from near_dup_audit import official_items
        with ZipFile(DATASET_ZIP) as z:
            off = official_items(z)
        qrows = [r for r in off if r["role"] == "official_query"]
        grows = [r for r in off if r["role"] == "official_gallery"]
        tag = "official"
    else:
        man = list(csv.DictReader((MANIFEST_DIR / "manifest.csv").open(newline="")))
        qrows = [r for r in man if r["role"] == "pilot_query"]
        grows = [r for r in man if r["role"] == "pilot_gallery"]
        tag = "pilot"
    q_items = [(str(DATASET_ZIP), r["archive_path"]) for r in qrows]
    g_items = [(str(DATASET_ZIP), r["archive_path"]) for r in grows]
    ql = np.array([cid[r["activity"]] for r in qrows])
    gl = np.array([cid[r["activity"]] for r in grows])
    q_paths = [r["archive_path"] for r in qrows]
    g_paths = [r["archive_path"] for r in grows]
    qd = cached(f"{tag}_query_dino", lambda: enc.encode("dino", q_items, QUERY_CONDS))
    gd = cached(f"{tag}_gallery_dino", lambda: enc.encode("dino", g_items, ["clean"]))[:, 0]
    qc = cached(f"{tag}_query_clip", lambda: enc.encode("clip", q_items, QUERY_CONDS))
    gc = cached(f"{tag}_gallery_clip", lambda: enc.encode("clip", g_items, ["clean"]))[:, 0]
    G = {"dino": gd, "clip": gc}
    # W8: fine-tuned backbones (own features per seed; protocols A, B, C)
    ft_paths = sorted(ROOT.glob("models/finetune_256_seed*.pt"))
    ftq = {}
    if len(ft_paths) == len(SEEDS):
        import torch
        from finetune import FineTuned

        def encode_ft(fn, items, conds):
            loader = torch.utils.data.DataLoader(Views(items, conds, IMNET), batch_size=16, num_workers=2)
            return np.concatenate([fn(x.flatten(0, 1)).reshape(x.shape[0], x.shape[1], -1) for x in loader])
        for s, pth in enumerate(ft_paths):
            fn = FineTuned(pth, device)
            key = sha(pth)[:10]
            ftq[s] = cached(f"{tag}_query_ft_{key}", lambda: encode_ft(fn, q_items, QUERY_CONDS))
            G[f"ft{s}"] = cached(f"{tag}_gallery_ft_{key}", lambda: encode_ft(fn, g_items, ["clean"]))[:, 0]
            del fn
        log(f"fine-tuned models: {[p.name for p in ft_paths]}")

    def Qc(c):
        i = QUERY_CONDS.index(c)
        return {"dino": qd[:, i], "clip": qc[:, i], **{f"ft{s}": v[:, i] for s, v in ftq.items()}}
    if not args.final:  # rehearsal check: fresh extraction reproduces the cached pilot features
        fr = metrics(osr.cos(Qc("clean")["dino"], gd), ql, gl)["AP"].mean()
        log(f"rehearsal check: frozen DINOv2 clean mAP {100 * fr:.2f}% (pilot 42.71%)")
    # exact duplicate between an official query and a gallery image (sensitivity check)
    dup_mask = None
    if args.final:
        pairs = list(csv.DictReader((ROOT / "results" / "near_dup" / "pairs.csv").open(newline="")))
        dup = [(r["a_path"], r["b_path"]) for r in pairs if r["kind"] == "official_query_vs_gallery"]
        dup_mask = np.zeros((len(ql), len(gl)), bool)
        for a, b in dup:
            if a in q_paths and b in g_paths:
                dup_mask[q_paths.index(a), g_paths.index(b)] = True
        log(f"query-gallery exact matches masked in the sensitivity check: {int(dup_mask.sum())}")

    # ---------------------------------------------------------------- models (15-class)
    from heads_store import get_head
    hs = json.loads(HEADS_SUMMARY.read_text())
    base = fit_baselines(d, log)
    cheap = max(("lda", "linear_probe"), key=lambda k: hs["methods"][k]["val_loo_map"])
    heads = {n: [get_head(d, n, s, device) for s in SEEDS] for n in HEAD_NAMES}
    fstar = json.loads((FOLDS_DIR / "summary_folds.json").read_text())["alpha_star"]
    v6 = {t: json.loads((ADAPTIVE / f"summary_{t}.json").read_text())["chosen"] for t in ("supcon", "ce")}
    blenders = {t: [Blender(h, f_fit, d["fit_labels"], fstar[f"{t}_256"], v6[t]) for h in heads[f"{t}_256"]]
                for t in ("supcon", "ce")}
    methods = {"frozen": [simple(lambda x: x)], "clip_vitb16": [simple(lambda x: x, "clip")]}
    methods.update({n: [simple(b["embed"])] for n, b in base.items() if n != "frozen"})
    methods.update({n: [simple(h) for h in hs_] for n, hs_ in heads.items()})
    if ftq:
        methods["finetune_256"] = [simple(lambda x: x, f"ft{s}") for s in ftq]
    for t, tagv in (("supcon", ""), ("ce", "_ce")):
        for b in blenders[t]:
            for n, sc in b.variants(tagv).items():
                methods.setdefault(n, []).append(sc)
    methods["frozen_rerank"] = [rerank_scorer(osr.rep_cos)]
    methods["V6_adaptive_rerank"] = [b.rerank_adaptive() for b in blenders["supcon"]]
    summary["config"] = {"rerank": {"k1": osr.RR_K1, "k2": osr.RR_K2, "lambda": osr.RR_LAMBDA, "status": "exploratory"},"cheap_projection_for_H3": cheap, "alpha_star": fstar, "v6": v6,
                         "sigmas": {t: [(b.s_h, b.s_f) for b in blenders[t]] for t in blenders}}

    def report(protocol, res, seed_maps, st, keys=("AP", "P@5", "P@10", "MAP@R")):
        entry = {n: {**{f"m{k}": float(m[k].mean()) for k in keys}, "seed_mAPs": seed_maps.get(n, [])} for n, m in res.items()}
        summary["protocols"][protocol] = {"methods": entry}
        log(f"[{protocol}] " + " | ".join(f"{n} {100 * e['mAP']:.2f}" for n, e in entry.items()))
        return entry

    # ---------------------------------------------------------------- protocol A (+ H1-H4, H8)
    if "A" not in args.skip:
        res, sm = evaluate(methods, Qc("clean"), G, ql, gl)
        st = Stats(ql)
        report("A", res, sm, st)
        ap = {n: m["AP"] for n, m in res.items()}
        famA = holm({"H1_supcon256_vs_frozen": st.paired(ap["supcon_256"], ap["frozen"]),
                     "H2_supcon256_vs_ce256": st.paired(ap["supcon_256"], ap["ce_256"]),
                     f"H3_supcon256_vs_{cheap}": st.paired(ap["supcon_256"], ap[cheap])})
        h8 = st.paired(ap["V2_blend05"], ap["supcon_256"])
        h8["passes"] = h8["ci90_lower_pp"] > NONINF_PP
        tests = {"family_A_holm": famA, "H4_supcon128_over_512": st.ratio(ap["supcon_128"], ap["supcon_512"]),
                 "H8_V2_vs_V1_noninferiority": h8,
                 "exploratory": {f"{n}_vs_frozen": st.paired(ap[n], ap["frozen"]) for n in ap if n != "frozen"}}
        if "finetune_256" in ap:
            tests["exploratory"]["finetune256_vs_supcon256"] = st.paired(ap["finetune_256"], ap["supcon_256"])
        tests["exploratory"]["V6_adaptive_rerank_vs_supcon256"] = st.paired(ap["V6_adaptive_rerank"], ap["supcon_256"])
        tests["H4_supcon128_over_512"]["passes"] = tests["H4_supcon128_over_512"]["ci95"][0] >= 0.95
        summary["protocols"]["A"]["tests"] = tests
        summary["protocols"]["A"]["per_activity_AP"] = {n: {c: float(a[ql == i].mean()) for i, c in enumerate(classes)} for n, a in ap.items()}
        save_rows("A", res, [classes[i] for i in ql], q_paths)
        if dup_mask is not None and dup_mask.any():
            res_s, _ = evaluate({k: methods[k] for k in ("frozen", "supcon_256", "ce_256", cheap, "V2_blend05")}, Qc("clean"), G, ql, gl, mask=dup_mask)
            summary["protocols"]["A"]["sensitivity_without_exact_match"] = {n: float(m["AP"].mean()) for n, m in res_s.items()}
        log("[A] tests: " + json.dumps({k: {"delta_pp": round(v["delta_pp"], 2), "p_holm": v.get("p_holm")} for k, v in famA.items()}))

    # ---------------------------------------------------------------- protocol B (leave-one-out in the gallery)
    if "B" not in args.skip:
        res, sm = evaluate(methods, G, G, gl, gl, exclude_self=True)
        st = Stats(gl)
        report("B", res, sm, st)
        ap = {n: m["AP"] for n, m in res.items()}
        summary["protocols"]["B"]["tests"] = {"family_A_holm_B": holm({
            "H1": st.paired(ap["supcon_256"], ap["frozen"]), "H2": st.paired(ap["supcon_256"], ap["ce_256"]),
            "H3": st.paired(ap["supcon_256"], ap[cheap])})}
        save_rows("B", res, [classes[i] for i in gl], g_paths)

    # ---------------------------------------------------------------- protocol C (degraded queries)
    if "C" not in args.skip:
        cm = {k: methods[k] for k in ("frozen", "clip_vitb16", "linear_probe", "lda", "ce_256", "supcon_256",
                                      "supcon_blur_256", "robust_256", "V2_blend05", "V6_adaptive", "finetune_256",
                                      "frozen_rerank", "V6_adaptive_rerank")
              if k in methods}
        groups = {"train": [c for c in QUERY_CONDS if c.rsplit("_s", 1)[0] in degrade.TRAIN_TYPES],
                  "held_out": [c for c in QUERY_CONDS if c.rsplit("_s", 1)[0] in degrade.HELD_OUT_TYPES]}
        per_cond = {}
        for c in QUERY_CONDS:
            res, _ = evaluate(cm, Qc(c), G, ql, gl)
            per_cond[c] = {n: m["AP"] for n, m in res.items()}
            save_rows("C", res, [classes[i] for i in ql], q_paths, {"condition": c})
        st = Stats(ql)
        avg = {g: {n: np.mean([per_cond[c][n] for c in cs], 0) for n in cm} for g, cs in groups.items()}
        h5b = st.paired(per_cond["clean"]["robust_256"], per_cond["clean"]["supcon_256"])
        h5b["passes"] = h5b["ci90_lower_pp"] > NONINF_PP
        summary["protocols"]["C"] = {
            "mAP_by_condition": {c: {n: float(a.mean()) for n, a in v.items()} for c, v in per_cond.items()},
            "mAP_train_types": {n: float(a.mean()) for n, a in avg["train"].items()},
            "mAP_held_out_types": {n: float(a.mean()) for n, a in avg["held_out"].items()},
            "tests": {"H5a_robust_vs_supcon_train_types": st.paired(avg["train"]["robust_256"], avg["train"]["supcon_256"]),
                      "H5b_noninferiority_clean": h5b,
                      "E_held_robust_vs_supcon_held_out": st.paired(avg["held_out"]["robust_256"], avg["held_out"]["supcon_256"])}}
        log("[C] train-type avg: " + " | ".join(f"{n} {100 * a.mean():.2f}" for n, a in avg["train"].items()))
        log("[C] held-out avg:   " + " | ".join(f"{n} {100 * a.mean():.2f}" for n, a in avg["held_out"].items()))

    # ---------------------------------------------------------------- protocol D (unseen activities)
    if "D" not in args.skip:
        from adaptive_dev import load_head
        from folds import fold_groups, subset
        groups_d = fold_groups(classes)
        fold_ap = {"unseen": {}, "seen": {}}
        summary["protocols"]["D"] = {"folds": {}}
        for k, unseen in enumerate(groups_d):
            seen = [c for c in range(len(classes)) if c not in unseen]
            dk = subset(d, seen)
            fb = fit_baselines(dk, lambda m: None)
            fm = np.isin(d["fit_labels"], seen)
            md = {"frozen": [simple(lambda x: x)], "clip_vitb16": [simple(lambda x: x, "clip")]}
            md.update({n: [simple(b["embed"])] for n, b in fb.items() if n != "frozen"})
            for n in ("ce_256", "supcon_256", "robust_256"):
                hk = [load_head(FOLDS_DIR / "heads" / f"fold{k}_{n}_seed{s}.pt", device) for s in SEEDS]
                md[n] = [simple(h) for h in hk]
                if n in ("supcon_256", "ce_256"):
                    t = n.split("_")[0]
                    for h in hk:
                        bl = Blender(h, f_fit[fm], d["fit_labels"][fm], fstar[n], v6[t])
                        for vn, sc in bl.variants("" if t == "supcon" else "_ce").items():
                            md.setdefault(vn, []).append(sc)
                        if t == "supcon":
                            md.setdefault("V6_adaptive_rerank", []).append(bl.rerank_adaptive())
            md["frozen_rerank"] = [rerank_scorer(osr.rep_cos)]
            summary["protocols"]["D"]["folds"][f"fold{k}"] = {"unseen_classes": [classes[c] for c in unseen]}
            for sub, cls in (("unseen", unseen), ("seen", seen)):
                qm, gm = np.isin(ql, cls), np.isin(gl, cls)
                Qs = {kk: v[qm] for kk, v in Qc("clean").items()}
                Gs = {kk: v[gm] for kk, v in G.items()}
                res, _ = evaluate(md, Qs, Gs, ql[qm], gl[gm])
                st = Stats(ql[qm])
                summary["protocols"]["D"]["folds"][f"fold{k}"][sub] = {
                    n: {"mAP": float(m["AP"].mean()), "vs_frozen": st.paired(m["AP"], res["frozen"]["AP"])} for n, m in res.items()}
                for n, m in res.items():
                    if sub == "unseen":
                        fold_ap["unseen"].setdefault(n, np.full(len(ql), np.nan))[qm] = m["AP"]
                save_rows("D", res, [classes[i] for i in ql[qm]], [q_paths[i] for i in np.flatnonzero(qm)], {"fold": k, "subset": sub})
            log(f"[D] fold {k} unseen: " + " | ".join(f"{n} {100 * e['mAP']:.2f}" for n, e in summary["protocols"]["D"]["folds"][f"fold{k}"]["unseen"].items()))
        st = Stats(ql)
        pooled = fold_ap["unseen"]
        summary["protocols"]["D"]["pooled_unseen"] = {n: {"mAP": float(a.mean()), "vs_frozen": st.paired(a, pooled["frozen"])}
                                                       for n, a in pooled.items()}

    # ---------------------------------------------------------------- protocol E (distractors)
    if "E" not in args.skip and COCO_FEATURES.exists():
        import faiss
        from index_bench import ap_at_k, build, latency, nbytes, recall10
        faiss.omp_set_num_threads(1)
        dist = np.load(COCO_FEATURES)["x"]
        em = {k: methods[k] for k in ("frozen", "supcon_256", "V2_blend05", "V6_adaptive", "frozen_rerank", "V6_adaptive_rerank")}
        summary["protocols"]["E"] = {"exact": {}, "index": []}
        for n_d in (10_000, 50_000):
            GE = {"dino": np.concatenate([gd, dist[:n_d]])}
            gle = np.concatenate([gl, -np.ones(n_d, int)])
            res, sm = evaluate(em, {"dino": Qc("clean")["dino"]}, GE, ql, gle)
            summary["protocols"]["E"]["exact"][n_d] = {n: {"mAP": float(m["AP"].mean()), "P@10": float(m["P@10"].mean())} for n, m in res.items()}
            save_rows("E", res, [classes[i] for i in ql], q_paths, {"distractors": n_d})
            log(f"[E] +{n_d}: " + " | ".join(f"{n} {100 * m['AP'].mean():.2f}" for n, m in res.items()))
            h0 = heads["supcon_256"][0]
            for name, qe, ge in (("frozen", osr.l2n(Qc("clean")["dino"]), osr.l2n(GE["dino"])),
                                 ("supcon_256_seed0", osr.l2n(h0(Qc("clean")["dino"])), osr.l2n(h0(GE["dino"])))):
                qe, ge = qe.astype(np.float32), ge.astype(np.float32)
                flat, bt = build("flat", ge)
                _, ex = flat.search(qe, 1000)
                rows = [{"method": name, "distractors": n_d, "index": "flat", "AP1000": float(ap_at_k(ex, ql, gle)[0].mean()),
                         "recall10": 1.0, "latency_ms": latency(flat, qe), "memory_MB": nbytes(flat) / 1e6, "build_s": bt}]
                for kind, param in (("ivf", 16), ("hnsw", 64)):
                    idx, bt = build(kind, ge, int(round(4 * np.sqrt(len(ge)))))
                    if kind == "ivf":
                        idx.nprobe = param
                    else:
                        idx.hnsw.efSearch = param
                    _, ids = idx.search(qe, 1000)
                    rows.append({"method": name, "distractors": n_d, "index": f"{kind}({param})",
                                 "AP1000": float(ap_at_k(ids, ql, gle)[0].mean()), "recall10": recall10(ids, ex),
                                 "latency_ms": latency(idx, qe), "memory_MB": nbytes(idx) / 1e6, "build_s": bt})
                summary["protocols"]["E"]["index"] += rows

    # ---------------------------------------------------------------- protocol F (external many-class, open set)
    if "F" not in args.skip:
        # free protocol E's distractor arrays before the large external pools (the first final attempt ran out of RAM)
        dist = GE = None  # noqa: F841
        gcmod.collect()
        if args.final:
            mapping = {(r["dataset"], r["class"]): r["group"] for r in csv.DictReader((EXT_DIR / "class_mapping_final.csv").open(newline=""))}
            review = list(csv.DictReader((EXT_DIR / "near_dup_external" / "review.csv").open(newline="")))
            sets = {}
            for ds in ("bu101", "stanford40"):
                drop = {r["a_path"] for r in review if r["kind"] == f"{ds}_vs_har" and r["confirmed"].strip().lower() == "y"}
                rows = [r for r in csv.DictReader((EXT_DIR / f"manifest_{ds}.csv").open(newline="")) if r["path"] not in drop]
                items = [(r["source"], r["path"]) for r in rows]
                sets[ds] = {"rows": rows, "dropped": len(drop),
                            "dino": cached(f"ext_{ds}_dino", lambda items=items: enc.encode("dino", items, ["clean"]))[:, 0],
                            "clip": cached(f"ext_{ds}_clip", lambda items=items: enc.encode("clip", items, ["clean"]))[:, 0],
                            "group": np.array([mapping[(ds, r["class"])] for r in rows])}
        else:  # stand-in: HAR reserved validation, 5 classes called "novel" (code test only)
            rows = [{"class": classes[c]} for c in d["val_labels"]]
            fake = {c: ("novel" if i % 3 == 0 else "overlapping") for i, c in enumerate(classes)}
            sets = {"standin_har_val": {"rows": rows, "dropped": 0, "dino": d["val_x"],
                                        "clip": np.zeros((len(rows), 1), np.float32),  # CLIP skipped in rehearsal F
                                        "group": np.array([fake[r["class"]] for r in rows])}}
        summary["protocols"]["F"] = {}
        for ds, sdat in sets.items():
            labels = np.unique([r["class"] for r in sdat["rows"]], return_inverse=True)[1]
            mf = {"V0_frozen": methods["frozen"], "V1_head": methods["supcon_256"], "V1_head_ce": methods["ce_256"]}
            for t, tagv in (("supcon", ""), ("ce", "_ce")):
                for b in blenders[t]:
                    for n, sc in b.variants(tagv).items():
                        mf.setdefault(n, []).append(sc)
            mf["V0_frozen_rerank"] = [rerank_scorer(osr.rep_cos)]
            mf["V6_adaptive_rerank"] = [b.rerank_adaptive() for b in blenders["supcon"]]
            if args.final:
                mf["clip_vitb16"] = methods["clip_vitb16"]
            X = {"dino": sdat["dino"], "clip": sdat["clip"]}
            res, sm = evaluate(mf, X, X, labels, labels, chunk=512)
            grp = sdat["group"]
            entry = {"n": len(labels), "dropped_as_leakage": sdat["dropped"], "groups": {},
                     "class_group": {r["class"]: str(g) for r, g in zip(sdat["rows"], grp)}}
            for g in ("novel", "overlapping", "ambiguous", "all"):
                m = np.ones(len(labels), bool) if g == "all" else grp == g
                if m.sum() == 0:
                    continue
                entry["groups"][g] = {"n": int(m.sum()), "mAP": {n: float(r["AP"][m].mean()) for n, r in res.items()}}
            ap = {n: r["AP"] for n, r in res.items()}
            nov = grp == "novel"
            st_n, st_a = stats_for(labels[nov]), stats_for(labels)
            fam_b = {"H6_V2_vs_V1_novel": st_n.paired(ap["V2_blend05"][nov], ap["V1_head"][nov]),
                     "H7_V2_vs_V0_all": st_a.paired(ap["V2_blend05"], ap["V0_frozen"])}
            fam_b = holm(fam_b)
            for v in fam_b.values():
                v["passes"] = v["p_holm"] < 0.05 and v["delta_pp"] >= MIN_GAIN_PP
            entry["family_B" if ds == "bu101" else "family_B_exploratory"] = fam_b
            entry["exploratory"] = {f"{n}_vs_V0_all": st_a.paired(ap[n], ap["V0_frozen"]) for n in ap if n != "V0_frozen"}
            entry["exploratory"].update({f"{n}_vs_V1_novel": st_n.paired(ap[n][nov], ap["V1_head"][nov]) for n in ap if n.startswith("V")})
            # alpha curve (diagnostic only; nothing is chosen on external data): SupCon-256 seed 0
            curve_ap = {}
            for a in osr.ALPHA_GRID:
                r_a, _ = evaluate({"a": [blenders["supcon"][0].fixed(a)]}, {"dino": X["dino"]}, {"dino": X["dino"]},
                                  labels, labels, chunk=512)
                curve_ap[a] = r_a["a"]["AP"]
            entry["alpha_curve_supcon_seed0"] = {
                g: {a: float(v[np.ones(len(labels), bool) if g == "all" else grp == g].mean()) for a, v in curve_ap.items()}
                for g in ("novel", "overlapping", "all") if g == "all" or (grp == g).any()}
            summary["protocols"]["F"][ds] = entry
            save_rows("F", res, [r["class"] for r in sdat["rows"]], [r.get("path", str(i)) for i, r in enumerate(sdat["rows"])], {"dataset": ds})
            log(f"[F] {ds} all: " + " | ".join(f"{n} {100 * v:.2f}" for n, v in entry["groups"]["all"]["mAP"].items()))
            if "novel" in entry["groups"]:
                log(f"[F] {ds} novel: " + " | ".join(f"{n} {100 * v:.2f}" for n, v in entry["groups"]["novel"]["mAP"].items()))

    # ---------------------------------------------------------------- outputs and run record
    for protocol, rows in all_rows.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "per_query" / f"{protocol}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    record = {"mode": summary["mode"], "commit": commit, "dirty": bool(dirty), "time": datetime.datetime.now().isoformat(timespec="seconds"),
              "seconds": round(time.time() - t0), "manifest_sha256": sha(MANIFEST_DIR / "manifest.csv"),
              "features_sha256": sha(FEATURES), "suite_sha256": sha(SUITE), "skipped": args.skip,
              "per_query_files": sorted(str(p.relative_to(ROOT)) for p in (out / "per_query").glob("*.csv"))}
    (out / "run_record.json").write_text(json.dumps(record, indent=2) + "\n")
    with (ROOT / "results" / "runs.jsonl").open("a") as f:
        f.write(json.dumps({"script": "final_eval.py", **record}) + "\n")
    log(f"done in {time.time() - t0:.0f}s; wrote {out}")


if __name__ == "__main__":
    main()

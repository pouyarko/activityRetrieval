"""Stage 2, step 2: baselines and trained projection heads on cached DINOv2 features.

Model selection uses leave-one-out mAP on the reserved validation images (role=reserved_validation).
Reported numbers use the pilot split (150 queries, 990 gallery), clean and blurred (radius 3) queries.
The official query and gallery sets are not touched.

Methods
  frozen         DINOv2 CLS, cosine (reproduces the pilot)
  pca_white      PCA whitening fit on training features, dimension chosen on validation
  lda            LDA projection (14-d), shrinkage LDA
  linear_probe   logistic regression; embedding = class-probability vector
  ce_{d}         MLP head (384-512-d) trained with cross-entropy, d in {128, 256, 512}
  supcon_{d}     same head trained with supervised contrastive loss
  supcon_blur_256  SupCon head whose training views include blurred copies (radius ~ U[1, 4])

Usage
  python run_heads.py features.npz heads_results            # full run (minutes on a GPU or CPU)
  python run_heads.py --smoke smoke_results                 # synthetic data, 2 epochs: checks the code end to end
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

SEED = 20261124
CLEAN, BLUR = "clean", "blur_radius_3"
DIMS = (128, 256, 512)
SEEDS = (0, 1, 2)
GRIDS = {
    "supcon": [{"lr": lr, "tau": tau} for lr in (1e-3, 3e-4) for tau in (0.05, 0.1, 0.2)],
    "ce": [{"lr": lr, "ls": ls} for lr in (3e-3, 1e-3, 3e-4) for ls in (0.0, 0.1)],
}


# ----------------------------------------------------------------------------- metrics
def l2n(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def scores_from_order(ranked_labels, q_labels):
    hits = ranked_labels == q_labels[:, None]
    pos = np.arange(1, hits.shape[1] + 1)
    ap = (hits * (hits.cumsum(1) / pos)).sum(1) / hits.sum(1)
    return ap, hits[:, :5].mean(1), hits[:, :10].mean(1)


def retrieve(q, g, q_labels, g_labels):
    order = np.argsort(-(l2n(q) @ l2n(g).T), axis=1, kind="stable")
    return scores_from_order(g_labels[order], q_labels)


def loo_map(x, labels):
    x = l2n(x)
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :-1]
    return float(scores_from_order(labels[order], labels)[0].mean())


# ----------------------------------------------------------------------------- data
def load(path, suite_path=None):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["fit_view_names"] = [str(v) for v in d["fit_view_names"]]
    d["classes"] = [str(c) for c in d["classes"]]
    if suite_path:
        s = np.load(suite_path, allow_pickle=False)
        if not (np.array_equal(s["q_paths"], d["q_paths"]) and len(s["fit_deg"]) == len(d["fit_labels"])):
            raise SystemExit(f"{suite_path} does not match {path} (different manifest?)")
        d["fit_deg"], d["fit_deg_names"] = s["fit_deg"], [str(v) for v in s["fit_deg_names"]]
        d["q_suite"], d["q_suite_names"] = s["q_suite"], [str(v) for v in s["q_suite_names"]]
        d["suite_meta"] = json.loads(str(s["meta"]))
    return d


def suite_groups(d):
    """Suite condition names (excluding the pilot blur, which is the BLUR condition) by role."""
    import degrade
    names = [n for n in d.get("q_suite_names", []) if n != "pilot_blur3"]
    return {"train": [n for n in names if n.rsplit("_s", 1)[0] in degrade.TRAIN_TYPES],
            "held_out": [n for n in names if n.rsplit("_s", 1)[0] in degrade.HELD_OUT_TYPES]}


def synthetic(seed=0):
    """Gaussian class clusters with the real split sizes scaled down; blur views are noisier."""
    rng = np.random.default_rng(seed)
    C, D = 15, 384
    means = rng.normal(size=(C, D)) * 0.35

    def draw(n, noise):
        y = np.repeat(np.arange(C), n)
        return means[y] + rng.normal(size=(len(y), D)) * noise, y

    fit, fy = draw(80, 1.0)
    views = np.stack([fit, fit + rng.normal(size=fit.shape) * 0.3, fit + rng.normal(size=fit.shape) * 0.3,
                      fit + rng.normal(size=fit.shape) * 0.9, fit + rng.normal(size=fit.shape) * 0.9], 1)
    val, vy = draw(20, 1.0)
    gal, gy = draw(66, 1.0)
    q, qy = draw(10, 1.0)
    classes = [f"class_{i:02d}" for i in range(C)]
    import degrade
    q_names = [degrade.condition_name(k, s) for k, s in degrade.CONDITIONS] + ["pilot_blur3"]
    noise = [0.5 + 0.2 * s for _, s in degrade.CONDITIONS] + [0.9]
    q_suite = np.stack([q + rng.normal(size=q.shape) * n for n in noise], 1)
    fit_deg = np.stack([fit + rng.normal(size=fit.shape) * (0.5 + 0.2 * s) for s in (1, 2, 3) for _ in range(3)], 1)
    return {
        "fit_deg": fit_deg.astype(np.float32),
        "fit_deg_names": [degrade.condition_name(k, s) for k in degrade.TRAIN_TYPES for s in (1, 2, 3)],
        "q_suite": q_suite.astype(np.float32), "q_suite_names": q_names,
        "classes": classes, "fit_views": views.astype(np.float32),
        "fit_view_names": ["clean", "aug", "aug", "blur", "blur"], "fit_labels": fy,
        "val_x": val.astype(np.float32), "val_labels": vy, "gal_x": gal.astype(np.float32), "gal_labels": gy,
        "q_clean": q.astype(np.float32), "q_blur": (q + rng.normal(size=q.shape) * 0.9).astype(np.float32),
        "q_labels": qy, "q_paths": np.array([f"q{i}.jpg" for i in range(len(qy))]),
        "q_activity": np.array([classes[c] for c in qy]),
    }


# ----------------------------------------------------------------------------- baselines (sklearn)
def fit_baselines(d, log):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    names = d["fit_view_names"]
    train_idx = [i for i, n in enumerate(names) if n in ("clean", "aug")]
    X = d["fit_views"][:, train_idx].reshape(-1, d["fit_views"].shape[-1])
    y = np.repeat(d["fit_labels"], len(train_idx))
    out = {"frozen": {"embed": lambda x: x, "val_map": loo_map(d["val_x"], d["val_labels"]), "config": {}}}

    best = None
    for n in (64, 128, 256, min(384, X.shape[1])):
        pca = PCA(n_components=n, whiten=True, random_state=0).fit(X)
        m = loo_map(pca.transform(d["val_x"]), d["val_labels"])
        log(f"  pca_white n={n}: val {m:.4f}")
        if best is None or m > best[0]:
            best = (m, pca, n)
    out["pca_white"] = {"embed": best[1].transform, "val_map": best[0], "config": {"n_components": best[2]}}

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=len(d["classes"]) - 1).fit(X, y)
    out["lda"] = {"embed": lda.transform, "val_map": loo_map(lda.transform(d["val_x"]), d["val_labels"]),
                  "config": {"n_components": len(d["classes"]) - 1, "shrinkage": "auto"}}
    log(f"  lda: val {out['lda']['val_map']:.4f}")

    scaler = StandardScaler().fit(X)
    best = None
    for C in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=3000).fit(scaler.transform(X), y)
        m = loo_map(clf.predict_proba(scaler.transform(d["val_x"])), d["val_labels"])
        log(f"  linear_probe C={C}: val {m:.4f}")
        if best is None or m > best[0]:
            best = (m, clf, C)
    clf = best[1]
    out["linear_probe"] = {"embed": lambda x, clf=clf: clf.predict_proba(scaler.transform(x)),
                           "val_map": best[0], "config": {"C": best[2]}}
    return out


# ----------------------------------------------------------------------------- heads (torch)
def supcon_loss(z, y, tau):
    import torch
    sim = z @ z.T / tau
    n = z.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~self_mask
    log_prob = log_prob.masked_fill(~pos, 0.0)
    return -(log_prob.sum(1) / pos.sum(1).clamp(min=1)).mean()


def train_head(d, objective, cfg, dim, seed, views, args, device, degrade_p=0.0):
    """Returns (embed_fn, best_val_map, best_epoch). views = names of fit views the head may sample.
    degrade_p > 0: each sampled view is replaced, with that probability, by a cached degraded copy of the
    same image (one of d["fit_deg"]'s training-type conditions, uniformly at random)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = len(d["classes"])
    clean_idx = d["fit_view_names"].index("clean")
    mu = d["fit_views"][:, clean_idx].mean(0)
    sd = d["fit_views"][:, clean_idx].std(0) + 1e-6
    pool = np.array([i for i, n in enumerate(d["fit_view_names"]) if n in views])
    feats = torch.as_tensor((d["fit_views"] - mu) / sd, dtype=torch.float32, device=device)
    labels = torch.as_tensor(d["fit_labels"], dtype=torch.long, device=device)
    feats_deg = None
    if degrade_p > 0:
        feats_deg = torch.as_tensor((d["fit_deg"] - mu) / sd, dtype=torch.float32, device=device)
    by_class = [np.flatnonzero(d["fit_labels"] == c) for c in range(C)]
    per_class = min(args.per_class, min(len(b) for b in by_class))
    steps = max(1, len(d["fit_labels"]) // (C * per_class))

    head = nn.Sequential(nn.Linear(feats.shape[-1], 512), nn.GELU(), nn.Linear(512, dim)).to(device)
    params = list(head.parameters())
    clf = None
    if objective == "ce":
        clf = nn.Linear(dim, C).to(device)
        params += list(clf.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    def embed(x):
        head.eval()
        with torch.no_grad():
            z = head(torch.as_tensor((x - mu) / sd, dtype=torch.float32, device=device))
        head.train()
        return z.cpu().numpy()

    best = (-1.0, None, 0)
    for epoch in range(1, args.epochs + 1):
        for _ in range(steps):
            idx = np.concatenate([rng.choice(b, per_class, replace=False) for b in by_class])
            pick = pool[np.argsort(rng.random((len(idx), len(pool))), axis=1)[:, :2]]  # 2 distinct views per image
            rows = torch.as_tensor(np.repeat(idx, 2), device=device)
            cols = torch.as_tensor(pick.ravel(), device=device)
            x, yb = feats[rows, cols], labels[rows]
            if feats_deg is not None:
                swap = rng.random(len(rows)) < degrade_p
                which = rng.integers(0, feats_deg.shape[1], len(rows))
                if swap.any():
                    sel = torch.as_tensor(np.flatnonzero(swap), device=device)
                    x = x.clone()
                    x[sel] = feats_deg[rows[sel], torch.as_tensor(which[swap], device=device)]
            z = head(x)
            if objective == "supcon":
                loss = supcon_loss(F.normalize(z, dim=1), yb, cfg["tau"])
            else:
                loss = F.cross_entropy(clf(z), yb, label_smoothing=cfg["ls"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = loo_map(embed(d["val_x"]), d["val_labels"])
            if m > best[0]:
                best = (m, copy.deepcopy(head.state_dict()), epoch)
    head.load_state_dict(best[1])
    embed.head, embed.mu, embed.sd = head, mu, sd  # for saving checkpoints and hidden-layer embeddings
    return embed, best[0], best[2]


# ----------------------------------------------------------------------------- statistics
class Stats:
    """Class-stratified bootstrap over queries and paired sign-flip randomization (same scheme as the pilot)."""

    def __init__(self, q_labels, iterations=10000):
        rng = np.random.default_rng(SEED)
        blocks = [np.flatnonzero(q_labels == c) for c in np.unique(q_labels)]
        self.boot = np.concatenate([rng.choice(b, size=(iterations, len(b)), replace=True) for b in blocks], axis=1)
        self.signs = rng.choice((-1, 1), size=(iterations, len(q_labels)))
        self.n = iterations

    def paired(self, a, b):
        delta = a - b
        obs = float(delta.mean())
        p = (1 + np.sum(np.abs((delta * self.signs).mean(1)) >= abs(obs))) / (self.n + 1)
        boot = delta[self.boot].mean(1)
        return {"delta_pp": 100 * obs, "ci95_pp": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
                "ci90_lower_pp": float(100 * np.quantile(boot, 0.05)), "p": float(p)}

    def ratio(self, a, b):
        r = a[self.boot].mean(1) / b[self.boot].mean(1)
        return {"ratio": float(a.mean() / b.mean()), "ci95": np.quantile(r, [0.025, 0.975]).tolist()}


def holm(results):
    order = sorted(results, key=lambda k: results[k]["p"])
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * results[k]["p"]))
        results[k]["p_holm"] = running
    return results


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("features", nargs="?", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="synthetic data and 2 epochs; checks the code end to end")
    parser.add_argument("--skip-heads", action="store_true", help="baselines and statistics only (no torch needed)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--suite", type=Path, help="features_suite*.npz from extract_suite.py (W5/W6, protocol C)")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.eval_every = 2, 1
    args.out.mkdir(parents=True, exist_ok=True)
    log_file = (args.out / "log.txt").open("w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    d = synthetic() if args.smoke else load(args.features, args.suite)
    has_suite = "q_suite" in d
    groups = suite_groups(d) if has_suite else {"train": [], "held_out": []}
    log(f"fit {d['fit_views'].shape}, val {d['val_x'].shape}, gallery {d['gal_x'].shape}, queries {d['q_clean'].shape}"
        + (f", suite fit {d['fit_deg'].shape}, suite queries {d['q_suite'].shape}" if has_suite else ""))
    if has_suite and "suite_meta" in d:
        log(f"suite: {json.dumps(d['suite_meta']['suite'])}")

    methods = {}  # name -> {"runs": [(embed_fn, val_map, epoch, seed)], "config": {...}, "family": str}
    t0 = time.time()
    log("baselines")
    for name, b in fit_baselines(d, log).items():
        methods[name] = {"runs": [(b["embed"], b["val_map"], None, None)], "config": b["config"], "family": "baseline"}

    if not args.skip_heads:
        import torch
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        log(f"heads on {device}")
        clean_views = ("clean", "aug")
        chosen = {}
        for objective, grid in GRIDS.items():  # tuning: d=256, seed 0, equal number of trials per objective
            trials = []
            for cfg in grid:
                _, m, ep = train_head(d, objective, cfg, 256, 0, clean_views, args, device)
                trials.append((m, cfg, ep))
                log(f"  tune {objective} {cfg}: val {m:.4f} (epoch {ep})")
            chosen[objective] = max(trials, key=lambda t: t[0])[1]
            log(f"  chosen {objective}: {chosen[objective]}")
        for objective in GRIDS:
            for dim in DIMS:
                runs = [(*train_head(d, objective, chosen[objective], dim, s, clean_views, args, device), s) for s in SEEDS]
                methods[f"{objective}_{dim}"] = {"runs": runs, "config": {**chosen[objective], "dim": dim}, "family": objective}
                log(f"  {objective}_{dim}: val " + ", ".join(f"{r[1]:.4f}" for r in runs))
        runs = [(*train_head(d, "supcon", chosen["supcon"], 256, s, ("clean", "aug", "blur"), args, device), s)
                for s in SEEDS]
        methods["supcon_blur_256"] = {"runs": runs, "config": {**chosen["supcon"], "dim": 256, "blur_views": True},
                                      "family": "supcon_blur"}
        log("  supcon_blur_256: val " + ", ".join(f"{r[1]:.4f}" for r in runs))
        if has_suite:  # W6: degradation-aware head (PRD: training types, p = 0.5, random severity)
            runs = [(*train_head(d, "supcon", chosen["supcon"], 256, s, clean_views, args, device, degrade_p=0.5), s)
                    for s in SEEDS]
            methods["robust_256"] = {"runs": runs, "config": {**chosen["supcon"], "dim": 256, "degrade_p": 0.5,
                                                              "degraded_views": d["fit_deg_names"]},
                                     "family": "robust"}
            log("  robust_256: val " + ", ".join(f"{r[1]:.4f}" for r in runs))
    log(f"training done in {time.time() - t0:.0f}s")

    # ---- evaluate on the pilot split (per query, averaged over seeds)
    per_query, summary = {}, {"methods": {}}
    metric_rows = []
    suite_conds = groups["train"] + groups["held_out"]
    for name, m in methods.items():
        res = {c: [] for c in [CLEAN, BLUR] + suite_conds}
        for embed, *_ in m["runs"]:
            g = embed(d["gal_x"])
            res[CLEAN].append(retrieve(embed(d["q_clean"]), g, d["q_labels"], d["gal_labels"]))
            res[BLUR].append(retrieve(embed(d["q_blur"]), g, d["q_labels"], d["gal_labels"]))
            for c in suite_conds:
                q = d["q_suite"][:, d["q_suite_names"].index(c)]
                res[c].append(retrieve(embed(q), g, d["q_labels"], d["gal_labels"]))
        entry = {"config": m["config"], "family": m["family"],
                 "val_loo_map": float(np.mean([r[1] for r in m["runs"]])),
                 "best_epochs": [r[2] for r in m["runs"]], "seeds": len(m["runs"])}
        for cond in res:
            ap = np.mean([r[0] for r in res[cond]], 0)
            p5 = np.mean([r[1] for r in res[cond]], 0)
            p10 = np.mean([r[2] for r in res[cond]], 0)
            per_query[(name, cond)] = ap
            seed_maps = [float(r[0].mean()) for r in res[cond]]
            entry[cond] = {"mAP": float(ap.mean()), "P@5": float(p5.mean()), "P@10": float(p10.mean()),
                           "mAP_seed_sd": float(np.std(seed_maps, ddof=1)) if len(seed_maps) > 1 else 0.0}
            for i in range(len(ap)):
                metric_rows.append({"method": name, "condition": cond, "query": str(d["q_paths"][i]),
                                    "activity": str(d["q_activity"][i]), "AP": float(ap[i]),
                                    "P@5": float(p5[i]), "P@10": float(p10[i])})
        entry["clean_per_activity_AP"] = {
            c: float(per_query[(name, CLEAN)][d["q_labels"] == i].mean()) for i, c in enumerate(d["classes"])}
        suite_txt = ""
        if has_suite:  # protocol C: per-query AP averaged over a group's 9 conditions (the source query is the unit)
            for grp, conds in groups.items():
                per_query[(name, f"suite_{grp}")] = np.mean([per_query[(name, c)] for c in conds], 0)
                entry[f"suite_{grp}_mAP"] = float(per_query[(name, f"suite_{grp}")].mean())
            suite_txt = (f" | suite train {100 * entry['suite_train_mAP']:.2f}"
                         f" held-out {100 * entry['suite_held_out_mAP']:.2f}")
        summary["methods"][name] = entry
        log(f"{name:>16}: val {entry['val_loo_map']:.4f} | clean mAP {100 * entry[CLEAN]['mAP']:.2f} "
            f"(sd {100 * entry[CLEAN]['mAP_seed_sd']:.2f}) P@5 {100 * entry[CLEAN]['P@5']:.2f} "
            f"| blur mAP {100 * entry[BLUR]['mAP']:.2f}" + suite_txt)

    with (args.out / "heads_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        w.writeheader()
        w.writerows(metric_rows)

    # ---- statistics
    st = Stats(d["q_labels"])
    pq = per_query
    tests = {}
    if "supcon_256" in methods:
        cheap = max(("lda", "linear_probe"), key=lambda k: summary["methods"][k]["val_loo_map"])  # chosen on validation
        conf = {
            "H1_supcon256_vs_frozen_clean": st.paired(pq[("supcon_256", CLEAN)], pq[("frozen", CLEAN)]),
            "H2_supcon256_vs_ce256_clean": st.paired(pq[("supcon_256", CLEAN)], pq[("ce_256", CLEAN)]),
            f"H3_supcon256_vs_{cheap}_clean": st.paired(pq[("supcon_256", CLEAN)], pq[(cheap, CLEAN)]),
        }
        tests["confirmatory_holm"] = holm(conf)
        tests["exploratory"] = {
            "ce256_vs_frozen_clean": st.paired(pq[("ce_256", CLEAN)], pq[("frozen", CLEAN)]),
            "supcon256_vs_frozen_blur": st.paired(pq[("supcon_256", BLUR)], pq[("frozen", BLUR)]),
            "supconblur256_vs_supcon256_blur": st.paired(pq[("supcon_blur_256", BLUR)], pq[("supcon_256", BLUR)]),
            "supconblur256_vs_supcon256_clean": st.paired(pq[("supcon_blur_256", CLEAN)], pq[("supcon_256", CLEAN)]),
            "supcon128_over_supcon512_clean_ratio": st.ratio(pq[("supcon_128", CLEAN)], pq[("supcon_512", CLEAN)]),
        }
        if "robust_256" in methods:
            ni = st.paired(pq[("robust_256", CLEAN)], pq[("supcon_256", CLEAN)])
            ni["noninferior_margin_pp"] = -1.0
            ni["passes"] = ni["ci90_lower_pp"] > -1.0  # 5th percentile of the bootstrap distribution
            tests["robustness"] = {
                "H5a_robust256_vs_supcon256_suite_train": st.paired(pq[("robust_256", "suite_train")],
                                                                    pq[("supcon_256", "suite_train")]),
                "H5b_robust256_vs_supcon256_clean_noninferiority": ni,
                "E_held_robust256_vs_supcon256_suite_held_out": st.paired(pq[("robust_256", "suite_held_out")],
                                                                          pq[("supcon_256", "suite_held_out")]),
                "supcon256_vs_frozen_suite_train": st.paired(pq[("supcon_256", "suite_train")],
                                                             pq[("frozen", "suite_train")]),
                "supcon256_vs_frozen_suite_held_out": st.paired(pq[("supcon_256", "suite_held_out")],
                                                                pq[("frozen", "suite_held_out")]),
                "robust256_vs_supconblur256_suite_held_out": st.paired(pq[("robust_256", "suite_held_out")],
                                                                       pq[("supcon_blur_256", "suite_held_out")]),
            }
    tests["exploratory_baselines"] = {
        f"{k}_vs_frozen_clean": st.paired(pq[(k, CLEAN)], pq[("frozen", CLEAN)])
        for k in ("pca_white", "lda", "linear_probe")}
    summary["tests"] = tests
    summary["reproduction_check"] = {"frozen_clean_mAP": summary["methods"]["frozen"][CLEAN]["mAP"],
                                     "pilot_clean_mAP": 0.42712292974000654,
                                     "frozen_blur_mAP": summary["methods"]["frozen"][BLUR]["mAP"],
                                     "pilot_blur_mAP": 0.314317019849122}
    (args.out / "summary_heads.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(tests, indent=1))

    # ---- LaTeX table rows (booktabs body) for the report
    label = {"frozen": "DINOv2, frozen", "pca_white": "+ PCA whitening", "lda": "+ LDA",
             "linear_probe": "+ linear probe (class probs.)"}
    lines = []
    for name, e in summary["methods"].items():
        dim = e["config"].get("dim") or e["config"].get("n_components") or ("15" if name == "linear_probe" else "384")
        if name.startswith(("ce_", "supcon", "robust")):
            obj = {"ce": "CE", "supcon": "SupCon", "supcon_blur": "SupCon + blur views",
                   "robust": "SupCon + degraded views"}[e["family"]]
            text = f"+ head, {obj}"
        else:
            text = label[name]
        sd = f"\\,$\\pm$\\,{100 * e[CLEAN]['mAP_seed_sd']:.2f}" if e["seeds"] > 1 else ""
        lines.append(f"{text} & {dim} & {100 * e['val_loo_map']:.2f} & {100 * e[CLEAN]['mAP']:.2f}{sd} & "
                     f"{100 * e[CLEAN]['P@5']:.2f} & {100 * e[BLUR]['mAP']:.2f} \\\\")
    (args.out / "table_rows.tex").write_text("\n".join(lines) + "\n")
    log(f"wrote {args.out}/summary_heads.json, heads_metrics.csv, table_rows.tex, log.txt")


if __name__ == "__main__":
    main()

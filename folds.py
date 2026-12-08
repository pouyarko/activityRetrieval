"""W7: protocol D (unseen activities) on the development split, and alpha* for the open-set blend (W19).

Three folds: the 15 classes are permuted with the project seed and cut into 3 groups of 5; in fold k, group k is
unseen. Everything trained or tuned in a fold sees only its 10 seen classes: fit images, hyper-parameter tuning
(same grids as run_heads.py, d = 256, seed 0) and checkpoint selection (LOO mAP on the seen classes' reserved
validation images). Methods: frozen, PCA whitening, LDA, linear probe, CE-256, SupCon-256, Robust-256 (if --suite).

Development evaluation (pilot split; the official sets are untouched): queries and gallery restricted to the
fold's unseen classes (protocol D on the pilot split) and, for contrast, to its seen classes. Every pilot query is
unseen in exactly one fold, so the unseen results also pool into one 150-query comparison.

alpha*: in each fold, blend each head with frozen DINOv2 (open_set.blend) for alpha in {0, 0.1, ..., 1} and score
LOO mAP on the reserved validation images of the fold's 5 unseen classes. alpha* maximizes the mean over folds and
seeds (SupCon-256; CE-256 reported separately). Blend variants V2-V5 are then scored on the pilot unseen classes.

Usage
  python folds.py features_w1.npz folds_results --suite features_suite_w1.npz
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import open_set as osr
from run_heads import GRIDS, SEEDS, SEED, Stats, fit_baselines, load, loo_map, train_head

N_FOLDS = 3
HEADS = ("ce_256", "supcon_256", "robust_256")


def fold_groups(classes):
    perm = np.random.default_rng(SEED).permutation(len(classes))
    return [sorted(int(c) for c in perm[k * 5:(k + 1) * 5]) for k in range(N_FOLDS)]


def subset(d, seen):
    """Fold training data: fit and validation images of the seen classes, labels remapped to 0..len(seen)-1."""
    remap = -np.ones(len(d["classes"]), dtype=int)
    remap[seen] = np.arange(len(seen))
    fm = np.isin(d["fit_labels"], seen)
    vm = np.isin(d["val_labels"], seen)
    out = {"classes": [d["classes"][c] for c in seen], "fit_view_names": d["fit_view_names"],
           "fit_views": d["fit_views"][fm], "fit_labels": remap[d["fit_labels"][fm]],
           "val_x": d["val_x"][vm], "val_labels": remap[d["val_labels"][vm]]}
    if "fit_deg" in d:
        out["fit_deg"], out["fit_deg_names"] = d["fit_deg"][fm], d["fit_deg_names"]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--per-class", type=int, default=16)
    p.add_argument("--device")
    p.add_argument("--save-heads", action="store_true", help="save fold head checkpoints (.pt) for later use")
    args = p.parse_args()

    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.out.mkdir(parents=True, exist_ok=True)
    log_file = (args.out / "log.txt").open("w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    d = load(args.features, args.suite)
    classes = d["classes"]
    groups = fold_groups(classes)
    assignment = {f"fold{k}": {"unseen": [classes[c] for c in g],
                               "seen": [classes[c] for c in range(len(classes)) if c not in g]}
                  for k, g in enumerate(groups)}
    (args.out / "fold_assignment.json").write_text(json.dumps(assignment, indent=2) + "\n")
    log(json.dumps(assignment))
    clean_views = ("clean", "aug")
    t0 = time.time()

    folds = []  # per fold: {"seen", "unseen", "methods": name -> [embed fns], "dk", "config"}
    for k, unseen in enumerate(groups):
        seen = [c for c in range(len(classes)) if c not in unseen]
        dk = subset(d, seen)
        log(f"fold {k}: unseen {[classes[c] for c in unseen]}; fit {len(dk['fit_labels'])}, val {len(dk['val_labels'])}")
        methods = {name: [b["embed"]] for name, b in fit_baselines(dk, log).items()}
        config = {}
        chosen = {}
        for objective, grid in GRIDS.items():
            trials = [(train_head(dk, objective, cfg, 256, 0, clean_views, args, device)[1], cfg) for cfg in grid]
            chosen[objective] = max(trials, key=lambda t: t[0])[1]
            log(f"  fold {k} chosen {objective}: {chosen[objective]} (val " + ", ".join(f"{t[0]:.4f}" for t in trials) + ")")
        for name in HEADS:
            if name == "robust_256" and "fit_deg" not in dk:
                continue
            objective = "ce" if name.startswith("ce") else "supcon"
            dp = 0.5 if name.startswith("robust") else 0.0
            runs = [train_head(dk, objective, chosen[objective], 256, s, clean_views, args, device, degrade_p=dp)
                    for s in SEEDS]
            methods[name] = [r[0] for r in runs]
            config[name] = {**chosen[objective], "dim": 256, "degrade_p": dp, "val": [r[1] for r in runs],
                            "best_epochs": [r[2] for r in runs]}
            log(f"  fold {k} {name}: seen-val " + ", ".join(f"{r[1]:.4f}" for r in runs))
            if args.save_heads:
                (args.out / "heads").mkdir(exist_ok=True)
                for s, r in zip(SEEDS, runs):
                    torch.save({"state_dict": r[0].head.state_dict(), "mu": r[0].mu, "sd": r[0].sd,
                                "seen": [classes[c] for c in seen], "config": config[name], "seed": s},
                               args.out / "heads" / f"fold{k}_{name}_seed{s}.pt")
        folds.append({"seen": seen, "unseen": unseen, "methods": methods, "dk": dk, "config": config})
    log(f"fold training done in {time.time() - t0:.0f}s")

    # ---- alpha curve on reserved validation, unseen classes only (LOO), per fold / head / seed
    f_fit = d["fit_views"][:, d["fit_view_names"].index("clean")]
    curve_rows, sig = [], {}
    for k, fo in enumerate(folds):
        vm = np.isin(d["val_labels"], fo["unseen"])
        vf, vl = d["val_x"][vm], d["val_labels"][vm]
        fit_k = f_fit[np.isin(d["fit_labels"], fo["seen"])]
        s_f = osr.sigma(fit_k)
        for name in ("ce_256", "supcon_256"):
            for s, emb in zip(SEEDS, fo["methods"][name]):
                s_h = osr.sigma(emb(fit_k))
                sig[(k, name, s)] = (s_h, s_f)
                vh = emb(vf)
                for a in osr.ALPHA_GRID:
                    m = loo_map(osr.blend(vh, vf, a, s_h, s_f), vl)
                    curve_rows.append({"fold": k, "method": name, "seed": s, "alpha": a, "val_unseen_loo_map": m})
    with (args.out / "alpha_curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        w.writeheader()
        w.writerows(curve_rows)
    alpha_star, curves = {}, {}
    for name in ("ce_256", "supcon_256"):
        curves[name] = {a: float(np.mean([r["val_unseen_loo_map"] for r in curve_rows
                                          if r["method"] == name and r["alpha"] == a])) for a in osr.ALPHA_GRID}
        alpha_star[name] = max(curves[name], key=lambda a: (curves[name][a], -abs(a - 0.5)))
        log(f"alpha curve {name} (val, unseen, mean of folds/seeds): "
            + " ".join(f"{a}:{100 * v:.2f}" for a, v in curves[name].items()) + f" -> alpha* = {alpha_star[name]}")

    # ---- development evaluation on the pilot split (seen / unseen subsets of each fold)
    per_query = {}  # (method, subset) -> AP array over all 150 pilot queries (NaN where not in that subset)
    nq = len(d["q_labels"])
    summary = {"assignment": assignment, "alpha_star": alpha_star, "alpha_curve_val_unseen": curves,
               "sigmas": {f"fold{k}_{n}_seed{s}": v for (k, n, s), v in sig.items()}, "folds": {}}
    rows = []
    for k, fo in enumerate(folds):
        summary["folds"][f"fold{k}"] = {"config": fo["config"], "subsets": {}}
        for sub, cls in (("unseen", fo["unseen"]), ("seen", fo["seen"])):
            qm, gm = np.isin(d["q_labels"], cls), np.isin(d["gal_labels"], cls)
            qf, gf, ql, gl = d["q_clean"][qm], d["gal_x"][gm], d["q_labels"][qm], d["gal_labels"][gm]
            res = {}
            for name, embs in fo["methods"].items():
                res[name] = np.mean([osr.ap_from_scores(osr.cos(e(qf), e(gf)), ql, gl)[0] for e in embs], 0)
            for name in ("ce_256", "supcon_256"):
                tag = "ce" if name.startswith("ce") else "supcon"
                v = {f"V2_blend05_{tag}": [], f"V3_blendstar_{tag}": [], f"V4_rrf_{tag}": [], f"V5_hidden_{tag}": []}
                for s, e in zip(SEEDS, fo["methods"][name]):
                    s_h, s_f = sig[(k, name, s)]
                    qh, gh = e(qf), e(gf)
                    for a, key in ((osr.ALPHA_FIXED, f"V2_blend05_{tag}"), (alpha_star[name], f"V3_blendstar_{tag}")):
                        v[key].append(osr.ap_from_scores(osr.cos(osr.blend(qh, qf, a, s_h, s_f),
                                                                 osr.blend(gh, gf, a, s_h, s_f)), ql, gl)[0])
                    v[f"V4_rrf_{tag}"].append(osr.ap_from_scores(osr.rrf_scores(osr.cos(qh, gh), osr.cos(qf, gf)), ql, gl)[0])
                    v[f"V5_hidden_{tag}"].append(osr.ap_from_scores(osr.cos(osr.hidden(e, qf), osr.hidden(e, gf)), ql, gl)[0])
                res.update({key: np.mean(val, 0) for key, val in v.items()})
            st = Stats(ql)
            entry = {name: {"mAP": float(ap.mean())} for name, ap in res.items()}
            for name, ap in res.items():
                if name != "frozen":
                    entry[name]["vs_frozen"] = st.paired(ap, res["frozen"])
            summary["folds"][f"fold{k}"]["subsets"][sub] = entry
            for name, ap in res.items():
                if sub == "unseen":  # each query is unseen in exactly one fold -> pooled 150-query arrays
                    per_query.setdefault(name, np.full(nq, np.nan))[np.flatnonzero(qm)] = ap
                for i, qi in enumerate(np.flatnonzero(qm)):
                    rows.append({"fold": k, "subset": sub, "method": name, "query": str(d["q_paths"][qi]),
                                 "activity": classes[d["q_labels"][qi]], "AP": float(ap[i])})
            log(f"fold {k} {sub:>6}: " + " | ".join(f"{n} {100 * e['mAP']:.2f}" for n, e in entry.items()))
    with (args.out / "folds_per_query.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- pooled unseen: every pilot query is unseen in exactly one fold
    st = Stats(d["q_labels"])
    pooled = per_query
    assert all(not np.isnan(v).any() for v in pooled.values())
    summary["pooled_unseen"] = {n: {"mAP": float(v.mean())} for n, v in pooled.items()}
    for n, v in pooled.items():
        if n != "frozen":
            summary["pooled_unseen"][n]["vs_frozen"] = st.paired(v, pooled["frozen"])
    for tag, head in (("supcon", "supcon_256"), ("ce", "ce_256")):
        for key in (f"V2_blend05_{tag}", f"V3_blendstar_{tag}", f"V4_rrf_{tag}", f"V5_hidden_{tag}"):
            summary["pooled_unseen"][key][f"vs_{head}"] = st.paired(pooled[key], pooled[head])
    log("pooled unseen (150 queries): " + " | ".join(f"{n} {100 * e['mAP']:.2f}" for n, e in summary["pooled_unseen"].items()))
    (args.out / "summary_folds.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"done in {time.time() - t0:.0f}s; wrote {args.out}")


if __name__ == "__main__":
    main()

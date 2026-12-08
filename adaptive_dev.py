"""W19: V6 novelty-adaptive blend, tuned and evaluated on HAR development data with the saved protocol D fold heads.

Familiarity of a query = cosine (head space) to the nearest centroid of the head's training classes. V6 uses
alpha_hi for familiar queries and alpha_lo for unfamiliar ones; the threshold is a percentile of the head's own
fit images' familiarity, so it transfers to any head without held-out data. One index still suffices (only the
query side is re-weighted).

Tuning (validation only): in each fold, every reserved validation image (all 15 classes) queries the other
validation images (leave-one-out, mixed gallery of seen and unseen classes); configs are ranked by the mean
over folds and seeds. Evaluation (pilot split, official sets untouched):
  mixed       all 150 pilot queries vs all 990 pilot gallery images, reported for seen and unseen queries
  restricted  protocol D on the pilot split (unseen queries vs unseen-class gallery), as in folds.py

Usage
  python adaptive_dev.py features_w1.npz folds_results adaptive_results
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import open_set as osr
from folds import fold_groups
from run_heads import SEEDS, Stats, load

HEADS = ("supcon_256", "ce_256")
# first grid (pct 1-50, alpha_lo 0-0.3) chose pct 1 and alpha_lo 0.3, both at its edge, so it was widened
GRID = {"alpha_hi": (0.6, 0.7, 0.8, 0.9, 1.0), "alpha_lo": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
        "pct": (0.1, 0.25, 0.5, 1, 2, 5, 10)}


def load_head(path, device):
    import torch
    import torch.nn as nn
    ck = torch.load(path, map_location=device, weights_only=False)
    w = ck["state_dict"]
    head = nn.Sequential(nn.Linear(w["0.weight"].shape[1], w["0.weight"].shape[0]), nn.GELU(),
                         nn.Linear(w["2.weight"].shape[1], w["2.weight"].shape[0])).to(device)
    head.load_state_dict(w)
    head.eval()
    mu, sd = ck["mu"], ck["sd"]

    def embed(x):
        with torch.no_grad():
            return head(torch.as_tensor((x - mu) / sd, dtype=torch.float32, device=device)).cpu().numpy()
    embed.head, embed.mu, embed.sd = head, mu, sd
    return embed


def mean_ap(scores, ql, gl, exclude_self=False):
    return osr.ap_from_scores(scores, ql, gl, exclude_self)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("folds_dir", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    d = load(args.features)
    groups = fold_groups(d["classes"])
    fstar = json.loads((args.folds_dir / "summary_folds.json").read_text())["alpha_star"]
    f_fit_all = d["fit_views"][:, d["fit_view_names"].index("clean")]
    configs = list(itertools.product(GRID["alpha_hi"], GRID["alpha_lo"], GRID["pct"]))

    # ---- per (fold, head, seed): embeddings and calibration
    runs = {}
    for k, unseen in enumerate(groups):
        seen = [c for c in range(len(d["classes"])) if c not in unseen]
        fm = np.isin(d["fit_labels"], seen)
        f_fit, y_fit = f_fit_all[fm], d["fit_labels"][fm]
        s_f = osr.sigma(f_fit)
        for name in HEADS:
            for s in SEEDS:
                e = load_head(args.folds_dir / "heads" / f"fold{k}_{name}_seed{s}.pt", device)
                h_fit = e(f_fit)
                cents = osr.centroids(h_fit, y_fit)
                runs[(k, name, s)] = {"e": e, "s_h": osr.sigma(h_fit), "s_f": s_f, "cents": cents,
                                      "fam_fit": osr.familiarity(h_fit, cents), "seen": seen, "unseen": unseen}

    # ---- tuning on validation (mixed LOO, all 15 classes)
    vf, vl = d["val_x"], d["val_labels"]
    tune = {name: {} for name in HEADS}
    fixed_val = {name: {a: [] for a in osr.ALPHA_GRID} for name in HEADS}
    for (k, name, s), r in runs.items():
        hv = r["e"](vf)
        ch, cf = osr.cos(hv, hv), osr.cos(vf, vf)
        fam = osr.familiarity(hv, r["cents"])
        for a in osr.ALPHA_GRID:
            sc = a * ch / r["s_h"] + (1 - a) * cf / r["s_f"]
            fixed_val[name][a].append(float(mean_ap(sc, vl, vl, True).mean()))
        for cfg in configs:
            a_hi, a_lo, pct = cfg
            if a_hi < a_lo:
                continue
            aq = osr.adaptive_alpha(fam, np.percentile(r["fam_fit"], pct), a_hi, a_lo)[:, None]
            sc = aq * ch / r["s_h"] + (1 - aq) * cf / r["s_f"]
            tune[name].setdefault(cfg, []).append(float(mean_ap(sc, vl, vl, True).mean()))
    chosen, alpha_mixed = {}, {}
    for name in HEADS:
        best = max(tune[name], key=lambda c: np.mean(tune[name][c]))
        chosen[name] = {"alpha_hi": best[0], "alpha_lo": best[1], "pct": best[2], "val_mixed_map": float(np.mean(tune[name][best]))}
        fv_mean = {a: float(np.mean(v)) for a, v in fixed_val[name].items()}
        alpha_mixed[name] = max(fv_mean, key=lambda a: fv_mean[a])
        print(f"{name}: V6 chosen {chosen[name]}; fixed-alpha val mixed curve "
              + " ".join(f"{a}:{100 * v:.2f}" for a, v in fv_mean.items()) + f" (best {alpha_mixed[name]})", flush=True)
        chosen[name]["fixed_alpha_val_mixed_curve"] = fv_mean

    # ---- evaluation on the pilot split
    qf, ql, gf, gl = d["q_clean"], d["q_labels"], d["gal_x"], d["gal_labels"]
    nq = len(ql)
    res = {}  # (setting, variant) -> per-query AP arrays

    def variants(name, r, q, g, qlab):
        e = r["e"]
        hq, hg = e(q), e(g)
        ch, cf = osr.cos(hq, hg), osr.cos(q, g)
        c = chosen[name]
        aq = osr.adaptive_alpha(osr.familiarity(hq, r["cents"]), np.percentile(r["fam_fit"], c["pct"]), c["alpha_hi"], c["alpha_lo"])
        fixed = lambda a: a * ch / r["s_h"] + (1 - a) * cf / r["s_f"]  # noqa: E731
        return {"V1_head": ch, "V2_blend05": fixed(osr.ALPHA_FIXED), "V3_blendstar": fixed(fstar[name]),
                "V3m_blend_mixed": fixed(alpha_mixed[name]),
                "V6_adaptive": aq[:, None] * ch / r["s_h"] + (1 - aq[:, None]) * cf / r["s_f"]}, aq

    fam_auc = []
    for name in HEADS:
        tag = name.split("_")[0]
        mixed = {}  # variant -> [fold] -> per-query AP (all 150), averaged over seeds
        restricted = {}
        for k, unseen in enumerate(groups):
            per_seed, per_seed_r, alphas = {}, {}, []
            for s in SEEDS:
                r = runs[(k, name, s)]
                sc, aq = variants(name, r, qf, gf, ql)
                alphas.append(aq)
                for v, m in sc.items():
                    per_seed.setdefault(v, []).append(mean_ap(m, ql, gl))
                qm, gm = np.isin(ql, unseen), np.isin(gl, unseen)
                sc_r, _ = variants(name, r, qf[qm], gf[gm], ql[qm])
                for v, m in sc_r.items():
                    per_seed_r.setdefault(v, []).append(mean_ap(m, ql[qm], gl[gm]))
                if name == HEADS[0]:
                    from sklearn.metrics import roc_auc_score
                    fam = osr.familiarity(r["e"](qf), r["cents"])
                    fam_auc.append(float(roc_auc_score(~np.isin(ql, unseen), fam)))
            for v, lst in per_seed.items():
                mixed.setdefault(v, []).append(np.mean(lst, 0))
            for v, lst in per_seed_r.items():
                restricted.setdefault(v, []).append(np.mean(lst, 0))
            mixed.setdefault("frac_alpha_hi", []).append(np.mean([a == chosen[name]["alpha_hi"] for a in alphas], 0))
        frozen_mixed = mean_ap(osr.cos(qf, gf), ql, gl)
        # pooled per query: unseen -> its unseen fold; seen -> mean over its 2 seen folds
        unseen_fold = np.zeros(nq, int)
        for k, unseen in enumerate(groups):
            unseen_fold[np.isin(ql, unseen)] = k
        pooled = {"unseen": {}, "seen": {}}
        for v, folds_ap in mixed.items():
            arr = np.stack(folds_ap)  # (3, 150)
            pooled["unseen"][v] = arr[unseen_fold, np.arange(nq)]
            mask = np.ones_like(arr, bool)
            mask[unseen_fold, np.arange(nq)] = False
            pooled["seen"][v] = (arr * mask).sum(0) / mask.sum(0)
        pooled["unseen"]["V0_frozen"] = pooled["seen"]["V0_frozen"] = frozen_mixed
        restricted_pooled = {}
        for v, folds_ap in restricted.items():
            arr = np.full(nq, np.nan)
            for k, unseen in enumerate(groups):
                arr[np.isin(ql, unseen)] = folds_ap[k]
            restricted_pooled[v] = arr
        st = Stats(ql)
        out = {"chosen": chosen[name], "alpha_star_protocolD": fstar[name], "alpha_mixed_val": alpha_mixed[name],
               "mixed_gallery": {}, "restricted_unseen": {}}
        for sub in ("unseen", "seen"):
            P = pooled[sub]
            out["mixed_gallery"][sub] = {v: {"mAP": float(P[v].mean())} for v in P if v != "frac_alpha_hi"}
            out["mixed_gallery"][sub]["share_of_queries_with_alpha_hi"] = float(P["frac_alpha_hi"].mean())
            for v in ("V2_blend05", "V3_blendstar", "V3m_blend_mixed", "V6_adaptive"):
                out["mixed_gallery"][sub][v]["vs_V0_frozen"] = st.paired(P[v], P["V0_frozen"])
                out["mixed_gallery"][sub][v]["vs_V1_head"] = st.paired(P[v], P["V1_head"])
            out["mixed_gallery"][sub]["V1_head"]["vs_V0_frozen"] = st.paired(P["V1_head"], P["V0_frozen"])
        frozen_r = np.full(nq, np.nan)
        for k, unseen in enumerate(groups):
            qm, gm = np.isin(ql, unseen), np.isin(gl, unseen)
            frozen_r[qm] = mean_ap(osr.cos(qf[qm], gf[gm]), ql[qm], gl[gm])
        restricted_pooled["V0_frozen"] = frozen_r
        out["restricted_unseen"] = {v: {"mAP": float(a.mean())} for v, a in restricted_pooled.items()}
        out["restricted_unseen"]["V6_adaptive"]["vs_V0_frozen"] = st.paired(restricted_pooled["V6_adaptive"], frozen_r)
        out["restricted_unseen"]["V6_adaptive"]["vs_V1_head"] = st.paired(restricted_pooled["V6_adaptive"], restricted_pooled["V1_head"])
        if name == HEADS[0]:
            out["familiarity_auroc_seen_vs_unseen_pilot_queries"] = {"mean": float(np.mean(fam_auc)), "per_fold_seed": fam_auc}
        (args.out / f"summary_{tag}.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"\n{name}  (V6: {chosen[name]['alpha_hi']}/{chosen[name]['alpha_lo']} at p{chosen[name]['pct']})")
        for sub in ("seen", "unseen"):
            m = out["mixed_gallery"][sub]
            print(f"  mixed gallery, {sub:>6} queries: " + " | ".join(
                f"{v} {100 * m[v]['mAP']:.2f}" for v in ("V0_frozen", "V1_head", "V2_blend05", "V3_blendstar", "V3m_blend_mixed", "V6_adaptive"))
                + f" | alpha_hi share {100 * m['share_of_queries_with_alpha_hi']:.0f}%")
        print("  restricted (protocol D) unseen: " + " | ".join(f"{v} {100 * e['mAP']:.2f}" for v, e in out["restricted_unseen"].items()))
        for sub in ("seen", "unseen"):
            t = out["mixed_gallery"][sub]["V6_adaptive"]
            print(f"  V6 {sub}: vs frozen {t['vs_V0_frozen']['delta_pp']:+.2f} [{t['vs_V0_frozen']['ci95_pp'][0]:.2f}, {t['vs_V0_frozen']['ci95_pp'][1]:.2f}]"
                  f", vs head {t['vs_V1_head']['delta_pp']:+.2f} [{t['vs_V1_head']['ci95_pp'][0]:.2f}, {t['vs_V1_head']['ci95_pp'][1]:.2f}]")
    print(f"\nfamiliarity AUROC (seen vs unseen pilot queries, SupCon): {np.mean(fam_auc):.3f}")


if __name__ == "__main__":
    main()

"""k-reciprocal re-ranking on top of the blends (protocol D folds) and at gallery scale (COCO distractors).
HAR development data only (pilot split, reserved validation); the official sets and BU101 / Stanford-40 are not read.

Re-ranking is a sparse k-reciprocal re-ranking (Zhong et al. 2017) that only needs each image's top neighbours, so it
runs on a 51,140-image pool. It works on any score of the form <q_i, g_j> / self_i: cosine for frozen features and
heads, the alpha blend (one concatenated vector), and V6, whose query side carries a per-image alpha. Its settings
(k1, k2, lambda) are chosen once on the reserved validation images (leave-one-out, frozen DINOv2) and then fixed.

Part 1 (protocol D): fold heads (SupCon-256, seeds 0-2) trained on 10 activities. Methods: frozen, head (V1),
         blend alpha* = 0.2 (V3), adaptive blend (V6), each with and without re-ranking. Evaluated on the restricted
         unseen / seen subsets (pooled over folds) and on the mixed gallery (all 990 images).
Part 2 (scale): the 15-class SupCon-256 heads (seeds 0-2), pilot queries vs. pilot gallery + 0 / 10k / 50k COCO
         no-person distractors. Methods: frozen, head, V3, V6, each with and without re-ranking; plus cost.

Usage
  python rerank_blends.py features_w1.npz folds_results C:/data/coco_distractors/features_coco50k.npz rerank_results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import open_set as osr
from folds import fold_groups
from run_heads import SEEDS, Stats, l2n, load

V6 = {"alpha_hi": 0.8, "alpha_lo": 0.4, "pct": 0.1}
ALPHA_STAR = 0.2


# ============================================================================ representations
class Rep:
    """Pool representation: score(i, j) = <Q[i], G[j]> / selfn[i] (cosine-like, self = 1)."""

    def __init__(self, Q, G, selfn=None):
        self.Q, self.G = np.ascontiguousarray(Q, np.float32), np.ascontiguousarray(G, np.float32)
        self.selfn = np.ones(len(Q), np.float32) if selfn is None else selfn.astype(np.float32)

    def take(self, idx):
        return Rep(self.Q[idx], self.G[idx], self.selfn[idx])

    def scores(self, qi, gi):
        return (self.Q[qi] @ self.G[gi].T) / self.selfn[qi, None]


def rep_cos(x):
    x = l2n(x)
    return Rep(x, x)


def rep_blend(h, f, alpha, s_h, s_f):
    return rep_cos(osr.blend(h, f, alpha, s_h, s_f))


def rep_v6(h, f, alpha, s_h, s_f):
    h, f = l2n(h), l2n(f)
    a = alpha[:, None]
    Q = np.concatenate([a * h / s_h, (1 - a) * f / s_f], 1)
    G = np.concatenate([h, f], 1)
    return Rep(Q, G, alpha / s_h + (1 - alpha) / s_f)


# ============================================================================ sparse k-reciprocal re-ranking
def knn(rep, K, device):
    """Top-K neighbours (self included) of every pool item, by chunked GPU matmul."""
    import torch
    G = torch.as_tensor(rep.G, device=device)
    out_i, out_s = [], []
    for a in range(0, len(rep.Q), 2048):
        q = torch.as_tensor(rep.Q[a:a + 2048], device=device)
        s = (q @ G.T) / torch.as_tensor(rep.selfn[a:a + 2048, None], device=device)
        v, i = torch.topk(s, K, dim=1)
        out_i.append(i.cpu().numpy())
        out_s.append(v.cpu().numpy())
    return np.concatenate(out_i), np.concatenate(out_s)


def reciprocal_sets(nbr, k):
    n = len(nbr)
    rows = np.repeat(np.arange(n, dtype=np.int64), k + 1)
    cols = nbr[:, :k + 1].astype(np.int64).ravel()
    keys = rows * n + cols
    ok = np.isin(cols * n + rows, keys)
    out = [[] for _ in range(n)]
    for r, c in zip(rows[ok], cols[ok]):
        out[r].append(c)
    return [np.array(o, dtype=np.int64) for o in out]


def rerank(rep, qi, gi, k1, k2, lam, device):
    """Final scores (higher = closer) for pool queries qi against pool gallery gi; self excluded by the caller."""
    n = len(rep.Q)
    nbr, _ = knn(rep, k1 + 1, device)
    R = reciprocal_sets(nbr, k1)
    Rh = reciprocal_sets(nbr, int(round(k1 / 2)))
    Rh_sets = [set(r.tolist()) for r in Rh]
    rows, cols, vals = [], [], []
    for i in range(n):
        Ri = R[i]
        Ri_set = set(Ri.tolist())
        exp = set(Ri_set)
        for c in Ri:
            hc = Rh_sets[c]
            if len(hc & Ri_set) > 2 / 3 * len(hc):
                exp |= hc
        e = np.fromiter(exp, dtype=np.int64)
        s = (rep.Q[i] @ rep.G[e].T) / rep.selfn[i]
        w = np.exp(-np.clip(2 - 2 * s, 0, None))
        rows.append(np.full(len(e), i))
        cols.append(e)
        vals.append(w / w.sum())
    V = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    if k2 > 1:
        A = sp.csr_matrix((np.full(n * k2, 1.0 / k2), (np.repeat(np.arange(n), k2), nbr[:, :k2].ravel())), shape=(n, n))
        V = (A @ V).tocsr()
    VT = V.T.tocsr()
    gpos = -np.ones(n, dtype=np.int64)
    gpos[gi] = np.arange(len(gi))
    inter = np.zeros((len(qi), len(gi)), dtype=np.float32)
    for a, q in enumerate(qi):
        row = V.getrow(q)
        for col, vq in zip(row.indices, row.data):
            rr = VT.indptr[col], VT.indptr[col + 1]
            r_idx, r_val = VT.indices[rr[0]:rr[1]], VT.data[rr[0]:rr[1]]
            m = gpos[r_idx] >= 0
            np.add.at(inter[a], gpos[r_idx[m]], np.minimum(r_val[m], vq))
    jac = 1 - inter / (2 - inter)
    dist = np.clip(2 - 2 * rep.scores(qi, gi), 0, None)
    return -((1 - lam) * jac + lam * dist)


def ap(scores, ql, gl, exclude_self=False):
    return osr.ap_from_scores(scores, ql, gl, exclude_self=exclude_self)[0]


# ============================================================================ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("folds_dir", type=Path)
    p.add_argument("distractors", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--skip", nargs="*", default=[])
    args = p.parse_args()
    import torch
    from adaptive_dev import load_head
    from heads_store import get_head
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    logf = (args.out / "log.txt").open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    d = load(args.features)
    ql, gl, vl = d["q_labels"], d["gal_labels"], d["val_labels"]
    nq, ng = len(ql), len(gl)
    f_fit = d["fit_views"][:, 0]
    st = Stats(ql)
    summary = {}

    # ---------------------------------------------------------------- tune k1, k2, lambda on validation (frozen)
    vrep = rep_cos(d["val_x"])
    allv = np.arange(len(vl))
    grid = [(k1, k2, lam) for k1 in (20, 30, 50, 80) for k2 in (3, 6, 10) for lam in (0.1, 0.3)]
    tune = {}
    for k1, k2, lam in grid:
        tune[(k1, k2, lam)] = float(ap(rerank(vrep, allv, allv, k1, k2, lam, device), vl, vl, True).mean())
    k1, k2, lam = max(tune, key=tune.get)
    base_val = float(ap(vrep.scores(allv, allv), vl, vl, True).mean())
    log(f"validation (frozen, LOO): no re-ranking {100 * base_val:.2f}; best k-reciprocal k1={k1} k2={k2} "
        f"lambda={lam}: {100 * tune[(k1, k2, lam)]:.2f}")
    summary["setting"] = {"k1": k1, "k2": k2, "lambda": lam, "val_frozen": base_val, "val_reranked": tune[(k1, k2, lam)],
                          "grid": {f"{a}/{b}/{c}": v for (a, b, c), v in tune.items()}}

    def evaluate(rep_fn, qmask, gmask, rr):
        """rep_fn(x) -> Rep for features x; pool = queries[qmask] + gallery[gmask]."""
        x = np.concatenate([d["q_clean"][qmask], d["gal_x"][gmask]])
        rep = rep_fn(x)
        nqq = int(qmask.sum())
        qi, gi = np.arange(nqq), np.arange(nqq, len(x))
        s = rerank(rep, qi, gi, k1, k2, lam, device) if rr else rep.scores(qi, gi)
        return ap(s, ql[qmask], gl[gmask])

    # ---------------------------------------------------------------- part 1: protocol D folds
    if "folds" not in args.skip:
        groups = fold_groups(d["classes"])
        methods = ("frozen", "V1 head", "V3 blend (alpha=0.2)", "V6 adaptive blend")
        res = {}
        allq = np.ones(nq, bool)
        allg = np.ones(ng, bool)
        for k, unseen in enumerate(groups):
            seen = [c for c in range(15) if c not in unseen]
            fm = np.isin(d["fit_labels"], seen)
            fk, yk = f_fit[fm], d["fit_labels"][fm]
            s_f = osr.sigma(fk)
            runs = []
            for s in SEEDS:
                e = load_head(args.folds_dir / "heads" / f"fold{k}_supcon_256_seed{s}.pt", device)
                h_fit = e(fk)
                cents = osr.centroids(h_fit, yk)
                runs.append((e, osr.sigma(h_fit), cents, float(np.percentile(osr.familiarity(h_fit, cents), V6["pct"]))))

            def rep_fns(m):
                if m == "frozen":
                    return [rep_cos]
                out = []
                for e, s_h, cents, thr in runs:
                    if m == "V1 head":
                        out.append(lambda x, e=e: rep_cos(e(x)))
                    elif m.startswith("V3"):
                        out.append(lambda x, e=e, s_h=s_h: rep_blend(e(x), x, ALPHA_STAR, s_h, s_f))
                    else:
                        def fn(x, e=e, s_h=s_h, cents=cents, thr=thr):
                            h = e(x)
                            a = osr.adaptive_alpha(osr.familiarity(h, cents), thr, V6["alpha_hi"], V6["alpha_lo"])
                            return rep_v6(h, x, a.astype(np.float64), s_h, s_f)
                        out.append(fn)
                return out

            for m in methods:
                for rr in (False, True):
                    tag = m + (" + re-ranking" if rr else "")
                    r = res.setdefault(tag, {"unseen_restricted": np.full(nq, np.nan), "seen_restricted": np.zeros(nq),
                                             "mixed_unseen": np.full(nq, np.nan), "mixed_seen": np.zeros(nq),
                                             "cnt": np.zeros(nq)})
                    um, sm = np.isin(ql, unseen), np.isin(ql, seen)
                    fns = rep_fns(m)
                    r["unseen_restricted"][um] = np.mean([evaluate(f, um, np.isin(gl, unseen), rr) for f in fns], 0)
                    r["seen_restricted"][sm] += np.mean([evaluate(f, sm, np.isin(gl, seen), rr) for f in fns], 0)
                    mixed = np.mean([evaluate(f, allq, allg, rr) for f in fns], 0)
                    r["mixed_unseen"][um] = mixed[um]
                    r["mixed_seen"][sm] += mixed[sm]
                    r["cnt"][sm] += 1
            log(f"fold {k} done ({time.time() - t_start:.0f}s)")
        part1 = {}
        for tag, r in res.items():
            for e in ("seen_restricted", "mixed_seen"):
                r[e] = r[e] / r["cnt"]
            part1[tag] = {e: float(r[e].mean()) for e in ("unseen_restricted", "seen_restricted", "mixed_unseen", "mixed_seen")}
        for tag, r in res.items():
            if not tag.endswith("re-ranking"):
                rr = res[tag + " + re-ranking"]
                part1[tag + " + re-ranking"]["gain_from_reranking"] = {
                    e: st.paired(rr[e], r[e]) for e in ("unseen_restricted", "seen_restricted", "mixed_unseen", "mixed_seen")}
            part1[tag]["vs_frozen"] = {e: st.paired(r[e], res["frozen"][e]) for e in ("unseen_restricted", "mixed_unseen")}
            log(f"[protocol D] {tag:<42} unseen-restr {100 * part1[tag]['unseen_restricted']:.2f} | seen-restr "
                f"{100 * part1[tag]['seen_restricted']:.2f} | mixed unseen {100 * part1[tag]['mixed_unseen']:.2f} | "
                f"mixed seen {100 * part1[tag]['mixed_seen']:.2f}")
        summary["protocol_D"] = part1

    # ---------------------------------------------------------------- part 2: scale with distractors
    if "scale" not in args.skip:
        dist_x = np.load(args.distractors)["x"].astype(np.float32)
        y_fit = d["fit_labels"]
        s_f = osr.sigma(f_fit)
        heads = []
        for s in SEEDS:
            e = get_head(d, "supcon_256", s, device)
            h_fit = e(f_fit)
            cents = osr.centroids(h_fit, y_fit)
            heads.append((e, osr.sigma(h_fit), cents, float(np.percentile(osr.familiarity(h_fit, cents), V6["pct"]))))
        part2 = {}
        for nd in (0, 10000, 50000):
            x = np.concatenate([d["q_clean"], d["gal_x"], dist_x[:nd]])
            g_lab = np.concatenate([gl, -np.ones(nd, dtype=gl.dtype)])
            qi, gi = np.arange(nq), np.arange(nq, len(x))
            for m in ("frozen", "V1 head", "V3 blend (alpha=0.2)", "V6 adaptive blend"):
                fns = [None] if m == "frozen" else heads
                for rr in (False, True):
                    aps, secs = [], []
                    for hd in fns:
                        if m == "frozen":
                            rep = rep_cos(x)
                        else:
                            e, s_h, cents, thr = hd
                            h = e(x)
                            if m == "V1 head":
                                rep = rep_cos(h)
                            elif m.startswith("V3"):
                                rep = rep_blend(h, x, ALPHA_STAR, s_h, s_f)
                            else:
                                a = osr.adaptive_alpha(osr.familiarity(h, cents), thr, V6["alpha_hi"], V6["alpha_lo"])
                                rep = rep_v6(h, x, a.astype(np.float64), s_h, s_f)
                        t0 = time.time()
                        s = rerank(rep, qi, gi, k1, k2, lam, device) if rr else rep.scores(qi, gi)
                        secs.append(time.time() - t0)
                        aps.append(ap(s, ql, g_lab))
                    tag = f"+{nd // 1000}k | {m}" + (" + re-ranking" if rr else "")
                    a = np.mean(aps, 0)
                    part2[tag] = {"mAP": float(a.mean()), "seconds_per_run": float(np.mean(secs)), "_ap": a}
                    log(f"[scale] {tag:<52} mAP {100 * a.mean():.2f} ({np.mean(secs):.1f}s per run)")
        for tag, r in part2.items():
            if tag.endswith("re-ranking"):
                r["gain_from_reranking"] = st.paired(r["_ap"], part2[tag.replace(" + re-ranking", "")]["_ap"])
        for r in part2.values():
            r.pop("_ap")
        summary["scale"] = part2

    summary["seconds"] = round(time.time() - t_start)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(f"done in {time.time() - t_start:.0f}s; wrote {args.out}")


if __name__ == "__main__":
    main()

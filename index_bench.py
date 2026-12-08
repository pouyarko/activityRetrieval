"""W10 scaling and W11 dynamic insertion with FAISS (protocol E; development run on the pilot split).

Gallery = the 990 pilot gallery images + the first 0 / 10,000 / 50,000 COCO distractors (never relevant);
queries = the 150 pilot queries. Methods: frozen DINOv2, the SupCon-256 head (seed 0) and, as an extra row,
the V6 adaptive blend (query-side weights, gallery [h ; f], so it is a single inner-product index).

Indexes: Flat IP (exact), IVF-Flat (nlist = round(4 sqrt N), nprobe 1/4/16/64), HNSW (M = 32, efSearch 16/64/256).
Measured: mAP over the full ranking (exact only), AP over the top K = 1000 (all indexes, normalized by the number
of relevant gallery images, so it is comparable across indexes), P@10, Recall@10 against exact search, build
time, index memory (serialized bytes) and median single-query latency (150 queries x 5 repeats, one thread,
after a warm-up).

Insertion (W11): an IVF index is trained on a random half of the 50,990-image pool; the rest is added in 5
equal steps. After each step: Recall@10 vs exact, AP@1000 and insertion time per image, next to an IVF index
rebuilt from scratch (nlist = round(4 sqrt N)) on the same images. nprobe = 16 for both.

Usage
  python index_bench.py features_w1.npz C:/data/coco_distractors/features_coco50k.npz index_results
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

import open_set as osr
from run_heads import load

K = 1000
SIZES = (0, 10_000, 50_000)
NPROBES = (1, 4, 16, 64)
EF_SEARCH = (16, 64, 256)
HNSW_M = 32
INSERT_STEPS = 5
INSERT_NPROBE = 16
SEED = 20261124


def ap_at_k(ids, q_labels, g_labels):
    """AP over the returned list (ids, -1 = empty), normalized by all relevant gallery images; and P@10."""
    lab = np.where(ids >= 0, g_labels[np.clip(ids, 0, None)], -2)
    hits = lab == q_labels[:, None]
    n_rel = np.array([(g_labels == c).sum() for c in q_labels])
    ap = (hits * (hits.cumsum(1) / np.arange(1, hits.shape[1] + 1))).sum(1) / n_rel
    return ap, hits[:, :10].mean(1)


def recall10(ids, exact_ids):
    return float(np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(ids, exact_ids)]))


def latency(index, q, repeats=5):
    index.search(q[:5], 10)  # warm-up
    t = []
    for _ in range(repeats):
        for i in range(len(q)):
            s = time.perf_counter()
            index.search(q[i:i + 1], 10)
            t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e3)


def nbytes(index):
    import faiss
    return int(faiss.serialize_index(index).size)


def build(kind, x, nlist=None):
    import faiss
    dim = x.shape[1]
    t = time.perf_counter()
    if kind == "flat":
        index = faiss.IndexFlatIP(dim)
    elif kind == "ivf":
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(x)
    else:
        index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.add(x)
    return index, time.perf_counter() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("distractors", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--adaptive", type=Path, default=Path("adaptive_results/summary_supcon.json"))
    args = p.parse_args()
    import faiss
    import torch
    from heads_store import get_head
    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load(args.features)
    dist = np.load(args.distractors)["x"]
    head = get_head(d, "supcon_256", 0, device)
    q, ql, g, gl = d["q_clean"], d["q_labels"], d["gal_x"], d["gal_labels"]
    pool = np.concatenate([g, dist]).astype(np.float32)
    pool_labels = np.concatenate([gl, -np.ones(len(dist), int)])

    # V6 calibration on the 15-class head (sigma, centroids and threshold from HAR fit images only)
    f_fit = d["fit_views"][:, d["fit_view_names"].index("clean")]
    h_fit = head(f_fit)
    s_h, s_f = osr.sigma(h_fit), osr.sigma(f_fit)
    cents = osr.centroids(h_fit, d["fit_labels"])
    v6 = json.loads(args.adaptive.read_text())["chosen"]
    thr = float(np.percentile(osr.familiarity(h_fit, cents), v6["pct"]))
    hq = head(q)
    aq = osr.adaptive_alpha(osr.familiarity(hq, cents), thr, v6["alpha_hi"], v6["alpha_lo"])
    h_pool = head(pool)
    emb = {
        "frozen": (osr.l2n(q), osr.l2n(pool)),
        "supcon_256": (osr.l2n(hq), osr.l2n(h_pool)),
        "v6_adaptive": (np.concatenate([aq[:, None] * osr.l2n(hq) / s_h, (1 - aq[:, None]) * osr.l2n(q) / s_f], 1),
                        np.concatenate([osr.l2n(h_pool), osr.l2n(pool)], 1)),
    }
    emb = {k: (a.astype(np.float32), b.astype(np.float32)) for k, (a, b) in emb.items()}
    meta = {"cpu": platform.processor(), "machine": platform.machine(), "faiss": faiss.__version__, "threads": 1,
            "K": K, "v6": {**v6, "threshold": thr, "sigma_h": s_h, "sigma_f": s_f,
                           "share_alpha_hi_pilot_queries": float((aq == v6["alpha_hi"]).mean())}}

    rows = []
    for name, (qe, ge_all) in emb.items():
        for n_d in SIZES:
            ge, glab = ge_all[:len(g) + n_d], pool_labels[:len(g) + n_d]
            N = len(ge)
            k = min(K, N)
            full_ap = osr.ap_from_scores(qe @ ge.T, ql, glab)[0]  # exact, full ranking
            flat, bt = build("flat", ge)
            _, exact_ids = flat.search(qe, k)
            ap, p10 = ap_at_k(exact_ids, ql, glab)
            base = {"method": name, "distractors": n_d, "N": N, "dim": ge.shape[1]}
            rows.append({**base, "index": "flat", "param": "", "mAP_full": float(full_ap.mean()), "mAP_at_1000": float(ap.mean()),
                         "P@10": float(p10.mean()), "recall10_vs_exact": 1.0, "build_s": bt, "memory_MB": nbytes(flat) / 1e6,
                         "latency_ms": latency(flat, qe)})
            nlist = int(round(4 * np.sqrt(N)))
            ivf, bt = build("ivf", ge, nlist)
            for npb in NPROBES:
                ivf.nprobe = npb
                _, ids = ivf.search(qe, k)
                ap, p10 = ap_at_k(ids, ql, glab)
                rows.append({**base, "index": "ivf", "param": f"nlist={nlist},nprobe={npb}", "mAP_full": None,
                             "mAP_at_1000": float(ap.mean()), "P@10": float(p10.mean()),
                             "recall10_vs_exact": recall10(ids, exact_ids), "build_s": bt,
                             "memory_MB": nbytes(ivf) / 1e6, "latency_ms": latency(ivf, qe)})
            hnsw, bt = build("hnsw", ge)
            for ef in EF_SEARCH:
                hnsw.hnsw.efSearch = max(ef, 10)
                _, ids = hnsw.search(qe, k)
                ap, p10 = ap_at_k(ids, ql, glab)
                rows.append({**base, "index": "hnsw", "param": f"M={HNSW_M},efSearch={ef}", "mAP_full": None,
                             "mAP_at_1000": float(ap.mean()), "P@10": float(p10.mean()),
                             "recall10_vs_exact": recall10(ids, exact_ids), "build_s": bt,
                             "memory_MB": nbytes(hnsw) / 1e6, "latency_ms": latency(hnsw, qe)})
            for r in rows[-8:]:
                print(f"{r['method']:>12} N={r['N']:>6} {r['index']:>5} {r['param']:<22} AP@1000 {100 * r['mAP_at_1000']:6.2f} "
                      f"R@10 {r['recall10_vs_exact']:.3f} lat {r['latency_ms']:7.3f} ms mem {r['memory_MB']:7.1f} MB build {r['build_s']:6.2f} s",
                      flush=True)

    # ---- W11 dynamic insertion (frozen and SupCon head)
    ins = []
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pool))
    half = len(pool) // 2
    steps = np.array_split(order[half:], INSERT_STEPS)
    for name in ("frozen", "supcon_256"):
        qe, ge_all = emb[name]
        cur = list(order[:half])
        nlist0 = int(round(4 * np.sqrt(half)))
        inc, _ = build("ivf", ge_all[cur], nlist0)
        inc.nprobe = INSERT_NPROBE
        ids_map = np.array(cur)
        for step, chunk in enumerate([np.array([], int)] + steps):
            if len(chunk):
                t = time.perf_counter()
                inc.add(ge_all[chunk])
                ins_time = (time.perf_counter() - t) / len(chunk)
                cur += list(chunk)
                ids_map = np.array(cur)
            else:
                ins_time = None
            glab = pool_labels[ids_map]
            flat, _ = build("flat", ge_all[ids_map])
            _, exact_ids = flat.search(qe, K)
            _, ids_inc = inc.search(qe, K)
            reb, bt = build("ivf", ge_all[ids_map], int(round(4 * np.sqrt(len(ids_map)))))
            reb.nprobe = INSERT_NPROBE
            _, ids_reb = reb.search(qe, K)
            ap_e = ap_at_k(exact_ids, ql, glab)[0].mean()
            row = {"method": name, "step": step, "N": len(ids_map), "nlist_incremental": nlist0,
                   "nlist_rebuilt": int(round(4 * np.sqrt(len(ids_map)))), "insert_ms_per_image": None if ins_time is None else ins_time * 1e3,
                   "rebuild_s": bt, "recall10_incremental": recall10(ids_inc, exact_ids), "recall10_rebuilt": recall10(ids_reb, exact_ids),
                   "AP1000_exact": float(ap_e), "AP1000_incremental": float(ap_at_k(ids_inc, ql, glab)[0].mean()),
                   "AP1000_rebuilt": float(ap_at_k(ids_reb, ql, glab)[0].mean())}
            ins.append(row)
            print(f"insert {name:>10} step {step} N={row['N']:>6}: R@10 inc {row['recall10_incremental']:.3f} "
                  f"rebuilt {row['recall10_rebuilt']:.3f} | AP@1000 exact {100 * ap_e:.2f} inc {100 * row['AP1000_incremental']:.2f} "
                  f"rebuilt {100 * row['AP1000_rebuilt']:.2f}", flush=True)

    import csv
    for fname, data in (("scale.csv", rows), ("insertion.csv", ins)):
        with (args.out / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

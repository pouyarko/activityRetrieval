"""W19 (library): open-set retrieval by blending a trained head with frozen DINOv2 (PRD v2.1).

Blended score  s_a(q, x) = a * h(q).h(x) / sigma_h + (1 - a) * f(q).f(x) / sigma_f
with h, f L2-normalized, sigma = std of cosine similarity over 100,000 random pairs of HAR fit images.
Equivalent to the inner product of e(x) = [sqrt(a / sigma_h) h(x) ; sqrt((1 - a) / sigma_f) f(x)], so one
flat index holds it. (Every e(x) has the same norm, so L2-normalizing e does not change any ranking.)

Variants: V0 frozen (a = 0), V1 head (a = 1), V2 a = 0.5, V3 a = a* (from protocol D folds),
V4 reciprocal rank fusion of V0 and V1 (k = 60), V5 the head's 512-d hidden layer, V6 novelty-adaptive a.
"""
import numpy as np

ALPHA_FIXED = 0.5
ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))
RRF_K = 60
SIGMA_PAIRS = 100_000
SIGMA_SEED = 20261208


def l2n(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def sigma(emb, n_pairs=SIGMA_PAIRS, seed=SIGMA_SEED):
    """Std of cosine similarity over random distinct pairs of rows (HAR fit images, clean view)."""
    rng = np.random.default_rng(seed)
    e = l2n(emb)
    i = rng.integers(0, len(e), n_pairs)
    j = rng.integers(0, len(e) - 1, n_pairs)
    j = j + (j >= i)  # distinct
    return float(np.std(np.einsum("nd,nd->n", e[i], e[j])))


def blend(h, f, alpha, sigma_h, sigma_f):
    """Concatenated embedding whose inner product is the calibrated blended score."""
    return np.concatenate([np.sqrt(alpha / sigma_h) * l2n(h), np.sqrt((1 - alpha) / sigma_f) * l2n(f)], axis=1)


def hidden(embed_fn, x):
    """V5: output of the head's first layer + GELU (512-d), for a run_heads embed function."""
    import torch
    head = embed_fn.head
    head.eval()
    with torch.no_grad():
        z = head[:2](torch.as_tensor((x - embed_fn.mu) / embed_fn.sd, dtype=torch.float32,
                                     device=next(head.parameters()).device))
    return z.cpu().numpy()


def ap_from_scores(scores, q_labels, g_labels, exclude_self=False):
    """Per-query AP (and P@5, P@10) of a query x gallery score matrix."""
    s = scores.astype(np.float64).copy()
    if exclude_self:
        np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    if exclude_self:
        order = order[:, :-1]
    hits = g_labels[order] == q_labels[:, None]
    ap = (hits * (hits.cumsum(1) / np.arange(1, hits.shape[1] + 1))).sum(1) / hits.sum(1)
    return ap, hits[:, :5].mean(1), hits[:, :10].mean(1)


def ranks(scores, exclude_self=False):
    s = scores.astype(np.float64).copy()
    if exclude_self:
        np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, s.shape[1] + 1)[None, :].repeat(len(s), 0), axis=1)
    return r


def rrf_scores(scores_a, scores_b, exclude_self=False, k=RRF_K):
    """V4: reciprocal rank fusion of two score matrices."""
    return 1.0 / (k + ranks(scores_a, exclude_self)) + 1.0 / (k + ranks(scores_b, exclude_self))


def cos(q, g):
    return l2n(q) @ l2n(g).T


# ---- V6: novelty-adaptive blend
def centroids(h_fit, labels):
    """L2-normalized class centroids of L2-normalized head embeddings of the head's training images."""
    h = l2n(h_fit)
    return l2n(np.stack([h[labels == c].mean(0) for c in np.unique(labels)]))


def familiarity(h, cents):
    """Cosine similarity to the nearest training-class centroid (high = looks like a known activity)."""
    return (l2n(h) @ cents.T).max(1)


def adaptive_alpha(fam, threshold, alpha_hi, alpha_lo):
    return np.where(fam >= threshold, alpha_hi, alpha_lo)


def adaptive_scores(hq, fq, hg, fg, alpha_q, sigma_h, sigma_f):
    """Per-query blended scores; equals <[a h(q)/s_h ; (1-a) f(q)/s_f], [h(x) ; f(x)]>, so one index suffices."""
    a = np.asarray(alpha_q, dtype=np.float64)[:, None]
    return a * cos(hq, hg) / sigma_h + (1 - a) * cos(fq, fg) / sigma_f


# ---- k-reciprocal re-ranking (Zhong et al., CVPR 2017), sparse, on any pool representation (Dec 9 additions)
# Settings chosen once on HAR reserved validation (leave-one-out, frozen DINOv2) by rerank_blends.py, then fixed.
RR_K1, RR_K2, RR_LAMBDA = 50, 10, 0.1


class Rep:
    """Pool representation: score(i, j) = <Q[i], G[j]> / selfn[i] (cosine-like, score(i, i) = 1)."""

    def __init__(self, Q, G, selfn=None):
        self.Q, self.G = np.ascontiguousarray(Q, np.float32), np.ascontiguousarray(G, np.float32)
        self.selfn = np.ones(len(Q), np.float32) if selfn is None else np.asarray(selfn, np.float32)

    def scores(self, qi, gi):
        return (self.Q[qi] @ self.G[gi].T) / self.selfn[qi, None]


def rep_cos(x):
    x = l2n(x)
    return Rep(x, x)


def rep_blend(h, f, alpha, sigma_h, sigma_f):
    return rep_cos(blend(h, f, alpha, sigma_h, sigma_f))


def rep_adaptive(h, f, alpha, sigma_h, sigma_f):
    """V6 with a per-item alpha on the query side (the pool's own items act as queries for its neighbour graph)."""
    h, f = l2n(h), l2n(f)
    a = np.asarray(alpha, np.float64)[:, None]
    Q = np.concatenate([a * h / sigma_h, (1 - a) * f / sigma_f], 1)
    return Rep(Q, np.concatenate([h, f], 1), a[:, 0] / sigma_h + (1 - a[:, 0]) / sigma_f)


def _knn(rep, K, device=None):
    import torch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = torch.as_tensor(rep.G, device=device)
    out = []
    for a in range(0, len(rep.Q), 2048):
        s = (torch.as_tensor(rep.Q[a:a + 2048], device=device) @ G.T) / torch.as_tensor(rep.selfn[a:a + 2048, None], device=device)
        out.append(torch.topk(s, K, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def _reciprocal(nbr, k):
    n = len(nbr)
    rows = np.repeat(np.arange(n, dtype=np.int64), k + 1)
    cols = nbr[:, :k + 1].astype(np.int64).ravel()
    ok = np.isin(cols * n + rows, rows * n + cols)
    out = [[] for _ in range(n)]
    for r, c in zip(rows[ok], cols[ok]):
        out[r].append(c)
    return [np.array(o, dtype=np.int64) for o in out]


def rerank_state(rep, k1=RR_K1, k2=RR_K2, device=None):
    """Sparse k-reciprocal encodings V (after local query expansion over k2 neighbours) for every pool item."""
    import scipy.sparse as sp
    n = len(rep.Q)
    nbr = _knn(rep, k1 + 1, device)
    R = _reciprocal(nbr, k1)
    Rh = [set(r.tolist()) for r in _reciprocal(nbr, int(round(k1 / 2)))]
    rows, cols, vals = [], [], []
    for i in range(n):
        Ri = set(R[i].tolist())
        exp = set(Ri)
        for c in R[i]:
            if len(Rh[c] & Ri) > 2 / 3 * len(Rh[c]):
                exp |= Rh[c]
        e = np.fromiter(exp, dtype=np.int64)
        w = np.exp(-np.clip(2 - 2 * (rep.Q[i] @ rep.G[e].T) / rep.selfn[i], 0, None))
        rows.append(np.full(len(e), i))
        cols.append(e)
        vals.append(w / w.sum())
    V = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    if k2 > 1:
        A = sp.csr_matrix((np.full(n * k2, 1.0 / k2), (np.repeat(np.arange(n), k2), nbr[:, :k2].ravel())), shape=(n, n))
        V = (A @ V).tocsr()
    return V, V.T.tocsr()


def rerank_scores(state, rep, qi, gi, lam=RR_LAMBDA):
    """Re-ranked scores (higher = closer) of pool items qi against pool items gi."""
    V, VT = state
    gpos = -np.ones(V.shape[0], dtype=np.int64)
    gpos[gi] = np.arange(len(gi))
    inter = np.zeros((len(qi), len(gi)), dtype=np.float32)
    for a, q in enumerate(qi):
        lo, hi = V.indptr[q], V.indptr[q + 1]
        for col, vq in zip(V.indices[lo:hi], V.data[lo:hi]):
            r_idx, r_val = VT.indices[VT.indptr[col]:VT.indptr[col + 1]], VT.data[VT.indptr[col]:VT.indptr[col + 1]]
            m = gpos[r_idx] >= 0
            np.add.at(inter[a], gpos[r_idx[m]], np.minimum(r_val[m], vq))
    jac = 1 - inter / (2 - inter)
    dist = np.clip(2 - 2 * rep.scores(qi, gi), 0, None)
    return -((1 - lam) * jac + lam * dist)

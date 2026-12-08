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

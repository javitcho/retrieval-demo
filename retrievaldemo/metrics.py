"""Retrieval metrics: full-catalogue recall@K, coverage, popularity slices, sampled vs full."""

import numpy as np

from .data import ML

KS = (10, 20, 50, 100, 200, 500, 1000)
BUCKETS = ("head", "torso", "tail")


def eval_set(ds: ML):
    """Warm test users (any train history) and their held-out positives."""
    tp = ds.test_pos()
    tp = tp[tp.user_id.isin(set(ds.train.user_id.unique()))]
    users = np.array(sorted(tp.user_id.unique()))
    held = tp.groupby("user_id").item_id.apply(lambda s: np.array(sorted(set(s)))).to_dict()
    return users, held


def popularity_buckets(ds: ML, head: float = 0.05, torso: float = 0.20):
    """Items by train positive count: head = top 5%, torso = next 20%, tail = the rest."""
    counts = np.bincount(ds.train_pos().item_id, minlength=ds.n_items)
    order = np.argsort(-counts, kind="stable")
    b = np.empty(ds.n_items, dtype=object)
    n_head, n_torso = int(head * ds.n_items), int(torso * ds.n_items)
    b[order[:n_head]] = "head"
    b[order[n_head:n_head + n_torso]] = "torso"
    b[order[n_head + n_torso:]] = "tail"
    return b, counts


def topk(ds: ML, scores_fn, users: np.ndarray, K: int, chunk: int = 512,
         seen: np.ndarray | None = None) -> np.ndarray:
    """Top-K unseen items per user. scores_fn(user_ids) -> (len, n_items); -inf = not retrievable.
    Slots with no reachable item are -1 (they count as misses)."""
    seen = ds.seen_matrix() if seen is None else seen
    out = np.empty((len(users), K), dtype=np.int64)
    for s in range(0, len(users), chunk):
        uu = users[s:s + chunk]
        sc = scores_fn(uu).astype(np.float32)
        sc[seen[uu]] = -np.inf
        part = np.argpartition(-sc, K, axis=1)[:, :K]
        ps = np.take_along_axis(sc, part, 1)
        order = np.argsort(-ps, axis=1)
        top = np.take_along_axis(part, order, 1)
        top[np.take_along_axis(ps, order, 1) == -np.inf] = -1   # fewer than K reachable items
        out[s:s + chunk] = top
    return out


def recall_report(ds: ML, top: np.ndarray, users: np.ndarray, held: dict, Ks=KS) -> dict:
    buckets, counts = popularity_buckets(ds)
    Ks = [K for K in Ks if K <= top.shape[1]]
    rec = {K: [] for K in Ks}
    hits, tot = {b: 0 for b in BUCKETS}, {b: 0 for b in BUCKETS}
    for row, u in zip(top, users):
        h = held[u]
        for K in Ks:
            rec[K].append(np.isin(h, row[:K]).mean())
        in100 = np.isin(h, row[:100])
        for i, hit in zip(h, in100):
            if buckets[i] in tot:
                tot[buckets[i]] += 1
                hits[buckets[i]] += int(hit)
    retrieved = top[:, :100].ravel()
    retrieved = retrieved[retrieved >= 0]
    heldout = np.concatenate([held[u] for u in users])
    bins = np.arange(0, np.log10(counts.max() + 1) + 0.25, 0.25)
    return {
        "recall": {K: float(np.mean(v)) for K, v in rec.items()},
        "coverage": {K: float(len(np.setdiff1d(np.unique(top[:, :K]), [-1])) / ds.n_items)
                     for K in Ks},
        "recall100_by_bucket": {b: hits[b] / max(tot[b], 1) for b in BUCKETS},
        "heldout_share_by_bucket": {b: tot[b] / sum(tot.values()) for b in BUCKETS},
        "retrieved_share_by_bucket": {b: float((buckets[retrieved] == b).mean()) for b in BUCKETS},
        "pop_bins": bins.tolist(),
        "pop_hist_retrieved": np.histogram(np.log10(counts[retrieved] + 1), bins)[0].tolist(),
        "pop_hist_heldout": np.histogram(np.log10(counts[heldout] + 1), bins)[0].tolist(),
    }


def subset_recall(top: np.ndarray, users: np.ndarray, held: dict, items: np.ndarray,
                  K: int = 100) -> tuple[float, int]:
    """Micro recall@K over held-out positives that fall in `items`, and how many there are."""
    items = set(np.asarray(items).tolist())
    hits = n = 0
    for row, u in zip(top, users):
        hs = [i for i in held[u] if i in items]
        if hs:
            r = set(row[:K].tolist())
            n += len(hs)
            hits += sum(i in r for i in hs)
    return hits / max(n, 1), n


def sampled_vs_full(ds: ML, scores_fn, users: np.ndarray, held: dict, n_sampled: int = 100,
                    seed: int = 0) -> dict:
    """Hit rate@10 per held-out positive: ranked against every unseen item, or against
    n_sampled random unseen items (the sampled protocol Krichene and Rendle criticise)."""
    rng = np.random.default_rng(seed)
    seen = ds.seen_matrix()
    full_hit, samp_hit = [], []
    for s in range(0, len(users), 512):
        uu = users[s:s + 512]
        sc = scores_fn(uu).astype(np.float32)
        for row_sc, u in zip(sc, uu):
            excl = seen[u].copy()
            excl[held[u]] = True
            cand = np.flatnonzero(~excl)
            valid = np.where(seen[u], -np.inf, row_sc)
            for i in held[u]:
                full_hit.append((valid > row_sc[i]).sum() < 10)
                neg = rng.choice(cand, n_sampled, replace=False)
                samp_hit.append((row_sc[neg] > row_sc[i]).sum() < 10)
    return {"hr10_full": float(np.mean(full_hit)), "hr10_sampled": float(np.mean(samp_hit))}

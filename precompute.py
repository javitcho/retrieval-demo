"""Precompute everything the app shows, so nothing depends on live training on stage.

    python precompute.py models   # train the four two-tower variants + metrics   (~10 min CPU)
    python precompute.py tsne     # embedding-map animation frames                (~10 min)
    python precompute.py ann      # ANN benchmarks on a synthetic 1M catalogue    (~15 min)
    python precompute.py fresh    # Act 4: stale index vs fresh side index        (~3 min)
    python precompute.py users    # users with a clear taste for the opening      (~1 min)
    python precompute.py negatives # Act 2: hard negatives with few in-batch negatives (~5 min)
    python precompute.py all

Outputs go to artifacts/. Needs data/ml-1m.zip.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from retrievaldemo import data, metrics, model

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"
ZIP = ROOT / "data" / "ml-1m.zip"

# The models the talk compares. Same seed, so all three are identical until they diverge.
VARIANTS = {
    "logq_off": dict(logq=False),
    "logq_on": dict(logq=True),
    "hard_neg": dict(logq=True, hard_neg=8, hard_band=(100, 500)),
}
TRAIN = dict(epochs=10, temperature=0.05, k=32, seed=0, n_snaps=30)
N_FEW = 16               # Act 2: in-batch negatives per user when mimicking a huge catalogue
NEW_YEAR = 2000          # Act 4: movies released this year are "new" (not in the stale index)


def save_json(name, obj):
    (ART / name).write_text(json.dumps(obj, indent=1, default=float))


def stage_models(ds):
    users, held = metrics.eval_set(ds)
    _, counts = metrics.popularity_buckets(ds)
    out = {"split": "per-user, last 20% of each user's ratings by time",
           "n_eval_users": len(users), "n_heldout": int(sum(len(h) for h in held.values())),
           "train": TRAIN, "models": {}}
    pop = counts.astype(np.float32)
    pop_fn = lambda uu: np.tile(pop, (len(uu), 1))  # noqa: E731
    top = metrics.topk(ds, pop_fn, users, 1000)
    out["models"]["popularity"] = metrics.recall_report(ds, top, users, held) | \
        metrics.sampled_vs_full(ds, pop_fn, users, held)
    for name, kw in VARIANTS.items():
        print(f"[models] training {name}", flush=True)
        t = model.train_two_tower(ds, **TRAIN, **kw, verbose=False)
        fn = lambda uu: t.U[uu] @ t.V.T  # noqa: E731
        top = metrics.topk(ds, fn, users, 1000)
        rep = metrics.recall_report(ds, top, users, held) | metrics.sampled_vs_full(ds, fn, users, held)
        rep |= {"loss": t.loss, "seconds": t.seconds, "config": t.config}
        out["models"][name] = rep
        np.savez_compressed(ART / f"model_{name}.npz", U=t.U, V=t.V,
                            snaps=np.stack(t.item_snaps).astype(np.float16),
                            snap_steps=np.array(t.snap_steps))
        print(f"[models] {name}: R@100 {rep['recall'][100]:.3f}  ({t.seconds:.0f}s)", flush=True)
    save_json("metrics.json", out)


def stage_tsne(ds):
    """One t-SNE per frame, each warm-started from the previous frame, so points move smoothly.
    Frames are aligned to the final frame of the logQ-on model with a Procrustes rotation."""
    from sklearn.manifold import TSNE
    frames = {}
    for name in ["logq_on", "hard_neg"]:
        snaps = np.load(ART / f"model_{name}.npz")["snaps"].astype(np.float32)
        prev, out = "pca", []
        for f, X in enumerate(snaps):
            ts = TSNE(2, perplexity=30, metric="cosine", init=prev, random_state=0,
                      max_iter=1000 if f == 0 else 350, n_jobs=2)
            Y = ts.fit_transform(X)
            out.append(Y)
            prev = Y
            print(f"[tsne] {name} frame {f + 1}/{len(snaps)}", flush=True)
        frames[name] = np.stack(out)
    # align the hard-negative run to the logQ-on run's last frame (rotation/reflection + scale)
    ref = frames["logq_on"][-1]

    def align(A, B):
        A0, B0 = A - A.mean(0), B - B.mean(0)
        U, S, Vt = np.linalg.svd(B0.T @ A0)
        R = U @ Vt
        return (B0 @ R) * (np.linalg.norm(A0) / np.linalg.norm(B0)) + A.mean(0)

    for name in frames:
        frames[name] = np.stack([align(ref, Y) for Y in frames[name]]) if name != "logq_on" \
            else frames[name]
    np.savez_compressed(ART / "tsne.npz", **{k: v.astype(np.float32) for k, v in frames.items()})


def stage_ann(ds):
    import faiss
    import hnswlib
    faiss.omp_set_num_threads(2)
    rng = np.random.default_rng(0)
    m = np.load(ART / "model_hard_neg.npz")
    V, U = m["V"].astype(np.float32), m["U"].astype(np.float32)
    d = V.shape[1]
    queries = U[rng.choice(len(U), 200, replace=False)]

    def synthetic(n):
        """Realistic-looking catalogue: real movie vectors plus noise, re-normalised."""
        base = V[rng.integers(0, len(V), n)]
        X = base + rng.normal(0, 0.5, base.shape).astype(np.float32) / np.sqrt(d)
        return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)

    def per_query_ms(search, q=queries):
        search(q[:5])
        t0 = time.perf_counter()
        for x in q:
            search(x[None, :])
        return (time.perf_counter() - t0) / len(q) * 1000

    def exact_top(X, q, k=100):
        sc = q @ X.T
        part = np.argpartition(-sc, k, axis=1)[:, :k]
        return part

    out = {"machine": "2 CPU threads", "dim": d, "scaling": [], "dial": {}}
    sizes = [10_000, 30_000, 100_000, 300_000, 1_000_000]
    for n in sizes:
        X = synthetic(n)
        row = {"n": n, "exact_ms": per_query_ms(lambda q: exact_top(X, q))}
        h = hnswlib.Index(space="ip", dim=d)
        t0 = time.perf_counter()
        h.init_index(max_elements=n, ef_construction=60, M=8)
        h.set_num_threads(2)
        h.add_items(X)
        row["hnsw_build_s"] = time.perf_counter() - t0
        h.set_ef(100)
        h.set_num_threads(1)
        row["hnsw_ms"] = per_query_ms(lambda q: h.knn_query(q, k=100))
        nlist = int(4 * np.sqrt(n))
        q_ = faiss.IndexFlatIP(d)
        ivf = faiss.IndexIVFFlat(q_, d, nlist, faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        ivf.train(X[rng.choice(n, min(n, 50 * nlist), replace=False)])
        ivf.add(X)
        row["ivf_build_s"] = time.perf_counter() - t0
        ivf.nprobe = 8
        row["ivf_ms"] = per_query_ms(lambda q: ivf.search(q, 100))
        out["scaling"].append(row)
        print(f"[ann] scaling {row}", flush=True)
        if n == sizes[-1]:
            truth = exact_top(X, queries)
            truth = [set(r) for r in truth]

            def ann_recall(ids):
                return float(np.mean([len(truth[j] & set(ids[j])) / 100 for j in range(len(ids))]))

            dial = {"hnsw": [], "ivf": []}
            for ef in [100, 120, 160, 240, 400, 800]:
                h.set_ef(ef)
                ids, _ = h.knn_query(queries, k=100)
                ms = per_query_ms(lambda q: h.knn_query(q, k=100))
                dial["hnsw"].append({"param": ef, "recall": ann_recall(ids), "ms": ms})
            for npb in [1, 2, 4, 8, 16, 32, 64]:
                ivf.nprobe = npb
                _, ids = ivf.search(queries, 100)
                ms = per_query_ms(lambda q: ivf.search(q, 100))
                dial["ivf"].append({"param": npb, "recall": ann_recall(ids), "ms": ms})
            out["dial"] = {"n": n, **dial}
            print(f"[ann] dial {dial}", flush=True)

    # The approximation, seen through Act 1's metric: IVF over the real MovieLens vectors.
    users, held = metrics.eval_set(ds)
    buckets, _ = metrics.popularity_buckets(ds)
    seen = ds.seen_matrix()
    nlist = 64
    km = faiss.Kmeans(d, nlist, niter=25, seed=0, spherical=True)
    km.train(V)
    assign = km.index.search(V, 1)[1].ravel()
    exact = metrics.topk(ds, lambda uu: U[uu] @ V.T, users, 100)
    real = []
    for npb in [1, 2, 4, 8, 16, 32, 64]:
        cs = U[users] @ km.centroids.T
        probe = np.argsort(-cs, axis=1)[:, :npb]

        def fn(uu, probe=probe):
            idx = np.searchsorted(users, uu)
            allowed = (assign[None, :] == probe[idx][:, :, None]).any(1)
            return np.where(allowed, U[uu] @ V.T, -np.inf)

        top = metrics.topk(ds, fn, users, 100)
        # how many users can reach fewer than 100 unseen movies through the probed clusters
        reach = np.array([len(np.flatnonzero((assign[None, :] == probe[j][:, None]).any(0)
                                             & ~seen[u])) for j, u in enumerate(users)])
        ann_rec = np.mean([len(set(a) & set(b)) / 100 for a, b in zip(top, exact)])
        rep = metrics.recall_report(ds, top, users, held, Ks=(100,))
        real.append({"nprobe": npb, "ann_recall": float(ann_rec),
                     "retrieval_recall100": rep["recall"][100],
                     "recall100_by_bucket": rep["recall100_by_bucket"],
                     "users_short_of_100": float((reach < 100).mean())})
        print(f"[ann] real nprobe={npb} {real[-1]}", flush=True)
    out["real"] = {"nlist": nlist, "rows": real}
    save_json("ann.json", out)


def stage_fresh(ds):
    """Act 4. Movies released in NEW_YEAR do not exist at training time. Compare:
    stale index (only old movies), fresh side index (new movies embedded from features by the
    item tower, merged at query time), and a full retrain (the main hard_neg model)."""
    import torch
    new = ds.movies.item_id[ds.movies.year == NEW_YEAR].to_numpy()
    users, held = metrics.eval_set(ds)
    t = model.train_two_tower(ds, **(TRAIN | {"n_snaps": 1}), **VARIANTS["hard_neg"],
                              exclude_items=new, verbose=False)
    cold = torch.zeros(ds.n_items, dtype=torch.bool)
    cold[torch.as_tensor(new)] = True
    with torch.no_grad():
        V_feat = torch.nn.functional.normalize(
            t.item_tower(torch.arange(ds.n_items), cold=cold), dim=1).numpy()
    U = t.U
    is_new = np.zeros(ds.n_items, bool)
    is_new[new] = True
    full = np.load(ART / "model_hard_neg.npz")
    rows = {}
    for name, fn in {
        "stale": lambda uu: np.where(is_new[None, :], -np.inf, U[uu] @ V_feat.T),
        "side_index": lambda uu: U[uu] @ V_feat.T,
        "retrained": lambda uu: full["U"][uu] @ full["V"].T,
    }.items():
        top = metrics.topk(ds, fn, users, 100)
        r_new, n_new = metrics.subset_recall(top, users, held, new)
        r_old, n_old = metrics.subset_recall(top, users, held, np.flatnonzero(~is_new))
        rep = metrics.recall_report(ds, top, users, held, Ks=(100,))
        rows[name] = {"recall100_new": r_new, "recall100_old": r_old, "n_new": n_new,
                      "n_old": n_old, "recall100": rep["recall"][100],
                      "share_new_in_top100": float(is_new[top].mean())}
        print(f"[fresh] {name} {rows[name]}", flush=True)
    np.savez_compressed(ART / "fresh.npz", V_feat=V_feat, U=U, new=new)
    save_json("fresh.json", {"new_year": NEW_YEAR, "n_new_movies": len(new), "rows": rows})
    stage_fresh_quota(ds)


def stage_fresh_quota(ds):
    """Naive merging lets feature-only vectors crowd out existing movies. Reserve q of the 100
    slots for the fresh index instead, and see what each quota costs and buys."""
    F = np.load(ART / "fresh.npz")
    U, V, new = F["U"], F["V_feat"], F["new"]
    users, held = metrics.eval_set(ds)
    is_new = np.zeros(ds.n_items, bool)
    is_new[new] = True
    old_ids = np.flatnonzero(~is_new)
    rows = []
    for q in [0, 1, 2, 3, 5, 10, 15, 20]:
        top_old = metrics.topk(ds, lambda uu: np.where(is_new[None], -np.inf, U[uu] @ V.T),
                               users, 100 - q)
        parts = [top_old]
        if q:
            parts.append(metrics.topk(ds, lambda uu: np.where(is_new[None], U[uu] @ V.T, -np.inf),
                                      users, q))
        top = np.concatenate(parts, 1)
        rn, _ = metrics.subset_recall(top, users, held, new)
        ro, _ = metrics.subset_recall(top, users, held, old_ids)
        rep = metrics.recall_report(ds, top, users, held, Ks=(100,))
        rows.append({"quota": q, "recall100_new": rn, "recall100_old": ro,
                     "recall100": rep["recall"][100]})
        print(f"[fresh] quota {q}: {rows[-1]}", flush=True)
    fr = json.loads((ART / "fresh.json").read_text())
    fr["quota"] = rows
    save_json("fresh.json", fr)


def stage_negatives(ds):
    """Act 2. Does mining hard negatives help? With 3,706 movies and batches of 1,024, every
    batch already holds about a quarter of the catalogue, so in-batch negatives are hard enough.
    Mimic a production-size catalogue by letting each user see only N_FEW in-batch negatives."""
    users, held = metrics.eval_set(ds)
    full = json.loads((ART / "metrics.json").read_text())["models"]
    out = {"n_few": N_FEW, "batch": TRAIN.get("batch_size", 1024), "rows": {}}
    for key in ["logq_on", "hard_neg"]:
        out["rows"][f"all_{key}"] = {k: full[key][k] for k in ["recall", "recall100_by_bucket"]}
    for key in ["logq_on", "hard_neg"]:
        print(f"[negatives] training {key} with {N_FEW} in-batch negatives", flush=True)
        t = model.train_two_tower(ds, **(TRAIN | {"n_snaps": 1}), **VARIANTS[key], n_neg=N_FEW,
                                  verbose=False)
        top = metrics.topk(ds, lambda uu: t.U[uu] @ t.V.T, users, 100)
        rep = metrics.recall_report(ds, top, users, held, Ks=(10, 50, 100))
        out["rows"][f"few_{key}"] = {k: rep[k] for k in ["recall", "recall100_by_bucket"]}
        print(f"[negatives] {key}: R@100 {rep['recall'][100]:.3f}", flush=True)
    save_json("negatives.json", out)


def stage_users(ds):
    """Users for the opening: a clear taste, a modest history, and some held-out likes in the
    logQ-on model's top 10 (so the opening looks as good as the model can look)."""
    users, held = metrics.eval_set(ds)
    m = np.load(ART / "model_logq_on.npz")
    U, V = m["U"], m["V"]
    seen = ds.seen_matrix()
    tp = ds.train_pos()
    n_pos = tp.groupby("user_id").size()
    G = ds.item_genres
    picks, used = [], set()
    for label, cols in [("Family and animation", ["Children's", "Animation"]),
                        ("Horror", ["Horror"]), ("Sci-fi", ["Sci-Fi"]), ("Romance", ["Romance"]),
                        ("Westerns", ["Western"]), ("Crime and film noir", ["Crime", "Film-Noir"]),
                        ("War films", ["War"])]:
        gi = [data.GENRES.index(c) for c in cols]
        best = None
        for u in users:
            if not 30 <= n_pos.get(u, 0) <= 150 or u in used:
                continue
            items = tp.item_id[tp.user_id == u].to_numpy()
            share = G[items][:, gi].max(1).mean()
            if share < 0.35:
                continue
            s = np.where(seen[u], -np.inf, U[u] @ V.T)
            hits = len(set(np.argsort(-s)[:10]) & set(held[u]))
            score = (hits, share)
            if best is None or score > best[0]:
                best = (score, u)
        if best:
            used.add(best[1])
            picks.append({"label": label, "user": int(best[1]), "hits_top10": best[0][0],
                          "genre_share": float(best[0][1])})
            print(f"[users] {label}: user {best[1] + 1} {best[0]}", flush=True)
    save_json("curated_users.json", picks)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    stages = sys.argv[1:] or ["all"]
    if "all" in stages:
        stages = ["models", "users", "negatives", "tsne", "ann", "fresh"]
    ds = data.load(ZIP)
    for s in stages:
        t0 = time.time()
        {"models": stage_models, "tsne": stage_tsne, "ann": stage_ann, "fresh": stage_fresh,
         "users": stage_users, "negatives": stage_negatives,
         "fresh_quota": stage_fresh_quota}[s](ds)
        print(f"[{s}] done in {time.time() - t0:.0f}s", flush=True)

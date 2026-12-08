"""The Session 2 two-tower (mfdemo/models.py), scaled to MovieLens.

Same design: user tower = [features, id, bag of history] -> MLP; item tower = [genres, decade, id]
-> MLP; L2-normalised outputs; in-batch softmax with temperature, logQ, and masking of
duplicate items in a batch. Changes for scale: batch 1024 (not 4), k = 32, wider MLPs,
item-embedding snapshots recorded for the embedding viz.
"""

from dataclasses import dataclass, field
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ML


class UserTower(nn.Module):
    def __init__(self, ds: ML, k: int, d: int = 16, hidden: int = 128):
        super().__init__()
        self.feats = {n: torch.as_tensor(v) for n, v in ds.user_feats.items()}
        self.feat_embs = nn.ModuleDict({n: nn.Embedding(c, d) for n, c in ds.user_vocab.items()})
        self.id_emb = nn.Embedding(ds.n_users, d)
        self.hist_emb = nn.Linear(ds.n_items, d * 2, bias=False)
        n_in = d * (len(self.feat_embs) + 1) + d * 2
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, uids, history):
        parts = [self.feat_embs[n](self.feats[n][uids]) for n in self.feat_embs]
        parts.append(self.id_emb(uids))
        parts.append(self.hist_emb(history / history.sum(1, keepdim=True).clamp(min=1)))
        return self.mlp(torch.cat(parts, 1))


class ItemTower(nn.Module):
    def __init__(self, ds: ML, k: int, d: int = 16, hidden: int = 128):
        super().__init__()
        g = torch.as_tensor(ds.item_genres)
        self.genres = g / g.sum(1, keepdim=True).clamp(min=1)
        self.decade = torch.as_tensor(ds.item_decade)
        self.genre_emb = nn.Linear(g.shape[1], d, bias=False)
        self.decade_emb = nn.Embedding(ds.n_decades, d)
        self.id_emb = nn.Embedding(ds.n_items, d)
        self.mlp = nn.Sequential(nn.Linear(d * 3, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, iids, cold: torch.Tensor | None = None):
        ide = self.id_emb(iids)
        if cold is not None:                      # features only: drop the untrained id vector
            ide = ide * (~cold[iids]).float()[:, None]
        parts = [self.genre_emb(self.genres[iids]), self.decade_emb(self.decade[iids]), ide]
        return self.mlp(torch.cat(parts, 1))


@dataclass
class Trained:
    U: np.ndarray                      # (n_users, k) unit vectors, serving history = all train pos
    V: np.ndarray                      # (n_items, k) unit vectors
    loss: list = field(default_factory=list)
    item_snaps: list = field(default_factory=list)
    snap_steps: list = field(default_factory=list)
    seconds: float = 0.0
    config: dict = field(default_factory=dict)
    user_tower: object = None
    item_tower: object = None


def train_two_tower(ds: ML, k: int = 32, epochs: int = 8, lr: float = 2e-3,
                    temperature: float = 0.05, batch_size: int = 1024, logq: bool = True,
                    l2: float = 0.0, n_snaps: int = 30, seed: int = 0, threads: int = 2,
                    hard_neg: int = 0, hard_band: tuple = (100, 500), hard_warmup: int = 2,
                    exclude_items: np.ndarray | None = None, progress=None,
                    n_neg: int | None = None,
                    verbose: bool = True) -> Trained:
    """hard_neg > 0 adds that many mined negatives per row (Act 2). After hard_warmup epochs of
    plain in-batch training, each epoch re-mines, per user, the items the current model ranks at
    positions hard_band[0]..hard_band[1] (train-seen items excluded) and samples from them.
    n_neg: keep about this many random in-batch negatives per row, to mimic a batch that is a
    tiny slice of a huge catalogue (Act 2). None = all 1,023.
    exclude_items: items that do not exist yet (Act 4); their interactions are dropped from
    training and history. progress(fraction, message) is called once per epoch if given."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    gen = torch.Generator().manual_seed(seed)
    pos = ds.train_pos()
    Pn = ds.pos_matrix()
    if exclude_items is not None:
        pos = pos[~pos.item_id.isin(exclude_items)]
        Pn[:, exclude_items] = 0
    P = torch.as_tensor(Pn)
    pu = torch.as_tensor(pos.user_id.to_numpy())
    pi = torch.as_tensor(pos.item_id.to_numpy())
    counts = torch.bincount(pi, minlength=ds.n_items).float()
    log_q = torch.log(counts.clamp(min=1) / counts.sum())

    ut, it = UserTower(ds, k), ItemTower(ds, k)
    opt = torch.optim.Adam(list(ut.parameters()) + list(it.parameters()), lr=lr, weight_decay=l2)
    all_items = torch.arange(ds.n_items)
    seen = torch.as_tensor(ds.seen_matrix())
    if exclude_items is not None:
        seen[:, torch.as_tensor(exclude_items)] = True        # never mine items that don't exist
    band = None

    def mine():
        with torch.no_grad():
            Ua = F.normalize(ut(torch.arange(ds.n_users), P), dim=1)
            Va = F.normalize(it(all_items), dim=1)
            sc = (Ua @ Va.T).masked_fill(seen, -1e9)
            return torch.topk(sc, hard_band[1], dim=1).indices[:, hard_band[0]:]

    steps_per_epoch = len(pu) // batch_size
    total = steps_per_epoch * epochs
    snap_at = set(np.unique(np.linspace(0, total, n_snaps + 1).round().astype(int)).tolist())
    out = Trained(U=None, V=None, config=dict(k=k, epochs=epochs, lr=lr, temperature=temperature,
                                              batch_size=batch_size, logq=logq, seed=seed,
                                              hard_neg=hard_neg, hard_band=hard_band,
                                              n_neg=n_neg))

    def snap(step):
        with torch.no_grad():
            out.item_snaps.append(F.normalize(it(all_items), dim=1).numpy().copy())
            out.snap_steps.append(step)

    t0, step = time.time(), 0
    snap(0)
    for ep in range(epochs):
        if hard_neg and ep >= hard_warmup:
            band = mine()
        perm = torch.randperm(len(pu), generator=gen)
        ep_loss = []
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            bu, bi = pu[idx], pi[idx]
            hist = P[bu].clone()
            hist[torch.arange(len(bu)), bi] = 0           # never feed the target as history
            u = F.normalize(ut(bu, hist), dim=1)
            v = F.normalize(it(bi), dim=1)
            logits = u @ v.T / temperature
            if logq:
                logits = logits - log_q[bi][None, :]
            same = (bi[:, None] == bi[None, :]) & ~torch.eye(len(bi), dtype=torch.bool)
            logits = logits.masked_fill(same, -1e9)
            if n_neg is not None:
                # each other item in the batch is kept as a negative with prob n_neg / (B - 1)
                keep = torch.rand(logits.shape, generator=gen) < n_neg / (len(bi) - 1)
                keep |= torch.eye(len(bi), dtype=torch.bool)
                logits = logits.masked_fill(~keep, -1e9)
            if band is not None:
                pick = torch.randint(band.shape[1], (len(bu), hard_neg), generator=gen)
                hn = band[bu][torch.arange(len(bu))[:, None], pick]          # (B, hard_neg)
                vh = F.normalize(it(hn.reshape(-1)), dim=1).view(len(bu), hard_neg, -1)
                logits = torch.cat([logits, (u[:, None, :] * vh).sum(-1) / temperature], 1)
            loss = F.cross_entropy(logits, torch.arange(len(bi)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss.append(loss.item())
            step += 1
            if step in snap_at:
                snap(step)
        out.loss.append(float(np.mean(ep_loss)))
        if progress is not None:
            progress((ep + 1) / epochs, f"epoch {ep + 1}/{epochs}, loss {out.loss[-1]:.3f}")
        if verbose:
            print(f"  epoch {ep + 1}/{epochs} loss {out.loss[-1]:.3f} ({time.time() - t0:.0f}s)",
                  flush=True)

    with torch.no_grad():
        out.U = F.normalize(ut(torch.arange(ds.n_users), P), dim=1).numpy()
        out.V = F.normalize(it(all_items), dim=1).numpy()
    out.seconds = time.time() - t0
    out.user_tower, out.item_tower = ut.eval(), it.eval()
    return out

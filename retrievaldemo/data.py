"""MovieLens 1M with a global time split, in the shape the Session 2 towers expect.

Positives follow Session 2: rating > 3 (4 or 5 stars).
Split: one global timestamp cutoff. Train = interactions before it, test = after it.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
          "Thriller", "War", "Western"]


@dataclass
class ML:
    movies: pd.DataFrame        # item_id, movie_id, title, genres, year
    users: pd.DataFrame         # user_id, gender, age, occupation
    train: pd.DataFrame         # user_id, item_id, rating, ts (all ratings before cutoff)
    test: pd.DataFrame          # same, after cutoff
    cutoff: int
    n_users: int
    n_items: int
    user_feats: dict            # name -> (n_users,) int codes
    user_vocab: dict            # name -> n values
    item_genres: np.ndarray     # (n_items, 18) multi-hot
    item_decade: np.ndarray     # (n_items,) int codes
    n_decades: int

    def train_pos(self) -> pd.DataFrame:
        return self.train[self.train.rating > 3]

    def test_pos(self) -> pd.DataFrame:
        return self.test[self.test.rating > 3]

    def pos_matrix(self) -> np.ndarray:
        m = np.zeros((self.n_users, self.n_items), np.float32)
        p = self.train_pos()
        m[p.user_id.to_numpy(), p.item_id.to_numpy()] = 1.0
        return m

    def seen_matrix(self) -> np.ndarray:
        """Every train interaction (any rating): excluded from retrieval at test time."""
        m = np.zeros((self.n_users, self.n_items), bool)
        m[self.train.user_id.to_numpy(), self.train.item_id.to_numpy()] = True
        return m


def _read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    with z.open(f"ml-1m/{name}") as f:
        text = f.read().decode("latin-1")
    rows = [line.split("::") for line in text.splitlines() if line]
    return pd.DataFrame(rows, columns=cols)


def load(zip_path: str | Path, cutoff_quantile: float = 0.8, split: str = "user") -> ML:
    """split="global": one timestamp cutoff for everyone. split="user": each user's last 20% of
    ratings (by time) are test, so every user is evaluated on their own future."""
    with zipfile.ZipFile(zip_path) as z:
        r = _read(z, "ratings.dat", ["uid", "mid", "rating", "ts"]).astype(int)
        u = _read(z, "users.dat", ["uid", "gender", "age", "occupation", "zip"])
        m = _read(z, "movies.dat", ["mid", "title", "genres"])

    m["mid"] = m.mid.astype(int)
    m = m[m.mid.isin(r.mid)].reset_index(drop=True)      # movies with at least one rating
    m["item_id"] = np.arange(len(m))
    m["year"] = m.title.map(lambda t: int(re.search(r"\((\d{4})\)\s*$", t).group(1)))
    u["uid"] = u.uid.astype(int)
    u = u.sort_values("uid").reset_index(drop=True)
    u["user_id"] = np.arange(len(u))

    r = r.merge(m[["mid", "item_id"]], on="mid").merge(u[["uid", "user_id"]], on="uid")
    r = r[["user_id", "item_id", "rating", "ts"]].sort_values("ts").reset_index(drop=True)
    cutoff = int(np.quantile(r.ts, cutoff_quantile))
    if split == "global":
        is_test = r.ts >= cutoff
    else:
        rank = r.groupby("user_id").ts.rank(method="first", pct=True)
        is_test = rank > cutoff_quantile
    train, test = r[~is_test].reset_index(drop=True), r[is_test].reset_index(drop=True)

    user_feats, user_vocab = {}, {}
    for col in ["gender", "age", "occupation"]:
        vals = sorted(u[col].unique())
        user_feats[col] = u[col].map({v: i for i, v in enumerate(vals)}).to_numpy()
        user_vocab[col] = len(vals)

    genres = np.array([[g in s.split("|") for g in GENRES] for s in m.genres], np.float32)
    decade = (m.year // 10 * 10).to_numpy()
    dvals = sorted(set(decade))
    decade_codes = np.array([dvals.index(d) for d in decade])

    return ML(movies=m[["item_id", "mid", "title", "genres", "year"]], users=u, train=train,
              test=test, cutoff=cutoff, n_users=len(u), n_items=len(m), user_feats=user_feats,
              user_vocab=user_vocab, item_genres=genres, item_decade=decade_codes,
              n_decades=len(dvals))

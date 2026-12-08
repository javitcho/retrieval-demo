"""Candidate generation masterclass: one MovieLens two-tower, four questions.

    streamlit run app.py

Reads data/ml-1m.zip and the precomputed artifacts/ (see precompute.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from retrievaldemo import data, metrics, model, ui
from retrievaldemo.ui import BLUE, INK, INK2, MUTED, MODEL, GOOD, BAD
from retrievaldemo.diagrams import GOLD_DARK

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"

st.set_page_config(page_title="Candidate generation", layout="wide",
                   initial_sidebar_state="collapsed")
ui.setup()


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading MovieLens 1M")
def load_ds():
    return data.load(ROOT / "data" / "ml-1m.zip")


@st.cache_resource
def load_models():
    return {n: dict(np.load(ART / f"model_{n}.npz")) for n in ["logq_off", "logq_on", "hard_neg"]}


@st.cache_data
def load_json(name):
    return json.loads((ART / name).read_text())


@st.cache_resource
def derived():
    ds = load_ds()
    users, held = metrics.eval_set(ds)
    buckets, counts = metrics.popularity_buckets(ds)
    return dict(users=users, held=held, buckets=buckets, counts=counts, seen=ds.seen_matrix())


ds = load_ds()
M = load_models()
D = derived()
MET = load_json("metrics.json")
TITLES = ds.movies.title.to_numpy()
GENRES = ds.movies.genres.to_numpy()


def short(i, n=40):
    t = TITLES[i]
    return t if len(t) <= n else t[:n - 1] + "…"


def top_for_user(name, u, k=10):
    U, V = M[name]["U"], M[name]["V"]
    s = U[u] @ V.T
    s[D["seen"][u]] = -np.inf
    return np.argsort(-s)[:k]


def _clean(i, n=60):
    name, year = ui._clean_title(TITLES[i])
    t = f"{name} ({year})" if year else name
    return t if len(t) <= n else t[:n - 1] + "…"


def legend_name(key):
    return MODEL[key][0]


def color(key):
    return MODEL[key][1]


from retrievaldemo import diagrams as dg  # noqa: E402

tabs = st.tabs(["Intro", "Where we left off", "1 · Is it good?", "2 · What does it learn from?",
                "3 · Can we search it fast?", "4 · Does it know new movies?",
                "Case · Airbnb filters"])

# ============================================================================== COVER
with tabs[0]:
    st.markdown('<div class="cover"><h1>Embeddings and candidate generation</h1>'
                '<div class="tag">Retrieval as a first-class problem</div>'
                '<div class="meta">RecSys Study Group, session 4. One two-tower model on '
                f'MovieLens 1M: {ds.n_items:,} movies, {ds.n_users:,} users.</div></div>',
                unsafe_allow_html=True)
    ui.diagram(dg.system_scene(2))

# ============================================================================ OPENING
with tabs[1]:
    left, right = st.columns([1.2, 1.8], gap="large")
    with left:
        ui.act_header("Where we left off", "A two-tower model, trained like last time",
                      "Session 2: in-batch softmax, temperature, logQ correction")
        ui.diagram(dg.two_tower())
        st.markdown("#### What is at play in retrieval")
        ui.diagram(dg.ranker_budget())
    with right:
        st.markdown("## Pick a user")
        opts = load_json("curated_users.json")
        labels = [f"{o['label']}, user {o['user'] + 1}" for o in opts] + ["Any user…"]
        choice = st.selectbox("User", labels, label_visibility="collapsed")
        if choice == "Any user…":
            u = int(st.number_input("User ID (1 to 6040)", 1, ds.n_users, 4169)) - 1
        else:
            u = opts[labels.index(choice)]["user"]
        tp = ds.train_pos()
        hist = tp[tp.user_id == u].sort_values("ts", ascending=False)
        held_u = set(D["held"].get(u, []))
        recs = top_for_user("logq_on", u, 10)
        n_hit = sum(i in held_u for i in recs)
        c1, c2 = st.columns([4, 5], gap="large")
        with c1:
            st.markdown(f'<div class="plabel">Loved before <span>{len(hist)} movies rated '
                        f'4 or 5</span></div>', unsafe_allow_html=True)
            ui.posters(hist.item_id.head(8).tolist(), TITLES, GENRES, cols=4)
        with c2:
            st.markdown(f'<div class="plabel">Two-tower top 10 <span>{n_hit} loved later'
                        f'</span></div>', unsafe_allow_html=True)
            ui.posters(recs.tolist(), TITLES, GENRES, gold=held_u, cols=5)
        st.caption("Gold = rated 4 or 5 in this user's held-out last 20% of ratings. "
                   "Tiles are coloured by genre; MovieLens has no poster images.")
        st.markdown("#### Looks good. Is it?")
        st.markdown('<div class="expl" style="font-size:1rem"><ol>'
                    '<li><b>Is it good?</b> Retrieval metrics</li>'
                    '<li><b>What does it learn from?</b> In-batch and hard negatives</li>'
                    '<li><b>Can we search it fast?</b> Approximate nearest-neighbour search</li>'
                    '<li><b>Does it know new movies?</b> Freshness and the index</li></ol></div>',
                    unsafe_allow_html=True)

# ============================================================================ ACT 1
with tabs[2]:
    left, right = st.columns([1.2, 1.8], gap="large")
    with left:
        ui.act_header("Is it good?", "Retrieval metrics: recall@K, coverage, full vs sampled",
                      "Session 1 asked: evaluation metrics, biases")
        ui.diagram(dg.recall_hit_miss())
        st.latex(r"\text{Recall@}K(u)=\frac{|R_u\cap \text{top-}K(u)|}{|R_u|}")
        ui.symbols([("R<sub>u</sub>", "movies user u liked in the held-out period"),
                    ("top-K(u)", "the K movies retrieved for u"),
                    ("K", "the ranker's budget")])
        ui.diagram(dg.popularity_negatives())
        ui.flaw_fix("In-batch negatives follow popularity, so blockbusters get pushed down.",
                    "logQ correction: subtract each movie's log sampling probability.")
        st.latex(r"s^{c}(u,j)=s(u,j)-\log p_j")
        ui.symbols([("p<sub>j</sub>", "chance that movie j lands in a batch, ∝ its popularity")])
        st.markdown('<div class="cite">Yi et al. 2019 (logQ, streaming frequency estimates). '
                    'Krichene &amp; Rendle 2020 (sampled metrics; session 07). '
                    'Covington et al. 2016.</div>', unsafe_allow_html=True)
    with right:
        view = st.segmented_control("View", ["Recall@K", "Who it serves", "What gets retrieved",
                                             "Sampled vs full"], default="Recall@K",
                                    label_visibility="collapsed", key="a1view") or "Recall@K"
        keys = st.multiselect("Models", ["popularity", "logq_off", "logq_on", "hard_neg"],
                              default=["popularity", "logq_off", "logq_on"],
                              format_func=legend_name, label_visibility="collapsed")
        mm = MET["models"]
        R = lambda k, K=100: mm[k]["recall"][str(K)]  # noqa: E731
        if view == "Recall@K":
            K = st.select_slider("Ranker budget K", [10, 20, 50, 100, 200, 500, 1000], value=100)
            ui.read(f"At K = {K}, the two-tower (logQ on) finds {R('logq_on', K):.0%} of what users "
                    f"went on to like; popularity finds {R('popularity', K):.0%}. Without logQ the "
                    f"two-tower stays below popularity at every K.",
                    "Each line: recall@K averaged over 5,974 users, as the ranker's budget K grows. "
                    "Higher is better; every curve reaches 100% once K is the whole catalogue.")
            fig = go.Figure()
            for k in keys:
                r = mm[k]["recall"]
                xs = [int(x) for x in r]
                fig.add_scatter(x=xs, y=list(r.values()), name=legend_name(k), mode="lines+markers",
                                line=dict(color=color(k), width=2), marker=dict(size=8))
            fig.add_vline(x=K, line_color=MUTED, line_width=1)
            fig.update_layout(height=360, xaxis_type="log", yaxis_tickformat=".0%",
                              xaxis=dict(tickvals=[10, 20, 50, 100, 200, 500, 1000],
                                         ticktext=["10", "20", "50", "100", "200", "500",
                                                   "1,000"]),
                              xaxis_title="K, candidates handed to the ranker",
                              yaxis_title="Recall@K", yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")
            cols = st.columns(len(keys) or 1)
            for c, k in zip(cols, keys):
                with c:
                    ui.kpi(f"{R(k, K):.0%}", f"{legend_name(k)}: recall@{K}", color(k))
                    st.caption(f"coverage@{K}: {mm[k]['coverage'][str(K)]:.0%} of movies appear "
                               f"in at least one user's top {K}")
        elif view == "Who it serves":
            share = mm["popularity"]["heldout_share_by_bucket"]
            b_on, b_off, b_pop = (mm[k]["recall100_by_bucket"] for k in
                                  ["logq_on", "logq_off", "popularity"])
            ui.read(f"Popularity only serves the head ({b_pop['head']:.0%}) and never finds a tail "
                    f"movie. logQ off serves the tail best ({b_off['tail']:.0%}) but misses the head. "
                    f"logQ on wins overall by winning the head ({b_on['head']:.0%}), at "
                    f"{b_on['tail']:.0%} on the tail.",
                    "Movies are split by how often they were liked in training: head = top 5%, "
                    "torso = next 20%, tail = the other 75%. Bars: recall@100 inside each slice.")
            names = {"head": f"Head: top 5% of movies<br>({share['head']:.0%} of held-out likes)",
                     "torso": f"Torso: next 20%<br>({share['torso']:.0%})",
                     "tail": f"Tail: other 75%<br>({share['tail']:.0%})"}
            fig = go.Figure()
            for k in keys:
                b = mm[k]["recall100_by_bucket"]
                fig.add_bar(x=[names[x] for x in metrics.BUCKETS], y=[b[x] for x in metrics.BUCKETS],
                            name=legend_name(k), marker_color=color(k),
                            text=[f"{b[x]:.0%}" for x in metrics.BUCKETS], textposition="outside")
            fig.update_layout(height=400, barmode="group", yaxis_tickformat=".0%",
                              yaxis_title="Recall@100 within slice", yaxis_range=[0, 1],
                              bargap=0.25, bargroupgap=0.05)
            st.plotly_chart(fig, width="stretch")
        elif view == "What gets retrieved":
            ui.read("The black area is what users actually liked next. Popularity spends all 100 "
                    "slots on blockbusters, logQ off on obscure movies; logQ on is the closest "
                    "match to the black area.",
                    "x: how often a movie was liked in training (log scale). y: share of the "
                    "100 retrieved slots that go to movies of that popularity.")
            bins = np.array(mm["popularity"]["pop_bins"])
            mid = 10 ** ((bins[:-1] + bins[1:]) / 2) - 1
            fig = go.Figure()
            h = np.array(mm["popularity"]["pop_hist_heldout"], float)
            fig.add_scatter(x=mid, y=h / h.sum(), name="What users actually liked next",
                            mode="lines", line=dict(color=INK, width=3), fill="tozeroy",
                            fillcolor="rgba(15,23,42,0.06)")
            for k in keys:
                r = np.array(mm[k]["pop_hist_retrieved"], float)
                fig.add_scatter(x=mid, y=r / r.sum(), name=legend_name(k), mode="lines",
                                line=dict(color=color(k), width=2))
            fig.update_layout(height=400, xaxis_type="log", yaxis_tickformat=".0%",
                              xaxis=dict(tickvals=[1, 10, 100, 1000],
                                         ticktext=["1", "10", "100", "1,000"]),
                              xaxis_title="Movie popularity (times liked in training, log scale)",
                              yaxis_title="Share of the 100 retrieved slots")
            st.plotly_chart(fig, width="stretch")
        else:
            f_on, s_on = mm["logq_on"]["hr10_full"], mm["logq_on"]["hr10_sampled"]
            f_off, s_off = mm["logq_off"]["hr10_full"], mm["logq_off"]["hr10_sampled"]
            ui.read(f"Same model, same users, two protocols: the two-tower scores {f_on:.1%} "
                    f"against the full catalogue and {s_on:.0%} against 100 sampled movies, "
                    f"{s_on / f_on:.0f}× higher. Comparisons distort too: logQ on beats logQ off "
                    f"{f_on / f_off:.1f}× on the full protocol but only {s_on / s_off:.1f}× sampled.",
                    "For every held-out like we rank the liked movie against other candidates and "
                    "count a hit if it lands in the top 10. <b>Full</b>: against every movie the "
                    "user has not seen (about 3,600). <b>Sampled</b>: against 100 random unseen "
                    "movies only.")
            fig = go.Figure()
            proto = ["Full: vs all ~3,600 unseen movies", "Sampled: vs 100 random movies"]
            for k in keys:
                f, smp = mm[k]["hr10_full"], mm[k]["hr10_sampled"]
                fig.add_bar(x=proto, y=[f, smp], name=legend_name(k), marker_color=color(k),
                            text=[f"{f:.1%}", f"{smp:.0%}"], textposition="outside")
            fig.update_layout(height=400, barmode="group", yaxis_tickformat=".0%",
                              yaxis_title="Hit rate@10: share of held-out likes in the top 10",
                              yaxis_range=[0, 0.85])
            st.plotly_chart(fig, width="stretch")

        with st.expander("Train live (optional)"):
            c1, c2, c3 = st.columns([1, 1, 1])
            ep = c1.slider("Epochs", 1, 10, 3)
            use_logq = c2.toggle("logQ correction", True)
            if c3.button("Train", type="primary"):
                bar = st.progress(0.0, "starting")
                t = model.train_two_tower(ds, epochs=ep, temperature=0.05, logq=use_logq,
                                          n_snaps=1, verbose=False,
                                          progress=lambda f, m: bar.progress(f, m))
                top = metrics.topk(ds, lambda uu: t.U[uu] @ t.V.T, D["users"], 100)
                rep = metrics.recall_report(ds, top, D["users"], D["held"], Ks=(100,))
                b = rep["recall100_by_bucket"]
                st.success(f"Recall@100 {rep['recall'][100]:.1%} · head {b['head']:.0%} · "
                           f"torso {b['torso']:.0%} · tail {b['tail']:.0%} · coverage "
                           f"{rep['coverage'][100]:.0%} · {t.seconds:.0f}s")

# ============================================================================ ACT 2
with tabs[3]:
    left, right = st.columns([1.2, 1.8], gap="large")
    with left:
        ui.act_header("What does it learn from?", "Negatives: in-batch and hard",
                      "Session 1 asked: what should the loss reward? Users and items in one space")
        ui.diagram(dg.batch_matrix())
        st.latex(r"\mathcal{L}=-\log\frac{e^{s(u,i^+)}}{e^{s(u,i^+)}+\sum_{j\in\text{batch}}"
                 r"e^{s(u,j)}+\sum_{h\in\text{hard}}e^{s(u,h)}}")
        ui.symbols([("i<sup>+</sup>", "the movie u liked"),
                    ("batch", "other users' liked movies, reused as negatives"),
                    ("hard", "movies the model ranks 101–500 for u")])
        ui.flaw_fix("In-batch negatives are mostly easy: “horror is not a cartoon”, not which "
                    "horror film.",
                    "Mix in hard negatives mined from the model's own near misses.")
        st.markdown('<div class="cite">Huang et al. 2020, Embedding-based retrieval in Facebook '
                    'search: hard negatives from the model\'s ranks 101–500.</div>',
                    unsafe_allow_html=True)
    with right:
        view2 = st.segmented_control("View", ["Easy vs hard", "Embedding map", "Neighbours",
                                              "Effect"],
                                     default="Easy vs hard", label_visibility="collapsed",
                                     key="a2view") or "Easy vs hard"
        TS = dict(np.load(ART / "tsne.npz"))
        group = np.full(ds.n_items, "Other", dtype=object)
        for label, pat, _ in reversed(ui.GENRE_GROUPS):
            group[ds.movies.genres.str.contains(pat).to_numpy()] = label
        cmap = {g: c for g, _, c in ui.GENRE_GROUPS} | {"Other": ui.OTHER}
        order = ["Other"] + [g for g, _, _ in ui.GENRE_GROUPS]
        lc = np.log1p(D["counts"])
        size = 2 + 14 * (lc / lc.max()) ** 2
        if view2 == "Easy vs hard":
            ui.read("The liked movie (gold) should end up closest to the user. Easy negatives "
                    "are already far away, so pushing them teaches little; hard negatives sit "
                    "close and carry the signal.",
                    "The closest negatives can be movies the user would like but never saw: "
                    "false negatives. That is why the hard band starts at rank 101, not rank 1.")
            ui.diagram(dg.negatives_space())
        elif view2 == "Embedding map":
            steps = np.load(ART / "model_logq_on.npz")["snap_steps"]
            n_ep = MET["train"]["epochs"]
            ep_of = steps / steps[-1] * n_ep
            fi = st.select_slider("Training progress", options=list(range(len(steps))),
                                  value=len(steps) - 1,
                                  format_func=lambda i: f"epoch {ep_of[i]:.1f} of {n_ep}")
            ui.read("Both runs learn the same broad layout: family films, horror and documentaries "
                    "pull apart as training goes on. Hard negatives do not redraw the map.",
                    "Each dot is a movie, placed by t-SNE from its 32-number item vector at that "
                    "point in training; dot size = popularity. Both runs share data and seed, and "
                    "hard negatives switch on after epoch 2, so the maps match until then. Genre "
                    "is also an input to the item tower, so some clustering is built in.")

            def aligned(key, f):
                A, B = TS["logq_on"][f], TS[key][f]
                if key == "logq_on":
                    return A
                A0, B0 = A - A.mean(0), B - B.mean(0)
                U_, _, Vt = np.linalg.svd(B0.T @ A0)
                return (B0 @ (U_ @ Vt)) * (np.linalg.norm(A0) / np.linalg.norm(B0)) + A.mean(0)

            maps = {k: aligned(k, fi) for k in ["logq_on", "hard_neg"]}
            allxy = np.concatenate(list(maps.values()))
            pad = 4
            rx = [allxy[:, 0].min() - pad, allxy[:, 0].max() + pad]
            ry = [allxy[:, 1].min() - pad, allxy[:, 1].max() + pad]
            st.markdown('<div class="how">' + " &nbsp; ".join(
                f'<span style="color:{cmap[g]};font-size:1.1rem">●</span> {g}' for g in order[1:])
                + f' &nbsp; <span style="color:{ui.OTHER};font-size:1.1rem">●</span> other genres'
                + "</div>", unsafe_allow_html=True)
            cols2 = st.columns(2, gap="medium")
            for c, key, name in [(cols2[0], "logq_on", "In-batch negatives only"),
                                 (cols2[1], "hard_neg", "+ hard negatives")]:
                F = maps[key]
                fig = go.Figure()
                for g in order:
                    m = group == g
                    fig.add_scatter(x=F[m, 0], y=F[m, 1], mode="markers", name=g,
                                    text=TITLES[m], hovertemplate="%{text}<extra></extra>",
                                    marker=dict(size=size[m], color=cmap[g], line_width=0,
                                                opacity=0.85), showlegend=False)
                fig.update_layout(height=430, title=name, xaxis=dict(visible=False, range=rx),
                                  yaxis=dict(visible=False, range=ry),
                                  margin=dict(l=0, r=0, t=40, b=0))
                with c:
                    st.plotly_chart(fig, width="stretch", key=f"map_{key}")
        elif view2 == "Neighbours":
            popular = np.argsort(-D["counts"])[:300]
            opts_a = sorted(popular, key=lambda i: TITLES[i])
            default = int(np.flatnonzero(TITLES == "Toy Story (1995)")[0])
            anchor = st.selectbox("Movie", opts_a, index=opts_a.index(default),
                                  format_func=lambda i: TITLES[i])

            def nearest(key):
                V = M[key]["V"]
                sim = V @ V[anchor]
                sim[anchor] = -9
                return [int(j) for j in np.argsort(-sim)[:10]]

            ta, tb = nearest("logq_on"), nearest("hard_neg")
            n_new = len(set(tb) - set(ta))
            ui.read(f"With hard negatives, {n_new} of the 10 nearest movies to "
                    f"{_clean(anchor)} change." if n_new else
                    f"With hard negatives, the 10 nearest movies to {_clean(anchor)} stay the same; "
                    f"only their order moves.",
                    "Left: its 10 nearest movies (cosine similarity of item vectors) with in-batch "
                    "negatives only. Right: with hard negatives. Green = moved up or entered the top "
                    "10, red = moved down or dropped out, grey = same rank.")
            OUT = 11.8
            fig = go.Figure()
            union = ta + [j for j in tb if j not in ta]
            for j in union:
                ra = ta.index(j) + 1 if j in ta else OUT
                rb = tb.index(j) + 1 if j in tb else OUT
                col = MUTED if ra == rb else (GOOD if rb < ra else BAD)
                fig.add_scatter(x=[0, 1], y=[ra, rb], mode="lines+markers", showlegend=False,
                                hoverinfo="skip", line=dict(color=col, width=3 if ra != rb else 1.5),
                                marker=dict(size=9, color=col))
                if j in ta:
                    fig.add_annotation(x=-0.04, y=ra, text=f"{ra}. {_clean(j, 30)}",
                                       showarrow=False, xanchor="right",
                                       font=dict(color=BAD if j not in tb else INK2, size=13))
                if j in tb:
                    tag = (" new" if j not in ta else (f" ▲{ra - rb}" if rb < ra else
                                                         (f" ▼{rb - ra}" if rb > ra else "")))
                    fig.add_annotation(x=1.04, y=rb, text=f"{rb}. {_clean(j, 30)}"
                                       f"<b>{tag}</b>", showarrow=False, xanchor="left",
                                       font=dict(color=GOOD if j not in ta else
                                                 (GOOD if rb < ra else (BAD if rb > ra else INK2)),
                                                 size=13))
            for x, anchor_x in [(-0.04, "right"), (1.04, "left")]:
                fig.add_annotation(x=x, y=OUT, text="outside the top 10", showarrow=False,
                                   xanchor=anchor_x, font=dict(color=MUTED, size=12))
            fig.update_layout(height=540, xaxis=dict(visible=False, range=[-1.25, 2.25]),
                              yaxis=dict(visible=False, range=[OUT + 0.8, -0.9]),
                              margin=dict(l=0, r=0, t=40, b=0),
                              annotations=list(fig.layout.annotations) + [
                                  dict(x=-0.04, y=-0.3, text="<b>In-batch negatives only</b>",
                                       showarrow=False, xanchor="right", yref="y",
                                       font=dict(color=BLUE, size=14)),
                                  dict(x=1.04, y=-0.3, text="<b>+ hard negatives</b>",
                                       showarrow=False, xanchor="left", yref="y",
                                       font=dict(color=MODEL["hard_neg"][1], size=14))])
            st.plotly_chart(fig, width="stretch")
        elif view2 == "Effect":
            NG = load_json("negatives.json")
            r = NG["rows"]
            g_all = r["all_hard_neg"]["recall"]["100"] / r["all_logq_on"]["recall"]["100"] - 1
            g_few = r["few_hard_neg"]["recall"]["100"] / r["few_logq_on"]["recall"]["100"] - 1
            ui.read(f"Hard negatives add {g_all:+.0%} recall@100 with all in-batch negatives and "
                    f"{g_few:+.0%} with only about {NG['n_few']}: a small, steady gain. Measure "
                    f"before adding complexity.",
                    f"Why so small here: with {ds.n_items:,} movies a batch of {NG['batch']:,} "
                    f"already covers much of the catalogue, and the low temperature (0.05) already "
                    f"weights the hardest in-batch negatives most. Right group: each user sees only "
                    f"~{NG['n_few']} in-batch negatives, as in a catalogue of millions.")
            regimes = [("all", f"All {NG['batch'] - 1:,} in-batch negatives<br>(a batch ≈ "
                               f"{NG['batch'] / ds.n_items:.0%} of the catalogue)"),
                       ("few", f"About {NG['n_few']} in-batch negatives<br>(like a huge "
                               f"catalogue)")]
            fig = go.Figure()
            for key in ["logq_on", "hard_neg"]:
                ys = [r[f"{g}_{key}"]["recall"]["100"] for g, _ in regimes]
                fig.add_bar(x=[lab for _, lab in regimes], y=ys,
                            name={"logq_on": "In-batch only", "hard_neg": "+ hard negatives"}[key],
                            marker_color=color(key), text=[f"{y:.1%}" for y in ys],
                            textposition="outside")
            fig.update_layout(height=400, barmode="group", yaxis_tickformat=".0%",
                              yaxis_title="Recall@100", yaxis_range=[0, 0.5])
            st.plotly_chart(fig, width="stretch")

# ============================================================================ ACT 3
with tabs[4]:
    ANN = load_json("ann.json")
    IDX = {"exact": ("Exact search", "#94A3B8"), "hnsw": ("HNSW (graph)", BLUE),
           "ivf": ("IVF (clusters)", "#F2A600")}
    left, right = st.columns([1.2, 1.8], gap="large")
    with left:
        ui.act_header("Can we search it fast enough?",
                      "Approximate nearest-neighbour (ANN) search",
                      "Session 1 asked: why is scale hard? Two-tower plus ANN")
        st.latex(r"\text{exact search: cost per query}\;\propto\; N\cdot d")
        ui.symbols([("N", "movies in the catalogue"), ("d", "vector size, 32 here")])
        ui.diagram(dg.two_recalls())
        ui.flaw_fix("Exact search is too slow at scale; ANN is fast but silently drops "
                    "candidates.",
                    "Choose the operating point, and price it in retrieval recall.")
        st.markdown('<div class="cite">Malkov &amp; Yashunin 2018 (HNSW). Johnson, Douze &amp; '
                    'Jégou 2019 (FAISS). Guo et al. 2020 (ScaNN). Huang et al. 2020.</div>',
                    unsafe_allow_html=True)
    with right:
        view3 = st.segmented_control("View", ["How ANN works", "Exact doesn't scale",
                                              "The trade-off"], default="How ANN works",
                                     label_visibility="collapsed", key="a3view") or "How ANN works"
        sc = pd.DataFrame(ANN["scaling"])
        if view3 == "How ANN works":
            ui.read("An ANN index avoids scoring every movie. Each family skips work differently, "
                    "and each has one knob that trades speed for the chance of missing the gold "
                    "movie.",
                    "Blue = the query (a user vector). Gold = the movie they will love.")
            ui.diagram(dg.ann_families())
            e1, e2, e3 = st.columns(3, gap="medium")
            e1.markdown('<div class="expl"><b>Exact.</b> Score the query against every movie, '
                        'keep the top K. Always right; the cost grows with N.<br><b>Knob:</b> '
                        'none.</div>', unsafe_allow_html=True)
            e2.markdown('<div class="expl"><b>IVF (inverted file).</b> Offline, k-means splits '
                        'the movies into clusters. Online, compare the query with the cluster '
                        'centres, then score only the movies in the nearest clusters. Misses '
                        'movies just across a cluster border.<br><b>Knob:</b> nprobe, the number '
                        'of clusters searched.</div>', unsafe_allow_html=True)
            e3.markdown('<div class="expl"><b>HNSW (layered graph).</b> Offline, link every '
                        'movie to its nearest neighbours; copy a random few into sparser layers '
                        'above, like highways over local roads. Online:<ol>'
                        '<li>enter at the top layer;</li>'
                        '<li>hop to whichever neighbour is closer to the query, until none is;</li>'
                        '<li>drop a layer and repeat;</li>'
                        '<li>on the bottom layer keep the best efSearch candidates while '
                        'exploring, and return the top K.</li></ol>'
                        '<b>Knob:</b> efSearch, candidates kept on the walk.</div>',
                        unsafe_allow_html=True)
            st.caption("Quantisation (PQ, ScaNN) is the third trick: compress the vectors so each "
                       "score is cheaper. Production systems stack it on IVF or HNSW.")
        elif view3 == "Exact doesn't scale":
            last = sc.iloc[-1]
            ui.read(f"Exact search time grows in a straight line with the catalogue: "
                    f"{last.exact_ms:.1f} ms per query at {int(last.n):,} movies, already past a "
                    f"10 ms budget. Both indexes stay flat at about "
                    f"{min(last.hnsw_ms, last.ivf_ms):.2f}–{max(last.hnsw_ms, last.ivf_ms):.2f} ms.",
                    f"Measured one query at a time on {ANN['machine']}, on a synthetic catalogue "
                    f"made of real movie vectors plus noise. At 100M items exact search would take "
                    f"about {last.exact_ms * 100 / 1000:.1f} s per query (projected, ∝ N).")
            fig = go.Figure()
            for key, col in [("exact", "exact_ms"), ("hnsw", "hnsw_ms"), ("ivf", "ivf_ms")]:
                fig.add_scatter(x=sc.n, y=sc[col], name=IDX[key][0], mode="lines+markers",
                                line=dict(color=IDX[key][1], width=3), marker=dict(size=9))
                fig.add_annotation(x=last.n, y=last[col], text=f"{IDX[key][0].split(' ')[0]}: "
                                   f"{last[col]:.2f} ms", showarrow=False, xanchor="left",
                                   xshift=10, yshift=8 if key == "hnsw" else (-8 if key == "ivf"
                                                                              else 0),
                                   font=dict(color=IDX[key][1] if key != "exact" else INK2,
                                             size=13))
            fig.add_hline(y=10, line_color=BAD, line_width=1)
            fig.add_annotation(x=0, y=10, xref="x", text="10 ms budget", showarrow=False,
                               xanchor="left", yanchor="bottom", font=dict(color=BAD, size=13))
            fig.update_layout(height=430, showlegend=False,
                              xaxis=dict(title="Movies in the catalogue",
                                         range=[0, last.n * 1.22], tickformat="~s"),
                              yaxis=dict(title="Milliseconds per query (top 100)",
                                         range=[0, max(14, last.exact_ms * 1.15)]),
                              margin=dict(r=20))
            st.plotly_chart(fig, width="stretch")
        else:
            real = ANN["real"]["rows"]
            nl = ANN["real"]["nlist"]
            exact_r = real[-1]["retrieval_recall100"]
            nps = [r["nprobe"] for r in real]
            p = st.select_slider(f"Clusters searched (nprobe), of {nl}", nps, value=8)
            cur = next(r for r in real if r["nprobe"] == p)
            kept = cur["retrieval_recall100"] / exact_r
            tail_txt = (f"yet keeps {kept:.0%} of the exact retrieval recall: the movies it drops "
                        f"are mostly ones users were not going to like anyway."
                        if cur["users_short_of_100"] < 0.05 else
                        f"and keeps only {kept:.0%} of the exact retrieval recall: "
                        f"{cur['users_short_of_100']:.0%} of users cannot even reach 100 unseen "
                        f"movies in that few clusters.")
            ui.read(f"Searching {p} of {nl} clusters scores about {p / nl:.0%} of the movies. It "
                    f"returns {cur['ann_recall']:.0%} of the exact top 100, {tail_txt}",
                    "IVF over the real 3,706 movie vectors of the Act 2 model. Yellow: ANN recall, "
                    "the share of exact search's top 100 that the index returns. Green: retrieval "
                    "recall@100 (Act 1) as a share of what exact search achieves.")
            labels = [f"{n} of {nl}<br>({n / nl:.0%})" for n in nps]
            fig = go.Figure()
            fig.add_bar(x=labels, y=[r["ann_recall"] for r in real], name="ANN recall@100",
                        marker_color="#F2A600",
                        marker_opacity=[1 if n == p else 0.35 for n in nps],
                        text=[f"{r['ann_recall']:.0%}" for r in real], textposition="outside")
            fig.add_bar(x=labels, y=[r["retrieval_recall100"] / exact_r for r in real],
                        name="Retrieval recall kept (vs exact)", marker_color=MODEL["hard_neg"][1],
                        marker_opacity=[1 if n == p else 0.35 for n in nps],
                        text=[f"{r['retrieval_recall100'] / exact_r:.0%}" for r in real],
                        textposition="outside")
            fig.update_layout(height=400, barmode="group", yaxis_tickformat=".0%",
                              yaxis_range=[0, 1.12], bargap=0.25,
                              xaxis_title="Clusters searched (share of movies scored)")
            st.plotly_chart(fig, width="stretch")
            c1, c2, c3 = st.columns(3)
            with c1:
                ui.kpi(f"{p / nl:.0%}", "of movies scored (cost)")
            with c2:
                ui.kpi(f"{cur['retrieval_recall100']:.1%}",
                       f"retrieval recall@100 (exact search: {exact_r:.1%})", MODEL["hard_neg"][1])
            with c3:
                ui.kpi(f"{cur['users_short_of_100']:.0%}", "users who reach fewer than 100 movies")

# ============================================================================ ACT 4
with tabs[5]:
    FR = load_json("fresh.json")
    FZ = dict(np.load(ART / "fresh.npz"))
    NEW = FZ["new"]
    FRESH = {"stale": ("Stale index", "#94A3B8"), "side_index": ("+ fresh side index", BLUE),
             "retrained": ("Full retrain", MODEL["hard_neg"][1])}
    left, right = st.columns([1.2, 1.8], gap="large")
    with left:
        ui.act_header("Does it know new movies?",
                      "Freshness: a vector is not enough, the movie must be in the index",
                      "Session 1 asked: freshness in the funnel. Session 2: cold start, the “Yes*”")
        ui.diagram(dg.freshness())
        st.latex(r"\text{index lag} = t_{\text{retrievable}} - t_{\text{created}}")
        ui.symbols([("t<sub>created</sub>", "the movie exists"),
                    ("t<sub>retrievable</sub>", "search can return it")])
        ui.flaw_fix(f"An index built before the release never returns the movie, however good "
                    f"its vector. Here: the {FR['n_new_movies']} movies of {FR['new_year']}.",
                    "A small fresh index next to the main one, with a quota of slots; rebuild on "
                    "a schedule.")
        st.markdown('<div class="cite">Model side: Covington et al. 2016 add an example-age '
                    'feature so the model does not undervalue fresh content. Generative retrieval '
                    '(TIGER, Rajput et al. 2023; session 08) drops the index altogether.</div>',
                    unsafe_allow_html=True)
    with right:
        view4 = st.segmented_control("View", ["Step through a new movie", "Measure"],
                                     default="Step through a new movie",
                                     label_visibility="collapsed", key="a4view") or "Step through a new movie"
        is_new = np.zeros(ds.n_items, bool)
        is_new[NEW] = True
        Vf, Uf = FZ["V_feat"], FZ["U"]
        FCOL = {"stale": "#94A3B8", "side_index": BLUE, "retrained": MODEL["hard_neg"][1]}
        if view4 == "Step through a new movie":
            likes_new = {}
            new_set = set(NEW.tolist())
            for u in D["users"]:
                for i in D["held"][u]:
                    if i in new_set:
                        likes_new.setdefault(int(i), []).append(int(u))
            ranked = sorted(likes_new, key=lambda i: -len(likes_new[i]))[:25]
            mv = st.selectbox("New movie", ranked,
                              format_func=lambda i: f"{_clean(i)}, loved later by "
                                                    f"{len(likes_new[i])} users")
            fans = np.array(likes_new[mv])
            old = np.flatnonzero(~is_new)
            near = old[np.argsort(-(Vf[old] @ Vf[mv]))[:4]]

            def rank_of(Ux, Vx, u):
                sc = Ux[u] @ Vx.T
                sc[D["seen"][u]] = -np.inf
                return int((sc > sc[mv]).sum()) + 1

            r_side = np.array([rank_of(Uf, Vf, u) for u in fans])
            r_full = np.array([rank_of(M["hard_neg"]["U"], M["hard_neg"]["V"], u) for u in fans])
            c1, c2 = st.columns([1, 3], gap="medium")
            with c1:
                st.markdown('<div class="plabel">Day one <span>features only</span></div>',
                            unsafe_allow_html=True)
                ui.posters([mv], TITLES, GENRES, gold={mv}, cols=1, max_width=120)
                st.caption(f"{GENRES[mv].replace('|', ', ')}, {ds.movies.year[mv]}. No ratings.")
            with c2:
                st.markdown('<div class="plabel">Its vector from the item tower sits next to '
                            '<span>(nearest existing movies)</span></div>',
                            unsafe_allow_html=True)
                ui.posters(near.tolist(), TITLES, GENRES, cols=4, max_width=470)
            st.markdown(f"#### Where it lands for the {len(fans)} users who later loved it")
            ui.read(f"Stale index: never retrieved. Fresh side index: in the top 100 for "
                    f"{(r_side <= 100).sum()} of {len(fans)}. Full retrain: "
                    f"{(r_full <= 100).sum()} of {len(fans)}.",
                    "Each dot is one of those users: the movie's rank in that user's list (log "
                    "scale). Left of the line = inside the 100 candidates handed to the ranker.")
            rng = np.random.default_rng(0)
            NOT_IN = 7000
            rows = [("Stale index", np.full(len(fans), NOT_IN), FCOL["stale"]),
                    ("+ fresh side index", r_side, FCOL["side_index"]),
                    ("Full retrain", r_full, FCOL["retrained"])]
            fig = go.Figure()
            fig.add_vrect(x0=0.8, x1=100, fillcolor="#FEF3C7", opacity=0.6, line_width=0,
                          layer="below")
            for k, (name, rr, col) in enumerate(rows):
                y = k + rng.uniform(-0.28, 0.28, len(rr))
                fig.add_scatter(x=rr, y=y, mode="markers", name=name, showlegend=False,
                                marker=dict(size=6, color=col, opacity=0.65, line_width=0),
                                hovertemplate="rank %{x}<extra></extra>")
                inside = (rr <= 100).sum()
                fig.add_annotation(x=np.log10(0.8), y=k, xref="x", text=f"<b>{name}</b><br>"
                                   f"{inside} of {len(rr)} in top 100", showarrow=False,
                                   xanchor="right", xshift=-8, font=dict(color=INK2, size=12.5))
            fig.add_vline(x=100, line_color=GOLD_DARK, line_width=2)
            fig.add_annotation(x=np.log10(100), y=2.55, text="K = 100", showarrow=False,
                               xanchor="left", xshift=6, font=dict(color=GOLD_DARK, size=12.5))
            fig.add_annotation(x=np.log10(NOT_IN), y=0.45, text="not in the index",
                               showarrow=False, font=dict(color=INK2, size=12))
            fig.update_layout(height=300, margin=dict(l=150, r=10, t=10, b=10),
                              xaxis=dict(type="log", range=[np.log10(0.8), np.log10(NOT_IN * 1.6)],
                                         tickvals=[1, 10, 100, 1000],
                                         ticktext=["1", "10", "100", "1,000"],
                                         title="Rank in that user's list (1 = top)"),
                              yaxis=dict(visible=False, range=[2.6, -0.6]))
            st.plotly_chart(fig, width="stretch")
            best = fans[np.argmin(r_side)]
            sc_stale = np.where(is_new, -np.inf, Uf[best] @ Vf.T)
            sc_fresh = Uf[best] @ Vf.T
            for arr in (sc_stale, sc_fresh):
                arr[D["seen"][best]] = -np.inf
            st.markdown(f'<div class="plabel">One of them: user {best + 1}\'s top 10 '
                        f'<span>stale index above, with the fresh index below</span></div>',
                        unsafe_allow_html=True)
            ui.posters(list(np.argsort(-sc_stale)[:10]), TITLES, GENRES, cols=10)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            ui.posters(list(np.argsort(-sc_fresh)[:10]), TITLES, GENRES, gold={mv}, cols=10)
        else:
            rows, qrows = FR["rows"], FR["quota"]
            share_new = rows["stale"]["n_new"] / (rows["stale"]["n_new"] + rows["stale"]["n_old"])
            ui.read(f"{share_new:.1%} of held-out likes are for movies released in "
                    f"{FR['new_year']}. The stale index finds none of them. Merging a fresh index "
                    f"naively finds {rows['side_index']['recall100_new']:.0%}, but its feature-only "
                    f"vectors grab {rows['side_index']['share_new_in_top100']:.0%} of the slots and "
                    f"existing movies drop from {rows['stale']['recall100_old']:.0%} to "
                    f"{rows['side_index']['recall100_old']:.0%}. The headline number says “don't "
                    f"bother”.",
                    "Recall@100 on held-out likes, split by whether the liked movie is new.")
            fig = go.Figure()
            for k in ["stale", "side_index", "retrained"]:
                r = rows[k]
                fig.add_bar(x=["Likes for new movies", "Likes for existing movies",
                               "All likes (Act 1 headline)"],
                            y=[r["recall100_new"], r["recall100_old"], r["recall100"]],
                            name={"stale": "Stale index", "side_index": "+ fresh index, naive merge",
                                  "retrained": "Full retrain"}[k], marker_color=FCOL[k],
                            text=[f"{r['recall100_new']:.0%}", f"{r['recall100_old']:.0%}",
                                  f"{r['recall100']:.0%}"], textposition="outside")
            fig.update_layout(height=300, barmode="group", yaxis_tickformat=".0%",
                              yaxis_title="Recall@100", yaxis_range=[0, 0.5],
                              margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            st.markdown("#### The fix: reserve a few slots for the fresh index")
            q = st.select_slider("Slots reserved for new movies (of 100)",
                                 [r["quota"] for r in qrows], value=3)
            cur = next(r for r in qrows if r["quota"] == q)
            ui.read(f"With {q} reserved slots, new movies are found {cur['recall100_new']:.0%} of "
                    f"the time and existing ones {cur['recall100_old']:.0%}. More slots buy "
                    f"freshness and cost existing movies; a full retrain "
                    f"({rows['retrained']['recall100_new']:.0%} on new movies) is the ceiling.",
                    "Top 100 = the best (100 − q) from the main index + the best q from the fresh "
                    "index.")
            qs = [r["quota"] for r in qrows]
            fig = go.Figure()
            fig.add_scatter(x=qs, y=[r["recall100_new"] for r in qrows], name="Likes for new movies",
                            mode="lines+markers", line=dict(color=GOLD_DARK, width=3),
                            marker=dict(size=8))
            fig.add_scatter(x=qs, y=[r["recall100_old"] for r in qrows],
                            name="Likes for existing movies", mode="lines+markers",
                            line=dict(color=INK2, width=3), marker=dict(size=8))
            for val, lab, col in [(rows["retrained"]["recall100_new"], "full retrain, new movies",
                                   GOLD_DARK),
                                  (rows["retrained"]["recall100_old"],
                                   "full retrain, existing movies", INK2)]:
                fig.add_hline(y=val, line_color=col, line_width=1, opacity=0.5)
                new_lab = "new" in lab
                fig.add_annotation(x=min(qs) if new_lab else max(qs), y=val, text=lab,
                                   showarrow=False, xanchor="left" if new_lab else "right",
                                   yanchor="bottom", font=dict(color=col, size=12))
            fig.add_vline(x=q, line_color=MUTED, line_width=1)
            fig.update_layout(height=300, yaxis_tickformat=".0%", yaxis_range=[0, 0.4],
                              xaxis_title="Slots reserved for the fresh index",
                              yaxis_title="Recall@100", margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")

# ============================================================================ AIRBNB
with tabs[6]:
    left, right = st.columns([1.2, 1.6], gap="large")
    with left:
        ui.act_header("Case: recommending filters at Airbnb",
                      "Same machinery, different object: the filter is the recommendation",
                      "Session 1 asked: what are we optimizing for? Biases")
        ui.diagram(dg.airbnb_problem())
        st.latex(r"g(F)=P(F\mid Q)\cdot\big[P(B{=}1\mid F,Q)-P(B{=}1\mid \varnothing,Q)\big]")
        ui.symbols([("F", "a filter, e.g. Pool"), ("Q", "the search"), ("B=1", "a booking"),
                    ("∅", "no filter")])
        ui.diagram(dg.filter_objective())
        st.markdown('<div class="cite">Li, Chen, Bellare, He, Katariya, Yang, Moyerman. '
                    '<a href="https://arxiv.org/abs/2602.23717">Recommending Search Filters To '
                    'Improve Conversions At Airbnb</a>. TSMO workshop at KDD 2025.</div>',
                    unsafe_allow_html=True)
    with right:
        st.markdown("#### Simple, flaw, fix: uncancelled bookings against production")
        ui.read("Ranking filters by how likely guests are to use them lost bookings in both test "
                "markets. Adding the booking term turned both positive.",
                "Change in uncancelled bookings against the production system, per market and "
                "ranking objective. Market names are anonymised in the paper.")
        markets = ["Market X", "Market Y"]
        fig = go.Figure()
        fig.add_bar(x=markets, y=[-0.59, -0.08], name="Rank by P(F|Q): will they use it",
                    marker_color="#94A3B8", text=["−0.59%", "−0.08%"], textposition="outside")
        fig.add_bar(x=markets, y=[2.9, 0.76], name="+ booking term P(B=1|F,Q)",
                    marker_color=BLUE, text=["+2.9%", "+0.76%"], textposition="outside")
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        fig.update_layout(height=330, barmode="group", yaxis_ticksuffix="%",
                          yaxis_range=[-1.2, 3.6], yaxis_title="Change in uncancelled bookings")
        st.plotly_chart(fig, width="stretch")
        st.caption("Popular filters are not helpful filters. Both lifts with the booking term "
                   "were statistically significant.")
        c1, c2, c3 = st.columns(3)
        with c1:
            ui.kpi("0.048 → 0.096", "Offline PR-AUC of the booking model, production → new")
        with c2:
            ui.kpi("+2.4%", "Uncancelled bookings, filter bar (p < 0.05)", BLUE)
        with c3:
            ui.kpi("+0.28%", "Uncancelled bookings, filter panel (p < 0.05)", BLUE)
        st.markdown(" ")
        ui.card("Lessons that carry over", "Same questions as Acts 1 to 4",
                "• <b>Offline ≠ online</b>: PR-AUC doubled; bookings moved 0.3 to 2.4%.<br>"
                "• <b>Use × uplift</b>: booking probability alone ignored the query.<br>"
                "• <b>Position bias</b>: rank by P(F|Q)·P(B=1|F,Q)<sup>N</sup>; larger N leans "
                "on bookings.<br>"
                "• <b>Serving constraints</b>: drop filters that leave fewer than 18 listings.",
                cite="Their limits: boolean filters only, no personalisation yet. One company's "
                     "A/B tests, not a benchmark.", kind="grey")

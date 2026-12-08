"""Look and feel, matched to the Session 1 deck: white cards with a brand-blue top rule,
slate text, Roboto, green and red only for pros and cons."""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BLUE = "#0047E5"
INK = "#0F172A"
INK2 = "#475569"
MUTED = "#64748B"
RULE = "#E2E8F0"
GOLD_C = "#F2A600"
GOOD = "#16A34A"
BAD = "#DC2626"

# Colour follows the entity everywhere in the app (validated categorical palette).
MODEL = {
    "popularity": ("Popularity", "#94A3B8"),
    "logq_off": ("Two-tower, logQ off", "#F47230"),
    "logq_on": ("Two-tower, logQ on", BLUE),
    "hard_neg": ("+ hard negatives", "#00B894"),
}
GENRE_GROUPS = [("Children's / Animation", "Children's|Animation", BLUE),
                ("Horror", "Horror", "#F47230"),
                ("Documentary", "Documentary", "#00B894"),
                ("Western", "Western", "#F2A600")]
OTHER = "#CBD5E1"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input {{
  font-family: 'Roboto', system-ui, sans-serif !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 1rem; max-width: 1500px; }}
h1, h2, h3 {{ color: {BLUE} !important; font-weight: 700 !important; letter-spacing: -0.01em; }}
.card {{ border-top: 3px solid {BLUE}; background: #fff; padding: 14px 16px 10px 16px;
  box-shadow: 0 1px 2px rgba(15,23,42,.06); margin-bottom: 14px; }}
.card.green {{ border-top-color: {GOOD}; }} .card.red {{ border-top-color: {BAD}; }}
.card.grey {{ border-top-color: {RULE}; }}
.label {{ color: {BLUE}; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
  text-transform: uppercase; margin-bottom: 2px; }}
.title {{ color: {INK}; font-size: 1.05rem; font-weight: 700; margin-bottom: 6px; }}
.body {{ color: {INK2}; font-size: 0.92rem; line-height: 1.45; }}
.body b {{ color: {INK}; }}
.ok {{ color: {GOOD}; font-weight: 700; }} .no {{ color: {BAD}; font-weight: 700; }}
.cite {{ color: {MUTED}; font-size: 0.8rem; margin-top: 6px; }}
.kpi {{ color: {INK}; font-size: 1.9rem; font-weight: 700; line-height: 1.1; }}
.kpi-l {{ color: {MUTED}; font-size: 0.8rem; }}
.pill {{ display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 0.75rem;
  background: #F1F5F9; color: {INK2}; margin: 1px 3px 1px 0; }}
.movie {{ border-bottom: 1px solid {RULE}; padding: 5px 0; color: {INK}; font-size: 0.92rem; }}
.flow {{ display: flex; gap: 6px; align-items: stretch; margin: 4px 0 10px 0; }}
.flow > div {{ flex: 1; border-top: 3px solid {RULE}; background: #fff; padding: 8px 8px;
  box-shadow: 0 1px 2px rgba(15,23,42,.06); font-size: 0.8rem; color: {INK2}; }}
.flow > div.on {{ border-top-color: {BLUE}; }}
.flow b {{ color: {INK}; display: block; font-size: 0.88rem; }}
div[data-testid="stTabs"] button p {{ font-size: 1.0rem; font-weight: 500; }}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Roboto, system-ui, sans-serif", color=INK2, size=13),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(gridcolor=RULE, linecolor=RULE, zeroline=False, ticks=""),
        yaxis=dict(gridcolor=RULE, linecolor=RULE, zeroline=False, ticks=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(font_family="Roboto"),
        title=dict(font=dict(color=INK, size=15), x=0, xanchor="left"),
    )
    pio.templates["s1"] = t
    pio.templates.default = "s1"


def card(label: str, title: str, body: str, cite: str = "", kind: str = ""):
    st.markdown(f'<div class="card {kind}"><div class="label">{label}</div>'
                f'<div class="title">{title}</div><div class="body">{body}</div>'
                + (f'<div class="cite">{cite}</div>' if cite else "") + "</div>",
                unsafe_allow_html=True)


def kpi(value: str, label: str, color: str = INK):
    st.markdown(f'<div class="kpi" style="color:{color}">{value}</div>'
                f'<div class="kpi-l">{label}</div>', unsafe_allow_html=True)


def flaw_fix(flaw: str, fix: str):
    st.markdown(f'<div class="card red"><div class="label" style="color:{BAD}">Flaw</div>'
                f'<div class="body">{flaw}</div></div>'
                f'<div class="card green"><div class="label" style="color:{GOOD}">Fix</div>'
                f'<div class="body">{fix}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ diagrams, terms, posters
CSS2 = f"""
<style>
.dgm {{ margin: 4px 0 10px 0; }}
.sub {{ color: {INK}; font-size: 1.05rem; font-weight: 500; margin: -10px 0 12px 0; }}
.asked {{ color: {MUTED}; font-size: .82rem; margin: 0 0 10px 0; }}
.terms {{ border-left: 3px solid {BLUE}; padding: 4px 0 4px 12px; margin: 6px 0 12px 0; }}
.terms div {{ color: {INK2}; font-size: .88rem; line-height: 1.4; margin: 3px 0; }}
.terms b {{ color: {INK}; }}
.ff {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 6px 0 10px 0; }}
.ff > div {{ border-top: 3px solid {BAD}; background: #fff; padding: 8px 10px;
  box-shadow: 0 1px 2px rgba(15,23,42,.06); font-size: .86rem; color: {INK2}; line-height: 1.35; }}
.ff > div.fix {{ border-top-color: {GOOD}; }}
.ff b {{ display: block; font-size: .72rem; letter-spacing: .04em; color: {BAD}; }}
.ff > div.fix b {{ color: {GOOD}; }}
.cover h1 {{ font-size: 3.4rem !important; line-height: 1.05; margin: 2.2rem 0 .3rem 0;
  letter-spacing: -0.02em; }}
.cover .tag {{ color: {INK}; font-size: 1.45rem; font-weight: 400; margin-bottom: .4rem; }}
.cover .meta {{ color: {MUTED}; font-size: .95rem; margin-bottom: 2.2rem; }}
.pgrid {{ display: grid; gap: 9px; }}
.pst {{ aspect-ratio: 2 / 3; border-radius: 7px; position: relative; overflow: hidden;
  display: flex; flex-direction: column; justify-content: flex-end; padding: 7px;
  box-shadow: 0 1px 3px rgba(15,23,42,.25); }}
.pst .ttl {{ color: #fff; font-weight: 700; font-size: .74rem; line-height: 1.15;
  display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
  text-shadow: 0 1px 2px rgba(0,0,0,.4); }}
.pst .yr {{ position: absolute; top: 6px; left: 7px; color: rgba(255,255,255,.85);
  font-size: .66rem; }}
.pst.gold {{ outline: 3px solid {GOLD_C}; outline-offset: 2px; }}
.pst .badge {{ position: absolute; top: 5px; right: 5px; background: {GOLD_C}; color: #fff;
  border-radius: 50%; width: 20px; height: 20px; font-size: .75rem; line-height: 20px;
  text-align: center; font-weight: 700; }}
.plabel {{ color: {INK}; font-weight: 700; font-size: .95rem; margin: 2px 0 8px 0; }}
.plabel span {{ color: {MUTED}; font-weight: 400; }}
</style>
"""

_setup_base = setup


def setup():  # noqa: F811
    _setup_base()
    st.markdown(CSS2, unsafe_allow_html=True)


def diagram(svg: str, caption: str = ""):
    st.markdown(f'<div class="dgm">{svg}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def act_header(question: str, subtitle: str, asked: str = ""):
    st.markdown(f"## {question}")
    st.markdown(f'<div class="sub">{subtitle}</div>' +
                (f'<div class="asked">{asked}</div>' if asked else ""), unsafe_allow_html=True)


def terms(pairs):
    st.markdown('<div class="terms">' + "".join(f"<div><b>{t}</b>: {d}</div>" for t, d in pairs)
                + "</div>", unsafe_allow_html=True)


def flaw_fix(flaw: str, fix: str):  # noqa: F811  compact side-by-side version
    st.markdown(f'<div class="ff"><div><b>FLAW</b>{flaw}</div>'
                f'<div class="fix"><b>FIX</b>{fix}</div></div>', unsafe_allow_html=True)


# Poster tiles: MovieLens has no poster images, so each movie gets a tile in its genre's colours.
_PRIMARY = ["Animation", "Children's", "Horror", "Sci-Fi", "Documentary", "Western", "War",
            "Musical", "Film-Noir", "Romance", "Comedy", "Crime", "Thriller", "Mystery", "Fantasy",
            "Action", "Adventure", "Drama"]
_TONES = {"Animation": ("#4F8FD6", "#1F4E96"), "Children's": ("#4FA3C7", "#1D5B78"),
          "Horror": ("#6E2433", "#1F0F14"), "Sci-Fi": ("#4447A0", "#15173D"),
          "Documentary": ("#3C8C6E", "#173D30"), "Western": ("#B07A3C", "#5C3A14"),
          "War": ("#66733F", "#2B3119"), "Musical": ("#9B4FA8", "#4A1D57"),
          "Film-Noir": ("#4A4F57", "#121417"), "Romance": ("#C2577A", "#6B2340"),
          "Comedy": ("#D99A2B", "#8A5410"), "Crime": ("#3A4A5C", "#141B24"),
          "Thriller": ("#46505E", "#171B21"), "Mystery": ("#4B4A7A", "#1C1B33"),
          "Fantasy": ("#2F8C8C", "#103E3E"), "Action": ("#B5542F", "#5A2310"),
          "Adventure": ("#C46A2E", "#6B3110"), "Drama": ("#6B5B8F", "#2E2445")}


def _clean_title(t: str):
    import re
    m = re.match(r"^(.*) \((\d{4})\)$", t)
    name, year = (m.group(1), m.group(2)) if m else (t, "")
    name = re.sub(r"\s*\(.*\)$", "", name)          # drop alternate titles: "(El Amor Brujo)"
    for art in ["The", "A", "An", "La", "Le", "Les", "Il", "Das", "Die", "El"]:
        if name.endswith(f", {art}"):
            name = f"{art} " + name[: -len(art) - 2]
    return name, year


def posters(items, titles, genres, gold=frozenset(), cols=5, badge="liked later",
            max_width=None):
    tiles = []
    for i in items:
        name, year = _clean_title(titles[i])
        gs = genres[i].split("|")
        g = next((p for p in _PRIMARY if p in gs), "Drama")
        c1, c2 = _TONES[g]
        is_gold = i in gold
        tiles.append(f'<div class="pst{" gold" if is_gold else ""}" title="{titles[i]} ({genres[i]})" '
                     f'style="background:linear-gradient(165deg,{c1},{c2})">'
                     f'<span class="yr">{year}</span>'
                     + ('<span class="badge">★</span>' if is_gold else "")
                     + f'<span class="ttl">{name}</span></div>')
    mw = f";max-width:{max_width}px" if max_width else ""
    st.markdown(f'<div class="pgrid" style="grid-template-columns:repeat({cols},1fr){mw}">'
                + "".join(tiles) + "</div>", unsafe_allow_html=True)


CSS3 = f"""
<style>
.read {{ color: {INK}; font-size: 1.0rem; line-height: 1.45; margin: 2px 0 2px 0; }}
.how {{ color: {INK2}; font-size: .9rem; line-height: 1.4; margin: 0 0 6px 0; }}
.sym {{ color: {INK2}; font-size: .95rem; line-height: 1.5; text-align: center;
  margin: -6px 0 14px 0; }}
.sym b {{ color: {INK}; }}
.expl {{ color: {INK2}; font-size: .92rem; line-height: 1.45; }}
.expl b {{ color: {INK}; }}
.expl ol {{ padding-left: 1.1rem; margin: 4px 0; }}
</style>
"""

_setup_v2 = setup


def setup():  # noqa: F811
    _setup_v2()
    st.markdown(CSS3, unsafe_allow_html=True)


def read(takeaway: str, how: str = ""):
    """A one-line interpretation above a chart, and optionally how to read it."""
    st.markdown(f'<div class="read">{takeaway}</div>'
                + (f'<div class="how">{how}</div>' if how else ""), unsafe_allow_html=True)


def symbols(pairs):
    """Symbol definitions directly under the formula that uses them."""
    st.markdown('<div class="sym">' + " &nbsp;·&nbsp; ".join(f"<b>{t}</b> {d}" for t, d in pairs)
                + "</div>", unsafe_allow_html=True)

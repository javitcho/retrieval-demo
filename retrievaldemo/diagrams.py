"""Hand-drawn-style SVG diagrams in the Session 2 visual language: posters, person icons, a blue
user side, a peach item side, a black dot-product node.

One device runs through the talk: the gold poster is the movie this user will love.
Every function returns an <svg> string that scales to its container's width."""

import numpy as np

BLUE, BLUE_SOFT, BLUE_BG = "#0047E5", "#DBE6FD", "#F5F8FF"
ORANGE, PEACH = "#F47230", "#FDE7D2"
GOLD, GOLD_DARK, GOLD_SOFT = "#F2A600", "#B7791F", "#FEF3C7"
INK, INK2, MUTED, GREY, RULE, PAPER = "#0F172A", "#475569", "#94A3B8", "#CBD5E1", "#E2E8F0", "#F1F5F9"
GOOD, BAD = "#16A34A", "#DC2626"
FONT = "Roboto, system-ui, -apple-system, sans-serif"
POSTER_TONES = ["#9FB1CF", "#C3B1D6", "#9CC7C1", "#E3B5A4", "#B6C2D4", "#D5C79F", "#A9B9E2",
                "#C9A9A9", "#A7C4A0"]


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_UID = [0]


def _svg(w, h, body, max_width=None):
    _UID[0] += 1
    uid = f"d{_UID[0]}"                    # marker ids must be unique per page (hidden tabs!)
    body = body.replace("url(#ah-", f"url(#{uid}ah-")
    style = f"width:100%;height:auto;font-family:{FONT};display:block"
    if max_width:
        style += f";max-width:{max_width}px;margin:0 auto"
    defs = "<defs>" + "".join(
        f'<marker id="{uid}ah-{n}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/>'
        f"</marker>" for n, c in [("muted", MUTED), ("blue", BLUE), ("ink", INK), ("orange", ORANGE),
                                  ("gold", GOLD_DARK), ("bad", BAD), ("good", GOOD)]) + "</defs>"
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="{style}" '
            f'role="img">{defs}{body}</svg>')


def T(x, y, s, size=15, color=INK2, anchor="start", weight=400, italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{st}>{_esc(s)}</text>')


def arrow(x1, y1, x2, y2, color="muted", width=2, dash=None):
    c = {"muted": MUTED, "blue": BLUE, "ink": INK, "orange": ORANGE, "gold": GOLD_DARK,
         "bad": BAD, "good": GOOD}[color]
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"'
            f'{d} marker-end="url(#ah-{color})"/>')


def star(cx, cy, r, fill="white"):
    pts = []
    for k in range(10):
        a = -np.pi / 2 + k * np.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append(f"{cx + rr * np.cos(a):.1f},{cy + rr * np.sin(a):.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="{fill}"/>'


def poster(x, y, w=16, h=24, fill=GREY, gold=False, stroke=None, dash=None, opacity=1.0):
    """A movie poster: rounded rectangle with a darker title band. gold = the movie they'll love."""
    if gold:
        fill, stroke = GOLD, GOLD_DARK
    s = f' stroke="{stroke}" stroke-width="{1.6 if w < 20 else 2}"' if stroke else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out = (f'<g opacity="{opacity}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{w * 0.12:.1f}" '
           f'fill="{fill}"{s}{d}/>'
           f'<rect x="{x}" y="{y + h * 0.72:.1f}" width="{w}" height="{h * 0.28:.1f}" '
           f'rx="{w * 0.12:.1f}" fill="#0F172A" opacity="0.18"/>')
    if gold:
        out += star(x + w / 2, y + h * 0.4, w * 0.3)
    return out + "</g>"


def person(x, y, r=8, color=INK, fill="white"):
    """Outline person, head centred at (x, y)."""
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="2"/>'
            f'<path d="M{x - 1.8 * r},{y + 3.2 * r} Q{x - 1.8 * r},{y + 1.3 * r} {x},{y + 1.3 * r} '
            f'Q{x + 1.8 * r},{y + 1.3 * r} {x + 1.8 * r},{y + 3.2 * r}" fill="{fill}" '
            f'stroke="{color}" stroke-width="2"/>')


def cloud(cx, cy, rx, ry, pw, ph, seed=0, gold_near=None, fill=PAPER, stroke=None, dash=None,
          tone_opacity=1.0, max_n=None):
    """Posters scattered on a jittered grid inside an ellipse. gold_near=(dx, dy) in [-1, 1]."""
    rng = np.random.default_rng(seed)
    s = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out = [f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}"{s}{d}/>']
    gx, gy = pw * 1.35, ph * 1.25
    pts = []
    for yy in np.arange(cy - ry + ph * 0.6, cy + ry - ph * 0.6, gy):
        for xx in np.arange(cx - rx + pw * 0.6, cx + rx - pw * 0.6, gx):
            jx, jy = xx + rng.uniform(-pw * .2, pw * .2), yy + rng.uniform(-ph * .15, ph * .15)
            if ((jx + pw / 2 - cx) / (rx * 0.86)) ** 2 + ((jy + ph / 2 - cy) / (ry * 0.84)) ** 2 <= 1:
                pts.append((jx, jy))
    if max_n and len(pts) > max_n:
        pts = [pts[i] for i in sorted(rng.choice(len(pts), max_n, replace=False))]
    gold_idx = None
    if gold_near is not None:
        tx, ty = cx + gold_near[0] * rx * 0.6, cy + gold_near[1] * ry * 0.6
        gold_idx = int(np.argmin([(px - tx) ** 2 + (py - ty) ** 2 for px, py in pts]))
    for k, (px, py) in enumerate(pts):
        if k == gold_idx:
            continue
        out.append(poster(px, py, pw, ph, POSTER_TONES[rng.integers(len(POSTER_TONES))],
                          opacity=tone_opacity))
    if gold_idx is not None:
        px, py = pts[gold_idx]
        out.append(poster(px, py, pw, ph, gold=True))
    return "".join(out)


# ------------------------------------------------------------------------------------- cover
def system_scene(highlight: int = 2) -> str:
    """The four stages as things you can see: a catalogue cloud, a smaller retrieval cloud,
    a ranked queue, a short re-ranked queue with the gold poster at the front, and the user."""
    W, H = 1000, 300
    b = []
    stages = [(15, 230, "Catalogue", "millions of items"),
              (272, 206, "Retrieval", "K = hundreds to thousands"),
              (505, 205, "Ranking", "heavy model scores the K"),
              (750, 140, "Re-ranking", "final top-k")]
    x0, w0, _, _ = stages[highlight - 1]
    b.append(f'<rect x="{x0}" y="18" width="{w0}" height="272" rx="14" fill="{BLUE_BG}" '
             f'stroke="{BLUE}" stroke-width="2.5"/>')
    b.append(T(x0 + w0 / 2, 42, "today", 15, BLUE, "middle", 700))
    b.append(cloud(130, 140, 108, 88, 11, 16, seed=1, tone_opacity=0.9))
    b.append(arrow(245, 140, 280, 140, width=3))
    b.append(cloud(375, 140, 72, 64, 13, 19, seed=4, gold_near=(0.15, -0.1)))
    b.append(arrow(465, 140, 500, 140, width=3))
    rng = np.random.default_rng(7)
    for k in range(8):                     # ranked queue: front of the queue is on the right
        x = 515 + k * 23
        hgt = 10 + k * 6
        b.append(f'<rect x="{x + 3}" y="{118 - hgt}" width="12" height="{hgt}" rx="2" '
                 f'fill="{BLUE_SOFT}"/>')
        b.append(poster(x, 124, 18, 27, POSTER_TONES[rng.integers(9)], gold=(k == 5)))
    b.append(arrow(708, 140, 745, 140, width=3))
    for k in range(4):
        b.append(poster(762 + k * 29, 116, 24, 36, POSTER_TONES[(k * 3) % 9], gold=(k == 3)))
    b.append(person(935, 118, 11))
    b.append(f'<path d="M918,124 Q905,128 892,132" stroke="{MUTED}" stroke-width="2" '
             f'stroke-dasharray="3 4" fill="none"/>')
    for x, w, name, sub in stages:
        cx = x + w / 2
        b.append(T(cx, 258, name, 17, INK, "middle", 700))
        b.append(T(cx, 280, sub, 14, INK2, "middle"))
    b.append(T(935, 175, "the user", 14, INK2, "middle"))
    return _svg(W, H, "".join(b))


# ----------------------------------------------------------------------------------- opening
def two_tower() -> str:
    W, H = 640, 330
    b = []
    b.append(f'<circle cx="320" cy="48" r="14" fill="{INK}"/>')
    b.append(T(320, 20, "score s(u, i) = ⟨u, v⟩ / τ", 16, INK, "middle", 700))
    b.append(T(320, 84, "dot product", 13.5, INK2, "middle"))
    for side, x, soft, stroke, name, chips, note in [
            ("u", 70, BLUE_SOFT, BLUE, "User tower", ["user ID", "demographics", "watch history"],
             "computed per request"),
            ("v", 370, PEACH, ORANGE, "Item tower", ["movie ID", "genres", "decade"],
             "precomputed for every movie")]:
        cx = x + 100
        b.append(f'<rect x="{x}" y="132" width="200" height="74" rx="10" fill="{soft}" '
                 f'stroke="{stroke}" stroke-width="2"/>')
        b.append(T(cx, 166, name, 17, INK, "middle", 700))
        b.append(T(cx, 188, "features → MLP", 14, INK2, "middle"))
        for k in range(6):                 # the output vector
            shade = [0.25, 0.9, 0.5, 0.7, 0.15, 0.6][k if side == "u" else 5 - k]
            b.append(f'<rect x="{cx - 39 + k * 13}" y="92" width="12" height="12" rx="2" '
                     f'fill="{stroke}" opacity="{shade}"/>')
        b.append(T(cx - 50, 103, side, 16, stroke, "end", 700, italic=True))
        b.append(arrow(cx, 128, cx, 110, "ink", 1.6))
        b.append(f'<path d="M{cx},{88} Q{cx},{48} {306 if side == "u" else 334},48" fill="none" '
                 f'stroke="{INK}" stroke-width="1.6"/>')
        for j, c in enumerate(chips):
            cxj = cx + (j - 1) * 90
            b.append(f'<rect x="{cxj - 43}" y="236" width="86" height="30" rx="15" fill="white" '
                     f'stroke="{stroke}" stroke-width="1.4"/>')
            b.append(T(cxj, 256, c, 12.5, INK2, "middle"))
            b.append(arrow(cxj, 234, cxj + (cx - cxj) * 0.35, 210, "muted", 1.4))
        b.append(T(cx, 296, note, 14, INK2, "middle", italic=True))
    b.append(T(470, 318, "→ stored in the index", 14, ORANGE, "middle", 700, italic=True))
    return _svg(W, H, "".join(b))


def ranker_budget() -> str:
    """Why K matters: retrieval scores everything cheaply, the ranker scores only K, expensively."""
    W, H = 640, 280
    b = []
    b.append(cloud(80, 100, 72, 64, 10, 15, seed=3, tone_opacity=0.85))
    b.append(T(80, 190, "N items", 16, INK, "middle", 700))
    b.append(T(80, 210, "all of them", 13.5, INK2, "middle"))
    b.append(arrow(160, 100, 205, 100, "blue", 2.5))
    b.append(T(183, 82, "cheap", 13.5, BLUE, "middle", 700))
    rng = np.random.default_rng(11)
    for k in range(10):                    # the K slots
        x = 214 + k * 22
        b.append(f'<rect x="{x - 2}" y="{84}" width="20" height="32" rx="3" fill="white" '
                 f'stroke="{BLUE}" stroke-width="1.4"/>')
        b.append(poster(x, 86, 16, 28, POSTER_TONES[rng.integers(9)], gold=(k == 6)))
    b.append(f'<path d="M212,128 v8 h220 v-8" fill="none" stroke="{BLUE}" stroke-width="1.6"/>')
    b.append(T(322, 156, "K slots", 16, BLUE, "middle", 700))
    b.append(arrow(440, 100, 485, 100, "ink", 2.5))
    b.append(T(462, 82, "costly", 13.5, INK, "middle", 700))
    b.append(f'<rect x="492" y="70" width="128" height="60" rx="10" fill="{PAPER}" stroke="{INK2}" '
             f'stroke-width="1.6"/>')
    b.append(T(556, 97, "Ranker", 16, INK, "middle", 700))
    b.append(T(556, 117, "heavy model", 13.5, INK2, "middle"))
    b.append(T(320, 240, "ranker latency ≈ K × cost per item  →  K is capped by the budget",
               17, INK, "middle", 700))
    b.append(T(320, 268, "Retrieval's job: get the gold poster into the K slots.", 17, GOLD_DARK,
               "middle", 700))
    return _svg(W, H, "".join(b))


# ------------------------------------------------------------------------------------- act 1
def recall_hit_miss() -> str:
    W, H = 640, 250
    b = []
    for x0, hit in [(0, True), (330, False)]:
        cx = x0 + 150
        b.append(cloud(cx, 110, 118, 78, 13, 19, seed=5 if hit else 8,
                       gold_near=(0.2, 0.1) if hit else None, stroke=BLUE, dash="6 5"))
        b.append(T(cx, 22, "the K retrieved", 14, BLUE, "middle", 700))
        if not hit:
            b.append(poster(x0 + 282, 30, 16, 24, gold=True))
            b.append(T(x0 + 290, 72, "✗", 18, BAD, "middle", 700))
        lab, col = ("hit: it is in the pool", GOOD) if hit else ("miss: the ranker never sees it", BAD)
        b.append(T(cx, 214, ("✓ " if hit else "✗ ") + lab, 15.5, col, "middle", 700))
    b.append(T(320, 242, "Order inside the pool does not matter. Membership does.", 14, INK2,
               "middle", italic=True))
    return _svg(W, H, "".join(b))


def popularity_negatives() -> str:
    """In-batch sampling follows popularity: blockbusters are drawn as negatives far more often."""
    W, H = 520, 220
    b = []
    hs = [118, 76, 50, 32, 20, 12, 7]
    for k, h in enumerate(hs):
        x = 60 + k * 62
        b.append(f'<rect x="{x}" y="{150 - h}" width="34" height="{h}" rx="4" fill="{MODEL_ORANGE}" '
                 f'opacity="0.85"/>')
        b.append(poster(x + 5, 158, 24, 34, POSTER_TONES[k]))
    b.append(T(60, 22, "times drawn as an in-batch negative", 14.5, INK, weight=700))
    b.append(T(77, 212, "blockbuster", 13, INK2, "middle"))
    b.append(T(449, 212, "niche", 13, INK2, "middle"))
    b.append(T(500, 70, "−log p_j", 16, BLUE, "end", 700, italic=True))
    b.append(T(500, 90, "gives the frequent", 13.5, BLUE, "end"))
    b.append(T(500, 106, "ones back their score", 13.5, BLUE, "end"))
    return _svg(W, H, "".join(b))


MODEL_ORANGE = ORANGE


# ------------------------------------------------------------------------------------- act 2
def batch_matrix() -> str:
    """One training batch: rows are (user, liked movie) pairs. Diagonal = positives, the rest of
    the batch = in-batch negatives, extra columns = mined hard negatives."""
    W, H = 620, 380
    b = []
    n, cw, ch, x0, y0 = 5, 58, 42, 120, 92
    hx0 = x0 + n * cw + 30
    b.append(T(x0 + n * cw / 2, 22, "movies in this batch", 15, INK, "middle", 700))
    b.append(T(hx0 + cw, 22, "mined", 15, ORANGE, "middle", 700))
    for j in range(n):
        b.append(poster(x0 + j * cw + 18, 34, 22, 33, POSTER_TONES[j * 2 % 9]))
    for j in range(2):
        b.append(poster(hx0 + j * cw + 18, 34, 22, 33, "white", stroke=ORANGE))
    for i in range(n):
        y = y0 + i * ch
        b.append(person(64, y + 12, 7, INK))
        for j in range(n):
            pos = i == j
            b.append(f'<rect x="{x0 + j * cw + 4}" y="{y}" width="{cw - 8}" height="{ch - 8}" rx="6" '
                     f'fill="{GOLD_SOFT if pos else PAPER}" stroke="{GOLD if pos else RULE}" '
                     f'stroke-width="{2 if pos else 1}"/>')
            b.append(T(x0 + j * cw + cw / 2, y + 23, "+" if pos else "−", 18,
                       GOLD_DARK if pos else MUTED, "middle", 700))
        for j in range(2):
            b.append(f'<rect x="{hx0 + j * cw + 4}" y="{y}" width="{cw - 8}" height="{ch - 8}" rx="6" '
                     f'fill="white" stroke="{ORANGE}" stroke-width="1.6"/>')
            b.append(T(hx0 + j * cw + cw / 2, y + 23, "−", 18, ORANGE, "middle", 700))
    yb = y0 + n * ch + 16
    b.append(T(x0 - 4, yb + 4, "+ positive: the movie this user liked", 15, GOLD_DARK, weight=700))
    b.append(T(x0 - 4, yb + 25, "− in-batch negative: someone else's positive, free",
               15, INK2, weight=700))
    b.append(T(x0 - 4, yb + 46, "− hard negative: the model's near misses, mined per user",
               15, ORANGE, weight=700))
    b.append(T(20, y0 - 12, "user", 13, INK2))
    return _svg(W, H, "".join(b))


def negatives_space() -> str:
    """The embedding space around one user: easy negatives far, hard negatives close."""
    W, H = 620, 330
    b = []
    ux, uy = 210, 170
    for r, op in [(70, 0.9), (135, 0.6), (210, 0.35)]:
        b.append(f'<circle cx="{ux}" cy="{uy}" r="{r}" fill="none" stroke="{RULE}" '
                 f'stroke-width="1.5" opacity="{op}"/>')
    rng = np.random.default_rng(2)
    for k in range(11):                    # easy negatives, far away
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(170, 205)
        x, y = ux + r * np.cos(a), uy + 0.72 * r * np.sin(a)
        if 10 < x < 600 and 8 < y < 300:
            b.append(poster(x - 8, y - 12, 16, 24, GREY))
    for a in [0.4, 1.5, 2.6, 3.9, 5.1]:      # hard negatives, close
        x, y = ux + 95 * np.cos(a), uy + 0.8 * 95 * np.sin(a)
        b.append(poster(x - 9, y - 13, 18, 26, "white", stroke=ORANGE))
        b.append(arrow(x + 12 * np.cos(a), y + 12 * np.sin(a), x + 34 * np.cos(a),
                       y + 34 * np.sin(a), "orange", 1.6))
    b.append(poster(ux + 18, uy - 45, 20, 30, gold=True))
    b.append(poster(ux - 44, uy - 32, 18, 26, "white", stroke=GOLD_DARK, dash="3 3"))
    b.append(f'<circle cx="{ux}" cy="{uy}" r="9" fill="{BLUE}"/>')
    b.append(T(ux, uy + 30, "user", 14, BLUE, "middle", 700))
    lx = 440
    b.append(T(lx, 70, "hard negatives", 15, ORANGE, weight=700))
    b.append(T(lx, 89, "near misses (ranks 101–500)", 13.5, INK2))
    b.append(T(lx, 106, "pushed away: lots of signal", 13.5, INK2))
    b.append(T(lx, 160, "easy negatives", 15, MUTED, weight=700))
    b.append(T(lx, 179, "random or in-batch: far", 13.5, INK2))
    b.append(T(lx, 196, "away already, little signal", 13.5, INK2))
    b.append(T(lx, 250, "too hard", 15, GOLD_DARK, weight=700))
    b.append(T(lx, 269, "may be a movie they'd like", 13.5, INK2))
    b.append(T(lx, 286, "but never saw: false negative", 13.5, INK2))
    return _svg(W, H, "".join(b))


# ------------------------------------------------------------------------------------- act 3
def _points(rng, n, x0, x1, y0, y1):
    return np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)]


def ann_families() -> str:
    W, H = 960, 330
    b = []
    rng = np.random.default_rng(3)
    titles = [("Exact", "score every item"), ("IVF", "search the nearest clusters"),
              ("HNSW", "walk a layered graph")]
    for p, (name, sub) in enumerate(titles):
        x0 = p * 325
        b.append(f'<rect x="{x0 + 5}" y="8" width="305" height="312" rx="12" fill="white" '
                 f'stroke="{RULE}" stroke-width="1.5"/>')
        b.append(T(x0 + 22, 36, name, 18, INK, weight=700))
        b.append(T(x0 + 22 + len(name) * 12 + 8, 36, sub, 14.5, INK2))
    # exact
    q = np.array([155, 165])
    pts = _points(rng, 34, 25, 290, 60, 270)
    for x, y in pts:
        b.append(f'<line x1="{q[0]}" y1="{q[1]}" x2="{x:.0f}" y2="{y:.0f}" stroke="{BLUE}" '
                 f'stroke-width="0.8" opacity="0.35"/>')
    for x, y in pts:
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4.5" fill="{MUTED}"/>')
    b.append(f'<circle cx="{q[0] + 22}" cy="{q[1] - 14}" r="7" fill="{GOLD}" stroke="{GOLD_DARK}" '
             f'stroke-width="1.5"/>')
    b.append(f'<circle cx="{q[0]}" cy="{q[1]}" r="8" fill="{BLUE}"/>')
    b.append(T(157, 300, "N dot products per query", 14.5, INK, "middle", 700))
    # IVF
    x0 = 325
    cents = np.array([[72, 100], [205, 100], [66, 226], [168, 222], [262, 218]]) + [x0, 0]
    probed = {1, 3}
    for k, (cx, cy) in enumerate(cents):
        on = k in probed
        b.append(f'<circle cx="{cx}" cy="{cy}" r="45" fill="{BLUE_SOFT if on else PAPER}" '
                 f'stroke="{BLUE if on else RULE}" stroke-width="{2 if on else 1.2}" opacity="0.95"/>')
        for x, y in _points(rng, 6, cx - 28, cx + 28, cy - 26, cy + 26):
            b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4.5" fill="{BLUE if on else MUTED}" '
                     f'opacity="{0.9 if on else 0.7}"/>')
        b.append(f'<path d="M{cx - 6},{cy} h12 M{cx},{cy - 6} v12" stroke="{INK}" stroke-width="2"/>')
    qx, qy = x0 + 150, 160
    b.append(f'<circle cx="{x0 + 104}" cy="{126}" r="7" fill="{GOLD}" stroke="{GOLD_DARK}" '
             f'stroke-width="1.5"/>')
    b.append(T(x0 + 60, 166, "missed", 13.5, BAD, "middle", 700))
    b.append(f'<circle cx="{qx}" cy="{qy}" r="8" fill="{BLUE}" stroke="white" stroke-width="2"/>')
    b.append(T(x0 + 157, 300, "nprobe = clusters searched (2 of 5)", 14.5, INK, "middle", 700))
    # HNSW
    x0 = 650
    layers = [(70, 3), (150, 6), (232, 12)]
    nodes = []
    for li, (y, n) in enumerate(layers):
        b.append(f'<rect x="{x0 + 22}" y="{y - 24}" width="270" height="48" rx="10" fill="{PAPER}"/>')
        b.append(T(x0 + 286, y - 10, f"layer {2 - li}", 12, MUTED, "end"))
        xs = np.linspace(x0 + 45, x0 + 275, n) + rng.uniform(-6, 6, n)
        ys = y + rng.uniform(-10, 12, n)
        nodes.append(np.c_[xs, ys])
        for k in range(n - 1):
            b.append(f'<line x1="{xs[k]:.0f}" y1="{ys[k]:.0f}" x2="{xs[k + 1]:.0f}" '
                     f'y2="{ys[k + 1]:.0f}" stroke="{GREY}" stroke-width="1.5"/>')
            if k + 2 < n and k % 2 == 0:
                b.append(f'<line x1="{xs[k]:.0f}" y1="{ys[k]:.0f}" x2="{xs[k + 2]:.0f}" '
                         f'y2="{ys[k + 2]:.0f}" stroke="{GREY}" stroke-width="1.2"/>')
        for x, yy in zip(xs, ys):
            b.append(f'<circle cx="{x:.0f}" cy="{yy:.0f}" r="4.5" fill="{MUTED}"/>')
    path = [nodes[0][0], nodes[0][1], nodes[1][3], nodes[1][4], nodes[2][8], nodes[2][9]]
    for (xa, ya), (xb, yb) in zip(path[:-1], path[1:]):
        b.append(f'<line x1="{xa:.0f}" y1="{ya:.0f}" x2="{xb:.0f}" y2="{yb:.0f}" stroke="{BLUE}" '
                 f'stroke-width="2.6"/>')
    for x, y in path[:-1]:
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5.5" fill="{BLUE}"/>')
    gx, gy = path[-1]
    b.append(f'<circle cx="{gx:.0f}" cy="{gy:.0f}" r="7" fill="{GOLD}" stroke="{GOLD_DARK}" '
             f'stroke-width="1.5"/>')
    ex, ey = path[0]
    b.append(T(ex, ey - 12, "enter", 12.5, BLUE, "middle", 700))
    mx, my = (path[1][0] + path[2][0]) / 2, (path[1][1] + path[2][1]) / 2
    b.append(T(mx + 10, my + 4, "drop a layer", 12.5, BLUE, "start", 700))
    b.append(T(gx, gy + 24, "closest found", 12.5, GOLD_DARK, "middle", 700))
    b.append(T(x0 + 157, 300, "efSearch = candidates kept on the walk", 14.5, INK, "middle", 700))
    return _svg(W, H, "".join(b))


def two_recalls() -> str:
    W, H = 620, 250
    b = []
    b.append(f'<circle cx="230" cy="112" r="92" fill="{PAPER}" stroke="{MUTED}" stroke-width="2"/>')
    b.append(f'<circle cx="345" cy="112" r="92" fill="{BLUE_SOFT}" fill-opacity="0.55" '
             f'stroke="{BLUE}" stroke-width="2"/>')
    b.append(T(170, 14, "exact top-K", 15, INK2, "middle", 700))
    b.append(T(410, 14, "ANN top-K", 15, BLUE, "middle", 700))
    rng = np.random.default_rng(4)
    for x, y in _points(rng, 9, 265, 310, 60, 165):
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4.5" fill="{INK2}"/>')
    for x, y in _points(rng, 4, 175, 225, 135, 170):
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4.5" fill="{MUTED}"/>')
    for x, y in _points(rng, 5, 360, 405, 70, 160):
        b.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4.5" fill="{BLUE}"/>')
    b.append(poster(165, 92, 20, 30, gold=True))
    b.append(T(287, 236, "ANN recall = overlap ÷ K", 15, INK, "middle", 700))
    b.append(T(70, 112, "lost by", 13.5, BAD, "end", 700))
    b.append(T(70, 129, "the index", 13.5, BAD, "end", 700))
    b.append(arrow(76, 116, 158, 108, "bad", 1.6))
    b.append(T(452, 175, "retrieval recall asks only:", 13.5, INK2))
    b.append(T(452, 193, "is the gold poster in here?", 13.5, INK2))
    return _svg(W, H, "".join(b))


# ------------------------------------------------------------------------------------- act 4
def freshness() -> str:
    W, H = 640, 330
    b = []

    def index_box(x, y, w, h, n, seed, label):
        out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{PAPER}" '
               f'stroke="{INK2}" stroke-width="1.6"/>']
        rng = np.random.default_rng(seed)
        cols = n // 2
        for k in range(n):
            out.append(poster(x + 12 + (k % cols) * 22, y + 12 + (k // cols) * 32, 16, 24,
                              POSTER_TONES[rng.integers(9)]))
        out.append(T(x + w / 2, y + h + 20, label, 13.5, INK2, "middle"))
        return "".join(out)

    b.append(T(14, 30, "Stale", 16, BAD, weight=700))
    b.append(index_box(80, 24, 200, 78, 16, 1, "main index, built before the release"))
    b.append(poster(340, 34, 30, 44, gold=True))
    b.append(f'<rect x="372" y="28" width="38" height="18" rx="9" fill="{INK}"/>')
    b.append(T(391, 41, "new", 12, "white", "middle", 700))
    b.append(T(430, 50, "vector ✓", 17, GOOD, weight=700))
    b.append(T(430, 74, "in the index ✗", 17, BAD, weight=700))
    b.append(f'<line x1="14" y1="152" x2="626" y2="152" stroke="{RULE}" stroke-width="1.5"/>')
    b.append(T(14, 190, "Fix", 16, GOOD, weight=700))
    b.append(index_box(80, 184, 200, 78, 16, 1, "main index"))
    b.append(f'<rect x="300" y="232" width="68" height="54" rx="10" fill="{GOLD_SOFT}" '
             f'stroke="{GOLD_DARK}" stroke-width="1.6"/>')
    b.append(poster(322, 243, 22, 32, gold=True))
    b.append(T(334, 304, "fresh index", 13.5, INK2, "middle"))
    b.append(arrow(282, 212, 408, 216, "muted", 2))
    b.append(arrow(370, 258, 408, 232, "gold", 2))
    for k in range(10):
        x = 416 + k * 20
        fresh = k >= 8
        b.append(f'<rect x="{x}" y="206" width="16" height="32" rx="3" fill="white" '
                 f'stroke="{GOLD_DARK if fresh else BLUE}" stroke-width="1.3"/>')
        b.append(poster(x + 1.5, 208, 13, 28, gold=fresh) if fresh else
                 poster(x + 1.5, 208, 13, 28, POSTER_TONES[k % 9]))
    b.append(T(515, 268, "top-K = main + a quota of fresh slots", 13.5, INK2, "middle"))
    return _svg(W, H, "".join(b))


# ------------------------------------------------------------------------------------ airbnb
def airbnb_problem() -> str:
    W, H = 660, 320
    b = []

    def panel(x0, active, n_cards, booked):
        out = [f'<rect x="{x0}" y="10" width="270" height="290" rx="14" fill="white" '
               f'stroke="{RULE}" stroke-width="1.6"/>',
               f'<rect x="{x0 + 16}" y="26" width="238" height="30" rx="15" fill="{PAPER}"/>',
               T(x0 + 32, 46, "Lisbon, 3 nights, 2 guests", 13, INK2)]
        chips = [("Pool", True), ("Parking", True), ("Entire home", False)]
        cx = x0 + 16
        for name, suggested in chips:
            w = 14 + len(name) * 7.4
            on = active and name == "Pool"
            fill = BLUE if on else ("white" if suggested else PAPER)
            stroke = BLUE if suggested else RULE
            out.append(f'<rect x="{cx}" y="68" width="{w:.0f}" height="26" rx="13" fill="{fill}" '
                       f'stroke="{stroke}" stroke-width="1.6"/>')
            out.append(T(cx + w / 2, 86, name, 12.5, "white" if on else (BLUE if suggested else INK2),
                         "middle", 700 if suggested else 400))
            cx += w + 8
        for k in range(n_cards):
            x = x0 + 16 + (k % 4) * 60
            y = 108 + (k // 4) * 62
            gold = booked and k == 1
            out.append(f'<rect x="{x}" y="{y}" width="52" height="52" rx="8" '
                       f'fill="{GOLD if gold else PAPER}" stroke="{GOLD_DARK if gold else RULE}" '
                       f'stroke-width="1.4"/>')
            out.append(f'<path d="M{x + 14},{y + 34} v-12 l12,-9 l12,9 v12 z" '
                       f'fill="{"white" if gold else GREY}"/>')
        return "".join(out)

    b.append(panel(10, False, 12, False))
    b.append(T(145, 316, "suggested filters (blue outline)", 13, INK2, "middle"))
    b.append(arrow(288, 160, 368, 160, "blue", 3))
    b.append(T(328, 146, "apply", 13.5, BLUE, "middle", 700))
    b.append(panel(380, True, 4, True))
    b.append(T(458, 184, "booked ✓", 15, GOLD_DARK, "middle", 700))
    b.append(T(515, 316, "fewer, better listings", 13, INK2, "middle"))
    return _svg(W, H, "".join(b))


def filter_objective() -> str:
    """Illustrative: popular filters are not the helpful ones. Rank by use × uplift."""
    W, H = 640, 250
    rows = [("Wifi", 0.60, 0.010), ("Pool", 0.25, 0.080), ("Pets allowed", 0.10, 0.050)]
    b = [T(150, 22, "P(use)", 14.5, INK2, "middle", 700),
         T(355, 22, "booking uplift", 14.5, INK2, "middle", 700),
         T(545, 22, "value g(F)", 14.5, GOLD_DARK, "middle", 700)]
    for i, (name, pu, up) in enumerate(rows):
        y = 50 + i * 58
        b.append(T(14, y + 20, name, 15, INK, weight=700))
        b.append(f'<rect x="110" y="{y + 4}" width="{pu * 140:.0f}" height="22" rx="4" '
                 f'fill="{GREY}"/>')
        b.append(T(258, y + 21, "×", 18, INK2, "middle"))
        b.append(f'<rect x="290" y="{y + 4}" width="{up * 1500:.0f}" height="22" rx="4" '
                 f'fill="{BLUE}"/>')
        b.append(T(470, y + 21, "=", 18, INK2, "middle"))
        v = pu * up
        b.append(f'<rect x="490" y="{y + 4}" width="{v * 5000:.0f}" height="22" rx="4" '
                 f'fill="{GOLD}"/>')
    b.append(T(14, 234, "Illustrative numbers. Ranked by use alone, Wifi wins; by value, Pool does.",
               13.5, INK2, italic=True))
    return _svg(W, H, "".join(b))

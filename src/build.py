"""Draw the figures of the profile README as self-contained, animated SVGs.

    python src/build.py            # every figure (light/dark x desktop/mobile)
    python src/build.py skills     # only this one

Fonts are subset and embedded, so the files load nothing from the network.
"""
import base64
import io
import json
import pathlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import lru_cache
from html import escape

import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

SRC = pathlib.Path(__file__).parent
OUT = SRC.parent / "assets"

# bead_*: fill of tiles without a brand colour, on: what sits on top of them
THEMES = {
    "light": dict(bg="#ffffff", ink="#14181f", sub="#57606a", hair="#d5dbe1",
                  psy="#d94a1e", eng="#4348d0", data="#17a89a",
                  bead_psy="#c4400f", bead_eng="#4348d0", bead_data="#0b7a70", bead_ink="#14181f", on="#ffffff"),
    "dark": dict(bg="#0d1117", ink="#e9eef4", sub="#9aa4af", hair="#30363d",
                 psy="#e8653a", eng="#7088fb", data="#16b0a6",
                 bead_psy="#f58a63", bead_eng="#93a5ff", bead_data="#3ccabf", bead_ink="#e9eef4", on="#0d1117"),
}


# ---------------------------------------------------------------- type
@lru_cache(None)
def font_bytes(weight):
    font = TTFont(SRC / "fonts" / "SofiaSans.ttf")
    latin = subset.Subsetter(subset.Options(layout_features=["kern", "liga"]))
    latin.populate(unicodes=range(0x20, 0x180))  # drop the rest first, instancing is slow
    latin.subset(font)
    buf = io.BytesIO()
    instancer.instantiateVariableFont(font, {"wght": weight}).save(buf)
    return buf.getvalue()


@lru_cache(None)
def metrics(weight):
    font = TTFont(io.BytesIO(font_bytes(weight)))
    return font.getBestCmap(), font["hmtx"], font["head"].unitsPerEm


def width(text, size, weight=400):
    cmap, hmtx, upm = metrics(weight)
    return sum(hmtx[cmap[ord(c)]][0] for c in text) * size / upm


def font_face(weight, chars):
    options = subset.Options(flavor="woff2", layout_features=["kern", "liga"], notdef_outline=True)
    font = TTFont(io.BytesIO(font_bytes(weight)))
    sub = subset.Subsetter(options)
    sub.populate(text="".join(sorted(chars)) + " ")
    sub.subset(font)
    font.flavor = "woff2"
    buf = io.BytesIO()
    font.save(buf)
    data = base64.b64encode(buf.getvalue()).decode()
    return f"@font-face{{font-family:S;font-weight:{weight};src:url(data:font/woff2;base64,{data}) format('woff2')}}"


# ---------------------------------------------------------------- svg canvas
class Svg:
    def __init__(self, w, h, theme, title):
        self.w, self.h, self.c, self.title = w, h, THEMES[theme], title
        self.body, self.css, self.chars = [], [], {}

    def add(self, markup):
        self.body.append(markup)

    def text(self, x, y, s, size=14, weight=400, fill="ink", anchor="start", halo=False, attrs=""):
        self.chars.setdefault(weight, set()).update(s)
        stroke = (f' stroke="{self.c["bg"]}" stroke-width="{4 if halo is True else halo}"'
                  ' stroke-linejoin="round" paint-order="stroke"') if halo else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{self.c.get(fill, fill)}" text-anchor="{anchor}"{stroke} {attrs}>{escape(s)}</text>')

    def save(self, name):
        faces = "".join(font_face(w, c) for w, c in sorted(self.chars.items()))
        css = (faces + "text{font-family:S,'Helvetica Neue',Arial,sans-serif}" + "".join(self.css)
               + "@media(prefers-reduced-motion:reduce){*{animation:none!important}}")
        (OUT / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}" role="img"><title>{escape(self.title)}</title><style>{css}</style>'
            + "".join(self.body) + "</svg>", encoding="utf-8")


# ---------------------------------------------------------------- 1 · hello: an inkblot that keeps changing its mind
GRID = np.stack(np.meshgrid(np.arange(-200, 200, 2.0), np.arange(-200, 200, 2.0)), -1)


def polygon(points, xy):
    """Even-odd test for a closed Catmull-Rom curve through points."""
    p, curve = np.array(points, float), []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        curve.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    q = np.concatenate(curve)
    x, y, inside = xy[..., 0], xy[..., 1], np.zeros(xy.shape[:2], bool)
    for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def disc(x, y, r, xy=GRID):
    return np.hypot(xy[..., 0] - x, xy[..., 1] - y) < r


def block(x0, y0, x1, y1, r, xy=GRID):
    dx = np.maximum(np.abs(xy[..., 0] - (x0 + x1) / 2) - (x1 - x0) / 2 + r, 0)
    dy = np.maximum(np.abs(xy[..., 1] - (y0 + y1) / 2) - (y1 - y0) / 2 + r, 0)
    return np.hypot(dx, dy) < r


def any_of(masks):
    return np.logical_or.reduce(list(masks))


def inkblot():
    """Mirrored like a folded sheet of paper, with a ragged edge."""
    m = GRID.copy()
    m[..., 0] = np.abs(m[..., 0])
    ragged = m.copy()
    x, y = m[..., 0], m[..., 1]
    ragged[..., 0] += 5 * np.sin(y / 9 + 1) + 4 * np.sin(x / 7 + y / 13)
    ragged[..., 1] += 5 * np.sin(x / 8) + 4 * np.sin(y / 6 - x / 15 + 2)
    ragged[..., 0] = np.where(x < 14, x, ragged[..., 0])
    upper = polygon([(0, -46), (34, -74), (70, -128), (122, -168), (172, -158), (184, -112), (160, -76),
                     (166, -46), (128, -14), (80, 2), (0, 6)], ragged)
    lower = polygon([(0, -6), (54, 10), (104, 14), (138, 44), (134, 88), (104, 116), (82, 104), (66, 146),
                     (38, 120), (20, 78), (0, 66)], ragged)
    body = any_of([polygon([(0, -112), (9, -96), (12, -40), (14, 40), (9, 120), (0, 168)], m), disc(0, -106, 12, m)])
    holes = any_of([disc(104, -94, 16, m), disc(132, -58, 9, m), disc(74, 56, 13, m), disc(36, -34, 9, m), disc(100, 84, 6, m)])
    return (upper | lower) & ~holes | body


# feelers and splatter, too fine for the packing: x, y, radius of the right half
SPLATTER = [(7, -120, 7), (11, -129, 7), (16, -138, 7), (21, -146, 7), (27, -154, 7), (34, -161, 7.5), (43, -167, 10),
            (190, -40, 7), (178, 4, 10), (194, 22, 6), (166, 118, 9), (150, 142, 6), (108, 152, 7.5), (26, 178, 6)]


def cloud():
    return any_of([disc(-112, 26, 52), disc(-52, -28, 72), disc(42, -44, 84), disc(118, 18, 60),
                   block(-140, 10, 150, 78, 34), disc(-84, 122, 10), disc(-28, 146, 10), disc(28, 122, 10), disc(84, 146, 10)])


def chart():
    tops = [70, 26, 44, -34, -92]
    bars = [block(-176 + 76 * i, top, -128 + 76 * i, 150, 10) for i, top in enumerate(tops)]
    return any_of(bars + [disc(-152 + 76 * i, top - 40, 13) for i, top in enumerate(tops)])


def bubble():
    talk = any_of([block(-166, -128, 166, 78, 78), polygon([(-96, 50), (-104, 100), (-134, 142), (-70, 124), (-20, 70)], GRID)])
    return talk & ~any_of(disc(x, -25, 21) for x in (-76, 0, 76))


COUNT = 144


def pack(mask, count):
    """Fill a mask with inscribed circles: big ones first, then whatever is still bare."""
    mask = mask.copy()
    mask[[0, -1]] = mask[:, [0, -1]] = False
    room = np.minimum(distance_transform_edt(mask) * 2, 30)
    bare, out = mask.copy(), []
    while len(out) < count:
        score = room * bare
        if score.max() < 3:  # shape is full: let the rest hide inside it
            i, j = np.unravel_index(np.argsort(-room, None)[len(out) * 37 % 900], room.shape)
            out.append((*GRID[i, j], room[i, j] * .6))
            continue
        i, j = np.unravel_index(score.argmax(), score.shape)
        x, y, r = *GRID[i, j], room[i, j]
        out.append((x, y, r + 1.5))
        bare &= ~disc(x, y, r * .9)
    return out


@lru_cache(None)
def droplets(shape):
    if shape is not inkblot:
        return np.array(pack(shape(), COUNT))
    half = shape()
    half[:, GRID[0, :, 0] < -8] = False  # pack one side, then fold the paper
    right = np.array(pack(half, COUNT // 2 - len(SPLATTER)) + SPLATTER)
    return np.concatenate([right, right * [-1, 1, 1]])


@lru_cache(None)
def morph():
    """Pair the droplets of consecutive shapes so that the ink travels as little as possible."""
    states = [droplets(inkblot)]
    for shape in (cloud, chart, bubble):
        target = droplets(shape)
        cost = ((states[-1][:, None, :2] - target[None, :, :2]) ** 2).sum(-1)
        states.append(target[linear_sum_assignment(cost)[1]])
    return np.stack(states, 1)


FRAMES = [  # line, detail
    ("I started with psychology.", "A degree full of statistics, and a thesis|built on regression models."),
    ("Then I went to the cloud.", "Computer science degree, and backend|and cloud engineering at Deloitte."),
    ("Now I look for patterns.", "Data science master's student,|working with data and AI."),
    ("And I can explain them.", "In German, Turkish or English."),
]
STAY = 6.0  # seconds per shape


def hello(theme, mobile):
    W, H = (390, 632) if mobile else (840, 424)
    svg = Svg(W, H, theme, "Hi, I am Melisa Cihan. An inkblot turns into a cloud, a chart and a speech bubble")
    total, c = STAY * len(FRAMES), svg.c
    cx, cy, k = (195, 296, .86) if mobile else (640, 200, .98)
    rng = np.random.default_rng(5)

    svg.css.append(
        f".d{{animation-duration:{total}s;animation-iteration-count:infinite;animation-timing-function:cubic-bezier(.7,0,.2,1)}}"
        f".f{{opacity:0;animation:f {total}s infinite}}.f0{{opacity:1}}"
        "@keyframes f{0%{opacity:0;transform:translateY(8px)}2.5%,21.5%{opacity:1;transform:none}23.5%,100%{opacity:0;transform:none}}"
        f"@keyframes ink{{0%,19%{{fill:{c['psy']}}}25%,44%{{fill:{c['eng']}}}50%,69%{{fill:{c['data']}}}75%,94%{{fill:{c['ink']}}}100%{{fill:{c['psy']}}}}}"
        f".ink{{fill:{c['psy']};animation:ink {total}s infinite}}")
    svg.add('<defs><filter id="g" x="-10%" y="-10%" width="120%" height="120%" color-interpolation-filters="sRGB">'
            '<feGaussianBlur stdDeviation="4"/><feColorMatrix values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 20 -9" result="ink"/>'
            '<feGaussianBlur in="ink" stdDeviation="9"/><feComponentTransfer><feFuncA type="linear" slope=".5"/></feComponentTransfer>'
            '<feComposite in2="ink" operator="in" result="core"/>'
            '<feColorMatrix in="ink" values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 .72 0" result="wash"/>'
            '<feMerge><feMergeNode in="wash"/><feMergeNode in="core"/></feMerge></filter></defs>')
    svg.add(f'<g transform="translate({cx} {cy}) scale({k})"><g class="ink" filter="url(#g)">')
    for n, states in enumerate(morph()):
        t = [f"translate({x:.0f}px,{y:.0f}px) scale({r / 10:.2f})" for x, y, r in states]
        lag = rng.uniform(0, 2.2)  # percent: droplets do not leave all at once
        steps = "".join(f"{25 * i + (lag if i else 0):.1f}%,{25 * i + 17 + lag:.1f}%{{transform:{t[i]}}}" for i in range(4))
        svg.css.append(f"@keyframes d{n}{{{steps}100%{{transform:{t[0]}}}}}")
        svg.add(f'<circle class="d" r="10" style="transform:{t[0]};animation-name:d{n}"/>')
    svg.add("</g></g>")

    x, anchor = (195, "middle") if mobile else (4, "start")
    name = 66 if mobile else 70
    top = 34 if mobile else 122
    svg.text(x - (0 if mobile else 4), top + (62 if mobile else 66), "Melisa Cihan", name, 850, anchor=anchor)
    svg.text(x, top - 6, "Hi, I am", 27, 600, anchor=anchor)
    for i, (line, detail) in enumerate(FRAMES):
        svg.add(f'<g class="f f{i}" style="animation-delay:{i * STAY:.0f}s">')
        if i == 0:  # only the inkblot asks
            svg.text(cx, cy + (188 if mobile else 212), "What do you see?", 15, 400, "sub", "middle")
        y = 546 if mobile else top + 122
        svg.text(x, y, line, 27, 600, anchor=anchor)
        for row, part in enumerate(detail.split("|")):
            svg.text(x, y + 30 + row * 24, part, 17.5, 400, "sub", anchor)
        svg.add("</g>")
    return svg


# ---------------------------------------------------------------- 2 · skills: one tile per skill, grouped like the CV
# label, icon ("lu-" = line icon for things without a logo), optional note
SKILLS = [
    ("Programming", "ink", [
        ("Python", "python"), ("SQL", "lu-database"), ("Java", "openjdk"), ("C#", "csharp"),
        ("R", "r"), ("JavaScript", "javascript"), ("TypeScript", "typescript")]),
    ("Data and ML", "data", [
        ("pandas", "pandas"), ("NumPy", "numpy"), ("scikit-learn", "scikitlearn"), ("HF Transformers", "huggingface"),
        ("Weights & Biases", "weightsandbiases"), ("FAISS", "lu-waypoints"), ("sentence-transformers", "lu-text-quote")]),
    ("AI and LLMs", "data", [
        ("Claude Code", "claudecode"), ("Gemini", "googlegemini"), ("ChatGPT", "openai"), ("Semantic search", "lu-search"),
        ("RAG workflows", "lu-library"), ("Prompting", "lu-message-square-code"), ("LLM annotation", "lu-highlighter"),
        ("Entity recognition", "lu-scan-text"), ("Reranking", "lu-arrow-down-wide-narrow"),
        ("Recommenders", "lu-thumbs-up"), ("Ranking evaluation", "lu-trophy")]),
    ("Data engineering", "eng", [
        ("Grafana", "grafana"), ("Dataiku", "dataiku"), ("Node-RED", "nodered"), ("ETL pipelines", "lu-workflow"),
        ("Star schemas", "lu-star"), ("ROLAP analysis", "lu-box"), ("Web scraping", "lu-globe"),
        ("Normalization", "lu-table-2"), ("Data quality", "lu-badge-check"), ("ydata-profiling", "lu-file-chart-column"), ("Visualization", "lu-chart-column")]),
    ("Frameworks", "eng", [
        (".NET", "dotnet"), ("FastAPI", "fastapi"), ("Angular", "angular"), ("Node.js", "nodedotjs"),
        ("Streamlit", "streamlit"), ("Bootstrap", "bootstrap"), ("Vaadin", "vaadin"), ("REST APIs", "lu-webhook")]),
    ("Cloud and DevOps", "eng", [
        ("Azure", "microsoftazure"), ("Azure DevOps", "azuredevops"), ("AWS", "amazonaws"), ("Google Cloud", "googlecloud"),
        ("Kubernetes, AKS", "kubernetes"), ("Docker", "docker"), ("Terraform", "terraform"), ("CI/CD", "lu-refresh-cw"),
        ("Git", "git"), ("GitHub", "github"), ("GitLab", "gitlab")]),
    ("Databases and tools", "eng", [
        ("PostgreSQL", "postgresql"), ("InfluxDB", "influxdb"), ("Jupyter", "jupyter"), ("Label Studio", "lu-tags")]),
    ("Languages", "psy", [("German", "DE", "native"), ("Turkish", "TR", "native"), ("English", "EN", "C1")]),
]
BRAND = json.loads((SRC / "icons" / "colors.json").read_text())


def luminance(color):
    v = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    v = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in v]
    return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]


def contrast(a, b):
    a, b = sorted((luminance(a), luminance(b)), reverse=True)
    return (a + .05) / (b + .05)


def icon(svg, name, x, y, size, color):
    raw = (SRC / "icons" / f"{name}.svg").read_text()
    inner = re.sub(r"<title>.*?</title>|\s*\n\s*", "", raw[raw.index(">", raw.index("<svg")) + 1:raw.rindex("</svg>")])
    paint = (f'fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"'
             if name.startswith("lu-") else f'fill="{color}"')
    svg.add(f'<g transform="translate({x:.1f} {y:.1f}) scale({size / 24:.3f})" {paint}>{inner}</g>')


def skills(theme, mobile):
    W, cols, x0 = (390, 2, 6) if mobile else (840, 4, 164)
    pitch, tile, gap = 42, 30, 26
    pitch_x = (W - x0) / cols
    rows = [-(-len(group) // cols) for *_, group in SKILLS]
    head = 34 if mobile else 0
    H = sum(rows) * pitch + (gap + head) * len(SKILLS) - gap + 8
    svg = Svg(W, H, theme, "Skills: " + "; ".join(f"{t}: {', '.join(i[0] for i in g)}" for t, _, g in SKILLS))
    c = svg.c
    # every few seconds a ripple runs down the page and turns each tile into a drop of ink for a moment
    svg.css.append("@keyframes drop{0%,9%,100%{transform:none;rx:8px}4%{transform:scale(1.2);rx:15px}}"
                   ".t{transform-box:fill-box;transform-origin:center;animation:drop 11s ease-in-out infinite}")
    y, step = 4, 0
    for n, ((title, kind, group), count) in enumerate(zip(SKILLS, rows)):
        if n:
            svg.add(f'<path d="M0 {y - gap / 2 - 2:.1f}H{W}" stroke="{c["hair"]}"/>')
        svg.text(x0 if mobile else 0, y + 20.5, title, 17 if mobile else 16.5, 600)
        y += head
        for i, (label, glyph, *note) in enumerate(group):
            col, row = i % cols, i // cols
            x, ty = x0 + col * pitch_x, y + row * pitch
            fill = BRAND.get(glyph, c[f"bead_{kind}"])
            paint = "#ffffff" if contrast(fill, "#ffffff") > 2.1 else "#14181f"
            if glyph not in BRAND:
                paint = c["on"]
            elif theme == "dark" and contrast(fill, c["bg"]) < 1.7:  # near-black logos on a dark page: swap tile and logo
                fill, paint = "#e9eef4", fill
            wait = (step + row) * .22 + col * .12
            svg.add(f'<rect class="t" style="animation-delay:{wait:.2f}s" x="{x:.1f}" y="{ty}" width="{tile}" height="{tile}" rx="8" fill="{fill}"/>')
            if len(glyph) == 2 and glyph.isupper():
                svg.text(x + tile / 2, ty + 20.5, glyph, 15, 850, paint, "middle")
            else:
                icon(svg, glyph, x + 6, ty + 6, 18, paint)
            svg.text(x + tile + 10, ty + 20.5, label, 15.5)
            if note:
                svg.text(x + tile + 10 + width(label + "  ", 15.5), ty + 20.5, note[0], 15.5, 400, "sub")
        y += count * pitch + gap
        step += count
    return svg


# ---------------------------------------------------------------- 3 · activity: the contribution calendar
GREENS = {"light": ["#ebedf0", "#9be9a8", "#40c463", "#30a14e", "#216e39"],
          "dark": ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]}
LANGUAGE_INK = {"Python": "data", "TypeScript": "eng", "Java": "psy"}  # everything else is grey


def activity(theme, mobile):
    data = json.loads((SRC / "data" / "activity.json").read_text())
    W, H = (390, 340) if mobile else (840, 258)
    svg = Svg(W, H, theme, f"{data['total']} contributions on GitHub in the last year")
    c = svg.c
    svg.text(-2 if not mobile else 4, 58, f"{data['total']:,}", 72, 850)
    svg.text(0 if not mobile else 6, 86, "contributions in the last year", 16, 400, "sub")

    # languages: one bar, split by the amount of code in my own public repositories
    x0, x1, y = (6, 384, 120) if mobile else (410, 836, 24)
    total = sum(data["languages"].values())
    top = [(n, v / total, c[LANGUAGE_INK[n]]) for n, v in data["languages"].items() if n in LANGUAGE_INK]
    top.append(("Other", 1 - sum(v for _, v, _ in top), c["sub"]))
    if not mobile:
        svg.text(x0, y - 8, "Code in my repositories", 15, 600)
    at, lx = x0, x0
    for name, share, fill in top:
        w = share * (x1 - x0)
        svg.add(f'<rect x="{at:.1f}" y="{y + 6}" width="{max(w - 2, 2):.1f}" height="14" rx="4" fill="{fill}"/>')
        at += w
        label = f"{name} {share * 100:.0f}%"
        svg.add(f'<circle cx="{lx + 5:.1f}" cy="{y + 41}" r="5" fill="{fill}"/>')
        svg.text(lx + 15, y + 46, label, 14 if mobile else 15)
        lx += 15 + width(label, 14 if mobile else 15) + (12 if mobile else 20)

    weeks = data["weeks"][-24:] if mobile else data["weeks"]
    left, y0 = (34, 208) if mobile else (32, 128)
    pitch = (W - left - 4) / len(weeks)
    size = pitch - 3
    svg.css.append("@keyframes glow{0%,7%,100%{transform:none}3.5%{transform:scale(1.22)}}"
                   ".w{transform-box:fill-box;transform-origin:center;animation:glow 10s ease-in-out infinite}")
    for j, name in ((1, "Mon"), (3, "Wed"), (5, "Fri")):
        svg.text(left - 7, y0 + j * pitch + size - 1, name, 12, 400, "sub", "end")
    month = None
    for i, week in enumerate(weeks):
        x, first = left + i * pitch, week[0][0]
        if first[5:7] != month:
            if (month is not None or i == 0 and first[8:] < "15") and i < len(weeks) - 2:
                name = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[int(first[5:7]) - 1]
                svg.text(x, y0 - 8, name, 12, 400, "sub")
            month = first[5:7]
        for day, _, level in week:
            j = date.fromisoformat(day).isoweekday() % 7
            wave = f' class="w" style="animation-delay:{(i + j) * .05:.2f}s"' if level else ""
            svg.add(f'<rect{wave} x="{x:.1f}" y="{y0 + j * pitch:.1f}" width="{size:.1f}" height="{size:.1f}" rx="2.5" '
                    f'fill="{GREENS[theme][level]}"/>')
    x, y = W - 4, y0 + 7 * pitch + 14
    svg.text(x, y, "More", 12, 400, "sub", "end")
    x -= width("More", 12) + 6
    for color in reversed(GREENS[theme]):
        x -= size
        svg.add(f'<rect x="{x:.1f}" y="{y - size + 1:.1f}" width="{size:.1f}" height="{size:.1f}" rx="2.5" fill="{color}"/>')
        x -= 3
    svg.text(x - 3, y, "Less", 12, 400, "sub", "end")
    return svg


# ---------------------------------------------------------------- 4 · selected projects: one card per pinned repository
def card(svg, x, y, title, line, languages, big=False):
    """Frame plus the text block, whose first baseline sits at x, y."""
    svg.add(f'<rect x="1" y="1" width="{svg.w - 2}" height="{svg.h - 2}" rx="14" fill="none" stroke="{svg.c["hair"]}" stroke-width="1.5"/>')
    svg.text(x, y, title, 34 if big else 19, 850)
    y += 8 if big else 0
    svg.text(x, y + 24, line, 18 if big else 15.5, 400, "sub")
    y += 4 if big else 0
    for name in languages:
        svg.add(f'<circle cx="{x + 5:.1f}" cy="{y + 48}" r="5" fill="{svg.c[LANGUAGE_INK[name]]}"/>')
        svg.text(x + 16, y + 53, name, 14)
        x += 16 + width(name, 14) + 18


def mix(a, b, t):
    a, b = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(a, b))


def project_rentcheck(theme, mobile):
    """A scanner crosses Berlin and shades each district by its share of flats over the limit."""
    districts = json.loads((SRC / "data" / "districts.json").read_text())["districts"]
    W, H, ox, oy, mw = (390, 418, 38, 22, 314) if mobile else (840, 300, 474, 20, 316)
    svg = Svg(W, H, theme, "RentCheck Berlin")
    if mobile:
        card(svg, 22, 340, "RentCheck Berlin", "Where Berlin rents break the legal limit", ["Python", "TypeScript"])
    else:
        card(svg, 36, 134, "RentCheck Berlin", "Where Berlin rents break the legal limit", ["Python", "TypeScript"], big=True)
    points = [p for d in districts for ring in d["rings"] for p in ring]
    west, east = min(p[0] for p in points), max(p[0] for p in points)
    south, north = min(p[1] for p in points), max(p[1] for p in points)
    k = mw / (east - west)
    low, high = min(d["share"] for d in districts), max(d["share"] for d in districts)
    pale, deep = ("#d3efec", "#0a6f66") if theme == "light" else ("#123c3b", "#4fdccf")
    c, T = svg.c, 10
    empty = "#eef1f4" if theme == "light" else "#1a2029"
    for i, d in enumerate(districts):
        path = "".join("M" + "L".join(f"{ox + (x - west) * k:.1f} {oy + (north - y) * k:.1f}" for x, y in ring) + "Z" for ring in d["rings"])
        fill = mix(pale, deep, (d["share"] - low) / (high - low))
        hit = 6 + (d["label"][0] - west) / (east - west) * 26  # when the scanner passes the district
        svg.css.append(f"@keyframes z{i}{{0%,{hit:.1f}%{{fill:{empty}}}{hit + 5:.1f}%,92%{{fill:{fill}}}98%,100%{{fill:{empty}}}}}"
                       f".z{i}{{fill:{fill};animation:z{i} {T}s linear infinite}}")
        svg.add(f'<path class="z{i}" d="{path}" stroke="{c["bg"]}" stroke-width="2" stroke-linejoin="round"/>')
    mh = (north - south) * k
    svg.css.append(f"@keyframes scan{{0%,4%{{transform:none;opacity:0}}6%{{transform:none;opacity:1}}32%{{transform:translateX({mw}px);opacity:1}}"
                   f"35%,100%{{transform:translateX({mw}px);opacity:0}}}}.scan{{opacity:0;animation:scan {T}s linear infinite}}")
    svg.add(f'<path class="scan" d="M{ox} {oy - 6}V{oy + mh + 6:.0f}" stroke="{c["psy"]}" stroke-width="3" stroke-linecap="round"/>')
    return svg


def project_books(theme, mobile):
    """A lens slides along the shelf and the matching books step forward."""
    svg = Svg(415, 226, theme, "Semantic Book Recommender")
    card(svg, 22, 154, "Semantic Book Recommender", "Finds books by meaning, not by keywords", ["Python", "TypeScript"])
    c, T, rng = svg.c, 9, np.random.default_rng(8)
    x, floor, match = 26, 118, {3: "psy", 8: "eng", 12: "data", 16: "psy"}
    n = 0
    while x < 384:
        w, h = int(rng.integers(13, 21)), int(rng.integers(50, 76))
        w = min(w, 390 - x)
        kind = match.get(n)
        band = f'<path d="M{x + 3} {floor - h + 10}h{w - 6}M{x + 3} {floor - 12}h{w - 6}" stroke="{c["bg"]}" stroke-width="2" opacity=".8"/>'
        if kind:
            hit = 8 + (x - 26) / 358 * 44
            svg.css.append(f"@keyframes k{n}{{0%,{hit - 1:.1f}%{{transform:none;fill:{c['hair']}}}{hit + 5:.1f}%,88%{{transform:translateY(-16px);fill:{c[kind]}}}"
                           f"95%,100%{{transform:none;fill:{c['hair']}}}}}.k{n}{{fill:{c[kind]};transform:translateY(-16px);animation:k{n} {T}s cubic-bezier(.4,0,.2,1.3) infinite}}")
            svg.add(f'<g class="k{n}"><rect x="{x}" y="{floor - h}" width="{w}" height="{h}" rx="3"/>{band}</g>')
        else:
            svg.add(f'<rect x="{x}" y="{floor - h}" width="{w}" height="{h}" rx="3" fill="{c["hair"]}"/>{band}')
        x, n = x + w + 3, n + 1
    svg.add(f'<path d="M20 {floor + 3}H395" stroke="{c["ink"]}" stroke-width="4" stroke-linecap="round"/>')
    svg.css.append(f"@keyframes lens{{0%,6%{{transform:none;opacity:0}}8%{{transform:none;opacity:1}}52%{{transform:translateX(352px);opacity:1}}"
                   f"56%,100%{{transform:translateX(352px);opacity:0}}}}.lens{{opacity:0;animation:lens {T}s linear infinite}}")
    svg.add(f'<g class="lens" fill="none" stroke="{c["ink"]}" stroke-width="4" stroke-linecap="round"><circle cx="32" cy="78" r="17"/><path d="M44 91l11 12"/></g>')
    return svg


def project_excel(theme, mobile):
    """Mixed cells sort themselves into two linked tables."""
    svg = Svg(415, 226, theme, "Automated Excel Data Model Tool")
    card(svg, 22, 154, "Excel Data Model Tool", "Turns messy spreadsheets into SQL tables", ["Java"])
    c, size, pitch = svg.c, 22, 27
    mixed = ["psy", "data", "eng", "data", "eng", "psy", "eng", "psy", "data", "psy", "data", "eng"]
    homes = {"psy": 232, "eng": 232 + pitch, "data": 336}  # two tables: two columns, and one column next to it
    seen = dict.fromkeys(homes, 0)
    svg.add(f'<path d="M{232 + 2 * pitch + 2} 37H{330}" stroke="{c["ink"]}" stroke-width="2"/>')
    for x, w in ((232, 2 * pitch - 5), (336, size)):
        svg.add(f'<rect x="{x}" y="14" width="{w}" height="6" rx="3" fill="{c["ink"]}"/>')
    for i, kind in enumerate(mixed):
        x, y = 24 + i % 4 * pitch, 26 + i // 4 * pitch
        svg.add(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="5" fill="{c[kind]}" opacity=".28"/>')
        tx, ty = homes[kind], 26 + seen[kind] * (pitch - 3)
        seen[kind] += 1
        go = 6 + i * 2.2
        away = f"transform:translate({x - tx}px,{y - ty}px)"
        svg.css.append(f"@keyframes m{i}{{0%,{go:.1f}%{{{away}}}{go + 14:.1f}%,90%{{transform:none;opacity:1}}94%{{transform:none;opacity:0}}"
                       f"95%{{{away};opacity:0}}100%{{{away};opacity:1}}}}.m{i}{{animation:m{i} 9s cubic-bezier(.6,0,.2,1) infinite}}")
        svg.add(f'<rect class="m{i}" x="{tx}" y="{ty}" width="{size}" height="{size - 3}" rx="5" fill="{c[kind]}"/>')
    return svg


# ---------------------------------------------------------------- 5 · scholarships
def scholarships(theme, mobile):
    items = [("Friedrich Naumann Foundation", "2026 to 2027", "award", "psy"),
             ("Deutschlandstipendium", "Amazon, 2024 to 2026", "graduation-cap", "eng"),
             ("Deutschlandstipendium", "Deutsche Bank, 2023 to 2024", "landmark", "data")]
    W, H = (390, 196) if mobile else (840, 66)
    svg = Svg(W, H, theme, "Scholarships")
    x = 4
    for i, (name, detail, glyph, kind) in enumerate(items):
        y = 6 + 64 * i if mobile else 8
        svg.add(f'<circle cx="{x + 24}" cy="{y + 24}" r="24" fill="{svg.c["bead_" + kind]}"/>')
        icon(svg, f"lu-{glyph}", x + 12, y + 12, 24, svg.c["on"])
        svg.text(x + 60, y + 20, name, 16.5, 600)
        svg.text(x + 60, y + 41, detail, 15, 400, "sub")
        if not mobile:
            x += 306 if i == 0 else 262
    return svg


FIGURES = {"hello": hello, "skills": skills, "activity": activity, "scholarships": scholarships,
           "project-rentcheck": project_rentcheck, "project-books": project_books, "project-excel": project_excel}


ONE_SIZE = {"project-books", "project-excel"}  # narrow enough for phones as they are


def build(job):
    name, mobile = job
    done = []
    for theme in THEMES:  # both themes share fonts and label placement
        file = f"{name}-{theme}{'-mobile' if mobile else ''}"
        FIGURES[name](theme, mobile).save(file)
        done.append((file, (OUT / f"{file}.svg").stat().st_size))
    return done


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(FIGURES)
    with ProcessPoolExecutor(4) as pool:
        for done in pool.map(build, [(n, m) for n in names for m in ((False,) if n in ONE_SIZE else (False, True))]):
            for file, size in done:
                print(f"{file:28}{size / 1024:6.0f} KB")

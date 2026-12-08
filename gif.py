"""Render one of the model's wins from results/eval.json as a GIF in assets/.

usage: uv run gif.py weights/c4.pt                       (strongest opponent: the perfect solver)
       uv run gif.py weights/c4.pt --vs "depth 8"        (any opponent name in results/eval.json)
"""
import argparse
import json
import re

import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont

from c4 import ROOT, encode, legal
from evaluate import load_model

S = 2  # supersampling
WIDTH, HEIGHT = 1080, 1350
BG, BOARD, INK, WHITE = "#f4f1ff", "#6c4cf5", "#141414", "#ffffff"
MODEL, LIME, GRID, MUTED = "#ff6b4a", "#c6f432", "#e4e0f2", "#5b5670"
M = 64
CARD_Y0, CARD_Y1, CARD_W = 56, 220, 406
CELL, DISC, PAD = 108, 42, 20  # cell pitch, hole radius, board rim
BX0, BY0 = (WIDTH - 7 * CELL - 2 * PAD) // 2, 268
BX1, BY1 = BX0 + 7 * CELL + 2 * PAD, BY0 + 6 * CELL + 2 * PAD
CHART = (M, 1004, WIDTH - M, 1294)


def font(size, bold=True):
    try:
        f = ImageFont.truetype("bahnschrift.ttf", size * S)
        f.set_variation_by_name("Bold" if bold else "Regular")
        return f
    except (OSError, ValueError):
        pass
    for name in (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, size * S)
        except OSError:
            pass
    return ImageFont.load_default(size * S)


def sc(*v):
    return [x * S for x in v]


def text_w(d, s, f):
    return d.textlength(s, font=f) / S


def text_at(d, x, cy, s, f, fill=INK, align="l"):
    """Draw s vertically centred on cy, aligned l/c/r on x."""
    l, t, r, b = d.textbbox((0, 0), s, font=f)
    shift = {"l": 0, "c": (r - l) / 2, "r": r - l}[align]
    d.text((x * S - l - shift, cy * S - (t + b) / 2), s, font=f, fill=fill)


def box(d, x0, y0, x1, y1, fill, shadow=8, width=4, radius=16):
    if shadow:
        d.rounded_rectangle(sc(x0 + shadow, y0 + shadow, x1 + shadow, y1 + shadow), radius=radius * S, fill=INK)
    d.rounded_rectangle(sc(x0, y0, x1, y1), radius=radius * S, fill=fill, outline=INK, width=width * S)


def disc(d, cx, cy, fill, r):
    d.ellipse(sc(cx - r, cy - r, cx + r, cy + r), fill=fill, outline=INK, width=3 * S)


def pill(d, x, y0, label, fill, right=False):
    f = font(17)
    w = text_w(d, label, f) + 30
    x0 = x - w if right else x
    box(d, x0, y0, x0 + w, y0 + 34, fill, shadow=3 if right else 0, width=3, radius=17)
    text_at(d, x0 + w / 2, y0 + 17, label, f, align="c")


def blend(a, b, t):
    a, b = ImageColor.getrgb(a), ImageColor.getrgb(b)
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


_FACE = []


def board_face():
    if not _FACE:
        face = Image.new("RGBA", sc(WIDTH, HEIGHT), (0, 0, 0, 0))
        d = ImageDraw.Draw(face)
        d.rounded_rectangle(sc(BX0, BY0, BX1, BY1), radius=26 * S, fill=BOARD, outline=INK, width=5 * S)
        for c in range(7):
            for r in range(6):
                cx, cy = cell_xy(c, r)
                d.ellipse(sc(cx - DISC, cy - DISC, cx + DISC, cy + DISC), fill=(0, 0, 0, 0))
                d.ellipse(sc(cx - DISC, cy - DISC, cx + DISC, cy + DISC), outline=INK, width=3 * S)
        _FACE.append(face)
    return _FACE[0]


def cell_xy(c, r):
    return BX0 + PAD + c * CELL + CELL // 2, BY0 + PAD + (5 - r) * CELL + CELL // 2


def card(d, x0, name, sub, tag, color, active, dy=0):
    x1, y0 = x0 + CARD_W, CARD_Y0 + dy
    box(d, x0, y0, x1, CARD_Y1 + dy, WHITE)
    disc(d, x0 + 42, y0 + 46, color, 17)
    text_at(d, x0 + 74, y0 + 46, name, font(30))
    text_at(d, x0 + 74, y0 + 80, sub, font(19, bold=False), fill=MUTED)
    pill(d, x0 + 25, y0 + 110, tag, BG)
    if active:
        pill(d, x1 - 25, y0 + 110, "TO MOVE", LIME, right=True)


def vs_badge(img, scale):
    if scale < 0.2:
        return
    b = Image.new("RGBA", sc(112, 112), (0, 0, 0, 0))
    d = ImageDraw.Draw(b)
    d.ellipse(sc(10, 10, 106, 106), fill=INK)
    d.ellipse(sc(4, 4, 100, 100), fill=LIME, outline=INK, width=4 * S)
    text_at(d, 52, 52, "VS", font(34), align="c")
    size = max(1, int(112 * S * scale))
    b = b.resize((size, size), Image.LANCZOS)
    cx, cy = (WIDTH // 2 + 3) * S, ((CARD_Y0 + CARD_Y1) // 2 + 3) * S
    img.paste(b, (cx - size // 2, cy - size // 2), b)


def chart(d, dist, pick, status, dy):
    x0, y0, x1, y1 = CHART
    y0, y1 = y0 + dy, y1 + dy
    box(d, x0, y0, x1, y1, WHITE)
    f = font(22)
    text_at(d, x0 + 28, y0 + 38, "WHERE IT WANTS TO PLAY", f)
    text_at(d, x1 - 28, y0 + 38, status, f, fill=MUTED, align="r")
    top, base = y0 + 104, y1 - 32
    for frac in (0.5, 1):
        y = base - (base - top) * frac
        d.line(sc(x0 + 28, y, x1 - 28, y), fill=GRID, width=2 * S)
    d.line(sc(x0 + 28, base, x1 - 28, base), fill=INK, width=3 * S)
    if dist is None:
        return
    for c in range(7):
        cx, p = cell_xy(c, 0)[0], dist[c]
        if p is None:
            text_at(d, cx, base - 18, "full", font(17, bold=False), fill=MUTED, align="c")
            continue
        h = (base - top) * p
        if h >= 3:
            d.rounded_rectangle(sc(cx - 30, base - h, cx + 30, base), radius=5 * S,
                                fill=MODEL if c == pick else blend(MODEL, WHITE, 0.55), outline=INK, width=2 * S)
        if p < 0.005 and c != pick:
            continue
        label = f"{p:.0%}"
        text_at(d, cx, base - h - 18, label, font(18 if c == pick else 17, bold=c == pick),
                fill=INK if c == pick else MUTED, align="c")


def banner(img, scale, title, sub):
    if scale <= 0:
        return
    x0, y0, x1, y1 = CHART
    w, h = x1 - x0, y1 - y0
    b = Image.new("RGBA", sc(w + 12, h + 12), (0, 0, 0, 0))
    d = ImageDraw.Draw(b)
    box(d, 0, 0, w, h, LIME)
    text_at(d, w / 2, h / 2 - 26, title, font(66), align="c")
    text_at(d, w / 2, h / 2 + 46, sub, font(26, bold=False), align="c")
    w, h = int(b.width * scale), int(b.height * scale)
    b = b.resize((w, h), Image.LANCZOS)
    cx, cy = (WIDTH // 2 + 6) * S, ((CHART[1] + CHART[3]) // 2 + 6) * S
    img.paste(b, (cx - w // 2, cy - h // 2), b)


def ease_back(t):
    t, c = min(max(t, 0.0), 1.0), 1.70158
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


FULL = {"left": 1, "right": 1, "vs": 1, "chart": 1}


def frame(g, parts=None, active=None, last=None, falling=None, four=(), fade=0.0, banner_scale=0, loose=()):
    """parts: slide-in progress 0..1 per element. loose: (x, y, color) discs clipped to the board."""
    p = {**FULL, **(parts or {})}
    img = Image.new("RGB", sc(WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(img)
    left, right = g["cards"]
    card(d, M, *left[:4], active == left[4], dy=-320 * (1 - ease_back(p["left"])))
    card(d, WIDTH - M - CARD_W, *right[:4], active == right[4], dy=-320 * (1 - ease_back(p["right"])))
    vs_badge(img, ease_back(p["vs"]) if p["vs"] > 0 else 0)
    d.rounded_rectangle(sc(BX0 + 12, BY0 + 12, BX1 + 12, BY1 + 12), radius=26 * S, fill=INK)
    d.rounded_rectangle(sc(BX0, BY0, BX1, BY1), radius=26 * S, fill=BG)
    if falling:
        c, y, owner = falling
        loose = [*loose, (cell_xy(c, 0)[0], y, MODEL if owner == "m" else INK)]
    if loose:
        layer = Image.new("RGBA", sc(BX1 - BX0, BY1 - BY0), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for x, y, color in loose:
            x, y = x - BX0, y - BY0
            ld.ellipse(sc(x - DISC - 4, y - DISC - 4, x + DISC + 4, y + DISC + 4), fill=color)
        img.paste(layer, (BX0 * S, BY0 * S), layer)
    for (c, r), owner in g["grid"].items():
        color = MODEL if owner == "m" else INK
        cx, cy = cell_xy(c, r)
        d.ellipse(sc(cx - DISC - 4, cy - DISC - 4, cx + DISC + 4, cy + DISC + 4), fill=color)
    img.paste(board_face(), (0, 0), board_face())
    rings = list(four) if fade else [last] if last else []
    for c, r in rings:
        cx, cy = cell_xy(c, r)
        R = DISC + 7
        d.ellipse(sc(cx - R, cy - R, cx + R, cy + R), outline=LIME, width=(7 if fade else 5) * S)
    chart(d, g["dist"] if p["chart"] >= 1 else None, g["pick"], g["status"], int(420 * (1 - ease_back(p["chart"]))))
    banner(img, banner_scale, *g["banner"])
    return img.resize((WIDTH, HEIGHT), Image.LANCZOS)


def winning_four(grid, c, r):
    p = grid[(c, r)]
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        line = [(c, r)]
        for s in (1, -1):
            x, y = c + s * dx, r + s * dy
            while grid.get((x, y)) == p:
                line.append((x, y))
                x, y = x + s * dx, y + s * dy
        if len(line) >= 4:  # a line of 5+: keep 4, including the last disc
            line = sorted(line)
            start = min(max(line.index((c, r)) - 2, 0), len(line) - 4)
            return line[start:start + 4]
    return []


@torch.no_grad()
def policies(model, moves, model_first):
    """{ply: 7 probs, None for a full column} for each model move."""
    out = {}
    for i in range(len(moves)):
        if (i % 2 == 0) != model_first:
            continue
        logits, _ = model(torch.tensor(encode(moves[:i]), dtype=torch.long, device="cuda")[None])
        ok = legal(moves[:i])
        p = dict(zip(ok, logits[0, ok].softmax(0).tolist()))
        out[i] = [p.get(c) for c in range(7)]
    return out


def describe(key):
    if "perfect solver" in key:
        return "PERFECT SOLVER", "longest possible defense", "FULL SEARCH"
    if m := re.search(r"depth (\d+)", key):
        return "SEARCH ENGINE", f"looks {m.group(1)} moves ahead", f"DEPTH {m.group(1)}"
    return "RANDOM PLAYER", "picks any legal move", "NO PLAN"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--vs", default="perfect solver", help="opponent to show, as named in results/eval.json")
    a = ap.parse_args()
    wins = json.loads((ROOT / "results" / "eval.json").read_text()).get("longest_wins", {})
    keys = sorted((k for k in wins if a.vs in k), key=lambda k: "first" not in k)
    if not keys:
        raise SystemExit(f"no win vs {a.vs!r} in results/eval.json (have: {', '.join(wins) or 'none'})")
    key, moves = keys[0], wins[keys[0]]
    model_first = "moves first" in key
    model = load_model(a.weights)
    n_params = sum(p.numel() for p in model.parameters())
    me = ("TINY TRANSFORMER", f"{n_params / 1e6:.2f}M params", "NO SEARCH", MODEL, "m")
    opp = (*describe(key), INK, "o")
    g = {"grid": {}, "dist": None, "pick": None, "status": f"MOVE 0 / {len(moves)}",
         "cards": (me, opp), "banner": ("FOUR IN A ROW!", f"Tiny transformer wins on move {len(moves)}")}
    to_move = lambda i: "m" if (i % 2 == 0) == model_first else "o"
    pol = policies(model, moves, model_first)

    def think(i):
        if i in pol:
            g["dist"], g["pick"] = pol[i], int(moves[i]) - 1

    frames, durations = [], []

    def add(ms, **kw):
        frames.append(frame(g, **kw))
        durations.append(ms)

    # intro
    pour = [(c, r, (MODEL, INK)[(c + r) % 2], c * 0.9 + r * 0.6) for c in range(7) for r in range(6)]

    def poured(k, drain=0):
        out = []
        for c, r, color, t0 in pour:
            if k >= t0:
                x, y = cell_xy(c, r)
                f = min(1.0, (k - t0) / 3) ** 2
                out.append((x, BY0 - DISC + (y - BY0 + DISC) * f + drain, color))
        return out

    stagger = {"left": (0, 7), "right": (2, 7), "chart": (4, 8), "vs": (8, 4)}  # (start frame, frames)
    for k in range(1, 15):
        add(35, parts={n: (k - st) / n_frames for n, (st, n_frames) in stagger.items()}, loose=poured(k))
    add(450, loose=poured(99))
    for drop in (10, 30, 70, 130, 220, 340, 500, 700):
        add(30, loose=poured(99, drop))
    think(0)
    add(800, active=to_move(0))

    heights, prev = [0] * 7, None
    for i, ch in enumerate(moves):
        c, owner = int(ch) - 1, to_move(i)
        r = heights[c]
        target = cell_xy(c, r)[1]
        start = BY0 - DISC - 4
        g["status"] = f"MOVE {i + 1} / {len(moves)}"
        for t in (0.3, 0.5, 0.68, 0.84, 1.0):
            add(20, active=owner, last=prev, falling=(c, start + (target - start) * t * t, owner))
        for y in (target - 10, target - 4):
            add(20, active=owner, last=prev, falling=(c, y, owner))
        g["grid"][(c, r)] = owner
        heights[c] += 1
        think(i + 1)
        prev = (c, r)
        if i < len(moves) - 1:
            add(380, active=to_move(i + 1), last=prev)

    four = winning_four(g["grid"], c, r)
    # outro
    add(450, four=four, fade=1)
    color = lambda o: MODEL if o == "m" else INK
    rest = [(*cell_xy(*cell), color(o)) for cell, o in g["grid"].items() if cell not in four]
    lit = [(*cell_xy(*cell), color(o)) for cell, o in g["grid"].items() if cell in four]
    g["grid"] = {cell: o for cell, o in g["grid"].items() if cell in four}
    drains = (10, 30, 70, 130, 220, 340, 500, 700)
    for drop in drains:
        add(30, four=four, fade=1, loose=[(x, y + drop, col) for x, y, col in rest])
    for s in (0.5, 0.85, 1.06, 1.0):
        add(40, four=four, fade=1, banner_scale=s)
    add(2600, four=four, fade=1, banner_scale=1.0)
    hold = len(frames) - 1
    g["grid"], g["dist"] = {}, None
    for k, drop in enumerate(drains, 1):
        t = 1 - k / len(drains)
        pop = max(0.0, 2 * t - 1)
        add(30, parts={**dict.fromkeys(FULL, t), "vs": pop}, banner_scale=pop, loose=[(x, y + drop, col) for x, y, col in lit])

    sample = Image.new("RGB", (WIDTH * 3, HEIGHT))  # shared palette
    for k, f in enumerate((frames[14], frames[len(frames) // 2], frames[hold])):
        sample.paste(f, (k * WIDTH, 0))
    pal = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    (ROOT / "assets").mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", key.removeprefix("vs ").split(", model")[0]).strip("_")
    path = ROOT / "assets" / f"model_vs_{slug}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"wrote {path} ({key}, {len(moves)} moves, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

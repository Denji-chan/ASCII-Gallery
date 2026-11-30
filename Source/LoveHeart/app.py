import argparse
import math
import os
import random
import shutil
import sys
import time
import unicodedata

DURATION = 10.0
ANIM = 0.672
LIFT = 2.0
GAP = 2
MIN_SPAN = 7
FPS = 60

BG = (6, 2, 8)
BGC = tuple(v / 255 for v in BG)
FLASH = (1.0, 0.78, 0.78)
WINE = (0.58, 0.0, 0.09)
CRIMSON = (0.90, 0.05, 0.14)
BLOOD = (0.98, 0.10, 0.16)

PHRASES = [
    "I love you", "Seni seviyorum", "Te amo", "Je t'aime",
    "Ich liebe dich", "Ti amo", "Eu te amo", "Я тебя люблю",
    "사랑해", "愛してる", "我爱你", "मैं तुमसे प्यार करता हूँ",
    "Σ' αγαπώ", "Ik hou van jou", "Jag älskar dig", "Kocham cię",
    "ฉันรักเธอ", "Anh yêu em", "Aku cinta kamu", "Я тебе кохаю",
]

BLANK = (" ", None, 1)


def heart_unit(a):
    x = 16 * math.sin(a) ** 3
    y = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
    return x, y


POLY_U = [heart_unit(2 * math.pi * i / 720) for i in range(720)]
UY_MAX = max(p[1] for p in POLY_U)
UY_MIN = min(p[1] for p in POLY_U)
UY_C = (UY_MAX + UY_MIN) / 2


def clamp(v):
    return max(0.0, min(1.0, v))


def mix(a, b, k):
    return tuple(p + (q - p) * k for p, q in zip(a, b))


def to_rgb(c):
    return tuple(int(clamp(v) * 255) for v in c)


def clusters(text):
    out = []
    for ch in text:
        if unicodedata.category(ch) in ("Mn", "Me", "Cf") and out:
            s, w = out[-1]
            out[-1] = (s + ch, w)
            continue
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        out.append((ch, w))
    return out


def clear_cell(row, j):
    cell = row[j]
    if cell[2] == 2:
        row[j] = BLANK
        row[j + 1] = BLANK
    elif cell[2] == 0:
        row[j] = BLANK
        row[j - 1] = BLANK


def put(row, x, cl, color):
    n = len(row)
    c = x
    for s, w in cl:
        if c >= 0 and c + w <= n:
            for j in range(c, c + w):
                clear_cell(row, j)
            row[c] = (s, color, w)
            if w == 2:
                row[c + 1] = ("", color, 0)
        c += w


def render_row(row, r):
    parts = ["\x1b[%d;1H" % (r + 1)]
    cur = None
    for s, col, w in row:
        if w == 0:
            continue
        if s == " ":
            parts.append(" ")
            continue
        if col != cur:
            parts.append("\x1b[38;2;%d;%d;%dm" % col)
            cur = col
        parts.append(s)
    return "".join(parts)


class Scene:
    def __init__(self, cols, rows, duration, now):
        self.cols, self.rows = cols, rows
        self.duration = duration
        self.start = now
        self.rng = random.Random(11)
        self.k = min((cols - 4) / 32.0, (rows - 2) * 2 / (UY_MAX - UY_MIN))
        self.cx, self.cy = cols / 2, rows / 2
        poly = [(self.cx + x * self.k, self.cy - (y - UY_C) * self.k / 2) for x, y in POLY_U]
        self.edges = list(zip(poly, poly[1:] + poly[:1]))
        self.order = self.build()
        self.base = [[BLANK] * cols for _ in range(rows)]
        self.last = [None] * rows
        self.dirty = set(range(rows))
        self.last_rows = set()
        self.live = []
        self.next_i = 0
        self.shimmers = {}
        self.shim_next = 0.0

    def spans(self, y):
        xs = []
        for (x1, y1), (x2, y2) in self.edges:
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        return list(zip(xs[0::2], xs[1::2]))

    def intersect(self, A, B):
        out = []
        for a in A:
            for b in B:
                lo, hi = max(a[0], b[0]), min(a[1], b[1])
                if hi - lo > MIN_SPAN:
                    out.append((lo, hi))
        return out

    def phrase_cycle(self):
        while True:
            order = PHRASES[:]
            self.rng.shuffle(order)
            yield from order

    def build(self):
        rng = self.rng
        cycle = self.phrase_cycle()
        widths = {t: sum(w for _, w in clusters(t)) for t in PHRASES}
        placed = []
        for r in range(self.rows):
            row = self.intersect(self.spans(r + 0.02), self.spans(r + 0.98))
            for lo, hi in row:
                lo = math.ceil(lo) + 1
                hi = math.floor(hi) - 1
                if hi - lo < 4:
                    continue
                cur = lo + rng.randint(0, 1)
                line = []
                while True:
                    fit = None
                    for _ in range(10):
                        text = next(cycle)
                        if cur + widths[text] <= hi:
                            fit = text
                            break
                    if fit is None:
                        break
                    line.append([cur, fit, widths[fit]])
                    cur += widths[fit] + GAP
                if not line:
                    continue
                if len(line) > 1:
                    left = hi - (line[-1][0] + line[-1][2])
                    for i, it in enumerate(line):
                        it[0] += round(left * i / (len(line) - 1))
                else:
                    line[0][0] = lo + (hi - lo - line[0][2]) // 2
                for i, (x, text, w) in enumerate(line):
                    placed.append(dict(x=x, row=r, text=text, cl=clusters(text), w=w,
                                       edge=i == 0 or i == len(line) - 1))
        for p in placed:
            xu = (p["x"] + p["w"] / 2 - self.cx) / self.k
            yu = UY_C - (p["row"] + 0.5 - self.cy) * 2 / self.k
            rad = min(1.0, math.hypot(xu / 16, (yu - UY_C) / 14.5))
            base = mix(WINE, CRIMSON, 0.25 + 0.75 * rad)
            base = mix(base, BLOOD, rng.uniform(0, 0.35) + (0.3 if p["edge"] else 0))
            p["color"] = tuple(min(1, v) for v in base)
            p["rgb"] = to_rgb(p["color"])
            p["rad"] = rad
            p["ang"] = math.atan2(xu, yu - UY_C) % (2 * math.pi)
            p["dx"] = rng.uniform(-2, 2)
        edges = sorted((p for p in placed if p["edge"]), key=lambda p: p["ang"])
        inner = [p for p in placed if not p["edge"]]
        inner.sort(key=lambda p: -p["rad"] + rng.uniform(0, 0.08))
        order = edges + inner
        for i, p in enumerate(order):
            p["t0"] = i / len(order) * self.duration
        return order

    def settle(self, p):
        put(self.base[p["row"]], p["x"], p["cl"], p["rgb"])
        self.dirty.add(p["row"])

    def frame(self, now):
        t = now - self.start
        while self.next_i < len(self.order) and self.order[self.next_i]["t0"] <= t:
            self.live.append(self.order[self.next_i])
            self.next_i += 1

        overlays = {}
        still = []
        for p in self.live:
            u = (t - p["t0"]) / ANIM
            if u >= 1:
                self.settle(p)
                continue
            still.append(p)
            e = 1 - (1 - u) ** 3
            flash = 0.75 * math.sin(math.pi * clamp((u - 0.55) / 0.45))
            col = mix(mix(BGC, p["color"], e ** 1.5), FLASH, flash)
            r = p["row"] - round(LIFT * (1 - e))
            if 0 <= r < self.rows:
                overlays.setdefault(r, []).append((p["x"] + round(p["dx"] * (1 - e)), p["cl"], to_rgb(col)))
        self.live = still

        if self.next_i >= len(self.order) and not self.live:
            if t >= self.shim_next and self.order:
                i = self.rng.randrange(len(self.order))
                self.shimmers[i] = t + 0.26
                self.shim_next = t + 0.14
            for i in [i for i, end in self.shimmers.items() if end <= t]:
                del self.shimmers[i]
                self.dirty.add(self.order[i]["row"])
            for i in self.shimmers:
                p = self.order[i]
                overlays.setdefault(p["row"], []).append((p["x"], p["cl"], to_rgb(mix(p["color"], FLASH, 0.6))))

        changed = self.dirty | self.last_rows | set(overlays)
        self.dirty = set()
        self.last_rows = set(overlays)
        out = []
        for r in sorted(changed):
            row = self.base[r][:]
            for x, cl, col in overlays.get(r, ()):
                put(row, x, cl, col)
            s = render_row(row, r)
            if s != self.last[r]:
                self.last[r] = s
                out.append(s)
        return "".join(out)


def main():
    ap = argparse.ArgumentParser(description="Heart made of 'I love you' in many languages, in your terminal")
    ap.add_argument("--duration", type=float, default=DURATION, help="seconds to draw the heart")
    a = ap.parse_args()

    os.system("")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    bgcode = "\x1b[48;2;%d;%d;%dm" % BG
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[1m" + bgcode + "\x1b[2J")
    size, scene = None, None
    try:
        while True:
            w, h = shutil.get_terminal_size((100, 40))
            cur = (w - 1, h - 1)
            if cur != size:
                size = cur
                sys.stdout.write(bgcode + "\x1b[2J")
                if cur[0] < 40 or cur[1] < 16:
                    scene = None
                    sys.stdout.write("\x1b[1;1HTerminal too small")
                else:
                    scene = Scene(cur[0], cur[1], a.duration, time.perf_counter())
            if scene:
                sys.stdout.write(scene.frame(time.perf_counter()))
            sys.stdout.flush()
            time.sleep(1 / FPS)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
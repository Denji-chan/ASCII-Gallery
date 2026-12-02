import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPLAY = shutil.which("ffplay") or "ffplay"

FONT_DIRS = ["C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
             "/usr/share/fonts/TTF", "/Library/Fonts", "/System/Library/Fonts", "/System/Library/Fonts/Supplemental"]
FONT_NAMES = {
    "mono_bold": ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "Menlo.ttc", "Courier New Bold.ttf"],
}


def load_font(kind, size):
    for name in FONT_NAMES[kind]:
        for d in FONT_DIRS:
            path = os.path.join(d, name)
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
    try:
        return ImageFont.truetype(FONT_NAMES[kind][1], size)
    except OSError:
        return ImageFont.load_default(size)


FPS = 30
DURATION = 22.0
VW, VH = 1080, 1920
BG = np.array([9, 6, 11], np.float32)

TEXT = "sakura-bloom-"
CHARS = "".join(chr(c) for c in range(32, 127))
CH_ARR = np.array(list(CHARS))
TEXT_I = np.array([CHARS.index(c) for c in TEXT])
ROW_OFF = np.random.default_rng(3).integers(0, len(TEXT), 512)
I_STAR, I_DOT = CHARS.index("*"), CHARS.index(".")
I_DASH, I_SLASH, I_BAR, I_BSLASH = (CHARS.index(c) for c in "-/|\\")

T_GROW = 2.0
SPEED = 0.27
T_BLOOM = 8.7
T_FALL0, T_FALL1 = 14.2, 19.8
T_GOLD0, T_GOLD1 = 19.5, 20.3
T_WIND = 20.3

BARK = np.array([232, 128, 62], np.float32)
TWIG = np.array([246, 158, 112], np.float32)
SPARK = np.array([255, 232, 150], np.float32)
PINK = np.array([255, 100, 170], np.float32)
PINK_L = np.array([255, 170, 212], np.float32)
PINK_W = np.array([255, 222, 234], np.float32)
FLASH = np.array([255, 245, 240], np.float32)
GOLD = np.array([255, 150, 50], np.float32)
MAGENTA = np.array([255, 70, 150], np.float32)
GROUND = np.array([78, 98, 80], np.float32)
RED = np.array([255, 52, 24], np.float32)
YEL = np.array([255, 205, 80], np.float32)


def sstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def lerp(a, b, k):
    return a + (b - a) * k


def char_for(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx)) % 180
    return np.select([ang < 22, ang < 68, ang < 112, ang < 158], [I_DASH, I_SLASH, I_BAR, I_BSLASH], I_DASH)


def unit(v):
    return v / np.linalg.norm(v)


rng = np.random.default_rng(126)
MAXD = 5


def build_tree():
    bp, bt, br, bd = [], [], [], []
    clumps = []

    def grow(p, d, L, depth, rad, t0):
        n = max(3, int(L / 0.007))
        step = L / n
        curl = unit(rng.normal(size=3)) * (0.004 if depth == 0 else 0.012)
        for i in range(n):
            d = unit(d + curl + rng.normal(0, 0.02 if depth == 0 else 0.03, 3))
            p = p + d * step
            bp.append(p.copy())
            bt.append(t0 + (i + 1) * step / SPEED)
            br.append(rad * (1 - 0.3 * i / n))
            bd.append(depth)
        t1 = t0 + L / SPEED
        if depth >= 2:
            clumps.append((p.copy(), 0.075 + 0.03 * (MAXD - depth) + 0.035 * rng.random(), t1))
        if depth == MAXD:
            return
        up = np.array([0.0, 1.0, 0.0])
        if depth == 0:
            kids = [((-1.0, 0.3), 54, 0.44), ((1.0, -0.25), 50, 0.44), ((0.2, 1.0), 24, 0.32)]
            for (hx, hz), ang, ln in kids:
                h = unit(np.array([hx, 0.0, hz]))
                a = math.radians(ang + rng.uniform(-4, 4))
                grow(p, unit(up * math.cos(a) + h * math.sin(a)), ln, 1, rad * 0.62, t1)
            return
        k = 2 if rng.random() < 0.5 else 3
        for _ in range(k):
            a = math.radians(rng.uniform(22, 44))
            side = unit(np.cross(d, rng.normal(size=3)))
            nd = d * math.cos(a) + side * math.sin(a)
            out = np.array([p[0], 0.0, p[2]])
            if np.linalg.norm(out) > 1e-3:
                nd = nd + 0.35 * unit(out)
            nd[1] += 0.08
            nd[1] = max(nd[1], 0.05)
            grow(p, unit(nd), L * rng.uniform(0.66, 0.8), depth + 1, rad * 0.66, t1 + rng.uniform(0, 0.15))

    grow(np.zeros(3), np.array([0.0, 1.0, 0.0]), 0.42, 0, 0.05, T_GROW)
    return np.array(bp), np.array(bt), np.array(br), np.array(bd), clumps


B_P, B_T, B_R, B_D, CLUMPS = build_tree()
NB = len(B_P)
B_RGB = lerp(BARK, TWIG, np.clip(B_D / MAXD, 0, 1)[:, None])
B_RGB = lerp(B_RGB, np.array([255, 70, 40], np.float32), (0.45 * np.exp(-B_P[:, 1] / 0.12))[:, None])

_bl = []
for ci, (c, r, tt) in enumerate(CLUMPS):
    n = int(40 + r * 900)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rr = r * rng.random(n) ** 0.35
    off = v * rr[:, None] * np.array([1.0, 0.72, 1.0])
    off[:, 1] += 0.25 * r
    tb = max(T_BLOOM + 1.9 * rng.random(), tt + 0.3)
    hue = rng.random()
    for o, q in zip(off, rr):
        _bl.append((c + o, tb + 0.6 * rng.random(), o[1] / r, hue, ci))
BL_P = np.array([b[0] for b in _bl])
BL_P[:, 1] = np.maximum(BL_P[:, 1], 0.12)
BL_TB = np.array([b[1] for b in _bl])
_light = np.clip(0.5 + 0.6 * np.array([b[2] for b in _bl]), 0, 1)
_hue = np.array([b[3] for b in _bl])
NBL = len(BL_P)
BL_RGB = lerp(PINK, PINK_L, (0.15 + 0.45 * _hue)[:, None] + 0.25 * rng.random((NBL, 1)))
BL_RGB = lerp(BL_RGB, PINK_W, (0.3 * _light ** 3)[:, None]) * (0.72 + 0.28 * _light)[:, None]
BL_SZ = 0.024 * (0.8 + 0.4 * rng.random(NBL))
BL_CH = TEXT_I[np.arange(NBL) % len(TEXT)]
BL_FLOAT = rng.random(NBL) < 0.012
BL_OFF = rng.normal(size=(NBL, 3)) * 0.16
BL_FALL = rng.random(NBL) < 0.5
BL_TF = T_FALL0 + (T_FALL1 - T_FALL0) * rng.random(NBL) ** 0.8
BL_PH = rng.random(NBL) * 6.28
BL_TW = rng.random(NBL) < 0.03
BL_W = 0.6 + 0.8 * rng.random(NBL)
BL_TW0 = T_WIND + 0.5 * rng.random(NBL)

_gx, _gz = np.meshgrid(np.arange(-1.7, 1.7, 0.02), np.arange(-1.1, 1.1, 0.04))
_gm = (_gx / 1.7) ** 2 + (_gz / 1.1) ** 2 < 1
G_P = np.stack([_gx[_gm], np.zeros(_gm.sum()), _gz[_gm]], 1)
G_R = np.hypot(G_P[:, 0] / 1.7, G_P[:, 2] / 1.1)
G_RGB = lerp(GROUND, np.array([200, 70, 50], np.float32), (0.6 * np.exp(-np.hypot(G_P[:, 0], G_P[:, 2]) / 0.3))[:, None])

NS = 260
S_P0 = np.stack([rng.uniform(-0.9, 0.9, NS), rng.uniform(0.75, 1.45, NS), rng.uniform(-0.4, 0.4, NS)], 1)
S_P0[: NS // 4, 0] *= 0.25
S_TS = 0.05 + 1.05 * rng.random(NS)
S_A = rng.uniform(0, 6.28, NS)
S_CH = TEXT_I[np.arange(NS) % len(TEXT)]
SEED = np.array([0.0, 0.03, 0.0])
T_SEED = 1.75

KEYS = [
    (0.0, 3.3, 6, -8, 0.66),
    (2.0, 3.2, 7, -4, 0.66),
    (8.6, 3.0, 10, 18, 0.70),
    (10.9, 1.7, 4, 38, 0.95),
    (13.2, 1.9, 28, 90, 0.95),
    (15.3, 2.3, 18, 135, 0.86),
    (17.5, 2.7, 9, 168, 0.74),
    (19.5, 2.85, 8, 185, 0.74),
    (22.0, 3.0, 8, 196, 0.78),
]


def cam_params(t):
    for a, b in zip(KEYS, KEYS[1:]):
        if t <= b[0]:
            k = float(sstep(a[0], b[0], t))
            return [lerp(x, y, k) for x, y in zip(a[1:], b[1:])]
    return list(KEYS[-1][1:])


def camera(t):
    D, el, az, ty = cam_params(t)
    el, az = math.radians(el), math.radians(az)
    T = np.array([0.0, ty, 0.0])
    C = T + D * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    f = (T - C) / np.linalg.norm(T - C)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return C, r, u, f, D


def project(P, cam):
    C, r, u, f, _ = cam
    d = P - C
    z = d @ f
    zz = np.maximum(z, 1e-3)
    return (d @ r) / zz, (d @ u) / zz, z


_c = camera(T_WIND)
WIND = unit(_c[1] + np.array([0.0, 0.75, 0.0]))


def sway(P, t):
    a = 0.006 * P[:, 1] ** 2
    return P + np.stack([a * np.sin(0.9 * t + 2 * P[:, 0]), np.zeros(len(P)), a * np.cos(0.7 * t + 2 * P[:, 2])], 1)


def wind_disp(t, w, t0, ph):
    u = np.maximum(t - t0, 0)
    s = (0.3 * u + 1.1 * u * u) * w
    sw = 0.08 * u * np.sin(3 * u + ph)
    return WIND[None, :] * s[:, None] + np.stack([sw, sw * 0.5, np.cos(ph) * 0.3 * u], 1), u


def render(t, cols, rows, cw, ch):
    Wpx, Hpx = cols * cw, rows * ch
    S = min(Wpx / 0.9, Hpx / 0.78)
    cam = camera(t)
    Dcam = cam[4]
    L_lin, L_pri, L_rgb, L_ch = [], [], [], []

    def screen(P):
        sx, sy, z = project(P, cam)
        return Wpx / 2 + sx * S, Hpx / 2 - sy * S, z

    def add(P, rgb, b, size, chs=None, bias=0.0, pre=None):
        px, py, z = pre if pre is not None else screen(P)
        n = len(px)
        if n == 0:
            return
        b = np.broadcast_to(b, (n,)).astype(np.float32)
        size = np.broadcast_to(size, (n,))
        rgb = np.broadcast_to(rgb, (n, 3))
        chs = np.full(n, -1) if chs is None else np.broadcast_to(chs, (n,))
        ok = (z > 0.05) & (b > 0.02)
        shade = np.clip(1.25 - 0.3 * (z - Dcam), 0.5, 1.3)
        c0 = np.floor(px / cw).astype(int)
        r0 = np.floor(py / ch).astype(int)
        hx = size * S / np.maximum(z, 1e-3) / cw
        hy = size * S / np.maximum(z, 1e-3) / ch
        K = int(min(5, math.ceil(float(max(hx[ok].max(initial=0), hy[ok].max(initial=0))))))
        colr = rgb * np.minimum(b * shade, 1.5)[:, None]
        for oy in range(-K, K + 1):
            for ox in range(-K, K + 1):
                if ox == 0 and oy == 0:
                    m = ok
                else:
                    m = ok & ((ox * ox) / (hx * hx + 1e-9) + (oy * oy) / (hy * hy + 1e-9) <= 1)
                if not m.any():
                    continue
                c, r = c0[m] + ox, r0[m] + oy
                inb = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
                ii = np.nonzero(m)[0][inb]
                L_lin.append(r[inb] * cols + c[inb])
                L_pri.append(-z[ii] + bias - 0.002 * (abs(ox) + abs(oy)))
                L_rgb.append(colr[ii])
                L_ch.append(chs[ii])

    gr = G_R
    front = 1.05 * float(sstep(T_SEED - 0.05, 3.6, t))
    gb = 0.5 * (1 - gr ** 2) * (gr < front) + 0.9 * np.exp(-((gr - front) / 0.04) ** 2) * (front < 1.0)
    gb = gb * (1 - float(sstep(20.8, 21.9, t)))
    if gb.max() > 0.02:
        add(G_P, G_RGB, gb, 0.009, bias=-0.03)

    if t < T_SEED + 0.3:
        u = np.clip((t - S_TS) / 0.7, 0, 1)
        e = u * u
        vis = (u < 1) & (t < T_SEED + 0.1)

        def seed_pos(tt):
            uu = np.clip((tt - S_TS) / 0.7, 0, 1)
            ee = uu * uu
            drift = 0.03 * np.stack([np.sin(tt * 1.3 + S_A), np.cos(tt * 1.1 + S_A), np.zeros(NS)], 1)
            P = lerp(S_P0 + drift, SEED, ee[:, None])
            sw = 0.12 * (1 - ee) * ee
            return P + np.stack([sw * np.cos(S_A + 4 * uu), np.zeros(NS), sw * np.sin(S_A + 4 * uu)], 1)

        P = seed_pos(t)
        rgb = lerp(np.array([235, 200, 185], np.float32), YEL, e[:, None])
        b = (0.75 * float(sstep(0, 0.4, t)) + 0.6 * e) * vis
        px, py, z = screen(P)
        for j in range(1, 4):
            qx, qy, qz = screen(seed_pos(t - 0.035 * j))
            m = vis & (e > 0.02)
            add(None, rgb[m], (0.6 ** j) * b[m], 0.0, char_for((px - qx)[m] * ch, -(py - qy)[m] * cw), 0.01,
                pre=(qx[m], qy[m], qz[m]))
        add(None, rgb, b, 0.0, S_CH, 0.02, pre=(px, py, z))

    fl = float(sstep(1.35, 1.75, t)) * (1 - float(sstep(1.85, 2.7, t)))
    if fl > 0.02:
        k = 16
        a = np.linspace(0, 2 * np.pi, k, endpoint=False)
        rr = 0.03 + 0.06 * fl
        P = SEED + np.stack([rr * np.cos(a), 0.6 * rr * np.sin(a) + 0.02, np.zeros(k)], 1)
        add(np.vstack([P, SEED[None]]), np.vstack([np.tile(YEL, (k, 1)), FLASH[None]]), 1.4 * fl, 0.0,
            np.full(k + 1, I_STAR), 0.05)

    age = t - B_T
    bv = age >= 0
    if bv.any():
        gk = sstep(0, 0.5, age[bv])[:, None]
        rgb = lerp(SPARK, B_RGB[bv], gk)
        b = (1.4 - 0.4 * gk[:, 0]) * (1 - 0.65 * float(sstep(T_GOLD0, 20.6, t))) * (1 - float(sstep(20.4, 21.2, t)))
        add(sway(B_P[bv], t), rgb, b, B_R[bv])

    bt = t - BL_TB
    P = sway(BL_P, t)
    rgb = BL_RGB.copy()
    b = np.zeros(NBL, np.float32)
    size = np.zeros(NBL)
    loose = np.zeros(NBL, bool)

    pre = BL_FLOAT & (bt < 0)
    if pre.any():
        k = 1 - sstep(-1.3, 0, bt[pre])
        dr = 0.03 * np.stack([np.sin(t * 0.8 + BL_PH[pre]), np.cos(t * 0.6 + BL_PH[pre]), np.zeros(pre.sum())], 1)
        P[pre] = P[pre] + BL_OFF[pre] * k[:, None] + dr
        rgb[pre] = np.array([240, 185, 160], np.float32)
        b[pre] = 0.55 * float(sstep(0.0, 1.5, t))
        loose[pre] = True

    on = bt >= 0
    if on.any():
        g = sstep(0.05, 0.6, bt[on])[:, None]
        rgb[on] = lerp(FLASH, BL_RGB[on], g)
        b[on] = 1.0 + 0.6 * (1 - sstep(0, 0.5, bt[on]))
        size[on] = BL_SZ[on] * (0.3 + 0.7 * sstep(0, 0.35, bt[on]))
        tw = BL_TW & on & (t > 10) & (t < T_GOLD0)
        if tw.any():
            s = np.maximum(0, np.sin(t * 7 + BL_PH[tw])) ** 12
            rgb[tw] = lerp(rgb[tw], FLASH, s[:, None])
            b[tw] = b[tw] * (1 + 0.8 * s)

    fall = BL_FALL & on & (t >= BL_TF)
    if fall.any():
        u = t - BL_TF[fall]
        y = BL_P[fall, 1] - (0.2 * u + 0.05 * u * u)
        landed = y <= 0.004
        x = BL_P[fall, 0] + 0.05 * u + 0.05 * np.sin(1.7 * u + BL_PH[fall]) * np.sqrt(u)
        zz = BL_P[fall, 2] + 0.04 * np.cos(1.3 * u + BL_PH[fall]) * np.sqrt(u)
        P[fall] = np.stack([x, np.maximum(y, 0.004), zz], 1)
        b[fall] = np.where(landed, 0.6, 1.05)
        loose[fall] = True
        size[fall] = 0

    gk = float(sstep(T_GOLD0, T_GOLD1, t))
    if gk > 0:
        rgb = lerp(rgb, GOLD * (0.85 + 0.3 * _light)[:, None], 0.9 * gk)
        b = b * (1 + 0.15 * gk)

    if t > T_WIND:
        dsp, u = wind_disp(t, BL_W, BL_TW0, BL_PH)
        P = P + dsp
        rgb = lerp(rgb, MAGENTA, np.clip(u * 1.2, 0, 1)[:, None] * 0.8)
        b = b * np.exp(-0.9 * u)
        flying = u > 0.06
        loose |= flying
        size = np.where(flying, 0, size)

    vis = b > 0.02
    solid = vis & ~loose
    add(P[solid], rgb[solid], b[solid], size[solid])
    lz = vis & loose
    add(P[lz], rgb[lz], b[lz], 0.0, BL_CH[lz], 0.01)

    col = np.zeros((rows * cols, 3), np.float32)
    idx = np.full(rows * cols, -2, np.int64)
    if L_lin:
        lin = np.concatenate(L_lin)
        pri = np.concatenate(L_pri)
        o = np.argsort(-pri, kind="stable")
        lin = lin[o]
        first = np.unique(lin, return_index=True)[1]
        sel = o[first]
        cells = lin[first]
        col[cells] = np.concatenate(L_rgb)[sel]
        idx[cells] = np.concatenate(L_ch)[sel]
    col = col.reshape(rows, cols, 3)
    idx = idx.reshape(rows, cols)
    has = idx > -2
    rr_, cc_ = np.mgrid[0:rows, 0:cols]
    pat = TEXT_I[(cc_ + ROW_OFF[rr_ % len(ROW_OFF)]) % len(TEXT)]
    idx = np.where(idx < 0, pat, idx)

    gx = (np.arange(cols) + 0.5) * cw
    gy = (np.arange(rows) + 0.5) * ch
    GX, GY = np.meshgrid(gx, gy)
    ox, oy, oz = screen(np.zeros((1, 3)))
    ox, oy, oz = float(ox[0]), float(oy[0]), float(oz[0])
    bg = np.broadcast_to(BG, (rows, cols, 3)).copy()
    if oz > 0.05:
        rx = S * 0.42 / oz
        C = cam[0]
        sel_ = abs(C[1]) / np.linalg.norm(C)
        ry = rx * max(0.32, min(1.0, 1.4 * sel_))
        pl = 0.82 + 0.06 * math.sin(t * 2.3) + 0.25 * fl
        g = np.exp(-(((GX - ox) / rx) ** 2 + ((GY - oy) / ry) ** 2)) * pl
        bg += RED * 0.85 * g[..., None]
        if fl > 0.02:
            sx_, sy_, sz_ = screen(SEED[None])
            rad = S * (0.08 + 0.25 * fl) / max(float(sz_[0]), 0.05)
            d2 = ((GX - float(sx_[0])) ** 2 + (GY - float(sy_[0])) ** 2) / rad ** 2
            bg += YEL * 1.1 * fl * np.exp(-d2)[..., None]
    halo = np.asarray(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(1.0, 3.0 / cw))), np.float32)
    bg = bg + 0.22 * halo + 0.05 * col
    return col, idx, has, bg


_atlas = {}


def atlas(size):
    if size not in _atlas:
        font = load_font("mono_bold", size)
        cw = int(round(font.getlength("M")))
        asc, desc = font.getmetrics()
        ch = asc + desc + 1
        at = np.zeros((len(CHARS), ch, cw), np.float32)
        for i, c in enumerate(CHARS):
            im = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(im).text((0, 0), c, font=font, fill=255)
            at[i] = np.clip(np.asarray(im, np.float32) / 255 * 1.25, 0, 1) ** 0.75
        _atlas[size] = (at, cw, ch)
    return _atlas[size]


def frame_image(t, size=15):
    at, cw, ch = atlas(size)
    cols, rows = VW // cw, VH // ch
    col, idx, has, bg = render(t, cols, rows, cw, ch)
    W, H = cols * cw, rows * ch
    bg_up = np.asarray(Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32)
    g = (at[idx] * has[:, :, None, None]).transpose(0, 2, 1, 3).reshape(H, W)
    colpx = np.repeat(np.repeat(np.clip(col * 1.1, 0, 255), ch, 0), cw, 1)
    img = bg_up + g[..., None] * (colpx - bg_up)
    img8 = np.clip(img, 0, 255).astype(np.uint8)
    glow = np.asarray(Image.fromarray(img8).filter(ImageFilter.GaussianBlur(6)), np.float32)
    out = np.clip(img + 0.6 * glow, 0, 255).astype(np.uint8)
    canvas = np.empty((VH, VW, 3), np.uint8)
    canvas[:] = BG.astype(np.uint8)
    y0, x0 = (VH - H) // 2, (VW - W) // 2
    canvas[y0:y0 + H, x0:x0 + W] = out
    return canvas


def export(path, audio=None, audio_start=0.0):
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += ["-ss", f"{audio_start:.3f}", "-t", str(DURATION), "-i", audio, "-map", "0:v", "-map", "1:a",
                "-af", f"afade=t=in:d=0.04,afade=t=out:st={DURATION - 0.3:.2f}:d=0.3",
                "-c:a", "aac", "-b:a", "192k", "-t", str(DURATION)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(DURATION * FPS)
    for i in range(n):
        p.stdin.write(frame_image(i / FPS).tobytes())
        if i % 60 == 0:
            print(f"{i}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    print("done:", path)


def to_term(col, idx, has, bg):
    rows, cols = idx.shape
    fg = (np.clip(col * 1.1, 0, 255).astype(int) // 4 * 4).tolist()
    bgq = (np.clip(bg, 0, 255).astype(int) // 6 * 6).tolist()
    chars = np.where(has, CH_ARR[idx], " ").tolist()
    out = []
    for r in range(rows):
        line = ["\x1b[%d;1H" % (r + 1)]
        pf, pb = None, None
        fr, br, cr = fg[r], bgq[r], chars[r]
        for c in range(cols):
            if br[c] != pb:
                pb = br[c]
                line.append("\x1b[48;2;%d;%d;%dm" % tuple(pb))
            if cr[c] != " " and fr[c] != pf:
                pf = fr[c]
                line.append("\x1b[38;2;%d;%d;%dm" % tuple(pf))
            line.append(cr[c])
        out.append("".join(line))
    return "".join(out)


def toggle_fullscreen():
    if os.name != "nt":
        return
    try:
        import ctypes
        kb = ctypes.windll.user32.keybd_event
        kb(0x12, 0, 0, 0)
        kb(0x0D, 0, 0, 0)
        kb(0x0D, 0, 2, 0)
        kb(0x12, 0, 2, 0)
        time.sleep(0.4)
    except Exception:
        pass


def play_terminal(audio=None, audio_start=0.0, fullscreen=True, aspect=2.0, loop=True):
    os.system("")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if fullscreen:
        toggle_fullscreen()
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
    player = None
    try:
        while True:
            if audio:
                player = subprocess.Popen([FFPLAY, "-nodisp", "-autoexit", "-loglevel", "quiet",
                                           "-ss", f"{audio_start:.3f}", "-t", str(DURATION), audio],
                                          stdin=subprocess.DEVNULL)
            t0 = time.perf_counter()
            while True:
                t = time.perf_counter() - t0
                if t >= DURATION:
                    break
                tw, th = shutil.get_terminal_size((100, 40))
                frame = render(t, tw, th - 1, 1.0, aspect)
                sys.stdout.write(to_term(*frame))
                sys.stdout.flush()
            if player:
                player.wait()
            if not loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if player and player.poll() is None:
            player.terminate()
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[?1049l")
        sys.stdout.flush()
        if fullscreen:
            toggle_fullscreen()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sakura tree made of text, growing in your terminal")
    ap.add_argument("--export", help="export an mp4 video instead of playing in the terminal")
    ap.add_argument("--audio", help="audio file to play / mux")
    ap.add_argument("--audio-start", type=float, default=0.0)
    ap.add_argument("--still", type=float, nargs="*", help="save still frames at the given times (seconds)")
    ap.add_argument("--out", default="stills")
    ap.add_argument("--aspect", type=float, default=2.0, help="terminal cell height / width")
    ap.add_argument("--once", action="store_true", help="play once instead of looping")
    ap.add_argument("--no-fs", action="store_true", help="do not switch the terminal to fullscreen")
    a = ap.parse_args()
    if a.still:
        os.makedirs(a.out, exist_ok=True)
        for s in sorted(a.still):
            Image.fromarray(frame_image(s)).save(f"{a.out}/t{s:05.2f}.png")
        print("stills ok", NB + NBL, "particles")
    elif a.export:
        export(a.export, a.audio, a.audio_start)
    else:
        play_terminal(a.audio, a.audio_start, fullscreen=not a.no_fs, aspect=a.aspect, loop=not a.once)
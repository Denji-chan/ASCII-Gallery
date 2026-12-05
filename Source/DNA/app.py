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
FONT_NAMES = {"mono_bold": ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "Menlo.ttc", "Courier New Bold.ttf"]}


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
DURATION = 10.0
VW, VH = 1080, 1920
BG = np.array([4, 4, 7], np.float32)

TEXT = "made of you "
CHARS = "".join(chr(c) for c in range(32, 127))
CH_ARR = np.array(list(CHARS))
TEXT_I = np.array([CHARS.index(c) for c in TEXT])
ROW_OFF = np.random.default_rng(3).integers(0, len(TEXT), 512)
RUNG_I = np.array([CHARS.index(c) for c in "%#xo=+*@%x"])
STAR_I = np.array([CHARS.index(c) for c in ".'`,:*+."])
I_DASH, I_SLASH, I_BAR, I_BSLASH = (CHARS.index(c) for c in "-/|\\")

T_SEED0, T_SEED1 = 0.25, 1.3
T_STARS = 1.2
T_BUILD0, T_BUILD1 = 1.9, 3.7
T_FLY = 0.9
T_DIS0, T_DIS1 = 7.9, 8.6
T_END = 9.8

H = 2.4
R = 0.46
TURNS = 2.0
KAPPA = 2 * math.pi * TURNS / H
RIB = 0.17
TILT_Z = math.radians(12)
TILT_X = math.radians(20)
SPIN = 1.1

CYAN = np.array([50, 205, 255], np.float32)
MAG = np.array([255, 60, 195], np.float32)
PAL = np.array([[255, 150, 40], [255, 222, 60], [80, 225, 95], [70, 125, 255],
                [175, 90, 255], [255, 70, 70], [40, 230, 210]], np.float32)
WHITE = np.array([255, 250, 240], np.float32)


def sstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def lerp(a, b, k):
    return a + (b - a) * k


def char_for(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx)) % 180
    return np.select([ang < 22, ang < 68, ang < 112, ang < 158], [I_DASH, I_SLASH, I_BAR, I_BSLASH], I_DASH)


rng = np.random.default_rng(11)

_th, _y, _rad, _kind, _rgb, _edge, _ch = [], [], [], [], [], [], []
for strand, (off, colr) in enumerate(((0.0, CYAN), (math.pi, MAG))):
    ys = np.arange(-H / 2, H / 2, 0.008)
    for v in np.linspace(-RIB / 2, RIB / 2, 7):
        th = KAPPA * ys + off
        _th.append(th)
        _y.append(ys + v)
        _rad.append(np.full(len(ys), R))
        _kind.append(np.full(len(ys), strand))
        _rgb.append(np.tile(colr, (len(ys), 1)))
        _edge.append(np.full(len(ys), abs(v) > RIB / 2 - 1e-6))
        _ch.append(np.full(len(ys), -1))
for y0 in np.arange(-H / 2 + 0.05, H / 2 - 0.04, 0.075):
    c1, c2 = PAL[rng.integers(0, len(PAL), 2)]
    fs = np.arange(-1, 1.0001, 0.03)
    for v in (-0.02, 0.0, 0.02):
        n = len(fs)
        _th.append(np.full(n, KAPPA * y0))
        _y.append(np.full(n, y0 + v))
        _rad.append(fs * R * 0.97)
        _kind.append(np.full(n, 2))
        _rgb.append(np.where((fs < 0)[:, None], c1, c2) * (0.85 + 0.3 * rng.random((n, 1))))
        _edge.append(np.zeros(n, bool))
        _ch.append(RUNG_I[rng.integers(0, len(RUNG_I), n)])

P_TH = np.concatenate(_th)
P_Y = np.concatenate(_y)
P_RAD = np.concatenate(_rad)
P_KIND = np.concatenate(_kind)
P_RGB = np.concatenate(_rgb).astype(np.float32)
P_EDGE = np.concatenate(_edge)
P_CH = np.concatenate(_ch)
NP = len(P_TH)
HN = (P_Y + H / 2) / H
P_LOOSE_CH = TEXT_I[rng.integers(0, len(TEXT), NP)]
P_SZ = np.where(P_KIND == 2, 0.014, 0.016)

T_A = T_BUILD0 + (T_BUILD1 - T_BUILD0 - T_FLY) * HN + 0.15 * rng.random(NP)
A_OFF = np.stack([0.5 + 0.4 * rng.random(NP), -0.5 - 0.5 * rng.random(NP), 0.3 * rng.normal(size=NP)], 1)
A_SPIN = 2.2 + 1.2 * rng.random(NP)

T_D = T_DIS0 + (T_DIS1 - T_DIS0) * (1 - HN) + 0.12 * rng.random(NP)
D_OUT = 0.35 + 0.9 * rng.random(NP) ** 1.5
D_SW = 1.4 + 1.4 * rng.random(NP)
D_DY = rng.normal(-0.15, 0.18, NP)

NSTAR = 380
ST_P = np.stack([rng.uniform(-3.2, 3.2, NSTAR), rng.uniform(-2.6, 2.6, NSTAR), rng.uniform(-3.5, 0.8, NSTAR)], 1)
ST_T = T_STARS + 0.35 * rng.random(NSTAR)
ST_B = 0.45 + 0.6 * rng.random(NSTAR) ** 2
ST_PH = rng.random(NSTAR) * 6.28
ST_CH = STAR_I[rng.integers(0, len(STAR_I), NSTAR)]

_cz, _sz = math.cos(TILT_Z), math.sin(TILT_Z)
_cx, _sx = math.cos(TILT_X), math.sin(TILT_X)


def tilt(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    x, y = x * _cz - y * _sz, x * _sz + y * _cz
    y, z = y * _cx - z * _sx, y * _sx + z * _cx
    return np.stack([x, y, z], 1)


def helix(th, y, rad):
    return np.stack([rad * np.cos(th), y, rad * np.sin(th)], 1)


CAM_C = np.array([0.0, 0.0, 4.6])


def project(P):
    d = P - CAM_C
    z = -d[:, 2]
    zz = np.maximum(z, 1e-3)
    return d[:, 0] / zz, d[:, 1] / zz, z


def layout(t):
    th = P_TH + SPIN * t
    y = P_Y.copy()
    rad = P_RAD.copy()
    shift = np.zeros((NP, 3))
    b = np.ones(NP, np.float32)
    loose = np.zeros(NP, bool)

    u = np.clip((t - T_A) / T_FLY, 0, 1)
    e = 1 - (1 - u) ** 3
    k = 1 - e
    th = th + A_SPIN * k
    rad = rad * (1 + 0.6 * k)
    shift += A_OFF * (k * k)[:, None]
    b *= (u > 0) * (0.6 + 0.4 * e) * (1 + 0.9 * np.exp(-((u - 0.85) / 0.12) ** 2) * (u < 1))
    loose |= (u > 0) & (u < 0.25)

    ud = np.maximum(t - T_D, 0)
    if t > T_DIS0:
        g = 1 - np.exp(-1.5 * ud)
        sgn = np.where(rad >= 0, 1.0, -1.0)
        rad = rad + sgn * D_OUT * g
        th = th + D_SW * ud
        y = y + D_DY * ud * (0.5 + ud)
        b *= np.where(ud > 0, np.exp(-1.1 * ud) * (1 + 0.6 * np.exp(-ud / 0.15)), 1.0)
        loose |= ud > 0.12
    b *= 1 - float(sstep(T_END - 0.7, T_END, t))
    return th, y, rad, shift, b, loose, ud


def render(t, cols, rows, cw, ch):
    Wpx, Hpx = cols * cw, rows * ch
    S = min(Wpx / 0.85, Hpx / 0.74)
    L_lin, L_pri, L_rgb, L_ch = [], [], [], []

    def to_px(P):
        sx, sy, z = project(P)
        return Wpx / 2 + sx * S, Hpx / 2 - sy * S, z

    def add(px, py, z, rgb, b, size, chs=None, bias=0.0):
        n = len(px)
        if n == 0:
            return
        b = np.broadcast_to(b, (n,)).astype(np.float32)
        size = np.broadcast_to(size, (n,))
        chs = np.full(n, -1) if chs is None else np.broadcast_to(chs, (n,))
        ok = (z > 0.05) & (b > 0.02)
        shade = np.clip(1.0 - 0.42 * (z - CAM_C[2]), 0.4, 1.3)
        c0 = np.floor(px / cw).astype(int)
        r0 = np.floor(py / ch).astype(int)
        hx = size * S / np.maximum(z, 1e-3) / cw
        hy = size * S / np.maximum(z, 1e-3) / ch
        K = int(min(4, math.ceil(float(max(hx[ok].max(initial=0), hy[ok].max(initial=0))))))
        colr = rgb * np.minimum(b * shade, 1.6)[:, None]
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

    sb = ST_B * (0.7 + 0.3 * np.sin(t * 3 + ST_PH)) * (1 - float(sstep(T_END - 0.9, T_END, t)))
    us = np.clip((t - ST_T) / 0.8, 0, 1)
    es = 1 - (1 - us) ** 3
    SP = ST_P * es[:, None]
    m = us > 0
    if m.any():
        px, py, z = to_px(SP[m])
        add(px, py, z, np.tile(np.array([200, 210, 255], np.float32), (m.sum(), 1)),
            sb[m] * (0.5 + 0.8 * (1 - es[m])), 0.0, ST_CH[m], -10)

    th, y, rad, shift, b, loose, ud = layout(t)
    vis = b > 0.02
    if vis.any():
        P = tilt(helix(th, y, rad) + shift)
        tang = np.stack([-np.sin(th), np.full(NP, 1 / KAPPA), np.cos(th)], 1) * 0.04
        P2 = tilt(helix(th, y, rad) + shift + tang)
        px, py, z = to_px(P)
        qx, qy, _ = to_px(P2)
        rgb = P_RGB.copy()
        ua = (t - T_A) / T_FLY
        flash = np.exp(-((ua - 0.85) / 0.12) ** 2) * (ua > 0) * (ua < 1)
        rgb = lerp(rgb, WHITE, (0.45 * flash)[:, None])
        if t > T_DIS0:
            rgb = lerp(rgb, PAL[(np.arange(NP) * 7) % len(PAL)], 0.35 * np.clip(ud * 1.5, 0, 1)[:, None])
        edge = vis & P_EDGE & ~loose
        solid = vis & ~loose & ~P_EDGE
        lz = vis & loose
        add(px[solid], py[solid], z[solid], rgb[solid], b[solid], P_SZ[solid],
            np.where(P_KIND[solid] == 2, P_CH[solid], -1))
        ech = char_for((qx - px)[edge] * ch, -(qy - py)[edge] * cw)
        add(px[edge], py[edge], z[edge], rgb[edge], 1.15 * b[edge], 0.0, ech, 0.004)
        add(px[lz], py[lz], z[lz], rgb[lz], b[lz], 0.0, np.where(P_KIND[lz] == 2, P_CH[lz], P_LOOSE_CH[lz]), 0.01)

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

    if T_SEED0 < t < T_SEED1 + 0.3:
        n = int(1 + 5 * float(sstep(T_SEED0, T_SEED1 - 0.4, t)))
        fade = float(sstep(T_SEED0, T_SEED0 + 0.15, t)) * (1 - float(sstep(T_SEED1, T_SEED1 + 0.3, t)))
        fl = 0.85 + 0.15 * math.sin(t * 40)
        r0 = rows // 2
        c0 = cols // 2 - n // 2
        for i in range(n):
            if 0 <= c0 + i < cols:
                idx[r0, c0 + i] = TEXT_I[i % len(TEXT)] if i < n - 1 else CHARS.index("_")
                col[r0, c0 + i] = WHITE * fade * fl

    has = idx > -2
    rr_, cc_ = np.mgrid[0:rows, 0:cols]
    pat = TEXT_I[(cc_ + ROW_OFF[rr_ % len(ROW_OFF)]) % len(TEXT)]
    idx = np.where(idx < 0, pat, idx)
    has &= ~((idx == 0) & (col.max(-1) < 1))

    bg = np.broadcast_to(BG, (rows, cols, 3)).copy()
    halo = np.asarray(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(1.0, 3.0 / cw))), np.float32)
    bg = bg + 0.25 * halo + 0.05 * col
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
    W, Hh = cols * cw, rows * ch
    bg_up = np.asarray(Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).resize((W, Hh), Image.BILINEAR), np.float32)
    g = (at[idx] * has[:, :, None, None]).transpose(0, 2, 1, 3).reshape(Hh, W)
    colpx = np.repeat(np.repeat(np.clip(col * 1.1, 0, 255), ch, 0), cw, 1)
    img = bg_up + g[..., None] * (colpx - bg_up)
    img8 = np.clip(img, 0, 255).astype(np.uint8)
    glow = np.asarray(Image.fromarray(img8).filter(ImageFilter.GaussianBlur(6)), np.float32)
    out = np.clip(img + 0.6 * glow, 0, 255).astype(np.uint8)
    canvas = np.empty((VH, VW, 3), np.uint8)
    canvas[:] = BG.astype(np.uint8)
    y0, x0 = (VH - Hh) // 2, (VW - W) // 2
    canvas[y0:y0 + Hh, x0:x0 + W] = out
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
    ap = argparse.ArgumentParser(description="DNA double helix made of text, in your terminal")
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
        print("stills ok", NP, "particles")
    elif a.export:
        export(a.export, a.audio, a.audio_start)
    else:
        play_terminal(a.audio, a.audio_start, fullscreen=not a.no_fs, aspect=a.aspect, loop=not a.once)
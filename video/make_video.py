"""Render the 3-minute ISAC counter-drone explainer (1920x1080, 30 fps, H.264 + AAC).

    python video/make_video.py --preview 5,25,45      # PNG stills at those seconds
    python video/make_video.py                        # full render -> video/isac_counter_drone.mp4

Every frame is drawn with matplotlib (pure motion graphics, no stock footage),
rendered in parallel chunks, encoded with the ffmpeg binary shipped with
imageio-ffmpeg and muxed with a synthesised ambient soundtrack.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
from multiprocessing import Pool

import imageio_ffmpeg
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba  # noqa: E402
from matplotlib.patches import (Arc, Circle, Ellipse, FancyArrowPatch,  # noqa: E402
                                FancyBboxPatch, Polygon, Rectangle, Wedge)

W, H, FPS = 1920, 1080, 30
DUR = 180.0
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
OUT = os.path.join(HERE, "isac_counter_drone.mp4")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# ------------------------------------------------------------------ palette
C_LOW, C_HIGH = "#030817", "#0b1d3d"
CYAN, BLUE, TEAL = "#22d3ee", "#3b82f6", "#2dd4bf"
MAGENTA, AMBER, GREEN = "#f472b6", "#fbbf24", "#34d399"
RED, VIOLET, WHITE, MUTED = "#f87171", "#a78bfa", "#eaf4ff", "#8fa8cc"
STEEL, PANEL, INK = "#9fb3d1", "#0e2142", "#030817"
HEAD = ["Bahnschrift", "Segoe UI Symbol", "DejaVu Sans"]
BODY = ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"]
plt.rcParams["font.family"] = BODY
plt.rcParams["mathtext.fontset"] = "dejavusans"
STROKE = [pe.withStroke(linewidth=7, foreground=INK)]
RD_CMAP = LinearSegmentedColormap.from_list("rd", [INK, "#0b3b6e", "#1d7fb8", CYAN, "#ffffff"])


# ------------------------------------------------------------------ helpers
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def appear(t, t0, d=0.7):
    return ease((t - t0) / d)


def lerp(a, b, u):
    return a + (b - a) * u


def T(ax, x, y, s, size=26, color=WHITE, a=1.0, weight="normal", ha="left", va="center",
      font=None, stroke=False, z=20, dy=0.0, rot=0):
    if a <= 0.01:
        return
    ax.text(x, y + dy, s, fontsize=size, color=color, alpha=min(a, 1.0), fontweight=weight,
            ha=ha, va=va, fontfamily=font or BODY, zorder=z, rotation=rot,
            path_effects=STROKE if stroke else None)


def reveal(ax, t, t0, x, y, s, size=26, color=WHITE, **kw):
    a = appear(t, t0)
    T(ax, x, y, s, size, color, a, dy=-18 * (1 - a), **kw)


def glow_line(ax, xs, ys, color, a=1.0, lw=2.5, z=8, ls="-"):
    for k, (w, al) in enumerate(((lw * 5, 0.06), (lw * 2.6, 0.14), (lw, 1.0))):
        ax.plot(xs, ys, color=color, lw=w, alpha=a * al, zorder=z + k, solid_capstyle="round",
                ls=ls if k == 2 else "-")


def glow_dot(ax, x, y, r, color, a=1.0, z=12):
    for k, (f, al) in enumerate(((3.2, 0.08), (2.0, 0.18), (1.0, 1.0))):
        ax.add_patch(Circle((x, y), r * f, color=color, alpha=a * al, lw=0, zorder=z + k))


def pill_w(s, size, pad=18):
    return len(s) * size * 0.70 + 2 * pad


def pill(ax, x, y, s, color, a=1.0, size=20, fc=PANEL, ha="center", pad=18, h=46, z=30):
    if a <= 0.01:
        return
    w = pill_w(s, size, pad)
    x0 = x - w / 2 if ha == "center" else x
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc=fc, ec=color, lw=1.6, alpha=a * 0.95, zorder=z))
    T(ax, x0 + w / 2, y, s, size, color, a, weight="bold", ha="center", z=z + 1)


def card(ax, x0, y0, w, h, ec=CYAN, a=1.0, z=5, glow=0.0):
    if a <= 0.01:
        return
    if glow > 0:
        for k, (pad, al) in enumerate(((16, 0.05), (9, 0.10), (4, 0.18))):
            ax.add_patch(FancyBboxPatch((x0 - pad, y0 - pad), w + 2 * pad, h + 2 * pad,
                                        boxstyle=f"round,pad=0,rounding_size={22 + pad}",
                                        fc="none", ec=ec, lw=3, alpha=a * al * glow, zorder=z))
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=22",
                                fc=PANEL, ec=ec, lw=1.6, alpha=a * 0.92, zorder=z + 1))


# ------------------------------------------------------------------ icons
def tower(ax, x, y, s=1.0, a=1.0, z=10, beacon_t=0.0):
    h = 250 * s
    c = STEEL
    ax.plot([x - 34 * s, x - 7 * s], [y, y + h], color=c, lw=3 * s, alpha=a, zorder=z)
    ax.plot([x + 34 * s, x + 7 * s], [y, y + h], color=c, lw=3 * s, alpha=a, zorder=z)
    n = 7
    for i in range(n):
        y1, y2 = y + h * i / n, y + h * (i + 1) / n
        w1, w2 = 34 * s - 27 * s * i / n, 34 * s - 27 * s * (i + 1) / n
        ax.plot([x - w1, x + w2], [y1, y2], color=c, lw=1.4 * s, alpha=a * 0.8, zorder=z)
        ax.plot([x + w1, x - w2], [y1, y2], color=c, lw=1.4 * s, alpha=a * 0.8, zorder=z)
    for dx in (-17, 0, 17):
        ax.add_patch(FancyBboxPatch((x + dx * s - 5 * s, y + h - 62 * s), 10 * s, 46 * s,
                                    boxstyle=f"round,pad=0,rounding_size={3 * s}", fc="#cfe0f5",
                                    ec="none", alpha=a, zorder=z + 1))
    ax.plot([x, x], [y + h, y + h + 26 * s], color=c, lw=2 * s, alpha=a, zorder=z)
    blink = 0.55 + 0.45 * math.sin(beacon_t * 4)
    glow_dot(ax, x, y + h + 28 * s, 5 * s, RED, a * blink, z=z + 2)
    return x, y + h - 30 * s


def receiver(ax, x, y, s=1.0, color=GREEN, a=1.0, z=10):
    ax.plot([x, x], [y, y + 150 * s], color=STEEL, lw=4 * s, alpha=a, zorder=z)
    ax.add_patch(FancyBboxPatch((x + 4 * s, y + 118 * s), 16 * s, 64 * s,
                                boxstyle=f"round,pad=0,rounding_size={4 * s}", fc=color, ec="none",
                                alpha=a, zorder=z + 1))
    ax.add_patch(FancyBboxPatch((x - 30 * s, y + 40 * s), 24 * s, 30 * s,
                                boxstyle=f"round,pad=0,rounding_size={4 * s}", fc="#1e3a63",
                                ec=color, lw=1.4, alpha=a, zorder=z + 1))
    return x + 12 * s, y + 150 * s


def drone(ax, x, y, s=1.0, a=1.0, t=0.0, color=WHITE, z=14):
    if a <= 0.01:
        return
    for dx in (-44, 44):
        ax.plot([x, x + dx * s], [y, y + 6 * s], color=color, lw=3 * s, alpha=a, zorder=z)
        spin = abs(math.cos(t * 23 + dx))
        ax.add_patch(Ellipse((x + dx * s, y + 9 * s), (10 + 38 * spin) * s, 5 * s, color=STEEL,
                             alpha=a * 0.85, zorder=z))
    ax.add_patch(FancyBboxPatch((x - 18 * s, y - 7 * s), 36 * s, 14 * s,
                                boxstyle=f"round,pad=0,rounding_size={6 * s}", fc=color, ec="none",
                                alpha=a, zorder=z + 1))
    ax.plot([x - 10 * s, x - 14 * s], [y - 7 * s, y - 16 * s], color=color, lw=2 * s, alpha=a, zorder=z)
    ax.plot([x + 10 * s, x + 14 * s], [y - 7 * s, y - 16 * s], color=color, lw=2 * s, alpha=a, zorder=z)
    glow_dot(ax, x, y - 2 * s, 2.5 * s, RED if int(t * 2) % 2 else GREEN, a, z=z + 2)


def drone_top(ax, x, y, s=1.0, color=WHITE, a=1.0, z=16):
    for ang in (45, 135):
        r = math.radians(ang)
        ax.plot([x - 13 * s * math.cos(r), x + 13 * s * math.cos(r)],
                [y - 13 * s * math.sin(r), y + 13 * s * math.sin(r)], color=color, lw=2.4 * s,
                alpha=a, zorder=z)
    for ang in (45, 135, 225, 315):
        r = math.radians(ang)
        ax.add_patch(Circle((x + 13 * s * math.cos(r), y + 13 * s * math.sin(r)), 6 * s, fc="none",
                            ec=color, lw=1.6 * s, alpha=a, zorder=z))


def phone(ax, x, y, s=1.0, color=TEAL, a=1.0, z=10):
    ax.add_patch(FancyBboxPatch((x - 16 * s, y), 32 * s, 58 * s, boxstyle=f"round,pad=0,rounding_size={7 * s}",
                                fc="#1e3a63", ec=color, lw=2, alpha=a, zorder=z))
    ax.add_patch(Rectangle((x - 11 * s, y + 8 * s), 22 * s, 40 * s, fc=color, alpha=a * 0.35, zorder=z + 1))


def server(ax, x, y, s=1.0, color=VIOLET, a=1.0, z=10):
    for k in range(3):
        ax.add_patch(FancyBboxPatch((x - 32 * s, y + k * 22 * s), 64 * s, 18 * s,
                                    boxstyle=f"round,pad=0,rounding_size={3 * s}", fc="#1e3a63",
                                    ec=color, lw=1.6, alpha=a, zorder=z))
        glow_dot(ax, x + 22 * s, y + k * 22 * s + 9 * s, 2.5 * s, color, a, z=z + 1)


def rings(ax, x, y, t, color, speed=260.0, spacing=120.0, rmax=1700.0, a=0.45, lw=2.0,
          theta=(-8, 188), z=6):
    if t <= 0:
        return
    k0 = int((t * speed - rmax) // spacing)
    for k in range(max(k0, 0), int(t * speed // spacing) + 1):
        r = t * speed - k * spacing
        if 4 < r < rmax:
            al = a * (1 - r / rmax) ** 1.3
            ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=theta[0], theta2=theta[1], color=color,
                             lw=lw, alpha=al, zorder=z))


# ------------------------------------------------------------------ scenery
RNG = np.random.default_rng(7)
_B = []
xb = -20
while xb < W + 20:
    bw = RNG.uniform(45, 120)
    bh = RNG.uniform(40, 230)
    _B.append((xb, bw, bh))
    xb += bw + RNG.uniform(2, 14)
_WIN = []
for (bx, bw, bh) in _B:
    for _ in range(int(bw * bh / 900)):
        _WIN.append((bx + RNG.uniform(6, bw - 6), 80 + RNG.uniform(8, bh - 8)))
_WIN = np.array(_WIN)
_WIN_PHASE = RNG.uniform(0, 6.28, len(_WIN))
STARS = np.column_stack([RNG.uniform(0, W, 160), RNG.uniform(300, H, 160)])
STAR_PH = RNG.uniform(0, 6.28, 160)


def _background():
    gy, gx = np.mgrid[0:1:270j, 0:1:480j]
    low, high = np.array(to_rgb(C_LOW)), np.array(to_rgb(C_HIGH))
    base = low + (high - low) * (0.25 + 0.55 * gy)[..., None]
    glow = np.exp(-((gx - 0.5) ** 2 / 0.12 + (gy - 0.55) ** 2 / 0.08))[..., None]
    img = base + glow * np.array([0.02, 0.06, 0.12])
    return np.clip(img, 0, 1)


BG = _background()


def skyline(ax, t, a=1.0, z=4):
    ax.add_patch(Rectangle((0, 0), W, 80, fc="#06112a", alpha=a, zorder=z))
    for (bx, bw, bh) in _B:
        ax.add_patch(Rectangle((bx, 80), bw, bh, fc="#0a1a38", ec="#13305e", lw=1, alpha=a, zorder=z))
    ax.scatter(_WIN[:, 0], _WIN[:, 1], s=5, c=AMBER, alpha=a * 0.55, zorder=z + 1, linewidths=0)


class MapView:
    def __init__(self, cx, cy, scale):
        self.cx, self.cy, self.s = cx, cy, scale

    def __call__(self, x, y):
        return self.cx + x * self.s, self.cy + y * self.s

    def grid(self, ax, a=1.0, extent=1900, step=500):
        e = extent * self.s
        ax.add_patch(FancyBboxPatch((self.cx - e, self.cy - e), 2 * e, 2 * e,
                                    boxstyle="round,pad=0,rounding_size=24", fc="#071733",
                                    ec="#1c3d6e", lw=1.5, alpha=a * 0.9, zorder=2))
        for v in range(-extent + extent % step, extent + 1, step):
            X, _ = self(v, 0)
            _, Y = self(0, v)
            ax.plot([X, X], [self.cy - e, self.cy + e], color="#16345f", lw=1, alpha=a, zorder=3)
            ax.plot([self.cx - e, self.cx + e], [Y, Y], color="#16345f", lw=1, alpha=a, zorder=3)
        rng = np.random.default_rng(3)
        for _ in range(34):
            bx, by = rng.uniform(-1750, 1550, 2)
            bw, bh = rng.uniform(80, 260, 2)
            X, Y = self(bx, by)
            ax.add_patch(Rectangle((X, Y), bw * self.s, bh * self.s, fc="#0c2346", ec="none",
                                   alpha=a * 0.8, zorder=3))


TX = np.array([0.0, 0.0])
RXS = [np.array(p) for p in ([1400, 100], [-200, 1500], [-1200, -800], [900, -1100])]
RX_COL = [BLUE, GREEN, AMBER, VIOLET]


def ellipse_pts(f1, f2, p, frac=1.0, n=240):
    S = np.linalg.norm(p - f1) + np.linalg.norm(p - f2)
    c = np.linalg.norm(f2 - f1) / 2
    a = S / 2
    b = math.sqrt(max(a * a - c * c, 1.0))
    ctr = (f1 + f2) / 2
    ang = math.atan2(*(f2 - f1)[::-1])
    th = np.linspace(0, 2 * math.pi * frac, max(int(n * frac), 2))
    x, y = a * np.cos(th), b * np.sin(th)
    ca, sa = math.cos(ang), math.sin(ang)
    return ctr[0] + ca * x - sa * y, ctr[1] + sa * x + ca * y


# ================================================================== scenes
def radar_scope(ax, t, cx=960, cy=540, R=470, a=1.0):
    for r in np.arange(R / 4, R + 1, R / 4):
        ax.add_patch(Circle((cx, cy), r, fc="none", ec=CYAN, lw=1.2, alpha=0.16 * a, zorder=3))
    for ang in range(0, 180, 30):
        rr = math.radians(ang)
        ax.plot([cx - R * math.cos(rr), cx + R * math.cos(rr)], [cy - R * math.sin(rr), cy + R * math.sin(rr)],
                color=CYAN, lw=0.8, alpha=0.08 * a, zorder=3)
    th = (90 - t * 55) % 360
    for k in range(22):
        ax.add_patch(Wedge((cx, cy), R, th + k * 2.2, th + (k + 1) * 2.2, color=CYAN,
                           alpha=0.20 * a * (1 - k / 22) ** 1.6, lw=0, zorder=4))
    rr = math.radians(th)
    glow_line(ax, [cx, cx + R * math.cos(rr)], [cy, cy + R * math.sin(rr)], CYAN, a * 0.9, lw=2)
    for (ba, br) in ((40, 0.62), (128, 0.81), (215, 0.47), (300, 0.72), (75, 0.9)):
        since = (ba - th) % 360
        al = math.exp(-since / 70)
        x, y = cx + R * br * math.cos(math.radians(ba)), cy + R * br * math.sin(math.radians(ba))
        glow_dot(ax, x, y, 5, MAGENTA, a * al, z=6)


def s_title(ax, t, d):
    radar_scope(ax, t, a=0.75)
    a = appear(t, 1.0, 1.0)
    T(ax, 960, 615, "ISAC Counter-Drone", 84, WHITE, a, weight="bold", ha="center", font=HEAD,
      stroke=True, dy=-30 * (1 - a))
    lw = 760 * ease((t - 2.0) / 1.2)
    if lw > 2:
        glow_line(ax, [960 - lw / 2, 960 + lw / 2], [545, 545], CYAN, 1.0, lw=3)
    reveal(ax, t, 2.6, 960, 490, "Turning 4G / 5G cell towers into a silent drone-detection network",
           31, WHITE, ha="center", stroke=True)
    tags = (("4G LTE", BLUE), ("5G NR", VIOLET), ("Passive radar", MAGENTA),
            ("Integrated Sensing & Communication", CYAN))
    ws = [pill_w(s, 19) for s, _ in tags]
    x = 960 - (sum(ws) + 22 * (len(ws) - 1)) / 2
    for i, ((s, c), w) in enumerate(zip(tags, ws)):
        pill(ax, x + w / 2, 405, s, c, appear(t, 4.6 + 0.5 * i), size=19)
        x += w + 22
    reveal(ax, t, 8.0, 960, 150, "by Ahmad ALJesirawi", 22, MUTED, ha="center", stroke=True)


def s_problem(ax, t, d):
    skyline(ax, t)
    x1 = lerp(-120, 2050, t / d)
    drone(ax, x1, 420 + 18 * math.sin(t * 1.4), 1.0, appear(t, 0.2), t)
    x2 = lerp(2050, -150, (t - 1.5) / (d - 1.5))
    drone(ax, x2, 500 + 12 * math.sin(t * 1.1 + 1), 0.8, appear(t, 1.8), t + 1)
    drone(ax, 1150 + 40 * math.sin(t * 0.5), 360 + 10 * math.sin(t * 1.7), 0.65, appear(t, 3.0), t + 2)

    fade = 1 - appear(t, 14.5, 0.8)
    T(ax, 120, 915, "Small drones are a new kind of threat", 46, WHITE, appear(t, 0.4) * fade,
      weight="bold", font=HEAD)
    items = (("Tiny", "radar cross-section ≈ 0.01 m², about the size of a bird", AMBER),
             ("Low & slow", "fly below 120 m, hidden in ground clutter", CYAN),
             ("Cheap & many", "hundreds can be launched at once", MAGENTA))
    for i, (h, s, c) in enumerate(items):
        a = appear(t, 2.0 + 1.6 * i) * fade
        y = 805 - 82 * i
        glow_dot(ax, 132, y, 7, c, a)
        T(ax, 158, y + 14, h, 27, c, a, weight="bold", dy=-12 * (1 - a))
        T(ax, 158, y - 18, s, 21, MUTED, a, dy=-12 * (1 - a))
    # conventional radar on a roof, emitting -> targeted
    ra = appear(t, 7.5) * fade
    if ra > 0.01:
        rx, ry = 1560, 300
        ax.add_patch(Rectangle((rx - 6, ry), 12, 46, fc=STEEL, alpha=ra, zorder=9))
        ax.add_patch(Wedge((rx, ry + 62), 46, 200 + 30 * math.sin(t), 340 + 30 * math.sin(t), width=10,
                           color="#cfe0f5", alpha=ra, zorder=9))
        rings(ax, rx, ry + 62, t - 7.5, RED, speed=330, spacing=95, rmax=520, a=0.5 * ra, theta=(0, 180))
        ta = appear(t, 10.0) * fade
        if ta > 0.01:
            blink = 0.6 + 0.4 * math.sin(t * 9)
            cx, cy = rx, ry + 50
            ax.add_patch(Circle((cx, cy), 70, fc="none", ec=RED, lw=2.5, alpha=ta * blink, zorder=12))
            ax.add_patch(Circle((cx, cy), 40, fc="none", ec=RED, lw=1.5, alpha=ta * blink, zorder=12))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ax.plot([cx + dx * 50, cx + dx * 95], [cy + dy * 50, cy + dy * 95], color=RED, lw=2.5,
                        alpha=ta * blink, zorder=12)
        reveal(ax, t, 9.5, 1560, 880, "Conventional radars transmit", 30, WHITE, weight="bold",
               ha="center", stroke=True)
        reveal(ax, t, 10.6, 1560, 836, "so they can be found, jammed and attacked", 23, RED,
               ha="center", stroke=True)
    a = appear(t, 15.2, 0.9)
    T(ax, 960, 760, "We need sensors that are everywhere,", 46, WHITE, a, weight="bold", ha="center",
      font=HEAD, stroke=True, dy=-20 * (1 - a))
    T(ax, 960, 690, "cheap and silent.", 46, CYAN, appear(t, 16.2, 0.9), weight="bold", ha="center",
      font=HEAD, stroke=True)


def _drone_pos_idea(t):
    u = ease((t - 3.5) / 3.0)
    return lerp(2100, 960, u) + 50 * math.sin(0.35 * t), 720 + 14 * math.sin(1.3 * t)


def s_idea(ax, t, d):
    skyline(ax, t, 0.85)
    ptx = tower(ax, 300, 80, 1.05, 1.0, beacon_t=t)
    prx = receiver(ax, 1640, 80, 1.1, GREEN)
    rings(ax, ptx[0], ptx[1], t, CYAN, speed=300, spacing=130, rmax=1750, a=0.42)
    T(ax, 300, 420, "4G / 5G cell tower", 20, CYAN, appear(t, 1.0), ha="center", weight="bold", stroke=True)
    T(ax, 1640, 280, "sensing receiver", 20, GREEN, appear(t, 2.0), ha="center", weight="bold", stroke=True)
    dx, dy = _drone_pos_idea(t)
    drone(ax, dx, dy, 1.15, appear(t, 3.5), t)
    rings(ax, dx, dy - 4, t - 6.0, MAGENTA, speed=240, spacing=105, rmax=950, a=0.55, theta=(0, 360), lw=1.8)
    pa = appear(t, 8.0, 1.0)
    if pa > 0.01:
        glow_line(ax, [ptx[0], prx[0]], [ptx[1], prx[1]], CYAN, pa * 0.9, lw=2.2, ls=(0, (6, 6)))
        glow_line(ax, [ptx[0], dx], [ptx[1], dy], MAGENTA, pa, lw=2.6)
        glow_line(ax, [dx, prx[0]], [dy, prx[1]], MAGENTA, pa, lw=2.6)
        for (p0, p1, c, per) in (((ptx[0], ptx[1]), (dx, dy), MAGENTA, 2.2), ((dx, dy), prx, MAGENTA, 2.2),
                                 ((ptx[0], ptx[1]), prx, CYAN, 1.8)):
            u = ((t - 8.0) / per) % 1.0
            glow_dot(ax, lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u), 6, c, pa, z=14)
        T(ax, 980, 255, "direct path", 22, CYAN, pa, ha="center", weight="bold", stroke=True)
        T(ax, dx + 70, dy + 70, "echo", 24, MAGENTA, pa, weight="bold", stroke=True)
    reveal(ax, t, 0.4, 120, 940, "Reuse the signal already in the air", 46, WHITE, weight="bold", font=HEAD,
           stroke=True)
    reveal(ax, t, 1.4, 120, 885, "Every 4G/5G tower transmits all the time. A drone reflects a tiny echo.",
           24, MUTED, stroke=True)
    reveal(ax, t, 12.0, 1260, 720, "Echo delay  →  distance", 28, CYAN, weight="bold", stroke=True)
    reveal(ax, t, 13.6, 1260, 665, "Doppler shift  →  speed", 28, MAGENTA, weight="bold", stroke=True)
    a = appear(t, 17.0, 0.9)
    if a > 0.01:
        ax.add_patch(FancyBboxPatch((390, 128), 1140, 70, boxstyle="round,pad=0,rounding_size=35",
                                    fc=PANEL, ec=GREEN, lw=1.6, alpha=0.95 * a, zorder=29))
        T(ax, 960, 163, "No transmitter of our own: silent, can't be jammed or located", 24, WHITE, a,
          ha="center", weight="bold", z=31)


UAV = np.array([600.0, 500.0])
UAV_V = np.array([12.0, -6.0])


def s_ellipse(ax, t, d):
    m = MapView(720, 505, 0.205)
    m.grid(ax, appear(t, 0.0, 0.8))
    tx, ty = m(*TX)
    ax.add_patch(Polygon([[tx - 15, ty - 11], [tx + 15, ty - 11], [tx, ty + 17]], color=RED,
                         alpha=appear(t, 0.5), zorder=20))
    T(ax, tx + 22, ty - 22, "cell tower", 18, RED, appear(t, 0.5), weight="bold", stroke=True)
    starts = [1.5, 7.0, 11.0, 12.2]
    for i, (rx, col, t0) in enumerate(zip(RXS, RX_COL, starts)):
        a = appear(t, t0 - 0.4, 0.5)
        X, Y = m(*rx)
        if a > 0.01:
            ax.add_patch(FancyBboxPatch((X - 11, Y - 11), 22, 22, boxstyle="round,pad=0,rounding_size=4",
                                        fc=col, ec=WHITE, lw=1.2, alpha=a, zorder=20))
            T(ax, X + 18, Y + (-26 if i == 0 else 20), f"Rx {i + 1}", 17, col, a, weight="bold", stroke=True)
        frac = ease((t - t0) / 2.4)
        if frac > 0.002:
            ex, ey = ellipse_pts(TX, rx, UAV, frac)
            sx, sy = m(ex, ey)
            glow_line(ax, sx, sy, col, 0.95, lw=2.2, z=9)
    # two candidate points after two ellipses
    ca = appear(t, 9.6) * (1 - appear(t, 13.5, 0.6))
    if ca > 0.01:
        ex, ey = ellipse_pts(TX, RXS[0], UAV, 1.0, 2000)
        S2 = np.linalg.norm(UAV - TX) + np.linalg.norm(UAV - RXS[1])
        f = np.hypot(ex - TX[0], ey - TX[1]) + np.hypot(ex - RXS[1][0], ey - RXS[1][1]) - S2
        idx = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        pulse = 0.6 + 0.4 * math.sin(t * 6)
        for i in idx[:2]:
            X, Y = m(ex[i], ey[i])
            ax.add_patch(Circle((X, Y), 15, fc="none", ec=WHITE, lw=2.2, alpha=ca * pulse, zorder=22))
            T(ax, X + 20, Y - 26, "?", 26, WHITE, ca, weight="bold", stroke=True)
    X, Y = m(*UAV)
    fa = appear(t, 14.2)
    if fa > 0.01:
        r = 24 + 10 * math.sin(t * 5)
        ax.add_patch(Circle((X, Y), r, fc="none", ec=WHITE, lw=2.5, alpha=fa, zorder=22))
        drone_top(ax, X, Y, 1.0, WHITE, fa, z=23)
        T(ax, X - 30, Y + 42, "drone", 20, WHITE, fa, weight="bold", ha="right", stroke=True)
    va = appear(t, 17.2)
    if va > 0.01:
        vx, vy = UAV_V * 12 * m.s * 4 * va
        ax.add_patch(FancyArrowPatch((X, Y), (X + vx, Y + vy), arrowstyle="-|>,head_length=12,head_width=8",
                                     color=GREEN, lw=3, alpha=va, zorder=24))
        T(ax, X + vx * 0.5 + 6, Y + vy * 0.5 - 34, "velocity", 18, GREEN, va, weight="bold", stroke=True)
    # narrative panel
    px = 1290
    reveal(ax, t, 0.3, px, 905, "Where is the drone?", 46, WHITE, weight="bold", font=HEAD)
    steps = ((1.5, "One tower + one receiver", "the drone lies somewhere on an ellipse", BLUE),
             (7.2, "A second receiver", "only two candidate points remain", GREEN),
             (11.4, "Three or more receivers", "one point: the drone's position", AMBER),
             (17.0, "Doppler at every receiver", "gives speed and heading", MAGENTA))
    for i, (t0, h, s, c) in enumerate(steps):
        a = appear(t, t0)
        y = 790 - 128 * i
        ax.add_patch(Circle((px + 18, y + 2), 18, fc="none", ec=c, lw=2, alpha=a, zorder=20))
        T(ax, px + 18, y + 2, str(i + 1), 18, c, a, weight="bold", ha="center")
        T(ax, px + 52, y + 14, h, 25, WHITE, a, weight="bold", dy=-12 * (1 - a))
        T(ax, px + 52, y - 22, s, 20, MUTED, a, dy=-12 * (1 - a))
    reveal(ax, t, 19.5, px, 215, r"$\rho = R_{tx} + R_{rx} - L$", 28, CYAN)
    reveal(ax, t, 20.2, px, 165, "bistatic range: extra path length of the echo", 18, MUTED)


# --- scene 5 data
_G = np.random.default_rng(11)
GRID_COL = _G.choice(["#0d2a52", "#12376b", "#0a2246", "#174382", "#0f3060"], size=(18, 18))
RD_NOISE = _G.exponential(1.0, size=(46, 60))
RD_PEAK = np.exp(-(((np.arange(46)[:, None] - 30) / 1.3) ** 2 + ((np.arange(60)[None, :] - 19) / 1.6) ** 2))
BARS = _G.uniform(0.02, 0.07, 41)


def s_receiver(ax, t, d):
    reveal(ax, t, 0.3, 120, 940, "Inside the sensing node", 46, WHITE, weight="bold", font=HEAD)
    reveal(ax, t, 1.2, 120, 885, "Software turns raw radio samples into drone detections", 24, MUTED)
    xs = [300, 740, 1180, 1620]
    t0s = [1.0, 6.0, 11.0, 16.0]
    titles = ["OFDM resource grid", "Channel   H = Y / X", "Remove clutter", "Range–Doppler map"]
    subs = ["known pilots: CRS, SSB or full grid", "echo response per subcarrier",
            "direct path and buildings cancelled", "the drone stands out: CFAR detection"]
    cols = [CYAN, TEAL, MAGENTA, AMBER]
    S, cy = 340, 540
    for i, (x, t0) in enumerate(zip(xs, t0s)):
        a = appear(t, t0)
        if a <= 0.01:
            continue
        active = t0 <= t < (t0s[i + 1] if i < 3 else 99)
        card(ax, x - S / 2 - 12, cy - S / 2 - 12, S + 24, S + 24, ec=cols[i] if active else "#2a4a7a", a=a,
             glow=1.0 if active else 0.0)
        x0, y0 = x - S / 2, cy - S / 2
        if i == 0:
            c = S / 18
            hi = int((t - t0) * 4) % 18
            for col in range(18):
                for row in range(18):
                    pilot = (col % 7 in (0, 4)) and ((row + (3 if col % 7 == 4 else 0)) % 6 == 0)
                    fc = cols[0] if pilot else GRID_COL[row, col]
                    al = a * (0.55 + 0.45 * math.sin(t * 3 + col * 0.3)) if pilot else a * 0.9
                    if col == hi:
                        al = min(1.0, al + 0.35)
                    ax.add_patch(Rectangle((x0 + col * c + 1, y0 + row * c + 1), c - 2, c - 2, fc=fc,
                                           alpha=al, lw=0, zorder=8))
        elif i == 1:
            u = np.linspace(0, 1, 160)
            for k in range(5):
                ph = t * (0.8 + 0.25 * k)
                yv = 0.5 + 0.30 * np.sin(2 * np.pi * (2 + 1.3 * k) * u + ph) * np.cos(2 * np.pi * 0.7 * u + k)
                glow_line(ax, x0 + 15 + (S - 30) * u, y0 + 30 + (S - 60) * (0.12 + 0.76 * (k + yv) / 5.6),
                          [TEAL, CYAN, BLUE, VIOLET, GREEN][k], a * 0.9, lw=1.6, z=9)
        elif i == 2:
            spike = lerp(0.95, 0.025, ease((t - 12.5) / 3.0))
            n = len(BARS)
            bw = (S - 30) / n
            for k in range(n):
                hgt = BARS[k] * (0.8 + 0.2 * math.sin(t * 4 + k))
                c = BLUE
                if k == n // 2:
                    hgt, c = spike, RED
                if k == n // 2 + 9:
                    hgt, c = 0.24, AMBER
                ax.add_patch(Rectangle((x0 + 15 + k * bw, y0 + 25), bw * 0.75, (S - 70) * hgt, fc=c,
                                       alpha=a, lw=0, zorder=9))
            lab = "before: direct path dominates" if t < 13.5 else "after: drone echo visible"
            T(ax, x, y0 + S - 22, lab, 16, RED if t < 13.5 else GREEN, a, ha="center", weight="bold")
            T(ax, x0 + 15 + (n // 2 + 9) * bw, y0 + 25 + (S - 70) * 0.24 + 18, "drone", 15, AMBER,
              a * appear(t, 14.5), ha="center", weight="bold")
        else:
            gain = 18 * ease((t - 16.5) / 3.0)
            img = RD_NOISE * (0.9 + 0.1 * np.sin(t * 2 + RD_NOISE)) + gain * RD_PEAK
            ax.imshow(10 * np.log10(img + 0.05), extent=[x0 + 10, x0 + S - 10, y0 + 10, y0 + S - 10],
                      cmap=RD_CMAP, vmin=-3, vmax=13, origin="lower", aspect="auto", alpha=a, zorder=9,
                      interpolation="bicubic")
            ca = appear(t, 19.5)
            if ca > 0.01:
                px_ = x0 + 10 + (S - 20) * (19.5 / 60)
                py_ = y0 + 10 + (S - 20) * (30.5 / 46)
                ax.add_patch(Circle((px_, py_), 22 + 3 * math.sin(t * 6), fc="none", ec=RED, lw=3,
                                    alpha=ca, zorder=12))
        T(ax, x, cy - S / 2 - 50, f"{i + 1}   {titles[i]}", 23, cols[i], a, weight="bold", ha="center")
        T(ax, x, cy - S / 2 - 88, subs[i], 18, MUTED, a, ha="center")
        if i > 0:
            ax0, ax1 = xs[i - 1] + S / 2 + 16, x - S / 2 - 16
            glow_line(ax, [ax0, ax1 - 6], [cy, cy], cols[i], a * 0.8, lw=2.2)
            ax.add_patch(Polygon([[ax1 + 2, cy], [ax1 - 12, cy + 9], [ax1 - 12, cy - 9]], color=cols[i],
                                 alpha=a, zorder=12))
            u = ((t - t0) * 0.9) % 1
            glow_dot(ax, lerp(ax0, ax1, u), cy, 4, cols[i], a, z=13)
    a = appear(t, 21.0, 0.9)
    if a > 0.01:
        ax.add_patch(FancyBboxPatch((430, 105), 1060, 70, boxstyle="round,pad=0,rounding_size=35",
                                    fc=PANEL, ec=AMBER, lw=1.8, alpha=0.95 * a, zorder=29))
        T(ax, 960, 140, "Detection:  283.0 m bistatic range  ·  −7.95 m/s  ·  SNR 30.8 dB", 25, AMBER, a,
          ha="center", weight="bold", z=31)
    reveal(ax, t, 23.0, 960, 72, "a real result from the 5G simulation (true value 283.1 m, −7.98 m/s)", 18,
           MUTED, ha="center")


# --- scene 6
def _uav_paths(tau):
    p1 = np.array([250 + 650 * math.cos(0.12 * tau + 0.6), 250 + 520 * math.sin(0.12 * tau + 0.6), 120])
    p2 = np.array([-1550 + 42 * tau, -420 - 12 * tau + 70 * math.sin(0.25 * tau), 85])
    p3 = np.array([1450 - 48 * (tau - 9), -1350 + 52 * (tau - 9), 150])
    return [p1, p2, p3]


def _track_est(k, tau):
    p = _uav_paths(tau)[k]
    n = np.array([4 * math.sin(1.7 * tau + k), 4 * math.cos(1.3 * tau + 2 * k), 0])
    return p + n


def s_track(ax, t, d):
    m = MapView(700, 495, 0.195)
    m.grid(ax, appear(t, 0.0, 0.8))
    tx, ty = m(*TX)
    ax.add_patch(Polygon([[tx - 14, ty - 10], [tx + 14, ty - 10], [tx, ty + 16]], color=RED, zorder=20))
    for i, (rx, col) in enumerate(zip(RXS, RX_COL)):
        X, Y = m(*rx)
        ax.add_patch(FancyBboxPatch((X - 10, Y - 10), 20, 20, boxstyle="round,pad=0,rounding_size=4", fc=col,
                                    ec=WHITE, lw=1.2, zorder=20))
        ph = (t * 2 + i * 0.13) % 1
        ax.add_patch(Circle((X, Y), 12 + 40 * ph, fc="none", ec=col, lw=1.5, alpha=0.6 * (1 - ph), zorder=19))
    starts = [0.5, 1.5, 9.0]
    colors = [CYAN, MAGENTA, GREEN]
    rows = []
    for k in range(3):
        if t < starts[k]:
            continue
        age = t - starts[k]
        taus = np.arange(max(starts[k], t - 9), t, 0.1)
        if len(taus) > 2:
            pts = np.array([m(*_track_est(k, s)[:2]) for s in taus])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            al = np.linspace(0.25, 1.0, len(segs))
            lc = LineCollection(segs, colors=[to_rgba(colors[k], a_) for a_ in al], linewidths=4.5, zorder=15)
            ax.add_collection(lc)
        p = _track_est(k, t)
        X, Y = m(p[0], p[1])
        confirmed = age > 1.5
        a = appear(t, starts[k], 0.5)
        drone_top(ax, X, Y, 0.95, colors[k], a, z=22)
        ax.add_patch(Circle((X, Y), 26, fc="none", ec=colors[k], lw=2.2, alpha=a, zorder=21,
                            ls="-" if confirmed else (0, (4, 4))))
        T(ax, X + 32, Y + 26, f"UAV-{k + 1}", 18, colors[k], a, weight="bold", stroke=True)
        v = (_uav_paths(t + 0.05)[k] - _uav_paths(t - 0.05)[k]) / 0.1 / 4      # playback x4
        rows.append((k, p, v, confirmed, a))
    T(ax, 1050, 108, "playback ×4", 16, MUTED, appear(t, 1.0), ha="right")
    reveal(ax, t, 0.3, 120, 965, "From detections to live tracks", 46, WHITE, weight="bold", font=HEAD)
    px = 1290
    card(ax, px - 30, 210, 600, 700, ec="#2a4a7a", a=appear(t, 0.6))
    T(ax, px, 865, "LIVE TRACKS", 22, AMBER, appear(t, 0.8), weight="bold")
    for j, (k, p, v, conf, a) in enumerate(rows):
        y = 790 - 150 * j
        glow_dot(ax, px + 10, y, 7, colors[k], a)
        T(ax, px + 34, y, f"UAV-{k + 1}", 24, WHITE, a, weight="bold")
        T(ax, px + 160, y, "confirmed" if conf else "tentative", 17, GREEN if conf else AMBER, a, weight="bold")
        hdg = (math.degrees(math.atan2(v[0], v[1])) + 360) % 360
        T(ax, px + 34, y - 42, f"E {p[0]:+6.0f} m    N {p[1]:+6.0f} m    alt {p[2]:.0f} m", 19, MUTED, a)
        T(ax, px + 34, y - 78, f"speed {np.linalg.norm(v[:2]):4.1f} m/s     heading {hdg:03.0f}°", 19, MUTED, a)
    a = appear(t, 4.0)
    T(ax, px, 300, "Kalman tracking  ·  ghost rejection", 20, WHITE, a, weight="bold")
    T(ax, px, 258, "≈ 1–2 m accuracy in simulation", 20, GREEN, a, weight="bold")


def s_modes(ax, t, d):
    reveal(ax, t, 0.3, 960, 950, "Three ways to deploy", 48, WHITE, weight="bold", ha="center", font=HEAD)
    reveal(ax, t, 1.0, 960, 892, "from a quick passive pilot to full network integration", 24, MUTED, ha="center")
    specs = [
        ("Passive LTE", "no operator needed", BLUE,
         ["SDR listens to existing cells", "regenerates the CRS pilots", "fast pilots, covert sites"]),
        ("Integrated 4G / 5G", "with the operator", VIOLET,
         ["taps the base-station signal", "+13 dB, removes far clutter (ECA)", "national coverage"]),
        ("Uplink 5G sensing", "with the operator", TEAL,
         ["uses phones' known SRS signals", "extra geometry in dense cities", "ready for 3GPP ISAC"]),
    ]
    for i, (title, tag, col, lines) in enumerate(specs):
        a = appear(t, 1.8 + 2.2 * i, 0.8)
        if a <= 0.01:
            continue
        cx = [400, 960, 1520][i]
        dy = -40 * (1 - a)
        hl = appear(t, 11.0) if i == 1 else 0.0
        card(ax, cx - 250, 170 + dy, 500, 620, ec=col, a=a, glow=hl)
        base = 560 + dy
        tower(ax, cx - 120, base, 0.5, a, z=10, beacon_t=t)
        ttop = (cx - 120, base + 110)
        if i == 0:
            rtop = receiver(ax, cx + 120, base, 0.62, col, a)
            dxy = (cx, base + 175 + 8 * math.sin(t * 1.5))
            drone(ax, dxy[0], dxy[1], 0.55, a, t)
            glow_line(ax, [ttop[0], dxy[0], rtop[0]], [ttop[1], dxy[1], rtop[1]], MAGENTA, a * 0.8, lw=1.6, z=9)
        elif i == 1:
            server(ax, cx + 110, base + 20, 0.9, col, a)
            glow_line(ax, [cx - 100, cx + 70], [base + 40, base + 40], col, a, lw=2.2, z=9)
            u = (t * 0.8) % 1
            glow_dot(ax, lerp(cx - 100, cx + 70, u), base + 40, 4, col, a, z=14)
        else:
            phone(ax, cx + 110, base + 10, 1.0, col, a)
            rings(ax, cx + 110, base + 70, (t * 1.0) % 2.5, col, speed=90, spacing=40, rmax=200, a=0.6 * a,
                  theta=(100, 200), lw=1.6, z=11)
        T(ax, cx, 500 + dy, title, 32, col, a, weight="bold", ha="center", font=HEAD)
        pill(ax, cx, 448 + dy, tag, GREEN if i == 0 else AMBER, a, size=16, h=38)
        for j, ln in enumerate(lines):
            T(ax, cx - 200, 378 - 52 * j + dy, "•  " + ln, 21, WHITE if j == 0 else MUTED, a)
    reveal(ax, t, 11.5, 960, 812, "recommended for 5G", 22, AMBER, weight="bold", ha="center")


def s_results(ax, t, d):
    reveal(ax, t, 0.3, 120, 940, "Where it stands", 46, WHITE, weight="bold", font=HEAD)
    stats = (("≈ 1 m", "drone tracking accuracy (5G, simulation)", GREEN),
             ("0 W", "extra power transmitted in passive mode", CYAN),
             ("11 / 11", "automated tests passing", AMBER))
    for i, (big, lab, c) in enumerate(stats):
        a = appear(t, 1.0 + 1.2 * i)
        y = 770 - 190 * i
        T(ax, 120, y, big, 70, c, a, weight="bold", font=HEAD, dy=-20 * (1 - a))
        T(ax, 122, y - 70, lab, 22, MUTED, a)
    x = 1180
    nodes = (("Simulation & software", "done", GREEN), ("Field pilot with a Jordanian operator", "next", AMBER),
             ("Government counter-drone contract", "", BLUE), ("Scale-up across MENA", "", VIOLET))
    ys = [790, 640, 490, 340]
    la = appear(t, 4.5, 1.2)
    if la > 0.01:
        ax.plot([x, x], [ys[0], lerp(ys[0], ys[-1], la)], color="#2a4a7a", lw=4, zorder=8)
        ax.plot([x, x], [ys[0], lerp(ys[0], ys[1], ease((t - 6) / 1.5))], color=GREEN, lw=4, zorder=9)
    for i, ((s, tag, c), y) in enumerate(zip(nodes, ys)):
        a = appear(t, 5.0 + 0.8 * i)
        if a <= 0.01:
            continue
        r = 18 + (4 * math.sin(t * 5) if tag == "next" else 0)
        ax.add_patch(Circle((x, y), r, fc=c if tag else PANEL, ec=c, lw=3, alpha=a, zorder=12))
        if tag == "done":
            T(ax, x, y, "✓", 20, INK, a, weight="bold", ha="center", z=14)
        T(ax, x + 44, y + 8, s, 27, WHITE, a, weight="bold", dy=-10 * (1 - a))
        if tag:
            T(ax, x + 44, y - 30, tag.upper(), 17, c, a, weight="bold")
    reveal(ax, t, 9.5, 960, 150, "Next step: a live field pilot in Jordan", 30, AMBER, weight="bold", ha="center",
           font=HEAD)


def s_outro(ax, t, d):
    radar_scope(ax, t + 20, a=0.3)
    a = appear(t, 0.4, 1.0)
    T(ax, 960, 650, "ISAC Counter-Drone", 80, WHITE, a, weight="bold", ha="center", font=HEAD, stroke=True)
    reveal(ax, t, 1.4, 960, 570, "Every cell tower can become a drone sensor.", 32, WHITE, ha="center", stroke=True)
    reveal(ax, t, 2.6, 960, 470, "github.com/ajisrawi/isac-counter-drone", 30, CYAN, weight="bold", ha="center",
           stroke=True)
    reveal(ax, t, 3.6, 960, 395, "Ahmad ALJesirawi", 28, WHITE, weight="bold", ha="center", stroke=True)
    reveal(ax, t, 4.6, 960, 340, "Let's build it in Jordan and the MENA region", 24, AMBER, ha="center", stroke=True)


SCENES = [
    (0, 14, s_title, ""),
    (14, 34, s_problem, "The threat"),
    (34, 58, s_idea, "The idea"),
    (58, 82, s_ellipse, "Locating"),
    (82, 110, s_receiver, "Processing"),
    (110, 136, s_track, "Tracking"),
    (136, 154, s_modes, "Deployment"),
    (154, 168, s_results, "Status"),
    (168, 180, s_outro, ""),
]


def draw_frame(ax, Tg):
    ax.cla()
    ax.imshow(BG, extent=[0, W, 0, H], origin="lower", aspect="auto", zorder=0, interpolation="bilinear")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    tw = 0.25 + 0.2 * np.sin(Tg * 1.3 + STAR_PH)
    ax.scatter(STARS[:, 0], STARS[:, 1], s=3, c=[to_rgba(WHITE, a_) for a_ in tw], linewidths=0, zorder=1)
    for i, (a, b, fn, title) in enumerate(SCENES):
        if a <= Tg < b or i == len(SCENES) - 1:
            t, d = Tg - a, b - a
            fn(ax, t, d)
            if title:
                ca = appear(t, 0.2, 0.5)
                ax.add_patch(FancyBboxPatch((50, 1006), 74 + len(title) * 15.5, 40,
                                            boxstyle="round,pad=0,rounding_size=20", fc=PANEL, ec=CYAN, lw=1.2,
                                            alpha=0.9 * ca, zorder=40))
                T(ax, 72, 1026, f"{i:02d}", 16, CYAN, ca, weight="bold", z=41)
                T(ax, 104, 1026, title.upper(), 16, WHITE, ca, weight="bold", z=41)
                T(ax, 1870, 1026, "ISAC · Counter-Drone", 15, MUTED, ca, ha="right", z=41)
            fin = 1 - ease(t / (1.2 if i == 0 else 0.55))
            fout = ease((t - (d - (2.0 if i == len(SCENES) - 1 else 0.55))) / (2.0 if i == len(SCENES) - 1 else 0.55))
            ov = max(fin, fout)
            if ov > 0.01:
                ax.add_patch(Rectangle((0, 0), W, H, color="black", alpha=ov, zorder=100))
            break
    ax.add_patch(Rectangle((0, 0), W, 5, color="#10284f", zorder=90))
    ax.add_patch(Rectangle((0, 0), W * Tg / DUR, 5, color=CYAN, zorder=91))


# ================================================================== audio
def make_audio(path, sr=44100):
    n = int(DUR * sr)
    t = np.arange(n) / sr
    chords = [[110.0, 164.81, 220.0, 261.63, 329.63], [87.31, 130.81, 174.61, 220.0, 261.63],
              [130.81, 196.0, 261.63, 329.63, 392.0], [98.0, 146.83, 196.0, 246.94, 293.66]]
    seg = 11.25
    out = np.zeros((n, 2))
    for ci in range(int(DUR / seg) + 1):
        notes = chords[ci % 4]
        t0 = ci * seg
        env = np.clip(np.minimum((t - (t0 - 2.5)) / 2.5, ((t0 + seg + 2.5) - t) / 2.5), 0, 1)
        env = np.sin(env * np.pi / 2) ** 2
        idx = env > 0
        if not idx.any():
            continue
        tt = t[idx]
        for j, f in enumerate(notes):
            for side, det in ((0, -0.6), (1, 0.6)):
                ph = 2 * np.pi * (f + det) * tt + j
                trem = 0.75 + 0.25 * np.sin(2 * np.pi * (0.07 + 0.02 * j) * tt + j)
                out[idx, side] += env[idx] * trem * (np.sin(ph) + 0.18 * np.sin(2 * ph)) / (1 + 0.25 * j)
    out *= 0.045
    sub = 0.03 * np.sin(2 * np.pi * 55 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 8))
    out += sub[:, None]

    def ping(t0, f=1320.0, amp=0.16):
        i0 = int(t0 * sr)
        k = np.arange(int(2.5 * sr))
        tk = k / sr
        s = amp * np.sin(2 * np.pi * f * tk * (1 - 0.02 * tk)) * np.exp(-tk * 3.2)
        for dly, g in ((0, 1.0), (0.18, 0.35), (0.37, 0.15)):
            j0 = i0 + int(dly * sr)
            j1 = min(n, j0 + len(s))
            if j0 < n:
                out[j0:j1, 0] += g * s[: j1 - j0]
                out[j0:j1, 1] += g * 0.8 * s[: j1 - j0]

    def whoosh(t0, amp=0.07):
        i0 = int((t0 - 0.6) * sr)
        L = int(1.2 * sr)
        if i0 < 0:
            return
        noise = np.random.default_rng(int(t0)).standard_normal(L)
        noise = np.convolve(noise, np.ones(40) / 40, mode="same")
        env = np.sin(np.linspace(0, np.pi, L)) ** 2
        j1 = min(n, i0 + L)
        out[i0:j1, :] += (amp * 6 * noise * env)[: j1 - i0, None]

    for tp in (1.0, 3.5):
        ping(tp)
    ping(40.0, 990)
    ping(72.2, 1320)
    ping(101.5, 1480)
    ping(169.0, 1320)
    for (a, _, _, _) in SCENES[1:]:
        whoosh(a)
    fade = np.clip(np.minimum(t / 2.0, (DUR - t) / 3.0), 0, 1)
    out *= fade[:, None]
    out /= max(1e-9, np.abs(out).max()) / 0.6
    from scipy.io import wavfile
    wavfile.write(path, sr, (out * 32767).astype(np.int16))


# ================================================================== render
def _new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def render_chunk(args):
    k, f0, f1 = args
    path = os.path.join(BUILD, f"seg_{k:03d}.mp4")
    fig, ax = _new_fig()
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-threads", "2",
           "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(f0, f1):
        draw_frame(ax, f / FPS)
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    return path


def preview(times):
    from PIL import Image
    os.makedirs(BUILD, exist_ok=True)
    fig, ax = _new_fig()
    for s in times:
        draw_frame(ax, s)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        p = os.path.join(BUILD, f"preview_{s:06.1f}.png")
        img.save(p)
        print(p)


def render(workers=8, chunks=24):
    os.makedirs(BUILD, exist_ok=True)
    n = int(DUR * FPS)
    edges = np.linspace(0, n, chunks + 1).astype(int)
    jobs = [(k, int(edges[k]), int(edges[k + 1])) for k in range(chunks)]
    with Pool(workers) as pool:
        segs = list(pool.imap(render_chunk, jobs))
    lst = os.path.join(BUILD, "segments.txt")
    with open(lst, "w") as fh:
        for s in segs:
            fh.write(f"file '{s.replace(os.sep, '/')}'\n")
    wav = os.path.join(BUILD, "soundtrack.wav")
    make_audio(wav)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT],
                   check=True)
    print(OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="comma-separated seconds to render as PNG stills")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.preview:
        preview([float(s) for s in a.preview.split(",")])
    else:
        render(a.workers)

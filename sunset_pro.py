"""
sunset_pro.py — Antigravity Enhanced LED Dot-Matrix Cityscape
Upgrades over sunset.py:
  - 4 live atmospheric themes (1: Golden Dusk, 2: Cyberpunk Neon, 3: Arctic Aurora, 4: Sakura Dawn)
  - Twinkling stars, shooting stars, animated aurora ribbons, & floating embers
  - Ferry boat with cabin windows, navigation lights, & bobbing physics
  - Procedural ambient lo-fi synth chord soundtrack (via sounddevice)
  - 60 FPS rendering, cinema mode (hide/show code), & smart context-aware code follow
Controls:
  1-4 / T : Switch Theme
  M       : Mute / Unmute Ambient Synth
  C       : Toggle Code Pane (Cinema Mode)
  E       : Toggle Embers / Fireflies
  A       : Toggle Smart Code Auto-Follow
  Space   : Pause / Resume
  S       : Save PNG Screenshot
  Esc / Q : Quit
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

# Optional real-time ambient synth via sounddevice
try:
    import sounddevice as sd
    HAS_AUDIO = True
except Exception:
    HAS_AUDIO = False

# ---------------------------------------------------------------------------
# Grid & Display Constants
# ---------------------------------------------------------------------------
PW, PH = 160, 144
HORIZON = 96
SX, SY = 88.0, 75.0
SUN_R = 12.5
LOOP = 60.0
FPS = 60

DOT_SIZE = 4
CANVAS_W = PW * DOT_SIZE   # 640 px
CANVAS_H = PH * DOT_SIZE   # 576 px
BAR_H = 28
CODE_H = 310
WIN_W = CANVAS_W
WIN_H = CANVAS_H + BAR_H + CODE_H  # 914 px

XX, YY = np.meshgrid(np.arange(PW, dtype=np.float32), np.arange(PH, dtype=np.float32))

BAYER8 = (
    np.array(
        [
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ],
        dtype=np.float32,
    )
    / 64.0
    - 0.5
)
BAYER_TILE = np.tile(BAYER8, (PH // 8 + 1, PW // 8 + 1))[:PH, :PW, None]


# ---------------------------------------------------------------------------
# Theme Definitions (Palettes + Sky/Atmosphere Config)
# ---------------------------------------------------------------------------
@dataclass
class Theme:
    name: str
    top_col: np.ndarray
    mid_col: np.ndarray
    hor_col: np.ndarray
    sun_col: np.ndarray
    halo_col: np.ndarray
    cloud_dark: np.ndarray
    cloud_lit: np.ndarray
    far_col: np.ndarray
    near_col: np.ndarray
    stone_dark: np.ndarray
    stone_lit: np.ndarray
    win_col: np.ndarray
    glint_col: np.ndarray
    accent_hud: tuple[int, int, int]
    aurora: bool
    stars_strength: float
    palette: np.ndarray


def _arr(vals):
    return np.array(vals, dtype=np.float32)


def build_nearest_lut(palette: np.ndarray, bits: int = 5) -> np.ndarray:
    steps = 1 << bits
    grid = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    diff = rgb[:, None, :] - palette[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    return np.argmin(dist2, axis=-1).astype(np.uint8).reshape(steps, steps, steps)


THEMES: list[Theme] = [
    Theme(
        name="Golden Dusk",
        top_col=_arr([0.08, 0.04, 0.16]),
        mid_col=_arr([0.46, 0.17, 0.35]),
        hor_col=_arr([0.96, 0.56, 0.32]),
        sun_col=_arr([1.00, 0.94, 0.68]),
        halo_col=_arr([0.99, 0.62, 0.30]),
        cloud_dark=_arr([0.19, 0.09, 0.22]),
        cloud_lit=_arr([0.96, 0.55, 0.34]),
        far_col=_arr([0.16, 0.08, 0.21]),
        near_col=_arr([0.07, 0.05, 0.10]),
        stone_dark=_arr([0.10, 0.07, 0.13]),
        stone_lit=_arr([0.23, 0.16, 0.24]),
        win_col=_arr([1.00, 0.78, 0.36]),
        glint_col=_arr([1.00, 0.80, 0.42]),
        accent_hud=(255, 192, 98),
        aurora=False,
        stars_strength=0.35,
        palette=_arr([
            [0.04, 0.03, 0.08], [0.09, 0.05, 0.14], [0.16, 0.08, 0.21], [0.24, 0.11, 0.26],
            [0.36, 0.15, 0.30], [0.50, 0.20, 0.33], [0.65, 0.27, 0.34], [0.78, 0.36, 0.31],
            [0.88, 0.48, 0.30], [0.95, 0.64, 0.33], [0.98, 0.80, 0.44], [1.00, 0.94, 0.68],
            [0.07, 0.05, 0.10], [0.13, 0.10, 0.17], [0.22, 0.16, 0.24], [0.94, 0.22, 0.28],
            [1.00, 0.78, 0.36], [0.11, 0.10, 0.20],
        ]),
    ),
    Theme(
        name="Cyberpunk Neon",
        top_col=_arr([0.03, 0.02, 0.12]),
        mid_col=_arr([0.22, 0.06, 0.36]),
        hor_col=_arr([0.85, 0.18, 0.56]),
        sun_col=_arr([1.00, 0.84, 0.95]),
        halo_col=_arr([0.96, 0.22, 0.64]),
        cloud_dark=_arr([0.10, 0.05, 0.22]),
        cloud_lit=_arr([0.25, 0.88, 0.96]),
        far_col=_arr([0.11, 0.06, 0.24]),
        near_col=_arr([0.05, 0.04, 0.11]),
        stone_dark=_arr([0.07, 0.06, 0.16]),
        stone_lit=_arr([0.18, 0.28, 0.45]),
        win_col=_arr([0.24, 0.94, 0.98]),
        glint_col=_arr([0.98, 0.36, 0.76]),
        accent_hud=(80, 240, 255),
        aurora=False,
        stars_strength=0.55,
        palette=_arr([
            [0.03, 0.02, 0.09], [0.06, 0.04, 0.18], [0.12, 0.06, 0.26], [0.22, 0.07, 0.36],
            [0.42, 0.10, 0.46], [0.68, 0.14, 0.52], [0.92, 0.22, 0.60], [0.98, 0.48, 0.76],
            [1.00, 0.84, 0.95], [0.10, 0.38, 0.54], [0.18, 0.70, 0.85], [0.32, 0.96, 1.00],
            [0.05, 0.04, 0.11], [0.12, 0.14, 0.26], [0.22, 0.28, 0.44], [1.00, 0.24, 0.42],
            [0.98, 0.86, 0.36], [0.08, 0.12, 0.24],
        ]),
    ),
    Theme(
        name="Arctic Aurora",
        top_col=_arr([0.02, 0.04, 0.10]),
        mid_col=_arr([0.06, 0.16, 0.24]),
        hor_col=_arr([0.18, 0.42, 0.46]),
        sun_col=_arr([0.84, 0.98, 0.92]),
        halo_col=_arr([0.22, 0.86, 0.64]),
        cloud_dark=_arr([0.05, 0.09, 0.16]),
        cloud_lit=_arr([0.26, 0.78, 0.62]),
        far_col=_arr([0.06, 0.10, 0.18]),
        near_col=_arr([0.04, 0.06, 0.10]),
        stone_dark=_arr([0.06, 0.09, 0.14]),
        stone_lit=_arr([0.14, 0.24, 0.30]),
        win_col=_arr([1.00, 0.84, 0.48]),
        glint_col=_arr([0.32, 0.94, 0.74]),
        accent_hud=(98, 245, 190),
        aurora=True,
        stars_strength=0.95,
        palette=_arr([
            [0.02, 0.03, 0.07], [0.04, 0.07, 0.14], [0.06, 0.14, 0.22], [0.10, 0.24, 0.32],
            [0.14, 0.42, 0.42], [0.20, 0.64, 0.54], [0.30, 0.88, 0.66], [0.64, 0.98, 0.82],
            [0.34, 0.24, 0.54], [0.56, 0.34, 0.72], [0.88, 0.96, 0.96], [1.00, 0.84, 0.48],
            [0.04, 0.06, 0.10], [0.09, 0.13, 0.20], [0.16, 0.24, 0.30], [0.96, 0.26, 0.34],
            [0.98, 0.72, 0.36], [0.05, 0.10, 0.18],
        ]),
    ),
    Theme(
        name="Sakura Dawn",
        top_col=_arr([0.14, 0.10, 0.24]),
        mid_col=_arr([0.52, 0.28, 0.46]),
        hor_col=_arr([0.98, 0.68, 0.60]),
        sun_col=_arr([1.00, 0.95, 0.84]),
        halo_col=_arr([1.00, 0.74, 0.68]),
        cloud_dark=_arr([0.28, 0.16, 0.30]),
        cloud_lit=_arr([1.00, 0.78, 0.76]),
        far_col=_arr([0.24, 0.15, 0.28]),
        near_col=_arr([0.10, 0.07, 0.14]),
        stone_dark=_arr([0.14, 0.10, 0.18]),
        stone_lit=_arr([0.32, 0.22, 0.32]),
        win_col=_arr([1.00, 0.88, 0.58]),
        glint_col=_arr([1.00, 0.84, 0.72]),
        accent_hud=(255, 178, 198),
        aurora=False,
        stars_strength=0.20,
        palette=_arr([
            [0.08, 0.05, 0.12], [0.14, 0.10, 0.22], [0.24, 0.15, 0.30], [0.38, 0.22, 0.38],
            [0.56, 0.30, 0.46], [0.76, 0.44, 0.54], [0.90, 0.58, 0.62], [0.98, 0.72, 0.68],
            [1.00, 0.84, 0.76], [1.00, 0.95, 0.86], [0.96, 0.42, 0.52], [1.00, 0.88, 0.54],
            [0.10, 0.07, 0.14], [0.18, 0.14, 0.24], [0.32, 0.22, 0.32], [0.96, 0.28, 0.38],
            [0.54, 0.74, 0.88], [0.16, 0.14, 0.24],
        ]),
    ),
]

THEME_LUTS = [build_nearest_lut(th.palette, bits=5) for th in THEMES]

T_PLANE = (4.0, 13.5)
T_BOAT = (2.0, 21.0)
FLOCKS = [(1.0, 10.5), (14.0, 25.0), (28.0, 39.0), (43.0, 55.0)]


def cell_hash(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    n = (x.astype(np.int64) * 374761393 + y.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF).astype(np.float32) / float(0x1000000)


# ---------------------------------------------------------------------------
# Procedural Ambient Lo-Fi Synth Audio Engine
# ---------------------------------------------------------------------------
class AmbientSynth:
    """Zero-asset warm Rhodes/pad chord synth using sounddevice."""

    # Fmaj7 -> Em7 -> Dm7 -> Cmaj7
    CHORDS = [
        [174.61, 220.00, 261.63, 329.63],
        [164.81, 196.00, 246.94, 293.66],
        [146.83, 174.61, 220.00, 261.63],
        [130.81, 164.81, 196.00, 246.94],
    ]

    def __init__(self):
        self.muted = False
        self.sample_rate = 22050
        self.phase = 0
        self.stream = None
        if HAS_AUDIO:
            try:
                self.stream = sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=2,
                    blocksize=1024,
                    callback=self._callback,
                )
                self.stream.start()
            except Exception:
                self.stream = None

    def _callback(self, outdata, frames, time_info, status):
        if self.muted:
            outdata.fill(0.0)
            self.phase += frames
            return
        idx = np.arange(self.phase, self.phase + frames, dtype=np.float64)
        self.phase += frames
        t = idx / float(self.sample_rate)

        bar_dur = 4.0
        chord_idx = int((t[0] // bar_dur) % len(self.CHORDS))
        local_t = t % bar_dur
        env = np.sin(np.pi * np.clip(local_t / bar_dur, 0.0, 1.0)) ** 0.55

        freqs = self.CHORDS[chord_idx]
        sig_l = np.zeros(frames, dtype=np.float64)
        sig_r = np.zeros(frames, dtype=np.float64)
        for k, f in enumerate(freqs):
            detune = 1.0 + (k - 1.5) * 0.0018
            osc = np.sin(2.0 * np.pi * f * t) + 0.25 * np.sin(4.0 * np.pi * f * t)
            osc2 = np.sin(2.0 * np.pi * (f * detune) * t)
            pan = 0.35 + 0.30 * (k / max(1, len(freqs) - 1))
            sig_l += osc * (1.0 - pan) + osc2 * 0.35
            sig_r += osc2 * pan + osc * 0.35

        # Gentle warm vinyl/breeze air floor
        lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.12 * t)
        gain = 0.032 * env * lfo
        outdata[:, 0] = (sig_l * gain).astype(np.float32)
        outdata[:, 1] = (sig_r * gain).astype(np.float32)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Procedural City & Bridge Geometry
# ---------------------------------------------------------------------------
def skyline(seed, x0, x1, hmin, hmax, wmin, wmax, low=None):
    rng = np.random.default_rng(seed)
    out, x = [], x0
    while x < x1:
        w = int(rng.integers(wmin, wmax + 1))
        h = int(rng.integers(hmin, hmax + 1))
        if low and low[0] <= x + w / 2 <= low[1]:
            h = int(rng.integers(5, 11))
        out.append((x, w, h, int(rng.choice([0, 0, 1, 2]))))
        x += w + int(rng.random() < 0.22)
    return out


class CityGeometry:
    def __init__(self):
        self.far_blds = skyline(105, 0, PW, 15, 44, 5, 11, low=(74, 102))
        self.near_blds = skyline(205, 0, PW, 10, 50, 5, 10, low=(76, 100))

        self.far_mask = np.zeros((PH, PW), dtype=bool)
        self.near_mask = np.zeros((PH, PW), dtype=bool)
        self.beacons = []
        self.neon_strips = []
        win_xs, win_ys, win_lit = [], [], []

        for bx, bw, bh, style in self.far_blds:
            y0 = max(0, HORIZON - bh)
            x1 = min(PW, bx + bw)
            self.far_mask[y0:HORIZON, bx:x1] = True
            if style == 1 and bw >= 6:
                self.far_mask[max(0, y0 - 3) : y0, bx + 1 : x1 - 1] = True

        rng = np.random.default_rng(309)
        for bx, bw, bh, style in self.near_blds:
            y0 = max(0, HORIZON - bh)
            x1 = min(PW, bx + bw)
            self.near_mask[y0:HORIZON, bx:x1] = True
            if style == 1 and bw >= 6:
                self.near_mask[max(0, y0 - 4) : y0, bx + 1 : x1 - 1] = True
            elif style == 2 and bh >= 32 and bx + bw // 2 < PW:
                sx = bx + bw // 2
                sy = max(2, y0 - 6)
                self.near_mask[sy:y0, sx] = True
                self.beacons.append((sx, sy))

            if bh >= 24 and rng.random() < 0.35 and x1 - bx >= 5:
                self.neon_strips.append((bx + 1, x1 - 1, y0 + 1))

            for wy in range(y0 + 3, HORIZON - 2, 3):
                for wx in range(bx + 1, x1 - 1, 2):
                    if wx < PW:
                        win_xs.append(wx)
                        win_ys.append(wy)
                        win_lit.append(float(rng.random()))

        self.win_xs = np.array(win_xs, dtype=np.int32)
        self.win_ys = np.array(win_ys, dtype=np.int32)
        self.win_lit = np.array(win_lit, dtype=np.float32)

        self._build_bridge()

    def _build_bridge(self):
        self.bridge_dark_mask = np.zeros((PH, PW), dtype=bool)
        self.bridge_lit_mask = np.zeros((PH, PW), dtype=bool)

        xs_all = np.arange(PW)
        self.deck_y = np.round(78.0 - 2.6 * np.sin(np.pi * xs_all / (PW - 1))).astype(np.int32)
        t1, t2 = 38, 118
        top_y = 29.0

        xl = np.arange(0, t1 + 1)
        yl = np.round(70.0 - (70.0 - top_y) * ((xl / float(t1)) ** 1.75)).astype(np.int32)
        xc = np.arange(t1, t2 + 1)
        sc = (xc - t1) / float(t2 - t1)
        yc = np.round(top_y + 41.0 * (1.0 - (2.0 * sc - 1.0) ** 2)).astype(np.int32)
        xr = np.arange(t2, PW)
        sr = (PW - 1 - xr) / float(PW - 1 - t2)
        yr = np.round(70.0 - (70.0 - top_y) * (sr**1.75)).astype(np.int32)

        for tx in (t1, t2):
            for dx in range(-30, 31, 4):
                x_end = tx + dx
                if 0 <= x_end < PW and abs(dx) >= 4:
                    y_end = int(self.deck_y[x_end])
                    steps = max(abs(dx), abs(y_end - int(top_y))) + 1
                    xs_line = np.round(np.linspace(tx, x_end, steps)).astype(np.int32)
                    ys_line = np.round(np.linspace(top_y + 2, y_end, steps)).astype(np.int32)
                    self.bridge_dark_mask[ys_line, xs_line] = True

        for x_arr, y_arr in ((xl, yl), (xc, yc), (xr, yr)):
            for idx in range(0, len(x_arr), 3):
                hx = int(x_arr[idx])
                hy0 = int(y_arr[idx])
                hy1 = int(self.deck_y[hx])
                if hy0 < hy1:
                    self.bridge_dark_mask[hy0:hy1, hx] = True
            self.bridge_dark_mask[y_arr, x_arr] = True
            self.bridge_dark_mask[np.clip(y_arr - 1, 0, PH - 1), x_arr] = True

        for x in xs_all:
            dy = int(self.deck_y[x])
            self.bridge_dark_mask[dy - 1 : dy + 3, x] = True
            self.bridge_lit_mask[dy, x] = True

        for tx in (t1, t2):
            tw_l, tw_r = tx - 3, tx + 4
            self.bridge_dark_mask[26 : HORIZON + 2, tw_l:tw_r] = True
            edge_x = tw_r - 1 if tx == t1 else tw_l
            self.bridge_lit_mask[26 : HORIZON + 2, edge_x] = True
            self.bridge_dark_mask[24:26, tw_l - 1 : tw_r + 1] = True
            for arch_y in (36, 55):
                self.bridge_dark_mask[arch_y : arch_y + 13, tx - 1 : tx + 2] = False
                self.bridge_lit_mask[arch_y : arch_y + 13, tx - 1 : tx + 2] = False
                self.bridge_dark_mask[arch_y - 2 : arch_y, tx] = False

        self.lamps = [(x, int(self.deck_y[x]) - 2) for x in range(6, PW - 4, 8)]


# ---------------------------------------------------------------------------
# Enhanced Pro Scene
# ---------------------------------------------------------------------------
class SunsetProScene:
    def __init__(self):
        self.geo = CityGeometry()
        self.theme_idx = 0
        self.show_embers = True
        rng = np.random.default_rng(999)

        # Starfield in upper sky
        self.star_x = rng.integers(0, PW, size=75)
        self.star_y = rng.integers(1, HORIZON // 2, size=75)
        self.star_phase = rng.uniform(0, 2 * np.pi, size=75).astype(np.float32)

        # Embers / fireflies drifting near bridge and bay
        self.ember_x = rng.uniform(0, PW, size=24).astype(np.float32)
        self.ember_y = rng.uniform(55, PH - 8, size=24).astype(np.float32)
        self.ember_vx = rng.uniform(-1.2, 1.8, size=24).astype(np.float32)
        self.ember_vy = rng.uniform(-1.5, -0.4, size=24).astype(np.float32)
        self.ember_p = rng.uniform(0, 2 * np.pi, size=24).astype(np.float32)

        # Traffic
        n_cars = 17
        self.car_x = rng.uniform(0, PW, size=n_cars).astype(np.float32)
        self.car_dir = rng.choice([-1.0, 1.0], size=n_cars).astype(np.float32)
        self.car_spd = rng.uniform(7.0, 15.0, size=n_cars).astype(np.float32)

        # Flock
        self.flock = {
            "x": rng.uniform(-6.0, 6.0, size=6).astype(np.float32),
            "y": rng.uniform(-4.0, 4.0, size=6).astype(np.float32),
            "phase": rng.uniform(0.0, 2 * np.pi, size=6).astype(np.float32),
        }

        # LED dot mask
        k = np.arange(DOT_SIZE, dtype=np.float32) + 0.5 - DOT_SIZE / 2.0
        dx, dy = np.meshgrid(k, k)
        dist = np.hypot(dx, dy) / (DOT_SIZE * 0.5)
        dot_alpha = np.clip(1.0 - np.maximum(0.0, dist - 0.58) / 0.42, 0.28, 1.0)
        dot_u8 = np.round(dot_alpha * 255).astype(np.uint8)
        tile_u8 = np.tile(dot_u8, (PH, PW))
        self.dots_surf = pygame.surfarray.make_surface(np.stack([tile_u8] * 3, axis=-1).transpose(1, 0, 2))

        d_sun = np.hypot(XX - SX, YY - SY)
        self.sun_disc = np.clip(1.0 - (d_sun - SUN_R + 0.8) / 1.6, 0.0, 1.0)[..., None]
        self.sun_halo = np.exp(-d_sun / 25.0)[..., None] * 0.60

        self.active_section = "sky"
        self.counts = {"cars": n_cars, "windows": 0, "birds": 0, "plane": False, "boat": False}

    @property
    def theme(self) -> Theme:
        return THEMES[self.theme_idx]

    def sky(self, t: float) -> np.ndarray:
        th = self.theme
        v = np.clip(YY / float(HORIZON), 0.0, 1.0)[..., None]
        img = np.where(
            v < 0.52,
            th.top_col + (th.mid_col - th.top_col) * (v / 0.52),
            th.mid_col + (th.hor_col - th.mid_col) * ((v - 0.52) / 0.48),
        )

        # Twinkling stars in upper sky
        if th.stars_strength > 0.05:
            tw = (0.45 + 0.55 * np.sin(t * 2.5 + self.star_phase)) * th.stars_strength
            img[self.star_y, self.star_x] += tw[:, None] * np.array([0.85, 0.90, 1.0], dtype=np.float32) * 0.65

        # Occasional shooting star
        st = t % 15.0
        if 2.0 <= st <= 2.9:
            sq = (st - 2.0) / 0.9
            sx = int(round(20 + sq * 58))
            sy = int(round(8 + sq * 22))
            for k in range(6):
                if 0 <= sx - k < PW and 0 <= sy - k // 2 < HORIZON:
                    img[sy - k // 2, sx - k] += np.array([1.0, 0.95, 0.9]) * (1.0 - k / 6.0) * 0.8

        # Aurora ribbons (for Arctic Aurora theme)
        if th.aurora:
            wave1 = np.sin(XX * 0.07 + t * 0.6 + np.sin(YY * 0.08 - t * 0.3))
            band_a = np.exp(-((YY - 28.0 + 8.0 * np.sin(XX * 0.05 + t * 0.35)) / 11.0) ** 2)
            aur = np.clip(wave1 * 0.5 + 0.5, 0.0, 1.0) * band_a * (YY < HORIZON - 5)
            aur_col = np.array([0.22, 0.95, 0.68], dtype=np.float32) * aur[..., None] * 0.62
            img = np.clip(img + aur_col, 0.0, 1.0)

        img += self.sun_halo * th.halo_col
        img = img * (1.0 - self.sun_disc) + self.sun_disc * th.sun_col

        # Drifting clouds lit from underneath
        shift = t * 1.4
        c1 = np.sin((XX + shift) * 0.085 + np.sin(YY * 0.14) * 1.3)
        c2 = np.sin((XX + shift * 0.55) * 0.17 - YY * 0.09)
        band = np.exp(-((YY - 46.0) / 26.0) ** 2)
        cloud_d = np.clip((c1 * 0.58 + c2 * 0.42 - 0.18) * band * 1.35, 0.0, 1.0)
        below = np.roll(cloud_d, -1, axis=0)
        lit_edge = np.clip(cloud_d - below * 0.75, 0.0, 1.0)
        cloud_col = th.cloud_dark + (th.cloud_lit - th.cloud_dark) * np.clip(lit_edge * 2.2 + self.sun_halo[..., 0] * 0.9, 0.0, 1.0)[..., None]

        mask = (cloud_d > 0.04) & (YY < HORIZON - 2)
        alpha = np.where(mask, np.minimum(cloud_d * 0.85, 0.82), 0.0)[..., None]
        return np.clip(img * (1.0 - alpha) + cloud_col * alpha, 0.0, 1.0)

    def birds(self, img: np.ndarray, t: float) -> int:
        seen = 0
        for t0, t1 in FLOCKS:
            if not (t0 <= t <= t1):
                continue
            q = (t - t0) / (t1 - t0)
            lead_x = -8.0 + q * (PW + 20.0)
            lead_y = 32.0 - np.sin(q * np.pi) * 10.0
            f = self.flock
            for i in range(len(f["x"])):
                bx = int(round(lead_x + f["x"][i] * 2.1))
                by = int(round(lead_y + f["y"][i] * 1.3 + np.sin(t * 2.4 + f["phase"][i])))
                wing_dy = -1 if np.sin(t * 9.5 + f["phase"][i]) > 0 else 1
                for dx, dy in ((0, 0), (-1, wing_dy), (1, wing_dy)):
                    px, py = bx + dx, by + dy
                    if 0 <= px < PW and 0 <= py < HORIZON:
                        img[py, px] = self.theme.near_col
                if 0 <= bx < PW and 0 <= by < HORIZON:
                    seen += 1
        return seen

    def plane(self, img: np.ndarray, t: float) -> bool:
        if not (T_PLANE[0] <= t <= T_PLANE[1]):
            return False
        q = (t - T_PLANE[0]) / (T_PLANE[1] - T_PLANE[0])
        x = -4.0 + q * (PW + 14.0)
        y = 17.0 - 7.0 * q
        for j in range(1, 22):
            tx = int(round(x - j * 0.9))
            ty = int(round(y + j * 0.05))
            if 0 <= tx < PW and 0 <= ty < HORIZON:
                fade = (1.0 - j / 22.0) * 0.45
                img[ty, tx] = img[ty, tx] * (1.0 - fade) + self.theme.sun_col * fade
        px, py = int(round(x)), int(round(y))
        if 0 <= px < PW and 0 <= py < HORIZON:
            strobe = (t * 1.8) % 1.0 < 0.22
            img[py, px] = _arr([1.0, 0.24, 0.34] if strobe else [0.95, 0.92, 0.84])
        return True

    def lights_and_traffic(self, img: np.ndarray, t: float):
        geo, th = self.geo, self.theme
        phase = np.floor(10.0 * t / LOOP + geo.win_lit * 10.0)
        on = (cell_hash(geo.win_xs, geo.win_ys, 42) + 0.18 * np.sin(phase)) < 0.62
        bright = 0.55 + 0.45 * geo.win_lit[on]
        img[geo.win_ys[on], geo.win_xs[on]] = th.win_col * bright[:, None]
        n_win = int(np.sum(on))

        for x0, x1, ny in geo.neon_strips:
            img[ny, x0:x1] = th.glint_col * 0.85

        pulse = 0.5 + 0.5 * np.sin(t * 4.0)
        for bx, by in geo.beacons:
            img[by, bx] = _arr([0.98, 0.18, 0.28]) * (0.35 + 0.65 * pulse)

        for lx, ly in geo.lamps:
            img[ly, lx] = th.win_col

        n_cars = 0
        for i in range(len(self.car_x)):
            cx = (self.car_x[i] + self.car_dir[i] * self.car_spd[i] * t) % PW
            ix = int(cx)
            iy = int(geo.deck_y[ix]) - 1
            if 0 <= ix < PW and 0 <= iy < HORIZON:
                is_right = self.car_dir[i] > 0
                img[iy, ix] = _arr([1.0, 0.88, 0.52] if is_right else [0.98, 0.22, 0.30])
                n_cars += 1
        return n_cars, n_win

    def river(self, img: np.ndarray, t: float):
        rows = np.arange(HORIZON, PH)
        depth = rows - HORIZON
        src_y = np.clip(HORIZON - 1 - np.round(depth * 0.92).astype(np.int32), 0, HORIZON - 1)
        wave = (
            1.45 * np.sin(rows * 0.52 + t * 2.8)
            + 0.85 * np.sin(rows * 1.15 - t * 4.0)
        ) * (0.25 + 0.9 * depth / float(PH - HORIZON))
        xs = np.clip(np.arange(PW)[None, :] + np.round(wave)[:, None].astype(np.int32), 0, PW - 1)
        water = img[src_y[:, None], xs]
        dim = (0.60 - 0.22 * (depth / float(PH - HORIZON)))[:, None, None]
        water = water * dim + self.theme.top_col * 0.30

        ripple_mod = 0.5 + 0.5 * np.sin(depth[:, None] * 0.85 - t * 4.4 + XX[HORIZON:, :] * 0.22)
        glint_w = 4.6 + depth[:, None] * 0.16
        glint_mask = np.exp(-(((XX[HORIZON:, :] - SX + wave[:, None] * 0.7) / glint_w) ** 2))
        glint = (glint_mask * ripple_mod * 0.84)[..., None] * self.theme.glint_col
        img[HORIZON:, :] = np.clip(water + glint, 0.0, 1.0)

    def boat(self, img: np.ndarray, t: float) -> bool:
        if not (T_BOAT[0] <= t <= T_BOAT[1]):
            return False
        q = (t - T_BOAT[0]) / (T_BOAT[1] - T_BOAT[0])
        x_at = -8.0 + q * (PW + 20.0)
        y = int(round(126 + 0.7 * np.sin(t * 2.6)))

        # Expanding V-wake
        for j in range(1, 28):
            wx = int(round(x_at - j * 0.85))
            spread = max(1, int(round(j * 0.22)))
            fade = (1.0 - j / 28.0) * 0.48
            for sgn in (-1, 1):
                wy = y + sgn * (spread // 2)
                if 0 <= wx < PW and HORIZON <= wy < PH:
                    img[wy, wx] = np.clip(img[wy, wx] + self.theme.glint_col * fade * 0.65, 0.0, 1.0)

        bx = int(round(x_at))
        for dx in range(-4, 5):
            px = bx + dx
            if 0 <= px < PW:
                img[y, px] = self.theme.near_col
        # Ferry cabin + warm windows + navigation lights
        for dx in (-2, -1, 0, 1):
            px = bx + dx
            if 0 <= px < PW:
                img[y - 1, px] = self.theme.win_col if dx in (-1, 1) else self.theme.stone_lit
        if 0 <= bx + 4 < PW:
            img[y - 1, bx + 4] = _arr([0.25, 0.96, 0.45])
        if 0 <= bx - 4 < PW:
            img[y - 1, bx - 4] = _arr([0.98, 0.24, 0.30])
        return True

    def embers(self, img: np.ndarray, t: float):
        if not self.show_embers:
            return
        ex = (self.ember_x + self.ember_vx * t + 2.5 * np.sin(t * 0.9 + self.ember_p)) % PW
        ey = (self.ember_y + self.ember_vy * t) % PH
        glow = 0.45 + 0.55 * np.sin(t * 3.5 + self.ember_p)
        for i in range(len(ex)):
            px, py = int(ex[i]), int(ey[i])
            if 0 <= px < PW and 0 <= py < PH:
                img[py, px] = np.clip(img[py, px] + self.theme.glint_col * glow[i] * 0.72, 0.0, 1.0)

    def render_frame(self, t: float) -> pygame.Surface:
        t_loop = t % LOOP
        th = self.theme
        img = self.sky(t_loop)

        geo = self.geo
        img[geo.far_mask] = th.far_col
        img[geo.near_mask] = th.near_col
        img[geo.bridge_dark_mask] = th.stone_dark
        img[geo.bridge_lit_mask] = th.stone_lit

        n_birds = self.birds(img, t_loop)
        has_plane = self.plane(img, t_loop)
        n_cars, n_win = self.lights_and_traffic(img, t_loop)
        self.river(img, t_loop)
        has_boat = self.boat(img, t_loop)
        self.embers(img, t)

        # Determine active code section for smart auto-follow
        if has_plane:
            self.active_section = "def plane"
        elif has_boat:
            self.active_section = "def boat"
        elif n_birds > 0:
            self.active_section = "def birds"
        else:
            self.active_section = "def river" if int(t) % 12 >= 6 else "def sky"

        self.counts = {"cars": n_cars, "windows": n_win, "birds": n_birds, "plane": has_plane, "boat": has_boat}

        dithered = np.clip(img + BAYER_TILE * 0.11, 0.0, 1.0)
        lut_idx = np.round(dithered * 31.0).astype(np.int32)
        pal_idx = THEME_LUTS[self.theme_idx][lut_idx[..., 0], lut_idx[..., 1], lut_idx[..., 2]]
        quant = th.palette[pal_idx]

        u8 = np.round(np.clip(quant, 0.0, 1.0) * 255.0).astype(np.uint8)
        small = pygame.surfarray.make_surface(u8.transpose(1, 0, 2))
        out = pygame.transform.scale(small, (CANVAS_W, CANVAS_H))
        out.blit(self.dots_surf, (0, 0), special_flags=pygame.BLEND_MULT)

        shine = np.clip(img - 0.60, 0.0, None) * 1.95
        shine_u8 = np.round(np.clip(shine, 0.0, 1.0) * 255.0).astype(np.uint8)
        shine_surf = pygame.surfarray.make_surface(shine_u8.transpose(1, 0, 2))
        bloom_s = pygame.transform.smoothscale(shine_surf, (PW // 3, PH // 3))
        bloom_f = pygame.transform.smoothscale(bloom_s, (CANVAS_W, CANVAS_H))
        out.blit(bloom_f, (0, 0), special_flags=pygame.BLEND_ADD)
        return out


# ---------------------------------------------------------------------------
# Smart Syntax-Highlighted Code Pane
# ---------------------------------------------------------------------------
TOKEN_COLORS = {
    Token.Keyword: (198, 120, 221),
    Token.Name.Function: (97, 175, 239),
    Token.Name.Class: (229, 192, 123),
    Token.Name.Builtin: (86, 182, 194),
    Token.String: (229, 192, 123),
    Token.Number: (209, 154, 102),
    Token.Operator: (171, 178, 191),
    Token.Comment: (92, 99, 118),
}


def token_color(tok_type) -> tuple[int, int, int]:
    while tok_type:
        if tok_type in TOKEN_COLORS:
            return TOKEN_COLORS[tok_type]
        tok_type = tok_type.parent
    return (205, 210, 224)


class SmartCodePane:
    def __init__(self, source_path: Path, width: int, height: int):
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,cascadiacode,monospace", 12)
        self.line_h = 17
        lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
        self.surfaces: list[pygame.Surface] = []
        self.section_y: dict[str, float] = {}

        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            for key in ("def sky", "def birds", "def plane", "def river", "def boat"):
                if stripped.startswith(key + "("):
                    self.section_y[key] = max(0.0, (idx - 3) * self.line_h)
            surf = pygame.Surface((width, self.line_h), pygame.SRCALPHA)
            num_s = self.font.render(f"{idx:3d}", True, (75, 79, 98))
            surf.blit(num_s, (10, 1))
            x = 46
            for ttype, text in lex(line, PythonLexer()):
                text = text.rstrip("\r\n")
                if not text:
                    continue
                chunk = self.font.render(text, True, token_color(ttype))
                surf.blit(chunk, (x, 1))
                x += chunk.get_width()
                if x > width - 8:
                    break
            self.surfaces.append(surf)

        self.total_h = max(1, len(self.surfaces) * self.line_h)
        self.scroll_y = 0.0
        self.auto_follow = True

    def draw(self, target: pygame.Surface, y_offset: int, dt: float, paused: bool, section: str):
        if not paused:
            if self.auto_follow and section in self.section_y:
                target_y = self.section_y[section]
                self.scroll_y += (target_y - self.scroll_y) * min(1.0, dt * 3.5)
            else:
                self.scroll_y = (self.scroll_y + dt * 24.0) % self.total_h

        pygame.draw.rect(target, (12, 11, 18), (0, y_offset, self.width, self.height))
        clip_prev = target.get_clip()
        target.set_clip(pygame.Rect(0, y_offset, self.width, self.height))

        start_line = int(self.scroll_y // self.line_h)
        fine_y = -(self.scroll_y % self.line_h)
        visible = self.height // self.line_h + 3

        active_y = y_offset + self.line_h * 2
        pygame.draw.rect(target, (26, 23, 38), (0, active_y, self.width, self.line_h))

        for k in range(visible):
            line_idx = (start_line + k) % len(self.surfaces)
            target.blit(self.surfaces[line_idx], (0, y_offset + int(fine_y + k * self.line_h)))

        target.set_clip(clip_prev)


# ---------------------------------------------------------------------------
# HUD & Main Loop
# ---------------------------------------------------------------------------
def draw_hud(screen: pygame.Surface, font: pygame.font.Font, scene: SunsetProScene, elapsed: float, paused: bool, fps_val: float, muted: bool, show_code: bool):
    th = scene.theme
    blink = (elapsed * 2.0) % 1.0 < 0.6
    dot_col = th.accent_hud if blink else (90, 80, 95)
    t_str = f"t {elapsed:05.2f}s"
    t_surf = font.render(t_str, True, (226, 220, 236))
    rx = CANVAS_W - t_surf.get_width() - 14
    pygame.draw.circle(screen, dot_col, (rx - 9, 14), 3)
    screen.blit(t_surf, (rx, 7))

    # Theme badge top-left
    badge = font.render(f"[{scene.theme_idx + 1}/4] {th.name}", True, th.accent_hud)
    screen.blit(badge, (12, 7))

    c = scene.counts
    parts = [f"cars {c['cars']}", f"windows {c['windows']}", f"birds {c['birds']}"]
    if c["plane"]:
        parts.append("plane")
    if c["boat"]:
        parts.append("boat")

    credit_s = font.render("@antigravity.sunset · pro", True, (195, 188, 214))
    stat_s = font.render("   ".join(parts), True, (228, 220, 236))
    screen.blit(credit_s, (12, CANVAS_H - 38))
    screen.blit(stat_s, (12, CANVAS_H - 21))

    bar_y = CANVAS_H
    pygame.draw.rect(screen, (18, 16, 26), (0, bar_y, WIN_W, BAR_H))
    pygame.draw.line(screen, (44, 38, 62), (0, bar_y), (WIN_W, bar_y), 1)
    pygame.draw.line(screen, (34, 30, 48), (0, bar_y + BAR_H - 1), (WIN_W, bar_y + BAR_H - 1), 1)

    audio_tag = "muted" if muted else ("synth" if HAS_AUDIO else "no-audio")
    left_s = font.render(f"sunset_pro.py  ·  [T] theme  [M] {audio_tag}  [C] code", True, (200, 194, 218))
    state = "paused" if paused else f"running · {int(round(fps_val))} fps"
    right_s = font.render(f"• {state}", True, th.accent_hud if not paused else (240, 185, 110))
    screen.blit(left_s, (12, bar_y + 6))
    screen.blit(right_s, (WIN_W - right_s.get_width() - 12, bar_y + 6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-preview", type=str, default=None)
    parser.add_argument("--theme", type=int, default=0, help="Initial theme index 0..3")
    args = parser.parse_args()

    if args.save_preview:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    pygame.init()
    show_code = True
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("sunset_pro.py — Antigravity Enhanced LED Cityscape")
    clock = pygame.time.Clock()
    hud_font = pygame.font.SysFont("consolas,cascadiacode,monospace", 12)

    scene = SunsetProScene()
    scene.theme_idx = args.theme % len(THEMES)
    code_pane = SmartCodePane(Path(__file__), WIN_W, CODE_H)

    if args.save_preview:
        canvas = scene.render_frame(7.5)
        screen.blit(canvas, (0, 0))
        draw_hud(screen, hud_font, scene, 7.5, False, 60.0, False, True)
        code_pane.scroll_y = code_pane.section_y.get("def plane", 180.0)
        code_pane.draw(screen, CANVAS_H + BAR_H, 0.0, True, scene.active_section)
        pygame.image.save(screen, args.save_preview)
        pygame.quit()
        return

    synth = AmbientSynth()
    elapsed = 0.0
    paused = False
    running = True
    try:
        while running:
            dt = clock.tick(FPS) / 1000.0
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        paused = not paused
                    elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                        scene.theme_idx = ev.key - pygame.K_1
                    elif ev.key == pygame.K_t:
                        scene.theme_idx = (scene.theme_idx + 1) % len(THEMES)
                    elif ev.key == pygame.K_m:
                        synth.toggle_mute()
                    elif ev.key == pygame.K_e:
                        scene.show_embers = not scene.show_embers
                    elif ev.key == pygame.K_a:
                        code_pane.auto_follow = not code_pane.auto_follow
                    elif ev.key == pygame.K_c:
                        show_code = not show_code
                        new_h = WIN_H if show_code else CANVAS_H + BAR_H
                        screen = pygame.display.set_mode((WIN_W, new_h))
                    elif ev.key == pygame.K_s:
                        pygame.image.save(screen, f"sunset_pro_{int(time.time())}.png")
                elif ev.type == pygame.MOUSEWHEEL and show_code:
                    code_pane.auto_follow = False
                    code_pane.scroll_y = (code_pane.scroll_y - ev.y * 34) % code_pane.total_h

            if not paused:
                elapsed += dt

            canvas = scene.render_frame(elapsed)
            screen.blit(canvas, (0, 0))
            draw_hud(screen, hud_font, scene, elapsed, paused, clock.get_fps() or FPS, synth.muted, show_code)
            if show_code:
                code_pane.draw(screen, CANVAS_H + BAR_H, dt, paused, scene.active_section)
            pygame.display.flip()
    finally:
        synth.close()
        pygame.quit()


if __name__ == "__main__":
    main()

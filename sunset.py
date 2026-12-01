"""
sunset.py — LED Dot-Matrix Sunset Cityscape & Live Code Viewer
Faithful reproduction of the retro dithered pixel-art bridge & skyline animation.
Controls:
  Space : Pause / Resume
  S     : Save PNG screenshot
  Esc/Q : Quit
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pygame
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

# ---------------------------------------------------------------------------
# Grid & Display Constants
# ---------------------------------------------------------------------------
PW, PH = 152, 138          # Pixel-art logical grid (columns x rows)
HORIZON = 94               # Waterline row
SX, SY = 85.0, 74.0        # Sun center (sits in the skyline valley)
SUN_R = 12.5
LOOP = 60.0                # Seamless visual cycle duration (seconds)
FPS = 30

DOT_SIZE = 4               # Screen pixels per LED dot
CANVAS_W = PW * DOT_SIZE   # 608 px
CANVAS_H = PH * DOT_SIZE   # 552 px
BAR_H = 26
CODE_H = 320
WIN_W = CANVAS_W
WIN_H = CANVAS_H + BAR_H + CODE_H  # 898 px portrait window

# ---------------------------------------------------------------------------
# Curated Sunset Palette + 8x8 Bayer Ordered Dithering Matrix
# ---------------------------------------------------------------------------
PALETTE = np.array(
    [
        [0.04, 0.03, 0.08],  # 0  deep midnight void
        [0.09, 0.05, 0.14],  # 1  twilight indigo
        [0.16, 0.08, 0.21],  # 2  deep plum
        [0.24, 0.11, 0.26],  # 3  muted violet
        [0.36, 0.15, 0.30],  # 4  sunset purple
        [0.50, 0.20, 0.33],  # 5  magenta dusk
        [0.65, 0.27, 0.34],  # 6  rose crimson
        [0.78, 0.36, 0.31],  # 7  burnt coral
        [0.88, 0.48, 0.30],  # 8  tangerine sunset
        [0.95, 0.64, 0.33],  # 9  warm amber
        [0.98, 0.80, 0.44],  # 10 golden glow
        [1.00, 0.94, 0.68],  # 11 sun core cream
        [0.07, 0.05, 0.10],  # 12 near-silhouette charcoal
        [0.13, 0.10, 0.17],  # 13 stone bridge shadow
        [0.22, 0.16, 0.24],  # 14 stone bridge mid
        [0.94, 0.22, 0.28],  # 15 beacon / taillight red
        [1.00, 0.78, 0.36],  # 16 warm lit window
        [0.11, 0.10, 0.20],  # 17 deep river slate
    ],
    dtype=np.float32,
)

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


def build_nearest_lut(palette: np.ndarray, bits: int = 5) -> np.ndarray:
    """Precompute a 3D RGB -> palette-index lookup table for fast dithering."""
    steps = 1 << bits
    grid = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    diff = rgb[:, None, :] - palette[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    return np.argmin(dist2, axis=-1).astype(np.uint8).reshape(steps, steps, steps)


NEAREST_LUT = build_nearest_lut(PALETTE, bits=5)
BAYER_TILE = np.tile(BAYER8, (PH // 8 + 1, PW // 8 + 1))[:PH, :PW, None]

# Precomputed coordinate grids
XX, YY = np.meshgrid(np.arange(PW, dtype=np.float32), np.arange(PH, dtype=np.float32))

# Deterministic schedule windows for plane & boat
T_PLANE = (4.5, 13.0)
T_BOAT = (1.5, 19.5)
FLOCKS = [(1.2, 10.5), (13.0, 24.0), (27.5, 38.0), (42.0, 54.0)]


def cell_hash(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic float hash in [0, 1) for integer cell coordinates."""
    n = (x.astype(np.int64) * 374761393 + y.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF).astype(np.float32) / float(0x1000000)


# ---------------------------------------------------------------------------
# Procedural Skyline & Suspension Bridge
# ---------------------------------------------------------------------------
def skyline(seed, x0, x1, hmin, hmax, wmin, wmax, low=None):
    """Generate procedural buildings: (x, width, height, roof_style)."""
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


class City:
    """Static geometry (sky, far/near skyline, bridge, windows, lamps, beacons)."""

    def __init__(self):
        # Base sky gradient (above horizon) — rich violet-magenta to fiery amber
        v = np.clip(YY / float(HORIZON), 0.0, 1.0)[..., None]
        top_c = np.array([0.08, 0.04, 0.16], dtype=np.float32)
        mid_c = np.array([0.46, 0.17, 0.35], dtype=np.float32)
        hor_c = np.array([0.96, 0.56, 0.32], dtype=np.float32)
        sky_grad = np.where(
            v < 0.52,
            top_c + (mid_c - top_c) * (v / 0.52),
            mid_c + (hor_c - mid_c) * ((v - 0.52) / 0.48),
        )
        self.sky_base = sky_grad

        # Sun disc + soft radial aura
        d_sun = np.hypot(XX - SX, YY - SY)
        self.sun_disc = np.clip(1.0 - (d_sun - SUN_R + 0.8) / 1.6, 0.0, 1.0)[..., None]
        self.sun_halo = np.exp(-d_sun / 25.0)[..., None] * 0.58
        self.sun_col = np.array([1.00, 0.94, 0.68], dtype=np.float32)
        self.halo_col = np.array([0.99, 0.62, 0.30], dtype=np.float32)

        # Far & near city skylines with valley gap around the sun
        self.far_blds = skyline(101, 0, PW, 14, 42, 5, 11, low=(72, 98))
        self.near_blds = skyline(202, 0, PW, 10, 48, 5, 10, low=(74, 96))

        self.city_mask = np.zeros((PH, PW), dtype=bool)
        self.city_img = np.zeros((PH, PW, 3), dtype=np.float32)

        # Paint far skyline (hazy twilight violet)
        far_col = np.array([0.16, 0.08, 0.20], dtype=np.float32)
        for bx, bw, bh, style in self.far_blds:
            y0 = max(0, HORIZON - bh)
            x1 = min(PW, bx + bw)
            self.city_img[y0:HORIZON, bx:x1] = far_col
            self.city_mask[y0:HORIZON, bx:x1] = True
            if style == 1 and bw >= 6:
                self.city_img[max(0, y0 - 3) : y0, bx + 1 : x1 - 1] = far_col
                self.city_mask[max(0, y0 - 3) : y0, bx + 1 : x1 - 1] = True

        # Paint near skyline + collect windows and tower beacons
        near_col = np.array([0.07, 0.05, 0.10], dtype=np.float32)
        self.near_mask = np.zeros((PH, PW), dtype=bool)
        self.beacons = []
        win_xs, win_ys, win_lit = [], [], []

        rng = np.random.default_rng(303)
        for bx, bw, bh, style in self.near_blds:
            y0 = max(0, HORIZON - bh)
            x1 = min(PW, bx + bw)
            self.city_img[y0:HORIZON, bx:x1] = near_col
            self.city_mask[y0:HORIZON, bx:x1] = True
            self.near_mask[y0:HORIZON, bx:x1] = True
            if style == 1 and bw >= 6:
                self.city_img[max(0, y0 - 4) : y0, bx + 1 : x1 - 1] = near_col
                self.city_mask[max(0, y0 - 4) : y0, bx + 1 : x1 - 1] = True
                self.near_mask[max(0, y0 - 4) : y0, bx + 1 : x1 - 1] = True
            elif style == 2 and bh >= 32 and bx + bw // 2 < PW:
                sx = bx + bw // 2
                sy = max(2, y0 - 6)
                self.city_img[sy:y0, sx] = near_col
                self.city_mask[sy:y0, sx] = True
                self.beacons.append((sx, sy))

            # Windows inside building interior
            for wy in range(y0 + 3, HORIZON - 2, 3):
                for wx in range(bx + 1, x1 - 1, 2):
                    if wx < PW:
                        win_xs.append(wx)
                        win_ys.append(wy)
                        win_lit.append(float(rng.random()))

        self.win_xs = np.array(win_xs, dtype=np.int32)
        self.win_ys = np.array(win_ys, dtype=np.int32)
        self.win_lit = np.array(win_lit, dtype=np.float32)

        # Bridge geometry (two stone towers, pointed arches, cables, hangers, deck)
        self.bridge_mask, self.bridge_img, self.deck_y, self.lamps = self._build_bridge()

    def _build_bridge(self):
        m = np.zeros((PH, PW), dtype=bool)
        img = np.zeros((PH, PW, 3), dtype=np.float32)

        stone_lit = np.array([0.23, 0.16, 0.23], dtype=np.float32)
        stone_dark = np.array([0.11, 0.08, 0.14], dtype=np.float32)
        cable_c = np.array([0.14, 0.10, 0.16], dtype=np.float32)

        # Slightly arched bridge deck spanning full width
        xs_all = np.arange(PW)
        deck_y = np.round(77.0 - 2.6 * np.sin(np.pi * xs_all / (PW - 1))).astype(np.int32)

        # Main catenary cables: left span, center span, right span
        t1, t2 = 36, 112
        top_y = 29.0

        # Left span (0 .. t1)
        xl = np.arange(0, t1 + 1)
        sl = xl / float(t1)
        yl = np.round(69.0 - (69.0 - top_y) * (sl**1.75)).astype(np.int32)

        # Center span (t1 .. t2)
        xc = np.arange(t1, t2 + 1)
        sc = (xc - t1) / float(t2 - t1)
        yc = np.round(top_y + 40.0 * (1.0 - (2.0 * sc - 1.0) ** 2)).astype(np.int32)

        # Right span (t2 .. PW-1)
        xr = np.arange(t2, PW)
        sr = (PW - 1 - xr) / float(PW - 1 - t2)
        yr = np.round(69.0 - (69.0 - top_y) * (sr**1.75)).astype(np.int32)

        # Paint diagonal stays fanning from tower tops
        for tx in (t1, t2):
            for dx in range(-28, 29, 4):
                x_end = tx + dx
                if 0 <= x_end < PW and abs(dx) >= 4:
                    y_end = int(deck_y[x_end])
                    steps = max(abs(dx), abs(y_end - int(top_y))) + 1
                    xs_line = np.round(np.linspace(tx, x_end, steps)).astype(np.int32)
                    ys_line = np.round(np.linspace(top_y + 2, y_end, steps)).astype(np.int32)
                    m[ys_line, xs_line] = True
                    img[ys_line, xs_line] = cable_c * 0.85

        # Paint vertical hangers from main cables to deck
        for x_arr, y_arr in ((xl, yl), (xc, yc), (xr, yr)):
            for idx in range(0, len(x_arr), 3):
                hx = int(x_arr[idx])
                hy0 = int(y_arr[idx])
                hy1 = int(deck_y[hx])
                if hy0 < hy1:
                    m[hy0:hy1, hx] = True
                    img[hy0:hy1, hx] = cable_c

            # Paint main cable (2px thick for readability)
            m[y_arr, x_arr] = True
            img[y_arr, x_arr] = cable_c
            m[np.clip(y_arr - 1, 0, PH - 1), x_arr] = True
            img[np.clip(y_arr - 1, 0, PH - 1), x_arr] = cable_c

        # Paint deck roadbed & guardrail
        for x in xs_all:
            dy = int(deck_y[x])
            m[dy - 1 : dy + 3, x] = True
            img[dy - 1 : dy + 3, x] = stone_dark
            img[dy, x] = stone_lit * 0.75

        # Paint two stone Gothic bridge towers with pointed arch openings
        for tx in (t1, t2):
            tw_l, tw_r = tx - 3, tx + 4
            m[26 : HORIZON + 2, tw_l:tw_r] = True
            img[26 : HORIZON + 2, tw_l:tw_r] = stone_dark
            # Sun-facing highlight edge on tower
            edge_x = tw_r - 1 if tx == t1 else tw_l
            img[26 : HORIZON + 2, edge_x] = stone_lit
            # Tower cap
            m[24:26, tw_l - 1 : tw_r + 1] = True
            img[24:26, tw_l - 1 : tw_r + 1] = stone_dark
            # Twin pointed arches (upper & lower)
            for arch_y in (36, 55):
                m[arch_y : arch_y + 13, tx - 1 : tx + 2] = False
                m[arch_y - 2 : arch_y, tx] = False

        # Warm bridge deck lamps
        lamps = [(x, int(deck_y[x]) - 2) for x in range(6, PW - 4, 8)]
        return m, img, deck_y, lamps


# ---------------------------------------------------------------------------
# Simulation Engine
# ---------------------------------------------------------------------------
class SunsetScene:
    def __init__(self):
        self.city = City()
        rng = np.random.default_rng(777)

        # Traffic on the bridge deck
        n_cars = 15
        self.car_x = rng.uniform(0, PW, size=n_cars).astype(np.float32)
        self.car_dir = rng.choice([-1.0, 1.0], size=n_cars).astype(np.float32)
        self.car_spd = rng.uniform(7.5, 14.5, size=n_cars).astype(np.float32)

        # Bird flock parameters
        self.flock = {
            "x": rng.uniform(-6.0, 6.0, size=6).astype(np.float32),
            "y": rng.uniform(-4.0, 4.0, size=6).astype(np.float32),
            "phase": rng.uniform(0.0, 2 * np.pi, size=6).astype(np.float32),
        }

        # Precompute soft circular LED dot mask (DOT_SIZE x DOT_SIZE)
        k = np.arange(DOT_SIZE, dtype=np.float32) + 0.5 - DOT_SIZE / 2.0
        dx, dy = np.meshgrid(k, k)
        dist = np.hypot(dx, dy) / (DOT_SIZE * 0.5)
        dot_alpha = np.clip(1.0 - np.maximum(0.0, dist - 0.58) / 0.42, 0.28, 1.0)
        dot_u8 = np.round(dot_alpha * 255).astype(np.uint8)
        tile_u8 = np.tile(dot_u8, (PH, PW))
        rgb_dots = np.stack([tile_u8, tile_u8, tile_u8], axis=-1)
        self.dots_surf = pygame.surfarray.make_surface(rgb_dots.transpose(1, 0, 2))

        self.counts = {"cars": n_cars, "windows": 0, "birds": 0, "plane": False, "boat": False}

    def sky(self, t: float) -> np.ndarray:
        cy = self.city
        img = cy.sky_base.copy()
        img += cy.sun_halo * cy.halo_col
        img = img * (1.0 - cy.sun_disc) + cy.sun_disc * cy.sun_col

        # Drifting layered clouds lit from underneath by the sunset
        shift = t * 1.4
        c1 = np.sin((XX + shift) * 0.085 + np.sin(YY * 0.14) * 1.3)
        c2 = np.sin((XX + shift * 0.55) * 0.17 - YY * 0.09)
        band = np.exp(-((YY - 45.0) / 26.0) ** 2)
        cloud_density = np.clip((c1 * 0.58 + c2 * 0.42 - 0.18) * band * 1.35, 0.0, 1.0)
        below = np.roll(cloud_density, -1, axis=0)
        lit_edge = np.clip(cloud_density - below * 0.75, 0.0, 1.0)

        cloud_dark = np.array([0.19, 0.09, 0.22], dtype=np.float32)
        cloud_lit = np.array([0.96, 0.55, 0.34], dtype=np.float32)
        cloud_col = cloud_dark + (cloud_lit - cloud_dark) * np.clip(lit_edge * 2.2 + cy.sun_halo[..., 0] * 0.9, 0.0, 1.0)[..., None]

        mask = (cloud_density > 0.04) & (YY < HORIZON - 2)
        alpha = np.where(mask, np.minimum(cloud_density * 0.88, 0.85), 0.0)[..., None]
        return img * (1.0 - alpha) + cloud_col * alpha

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
                up = np.sin(t * 9.0 + f["phase"][i]) > 0
                wing_dy = -1 if up else 1
                bird_col = np.array([0.11, 0.06, 0.14], dtype=np.float32)
                for dx, dy in ((0, 0), (-1, wing_dy), (1, wing_dy)):
                    px, py = bx + dx, by + dy
                    if 0 <= px < PW and 0 <= py < HORIZON:
                        img[py, px] = bird_col
                if 0 <= bx < PW and 0 <= by < HORIZON:
                    seen += 1
        return seen

    def plane(self, img: np.ndarray, t: float) -> bool:
        if not (T_PLANE[0] <= t <= T_PLANE[1]):
            return False
        q = (t - T_PLANE[0]) / (T_PLANE[1] - T_PLANE[0])
        x = -4.0 + q * (PW + 14.0)
        y = 18.0 - 8.0 * q

        # Faint fading contrail
        for j in range(1, 20):
            tx = int(round(x - j * 0.9))
            ty = int(round(y + j * 0.05))
            if 0 <= tx < PW and 0 <= ty < HORIZON:
                fade = (1.0 - j / 20.0) * 0.42
                img[ty, tx] = img[ty, tx] * (1.0 - fade) + np.array([0.85, 0.68, 0.72]) * fade

        px, py = int(round(x)), int(round(y))
        if 0 <= px < PW and 0 <= py < HORIZON:
            strobe = (t * 1.8) % 1.0 < 0.22
            img[py, px] = np.array([1.0, 0.28, 0.34] if strobe else [0.95, 0.88, 0.76], dtype=np.float32)
        return True

    def lights_and_traffic(self, img: np.ndarray, t: float):
        cy = self.city
        # Twinkling skyline windows
        phase = np.floor(10.0 * t / LOOP + cy.win_lit * 10.0)
        on = (cell_hash(cy.win_xs, cy.win_ys, 42) + 0.18 * np.sin(phase)) < 0.62
        bright = 0.55 + 0.45 * cy.win_lit[on]
        win_col = np.array([1.0, 0.78, 0.36], dtype=np.float32) * bright[:, None]
        img[cy.win_ys[on], cy.win_xs[on]] = win_col
        n_win = int(np.sum(on))

        # Pulsing red aviation beacons on tall spires
        pulse = 0.5 + 0.5 * np.sin(t * 3.8)
        for bx, by in cy.beacons:
            img[by, bx] = np.array([0.96, 0.18, 0.25], dtype=np.float32) * (0.4 + 0.6 * pulse)

        # Warm bridge lamps
        lamp_col = np.array([1.0, 0.76, 0.38], dtype=np.float32)
        for lx, ly in cy.lamps:
            img[ly, lx] = lamp_col

        # Moving bridge traffic
        n_cars = 0
        for i in range(len(self.car_x)):
            cx = (self.car_x[i] + self.car_dir[i] * self.car_spd[i] * t) % PW
            ix = int(cx)
            iy = int(cy.deck_y[ix]) - 1
            if 0 <= ix < PW and 0 <= iy < HORIZON:
                is_right = self.car_dir[i] > 0
                img[iy, ix] = np.array([1.0, 0.85, 0.45] if is_right else [0.98, 0.24, 0.28], dtype=np.float32)
                n_cars += 1

        return n_cars, n_win

    def river(self, img: np.ndarray, t: float):
        """Reflect everything above HORIZON into rippling water with sun glint."""
        rows = np.arange(HORIZON, PH)
        depth = rows - HORIZON
        src_y = np.clip(HORIZON - 1 - np.round(depth * 0.92).astype(np.int32), 0, HORIZON - 1)

        # Horizontal ripple displacement increasing with water depth
        wave = (
            1.4 * np.sin(rows * 0.52 + t * 2.6)
            + 0.8 * np.sin(rows * 1.15 - t * 3.8)
        ) * (0.25 + 0.9 * depth / float(PH - HORIZON))
        xs = np.clip(
            np.arange(PW)[None, :] + np.round(wave)[:, None].astype(np.int32),
            0,
            PW - 1,
        )

        water = img[src_y[:, None], xs]
        # Cool dusk water tint & depth darkening
        dim = (0.58 - 0.22 * (depth / float(PH - HORIZON)))[:, None, None]
        water = water * dim + np.array([0.04, 0.03, 0.08], dtype=np.float32) * 0.35

        # Shimmering sun glint path
        ripple_mod = 0.5 + 0.5 * np.sin(depth[:, None] * 0.85 - t * 4.2 + XX[HORIZON:, :] * 0.22)
        glint_w = 4.5 + depth[:, None] * 0.16
        glint_mask = np.exp(-(((XX[HORIZON:, :] - SX + wave[:, None] * 0.7) / glint_w) ** 2))
        glint = (glint_mask * ripple_mod * 0.82)[..., None] * np.array([1.0, 0.78, 0.42], dtype=np.float32)
        img[HORIZON:, :] = np.clip(water + glint, 0.0, 1.0)

    def boat(self, img: np.ndarray, t: float) -> bool:
        if not (T_BOAT[0] <= t <= T_BOAT[1]):
            return False
        q = (t - T_BOAT[0]) / (T_BOAT[1] - T_BOAT[0])
        x_at = -6.0 + q * (PW + 16.0)
        y = 123

        # Expanding V-wake behind boat
        for j in range(1, 24):
            wx = int(round(x_at - j * 0.9))
            spread = max(1, int(round(j * 0.22)))
            fade = (1.0 - j / 24.0) * 0.45
            for sgn in (-1, 1):
                wy = y + sgn * (spread // 2)
                if 0 <= wx < PW and HORIZON <= wy < PH:
                    img[wy, wx] = np.clip(img[wy, wx] + np.array([0.45, 0.38, 0.52]) * fade, 0.0, 1.0)

        # Boat hull & warm cabin lantern
        bx = int(round(x_at))
        for dx in range(-2, 3):
            px = bx + dx
            if 0 <= px < PW:
                img[y, px] = np.array([0.08, 0.06, 0.12], dtype=np.float32)
        if 0 <= bx < PW:
            img[y - 1, bx] = np.array([1.0, 0.82, 0.42], dtype=np.float32)
        return True

    def render_frame(self, t: float) -> pygame.Surface:
        t_loop = t % LOOP
        img = self.sky(t_loop)

        # Layer cities & bridge
        cy = self.city
        img[cy.city_mask] = cy.city_img[cy.city_mask]
        img[cy.bridge_mask] = cy.bridge_img[cy.bridge_mask]

        n_birds = self.birds(img, t_loop)
        has_plane = self.plane(img, t_loop)
        n_cars, n_win = self.lights_and_traffic(img, t_loop)
        self.river(img, t_loop)
        has_boat = self.boat(img, t_loop)

        self.counts = {
            "cars": n_cars,
            "windows": n_win,
            "birds": n_birds,
            "plane": has_plane,
            "boat": has_boat,
        }

        # Ordered Bayer dithering -> palette quantization
        dithered_in = np.clip(img + BAYER_TILE * 0.11, 0.0, 1.0)
        lut_idx = np.round(dithered_in * 31.0).astype(np.int32)
        pal_idx = NEAREST_LUT[lut_idx[..., 0], lut_idx[..., 1], lut_idx[..., 2]]
        quant = PALETTE[pal_idx]

        # Convert to Pygame surface, upscale & apply LED dot mask
        u8 = np.round(np.clip(quant, 0.0, 1.0) * 255.0).astype(np.uint8)
        small_surf = pygame.surfarray.make_surface(u8.transpose(1, 0, 2))
        out_surf = pygame.transform.scale(small_surf, (CANVAS_W, CANVAS_H))
        out_surf.blit(self.dots_surf, (0, 0), special_flags=pygame.BLEND_MULT)

        # Multi-pass additive bloom on bright highlights (sun, windows, lamps, glint)
        shine = np.clip(img - 0.62, 0.0, None) * 1.9
        shine_u8 = np.round(np.clip(shine, 0.0, 1.0) * 255.0).astype(np.uint8)
        shine_surf = pygame.surfarray.make_surface(shine_u8.transpose(1, 0, 2))
        bloom_small = pygame.transform.smoothscale(shine_surf, (PW // 3, PH // 3))
        bloom_full = pygame.transform.smoothscale(bloom_small, (CANVAS_W, CANVAS_H))
        out_surf.blit(bloom_full, (0, 0), special_flags=pygame.BLEND_ADD)

        return out_surf


# ---------------------------------------------------------------------------
# Live Syntax-Highlighted Scrolling Code Pane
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


class CodePane:
    def __init__(self, source_path: Path, width: int, height: int):
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,cascadiacode,monospace", 12)
        self.line_h = 17
        lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
        self.surfaces: list[pygame.Surface] = []
        for idx, line in enumerate(lines, start=1):
            surf = pygame.Surface((width, self.line_h), pygame.SRCALPHA)
            num_s = self.font.render(f"{idx:3d}", True, (75, 79, 98))
            surf.blit(num_s, (10, 1))
            x = 46
            for ttype, text in lex(line, PythonLexer()):
                text = text.rstrip("\r\n")
                if not text:
                    continue
                col = token_color(ttype)
                chunk = self.font.render(text, True, col)
                surf.blit(chunk, (x, 1))
                x += chunk.get_width()
                if x > width - 8:
                    break
            self.surfaces.append(surf)
        self.total_h = max(1, len(self.surfaces) * self.line_h)
        self.scroll_y = 0.0

    def draw(self, target: pygame.Surface, y_offset: int, dt: float, paused: bool):
        if not paused:
            self.scroll_y = (self.scroll_y + dt * 24.0) % self.total_h

        pygame.draw.rect(target, (12, 11, 18), (0, y_offset, self.width, self.height))
        clip_prev = target.get_clip()
        target.set_clip(pygame.Rect(0, y_offset, self.width, self.height))

        start_line = int(self.scroll_y // self.line_h)
        fine_y = -(self.scroll_y % self.line_h)
        visible = self.height // self.line_h + 3

        # Subtle active-line highlight band
        active_y = y_offset + self.height // 3
        pygame.draw.rect(target, (24, 21, 34), (0, active_y, self.width, self.line_h))

        for k in range(visible):
            line_idx = (start_line + k) % len(self.surfaces)
            target.blit(self.surfaces[line_idx], (0, y_offset + int(fine_y + k * self.line_h)))

        target.set_clip(clip_prev)


# ---------------------------------------------------------------------------
# Main Loop & Headless Export Support
# ---------------------------------------------------------------------------
def draw_hud(screen: pygame.Surface, font: pygame.font.Font, scene: SunsetScene, elapsed: float, paused: bool, fps_val: float):
    # Top-right timestamp
    blink = (elapsed * 2.0) % 1.0 < 0.6
    dot_col = (255, 190, 95) if blink else (120, 85, 65)
    t_str = f"t {elapsed:05.2f}s"
    t_surf = font.render(t_str, True, (220, 212, 230))
    rx = CANVAS_W - t_surf.get_width() - 14
    pygame.draw.circle(screen, dot_col, (rx - 9, 14), 3)
    screen.blit(t_surf, (rx, 7))

    # Bottom-left credit & entity counters
    c = scene.counts
    parts = [f"cars {c['cars']}", f"windows {c['windows']}", f"birds {c['birds']}"]
    if c["plane"]:
        parts.append("plane")
    if c["boat"]:
        parts.append("boat")

    credit_s = font.render("@ducminh.ascii · antigravity", True, (185, 174, 200))
    stat_s = font.render("   ".join(parts), True, (222, 208, 224))
    screen.blit(credit_s, (12, CANVAS_H - 38))
    screen.blit(stat_s, (12, CANVAS_H - 21))

    # Status divider bar
    bar_y = CANVAS_H
    pygame.draw.rect(screen, (18, 16, 26), (0, bar_y, WIN_W, BAR_H))
    pygame.draw.line(screen, (42, 36, 58), (0, bar_y), (WIN_W, bar_y), 1)
    pygame.draw.line(screen, (34, 30, 48), (0, bar_y + BAR_H - 1), (WIN_W, bar_y + BAR_H - 1), 1)

    left_s = font.render("sunset.py", True, (205, 198, 220))
    state = "paused" if paused else f"running · {int(round(fps_val))} fps"
    right_s = font.render(f"• {state}", True, (165, 220, 175) if not paused else (240, 185, 110))
    screen.blit(left_s, (12, bar_y + 5))
    screen.blit(right_s, (WIN_W - right_s.get_width() - 12, bar_y + 5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-preview", type=str, default=None, help="Render a single frame at t=6.0s and exit")
    args = parser.parse_args()

    if args.save_preview:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("sunset.py — LED Cityscape (Antigravity Edition)")
    clock = pygame.time.Clock()
    hud_font = pygame.font.SysFont("consolas,cascadiacode,monospace", 12)

    scene = SunsetScene()
    code_pane = CodePane(Path(__file__), WIN_W, CODE_H)

    if args.save_preview:
        canvas = scene.render_frame(6.2)
        screen.blit(canvas, (0, 0))
        draw_hud(screen, hud_font, scene, 6.2, False, 30.0)
        code_pane.scroll_y = 210.0
        code_pane.draw(screen, CANVAS_H + BAR_H, 0.0, True)
        pygame.image.save(screen, args.save_preview)
        pygame.quit()
        return

    elapsed = 0.0
    paused = False
    running = True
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
                elif ev.key == pygame.K_s:
                    fname = f"sunset_capture_{int(time.time())}.png"
                    pygame.image.save(screen, fname)
            elif ev.type == pygame.MOUSEWHEEL:
                code_pane.scroll_y = (code_pane.scroll_y - ev.y * 34) % code_pane.total_h

        if not paused:
            elapsed += dt

        canvas = scene.render_frame(elapsed)
        screen.blit(canvas, (0, 0))
        draw_hud(screen, hud_font, scene, elapsed, paused, clock.get_fps() or FPS)
        code_pane.draw(screen, CANVAS_H + BAR_H, dt, paused)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

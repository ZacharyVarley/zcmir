#!/usr/bin/env python3
"""Registration of hard synthetic pairs with known poses, through obstacles in both images.

    python tests/test_synthetic.py                     24 pairs, about 20 s
    python tests/test_synthetic.py --hidden 0,0.2,0.4,0.6    how registration holds up as the
                                                       obstacles grow, the same scenes throughout
    python tests/test_synthetic.py --n 96 --part 1/3   a longer run in independent parts
    python tests/test_synthetic.py --sheet pairs.png   also draw the pairs
    python tests/test_synthetic.py --set detector=gls_mift --set match_method=magsac

Each pair shares one scene, A, under a known pose H, and neither image shows all of it:

    moving = A, with an unrelated image B showing through an organic mask
    fixed  = A′ warped by H, with another unrelated image C showing through a different mask

A′ is A after a pixel-value map of one of many kinds (inverted, gamma, solarized, periodic,
posterized, a random smooth curve that is not monotone, …), optionally under a slow shading, plus
noise. The masks are thresholded fractal gradient (Perlin) noise with soft edges; the threshold sets how
much of the scene each obstacle hides (15, 30 or 45% by default). Everything is drawn from the pair's
number, so a case can be repeated on its own (--only 17), and changing the threshold changes nothing
else about it.

Each pair is registered with the model that made it: the affine, or the homography where H has
perspective. (Given a homography where the truth is affine, the score spends the perspective terms on
chance structure under the obstacles, and the corners drift by several pixels: --model homography.)
A pair counts as registered when every corner of the moving image lands within 3 px of its true
place (images of 512 px). The hardest third hides 45% of the scene in both images, leaving under a
third of it in common, and some of those do fail: the test fails when fewer pairs register than the
floor below, 18 of 24 when it was written.
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import zcmir  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
N = 512
OK_PX = 3.0
FLOOR = 0.65  # the share of the default pairs that must register


# ── noise and content ───────────────────────────────────────────────────────
def perlin(rng, n, cells):
    """Gradient noise with `cells` lattice cells per side, about [-0.7, 0.7]."""
    t = rng.uniform(0, 2 * np.pi, (cells + 1, cells + 1))
    gx, gy = np.cos(t), np.sin(t)
    x = np.linspace(0, cells, n, endpoint=False)
    i = x.astype(int)
    f = x - i
    s = f * f * f * (f * (f * 6 - 15) + 10)
    ix, iy, fx, fy = i[None, :], i[:, None], f[None, :], f[:, None]

    def corner(dx, dy):
        return gx[iy + dy, ix + dx] * (fx - dx) + gy[iy + dy, ix + dx] * (fy - dy)

    top = corner(0, 0) + s[None, :] * (corner(1, 0) - corner(0, 0))
    bot = corner(0, 1) + s[None, :] * (corner(1, 1) - corner(0, 1))
    return top + s[:, None] * (bot - top)


def fractal(rng, n, cells, octaves, gain=0.5):
    out = np.zeros((n, n))
    for o in range(octaves):
        if cells << o > n // 2:
            break
        out += gain ** o * perlin(rng, n, cells << o)
    return out


def unit(a):
    return (a - a.min()) / max(np.ptp(a), 1e-12)


def window(n, cx, cy, r):
    """The pixels within r of (cx, cy): their slices and their offsets from it."""
    x0, x1 = max(int(cx - r), 0), min(int(cx + r) + 2, n)
    y0, y1 = max(int(cy - r), 0), min(int(cy + r) + 2, n)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    return (slice(y0, y1), slice(x0, x1)), xx - cx, yy - cy


def grains(rng, n):
    """Polycrystal: Voronoi cells of random gray with darker boundaries (sites on a jittered grid,
    so a pixel's two nearest lie among the 5 × 5 sites around it)."""
    g = int(rng.integers(8, 15)) * n // 512
    px = (np.arange(g)[None, :] + rng.uniform(0, 1, (g, g))) * n / g
    py = (np.arange(g)[:, None] + rng.uniform(0, 1, (g, g))) * n / g
    v = rng.uniform(0.15, 1, (g, g))
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cell = np.arange(n) * g // n
    d1 = np.full((n, n), np.inf, np.float32)
    d2, val = d1.copy(), np.zeros((n, n), np.float32)
    for a in range(-2, 3):
        for b in range(-2, 3):
            at = np.ix_(np.clip(cell + a, 0, g - 1), np.clip(cell + b, 0, g - 1))
            d = (xx - px[at].astype(np.float32)) ** 2 + (yy - py[at].astype(np.float32)) ** 2
            near = d < d1
            d2 = np.where(near, d1, np.where(d > d1, np.minimum(d2, d), d2))
            val = np.where(near, v[at], val)
            d1 = np.minimum(d, d1)
    edge = np.clip((np.sqrt(d2) - np.sqrt(d1)) / 3, 0, 1)
    return val * (0.35 + 0.65 * edge) + 0.05 * fractal(rng, n, 16, 3)


def clouds(rng, n):
    return fractal(rng, n, int(rng.integers(3, 7)), 7, 0.62)


def ridges(rng, n):
    """Vein-like ridged noise: 1 − |noise|, sharpened."""
    return sum(0.55 ** o * (1 - np.abs(perlin(rng, n, c)) * 2.2) ** 3 for o, c in enumerate((5, 10, 20, 40)))


def blobs(rng, n):
    """Cells on a dim background: soft ellipses of random size and brightness."""
    img = 0.15 * fractal(rng, n, 6, 4)
    for _ in range(140 * n * n // 512 ** 2):
        a, b, t = rng.uniform(5, 22), rng.uniform(5, 22), rng.uniform(0, np.pi)
        at, x, y = window(n, *rng.uniform(0, n, 2), 2.2 * max(a, b))
        r = np.hypot((x * np.cos(t) + y * np.sin(t)) / a, (y * np.cos(t) - x * np.sin(t)) / b)
        img[at] = np.maximum(img[at], rng.uniform(0.3, 1) / (1 + np.exp(6 * (r - 1))))
    return img


def parcels(rng, n):
    """Fields and roofs: overlapping rotated rectangles."""
    img = 0.4 * unit(fractal(rng, n, 4, 5))
    for _ in range(110 * n * n // 512 ** 2):
        a, b, t = rng.uniform(6, 42), rng.uniform(6, 42), rng.uniform(0, np.pi)
        at, x, y = window(n, *rng.uniform(0, n, 2), np.hypot(a, b))
        on = (np.abs(x * np.cos(t) + y * np.sin(t)) < a) & (np.abs(y * np.cos(t) - x * np.sin(t)) < b)
        img[at][on] = rng.uniform(0, 1)
    return img


CONTENT = {"grains": grains, "clouds": clouds, "ridges": ridges, "blobs": blobs, "parcels": parcels}


# ── the pixel-value maps that turn A into A′ ────────────────────────────────
def curve(rng, v):
    """A random smooth curve, generally not monotone."""
    a = rng.normal(size=4) / np.arange(1, 5)
    ph = rng.uniform(0, 2 * np.pi, 4)
    return unit(sum(a[k] * np.sin((k + 1) * np.pi * v * 1.3 + ph[k]) for k in range(4)))


def steps(rng, v):
    """Posterized into 5 to 8 levels in a random order."""
    k = int(rng.integers(5, 9))
    return rng.permutation(np.linspace(0, 1, k))[np.minimum((v * k).astype(int), k - 1)]


REMAP = {
    "invert": lambda rng, v: 1 - v,
    "gamma": lambda rng, v: v ** float(rng.choice([0.35, 2.8])),
    "inverse gamma": lambda rng, v: 1 - v ** float(rng.choice([0.4, 2.5])),
    "sigmoid": lambda rng, v: 1 / (1 + np.exp(-10 * (v - rng.uniform(0.35, 0.65)))),
    "solarize": lambda rng, v: np.where(v < 0.55, v / 0.55, (1 - v) / 0.45),
    "periodic": lambda rng, v: 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * v + rng.uniform(0, 2 * np.pi)),
    "curve": curve,
    "steps": steps,
}


# ── pairs ───────────────────────────────────────────────────────────────────
def bilinear(img, x, y):
    """img at 0-based (x, y), and whether the point is inside."""
    h, w = img.shape
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j
    top = img[j, i] * (1 - fx) + img[j, i + 1] * fx
    bot = img[j + 1, i] * (1 - fx) + img[j + 1, i + 1] * fx
    return top * (1 - fy) + bot * fy, inside


def pose(rng, n, turn, persp):
    """Moving → fixed, 1-based: a turn, scale, shear, shift and a little perspective about the centre."""
    c = (n + 1) / 2
    th, s, k = np.deg2rad(turn), np.exp(rng.uniform(-0.25, 0.25)), rng.uniform(-0.06, 0.06)
    L = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1, k], [0, 1]])
    P = np.eye(3)
    P[:2, :2] = L
    P[2, :2] = rng.uniform(-persp, persp, 2)
    P[:2, 2] = rng.uniform(-0.08, 0.08, 2) * n
    T = np.array([[1, 0, c], [0, 1, c], [0, 0, 1.0]])
    return T @ P @ np.linalg.inv(T)


def organic_mask(f, hidden):
    """1 where the scene shows, 0 where the obstacle covers it: the noise field f thresholded so that
    `hidden` of the area is covered, with soft edges."""
    if hidden <= 0:
        return np.ones_like(f)
    return 1 / (1 + np.exp(-np.clip((f - np.quantile(f, min(hidden, 1))) / 0.012, -40, 40)))


def make_pair(k, hidden=None, n=N):
    """Pair k: (moving, fixed, H, a line saying what it is), images uint8. hidden: the share of the
    scene each mask covers (default 15, 30 or 45% by the pair's number); a list gives a list of pairs."""
    rng = np.random.default_rng(9000 + k)
    kinds, maps = list(CONTENT), list(REMAP)
    kind = kinds[k % len(kinds)]
    other = [c for c in kinds if c != kind]
    remap = maps[k % len(maps)]
    levels = hidden if isinstance(hidden, (list, tuple)) else [(0.15, 0.3, 0.45)[k % 3] if hidden is None else hidden]
    turn = rng.uniform(-180, 180) if k % 2 else rng.uniform(-20, 20)
    H = pose(rng, n, turn, 8e-5 if k % 4 == 3 else 0)
    # A on a larger canvas, so the fixed image shows scene, not a border, where the moving one ends
    m = 2 * n
    big = unit(CONTENT[kind](rng, m))
    o = n // 2
    A = big[o:o + n, o:o + n]
    yy, xx = np.mgrid[1:n + 1, 1:n + 1].astype(float)
    X = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(H).T
    warped, _ = bilinear(big, X[..., 0] / X[..., 2] - 1 + o, X[..., 1] / X[..., 2] - 1 + o)
    A2 = unit(REMAP[remap](rng, warped))
    shaded = k % 5 == 4
    if shaded:
        A2 = A2 * (0.45 + 0.55 * unit(perlin(rng, n, 2)))
    B = unit(CONTENT[other[int(rng.integers(len(other)))]](rng, n))
    C = unit(CONTENT[other[int(rng.integers(len(other)))]](rng, n))
    fa, fb = (fractal(rng, n, int(rng.integers(3, 6)), 5, 0.55) for _ in range(2))
    na, nb = 0.015 * rng.standard_normal((n, n)), 0.03 * rng.standard_normal((n, n))
    u8 = lambda g: (np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)
    out = []
    for h in levels:
        ma, mb = organic_mask(fa, h), organic_mask(fb, h)
        what = f"{kind:8s} {remap:14s} {100 * h:2.0f}% hidden  turn {turn:+7.1f}°{'  shaded' if shaded else ''}{'  perspective' if k % 4 == 3 else ''}"
        out.append((u8(ma * A + (1 - ma) * B + na), u8(mb * A2 + (1 - mb) * C + nb), H, what))
    return out if isinstance(hidden, (list, tuple)) else out[0]


def corner_error(A, B, n=N):
    p = np.array([[1, 1, 1], [n, 1, 1], [n, n, 1], [1, n, 1.0]]).T
    a, b = A @ p, B @ p
    return float(np.hypot(*(a[:2] / a[2] - b[:2] / b[2])).max())


def setting(text):
    k, _, v = text.partition("=")
    for conv in (int, float):
        try:
            return k, conv(v)
        except ValueError:
            pass
    return k, {"true": True, "false": False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=24, help="how many pairs")
    ap.add_argument("--part", default="1/1", help="i/k: this process takes every k-th pair from the i-th")
    ap.add_argument("--only", type=int, help="one pair by number")
    ap.add_argument("--hidden", help="the share of the scene each mask hides, 0 to 1 (default: 0.15, 0.3 or 0.45 by pair); several, comma-separated, give one row each")
    ap.add_argument("--model", choices=("true", "affine", "homography"), default="true", help="the model to fit (default: the pair's own)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="an engine setting")
    ap.add_argument("--sheet", help="draw the pairs into this image (needs Pillow)")
    ap.add_argument("--floor", type=float, default=FLOOR, help="the share of pairs that must register")
    a = ap.parse_args()
    i, k = map(int, a.part.split("/"))
    todo = [a.only] if a.only is not None else list(range(a.n))[i - 1::k]
    opts = dict(setting(s) for s in a.set)
    warnings.filterwarnings("ignore", message=".*may be wrong")  # (counted below)
    levels = [float(v) for v in a.hidden.split(",")] if a.hidden else None
    with ThreadPoolExecutor(6) as ex:
        made = list(ex.map(lambda q: make_pair(q, levels), todo))

    def fit(mov, fix, H):
        """(the registration, its corner error, ms), with the pair's own model or the one asked for"""
        opts["group"] = a.model if a.model != "true" else "homography" if np.any(H[2, :2]) else "affine"
        t = time.perf_counter()
        r = zcmir.register(mov, fix, **opts)
        return r, corner_error(r.H, H), 1e3 * (time.perf_counter() - t)

    if levels and len(levels) > 1:
        print(f"hidden in each   in common   within {OK_PX:g} px   median error   median inliers")
        for j, h in enumerate(levels):
            res = [fit(*pair[j][:3]) for pair in made]
            good = sum(e < OK_PX for _, e, _ in res)
            print(f"{100 * h:8.0f}%       {100 * (1 - h) ** 2:5.0f}%      {good:3d} / {len(res):<3d}    {np.median([e for _, e, _ in res]):8.2f} px      {np.median([r.inliers or 0 for r, _, _ in res]):6.0f}", flush=True)
        zcmir.close()
        return
    pairs = {q: m[0] if levels else m for q, m in zip(todo, made)}
    if a.sheet:
        from PIL import Image
        cols = 6
        tile = [np.hstack([p[0][::3, ::3], p[1][::3, ::3], np.full((171, 6), 90, np.uint8)]) for p in pairs.values()]
        tile += [np.zeros_like(tile[0])] * (-len(tile) % cols)
        Image.fromarray(np.vstack([np.hstack(tile[r:r + cols]) for r in range(0, len(tile), cols)])).save(a.sheet)
    good, ms = 0, []
    doubted = [0, 0]  # of the misses, of the registered: how many the engine called weak
    for q, (mov, fix, H, what) in pairs.items():
        r, e, took = fit(mov, fix, H)
        ms.append(took)
        good += e < OK_PX
        doubted[e < OK_PX] += r.weak
        # a miss with a higher score than the truth is the metric's; one with a lower score, the search's
        why = "" if e < OK_PX else f"  score {r.score:.0f}, at the truth {zcmir.score(mov, fix, H, **opts):.0f}"
        print(f"{'ok  ' if e < OK_PX else 'miss'} {q:3d}  {what:66s} {e:8.2f} px  {r.inliers or 0:5d} inliers  {ms[-1]:4.0f} ms{why}", flush=True)
    zcmir.close()
    share = good / max(len(pairs), 1)
    print(f"{good}/{len(pairs)} registered within {OK_PX:g} px, median {np.median(ms):.0f} ms; "
          f"flagged as weak: {doubted[0]} of {len(pairs) - good} misses, {doubted[1]} of {good} registered")
    ok = a.only is not None or share >= a.floor
    print("synthetic OK" if ok else f"FAILED: under {100 * a.floor:.0f}%")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

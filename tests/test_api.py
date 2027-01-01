#!/usr/bin/env python3
"""End-to-end check of the Python API, native build.

    python tests/test_api.py                    (after `zig build -Doptimize=ReleaseFast`)
    python tests/test_api.py moving.png fixed.png
    python tests/test_api.py --part functions   one independent part: functions, stack or steps

Without arguments the pair is synthetic: a textured image and a copy warped by a known
homography, with inverted, nonlinear contrast and noise (a cross-modal pair with ground truth).
Checks the functions (register with each detector and with a spline, refine, score, both maps,
match, overlay, both searches, warping, the warp export), a synthetic stack with a drifting
known pose (register_stack, the TIFF writer), and the step-by-step Registrar.
"""
import ctypes
import io
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import zcmir  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def rgba(path):
    return np.asarray(Image.open(path).convert("RGBA"))


def smooth_noise(rng, n, power):
    f = np.fft.fftfreq(n)
    r = np.hypot(*np.meshgrid(f, f))
    r[0, 0] = 1
    spec = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / r ** power
    spec[0, 0] = 0
    img = np.fft.ifft2(spec).real
    return (img - img.min()) / np.ptp(img)


def bilinear(img, x, y):
    """img sampled at 0-based (x, y); 0 outside."""
    h, w = img.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    out = np.zeros_like(x)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            out[ok] += (wx * wy)[ok] * img[yi[ok], xi[ok]]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return np.where(inside, out, 0.0), inside


def texture(n, seed):
    rng = np.random.default_rng(seed)
    img = 0.6 * smooth_noise(rng, n, 1.6)
    yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(80):  # rotated rectangles: corners for the detectors
        cx, cy = rng.uniform(0, n, 2)
        a, b = rng.uniform(6, 40, 2)
        t = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
        v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
        img[(np.abs(u) < a) & (np.abs(v) < b)] = rng.uniform(0, 1)
    return np.clip(img + 0.02 * rng.standard_normal((n, n)), 0, 1)


def pose(n, deg, s, tx, ty, persp=(2e-5, -1e-5)):
    c = (n + 1) / 2
    th = np.deg2rad(deg)
    C = np.array([[1, 0, c], [0, 1, c], [0, 0, 1.0]])
    R = np.array([[s * np.cos(th), -s * np.sin(th), 0], [s * np.sin(th), s * np.cos(th), 0], [persp[0], persp[1], 1.0]])
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]]) @ C @ R @ np.linalg.inv(C)


def other_modality(img, H, seed):
    """fixed(X) = f(moving(H⁻¹ X)), 1-based X, with f inverted and nonlinear, plus noise."""
    n = img.shape[0]
    rng = np.random.default_rng(seed + 1000)
    yy, xx = np.mgrid[0:n, 0:n]
    X = np.stack([xx + 1.0, yy + 1.0, np.ones_like(xx, dtype=float)], -1) @ np.linalg.inv(H).T
    src, inside = bilinear(img, X[..., 0] / X[..., 2] - 1, X[..., 1] / X[..., 2] - 1)
    fixed = np.where(inside, 1 - src ** 0.6, 0.0)
    return np.clip(fixed + 0.03 * rng.standard_normal((n, n)), 0, 1)


def u8(g):
    return (np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)


def synthetic_pair(n=512, seed=7):
    """(moving gray uint8, fixed gray uint8, H true): H maps moving → fixed, 1-based pixels."""
    img = texture(n, seed)
    H = pose(n, 8.0, 1.06, 14.0, -9.0)
    return u8(img), u8(other_modality(img, H, seed)), H


def corner_dist(A, B, w, h):
    d = 0.0
    for x, y in [(1, 1), (w, 1), (w, h), (1, h)]:
        a = A @ [x, y, 1.0]
        b = B @ [x, y, 1.0]
        d = max(d, float(np.hypot(*(a[:2] / a[2] - b[:2] / b[2]))))
    return d


failures = []


def check(name, ok, info=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + info if info else ''}", flush=True)
    if not ok:
        failures.append(name)


PARTS = ("functions", "stack", "steps")
part = None
if "--part" in sys.argv:
    k = sys.argv.index("--part")
    part = sys.argv[k + 1]
    del sys.argv[k:k + 2]
    if part not in PARTS:
        sys.exit(f"--part takes one of {', '.join(PARTS)}")
run = lambda name: part in (None, name)

if len(sys.argv) == 3:
    mov, fix, H_true = rgba(sys.argv[1]), rgba(sys.argv[2]), None
else:
    mov, fix, H_true = synthetic_pair()
lw, lh = mov.shape[1], mov.shape[0]

# ── the functions ───────────────────────────────────────────────────────────
t0 = time.perf_counter()
r = zcmir.register(mov, fix)
dt = time.perf_counter() - t0
check("register (POS-GIFT)", r.score > 0 and r.inliers and r.inliers > 20, f"{r}  {dt:.2f} s")
if H_true is not None:
    e = corner_dist(r.H, H_true, lw, lh)
    check("register recovers the true pose", e < 1.0, f"{e:.3f} px from the truth (corners)")
T = np.array([[np.cos(0.3), -np.sin(0.3), 40], [np.sin(0.3), np.cos(0.3), -30], [0, 0, 1.0]])
if run("functions"):
    rg = zcmir.register(mov, fix, detector="gls_mift")
    check("register (GLS-MIFT) reaches the same pose", corner_dist(rg.H, r.H, lw, lh) < 1.0, f"{rg}  {corner_dist(rg.H, r.H, lw, lh):.3f} px apart")
    rs = zcmir.register(mov, fix, spline=True)
    check("register with a spline", rs.spline is not None and rs.spline.shape == (32,) and rs.score >= 0.999 * r.score
          and rs.displacement().shape == (fix.shape[0], fix.shape[1], 2), f"{rs}")
    ref = zcmir.refine(mov, fix, r.H)
    check("refine from the registered pose stays", corner_dist(ref.H, r.H, lw, lh) < 0.2 and ref.method == "refine", f"{corner_dist(ref.H, r.H, lw, lh):.3f} px")
    s = zcmir.score(mov, fix, r.H)
    check("score = register's score", abs(s - r.score) < 1e-3 * r.score, f"{s:.1f}")
    check("score changes with the settings only for the call", abs(zcmir.score(mov, fix, r.H, metric="ncc")) <= 1
          and abs(zcmir.score(mov, fix, r.H) - s) < 1e-6 * s)
    sm = zcmir.shift_map(mov, fix, r.H)
    check("shift map peaks at the pose", abs(sm.dx) < 2 and abs(sm.dy) < 2 and sm.map is not None, f"peak {sm.peak:.2f} at ({sm.dx:.2f}, {sm.dy:.2f})  map {sm.map.shape}")
    rm = zcmir.rs_map(mov, fix, r.H)
    check("roto-scale map peaks at the pose", abs(rm.dth) < 0.02 and abs(rm.dsg) < 0.02, f"dθ {rm.dth:.4f} dσ {rm.dsg:.4f}")
    mt = zcmir.match(mov, fix)
    check("match", mt.inliers.sum() > 20 and mt.moving.shape[1] == 4 and len(mt.pairs) == len(mt.inliers), f"{len(mt.moving)}/{len(mt.fixed)} keypoints, {len(mt.pairs)} matches, {mt.inliers.sum()} inliers")
    ov = zcmir.overlay(mov, fix, r.H)
    check("overlay", ov.moving.shape == ov.fixed.shape and ov.fixed.max() > 0.5, f"canvas {ov.moving.shape[1]}×{ov.moving.shape[0]}")
    t0 = time.perf_counter()
    sw = zcmir.search(mov, fix, T @ r.H, mode="sweep")
    check("search sweep recovers the pose", corner_dist(sw.H, r.H, lw, lh) < 5 and sw.score > 0.99 * r.score, f"{corner_dist(sw.H, r.H, lw, lh):.2f} px from register  {time.perf_counter() - t0:.2f} s")
    # a rotation range around the answer (and one that misses it), shear and stretch in the sweep
    J = r.H[:2, :2]
    ang = np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))
    t0 = time.perf_counter()
    sr = zcmir.search(mov, fix, rotation=(ang - 40, ang + 40), sw_nth=21, shear=0.05, stretch=(0.05, 3))
    check("search sweep with a rotation range, shear and stretch", corner_dist(sr.H, r.H, lw, lh) < 5,
          f"{corner_dist(sr.H, r.H, lw, lh):.2f} px from register  {time.perf_counter() - t0:.2f} s")
    sx = zcmir.search(mov, fix, rotation=(ang + 90, ang + 150), sw_nth=11)
    check("search sweep keeps to its rotation range", corner_dist(sx.H, r.H, lw, lh) > 5, f"{corner_dist(sx.H, r.H, lw, lh):.0f} px from register")
    cl = zcmir.search(mov, fix, T @ r.H, mode="cloud")
    check("search cloud improves", cl.score > zcmir.score(mov, fix, T @ r.H), f"{cl.score:.1f}")
    w, m = r.warp(mov, mask=True)
    check("warp: the moving image in the fixed frame", w.shape == fix.shape and w.dtype == mov.dtype and 0.5 < m.mean() <= 1, f"{w.shape} {w.dtype}, covers {100 * m.mean():.0f}%")
    if H_true is not None:
        truth_w, tm = zcmir.warp_image(mov, zcmir.Registration(H=H_true, score=0, model="homography", moving_shape=mov.shape, fixed_shape=fix.shape).displacement())
        both = m & tm
        err = np.abs(w.astype(float) - truth_w.astype(float))[both].mean()
        check("warp matches the truth's warp", err < 4, f"mean |difference| {err:.2f} gray levels")
    z = zipfile.ZipFile(io.BytesIO(r.export_warp(stem="pair")))
    head, body = z.read("pair_Warp.nrrd").split(b"\n\n", 1)
    field = np.frombuffer(body, "<f4").reshape(fix.shape[0], fix.shape[1], 2)
    check("warp export = displacement()", np.abs(field - r.displacement()).max() < 1e-3, f"{z.namelist()}")
    # the keypoint steps at a reduced size: poses and keypoints stay in the images' own pixels
    if H_true is not None:
        small = zcmir.match(mov, fix, work_size=256)
        full = zcmir.match(mov, fix, work_size="full")
        check("work_size 256: keypoints and pose in full pixels", small.fixed[:, 0].max() > 400 and small.inliers.sum() > 20
              and len(small.fixed) != len(full.fixed) and corner_dist(small.H, H_true, lw, lh) < 8, f"{corner_dist(small.H, H_true, lw, lh):.2f} px, {small.inliers.sum()} inliers")
        # an eighth of the pixels per side against the other image: auto brings them together
        k = 4
        tiny = u8(mov.reshape(lh // k, k, lw // k, k).mean((1, 3)) / 255)
        big = np.kron(fix, np.ones((2, 2), np.uint8))
        up = lambda f: np.array([[f, 0, 0.5 - 0.5 * f], [0, f, 0.5 - 0.5 * f], [0, 0, 1.0]])
        e = corner_dist(zcmir.register(tiny, big).H, up(2) @ H_true @ up(k), lw // k, lh // k)
        check("a 128 px image against a 1024 px one (auto work_size)", e < 3, f"{e:.2f} of the large one's pixels from the truth")
    # a pose the keypoints back, and a pair with nothing in common
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u = zcmir.register(u8(texture(300, 21)), u8(texture(300, 22)))
    check("a pose few keypoints agree on is flagged, with a warning", u.weak and not r.weak and any("may be wrong" in str(c.message) for c in caught), f"{u}")
    # other pixel types and ranges: the same pose, whatever scale the values are on
    if H_true is not None:
        g = mov.astype(np.float32)
        holes = g.copy()
        holes[:40, :60] = np.nan
        for name, img in (("float 0–255", g), ("16-bit, a narrow range", mov.astype(np.uint16) * 3 + 20000), ("signed", mov.astype(np.int32) * 9 - 700), ("float with NaN", holes), ("(h, w, 1)", mov[:, :, None])):
            e = corner_dist(zcmir.register(img, fix).H, H_true, lw, lh)
            check(f"image values: {name}", e < 1.0, f"{e:.3f} px from the truth")
    for name, img, kw, say in (("float 0–255 as is", mov.astype(np.float32), {"preprocess": False}, "[0, 1]"), ("a flat image", np.full((200, 200), 9, np.uint8), {}, "no keypoints on the moving image"), ("a 4 × 4 image", mov[:4, :4], {}, "8 × 8")):
        try:
            zcmir.register(img, fix, **kw)
            check(f"refused: {name}", False)
        except (ValueError, RuntimeError) as e:
            check(f"refused: {name}", say in str(e), str(e))
    try:
        zcmir.register(mov, fix, metrc="smi")
        check("unknown settings are rejected", False)
    except TypeError as e:
        check("unknown settings are rejected", "metric" in str(e), str(e))

# ── a stack: drifting known poses, the texture changing slowly from slice to slice ──
if H_true is not None and run("stack"):
    n = 5
    base = texture(384, 11)
    rng = np.random.default_rng(3)
    mov_s, fix_s, truth = [], [], []
    for k in range(n):
        img = np.clip(0.85 * base + 0.15 * texture(384, 100 + k) + 0.01 * rng.standard_normal(base.shape), 0, 1)
        Hk = pose(384, -6.0 + 0.4 * k, 1.04 + 0.004 * k, 10.0 + 1.5 * k, -7.0 + k)
        mov_s.append(u8(img))
        fix_s.append(u8(other_modality(img, Hk, 50 + k)))
        truth.append(Hk)
    t0 = time.perf_counter()
    st = zcmir.register_stack(mov_s, fix_s)
    dt = time.perf_counter() - t0
    errs = [corner_dist(sl.H, Hk, 384, 384) for sl, Hk in zip(st.slices, truth)]
    check("register_stack recovers every slice", max(errs) < 1.0, f"{st}  errors {', '.join(f'{e:.2f}' for e in errs)} px  {dt:.2f} s")
    check("register_stack: keypoints, then carried", [sl.method for sl in st.slices] == ["keypoints"] + ["carry"] * (n - 1) and not any(st.flagged),
          f"{[sl.method for sl in st.slices]}")
    tif = Path(tempfile.gettempdir()) / "zcmir_test_stack.tif"
    st.save_tiff(tif, mov_s)
    im = Image.open(tif)
    check("save_tiff: a multi-page TIFF", im.n_frames == n and im.size == (384, 384), f"{im.n_frames} pages {im.size} {im.mode}  {im.tag_v2.get(270, '')!r}"[:120])
    im.close()
    tif.unlink()

# ── step by step ────────────────────────────────────────────────────────────
if run("steps"):
    reg = zcmir.Registrar(group="homography")
    print("adapter:", reg.adapter)
    reg.set_images(mov, fix)
    a = reg.auto()
    H = reg.pose
    check("Registrar.auto", corner_dist(H, r.H, lw, lh) < 1.0, f"nS {a.score:.1f}")
    g = reg.gradient(hess=True)
    step = np.linalg.solve(g.hess + 1e-4 * np.diag(np.maximum(np.diag(g.hess), 1e-12)), 0.5 * g.grad)
    check("Gauss–Newton step at the optimum is small", np.linalg.norm(step) < 5e-3, f"|step| {np.linalg.norm(step):.2e} (tangent units)")
    # where the submissions fall changes no result (gpu.zig PORTION), not one bit of it
    def whole():
        reg.configure(search_mode="sweep", sw_nth=12, sw_ns=5)
        reg.set_images(mov, fix)
        reg.detect()
        m = reg.match().H
        reg.climb()
        c = reg.pose
        reg.pose = np.eye(3)
        reg.search()
        return np.r_[m.ravel(), c.ravel(), reg.pose.ravel()]
    base_run = whole()
    reg._lib.zc_tune_portion(1)
    split_run = whole()
    reg._lib.zc_tune_portion(0)
    check("submitting after every dispatch gives the same poses", np.array_equal(base_run, split_run), f"largest difference {np.abs(base_run - split_run).max():.1e}")
    # running out of GPU memory is an error, and the engine goes on (1 TB of planes: no device has it)
    ms = ctypes.c_double()
    rc = reg._lib.zc_bench_fft2(reg._e, 1024, 131072, 1, 0, ctypes.byref(ms))
    why = reg._error()
    check("out of GPU memory: an error, then business as usual", rc != 0 and "memory" in why and np.array_equal(whole(), base_run), why)
    reg.configure(**{k: v for k, v in zcmir.settings().items() if k.startswith("sw_")})
    reg.set_images(mov, fix)
    reg.pose = H
    th = reg.tile_heat()
    check("tile heat", th.dest.shape == (8, 8) and np.isfinite(th.score), f"{th.score:.2f}")
    # descriptor frames: a match's frames differ by the pose's rotation (GLS-MIFT up to its 180° polarity)
    rot = np.arctan2(H[1, 0] - H[0, 1], H[0, 0] + H[1, 1])
    for det, period in (("pos_gift", 2 * np.pi), ("gls_mift", np.pi)):
        reg.configure(detector=det)
        reg.detect()
        reg.match()
        kl, kr, mj = reg.keypoints(0), reg.keypoints(1), reg.matches()
        fl, fr = reg.keypoint_frames(0), reg.keypoint_frames(1)
        i = np.flatnonzero(mj >= 0)
        p = np.c_[kl[i, :2], np.ones(len(i))] @ H.T
        i = i[np.hypot(*(p[:, :2] / p[:, 2:] - kr[mj[i], :2]).T) < 3]
        d = (fr[mj[i], 0] - fl[i, 0] - rot + period / 2) % period - period / 2
        ok = np.abs(d) < np.radians(20)
        check(f"keypoint frames ({det}) turn with the pose", len(fl) == len(kl) and len(fr) == len(kr) and np.all(fl[:, 1] > 0)
              and len(i) > 20 and ok.mean() > 0.9, f"{ok.sum()}/{len(i)} matches within 20° of {np.degrees(rot):.1f}°")
    reg.configure(detector="pos_gift")
    # the sanity check of fitted poses, and every robust fit under it
    bow = H.copy()
    bow[2, :2] = [-1.5 / lw, 0]  # its horizon crosses the moving image
    mir = H @ np.diag([-1.0, 1, 1])
    check("fit check", reg.fit_check(H) is None and "horizon" in reg.fit_check(bow) and "mirror" in reg.fit_check(mir)
          and "scale" in reg.fit_check(np.diag([8.0, 8, 1])), f"{reg.fit_check(bow)}; {reg.fit_check(mir)}")
    for det in ("pos_gift", "gls_mift"):
        for method in ("lofsc", "prosac", "magsac"):
            reg.configure(detector=det, match_method=method)
            reg.detect()
            m = reg.match()
            e = corner_dist(m.H, H, lw, lh)
            check(f"match {det} / {method}", e < 8 and m.inliers > 20 and reg.fit_check(m.H) is None, f"{e:.2f} px from the registered pose, {m.inliers} inliers")
    reg.configure(detector="pos_gift", match_method="lofsc")
    # the SMI features: the fourth is a setting, and changing it rebuilds the features
    for mode in ("three", "cubic", "laplacian"):
        reg.configure(smi_features=mode)
        f4 = reg.features(0)[3]
        reg.pose = H
        c = reg.climb()
        sm = reg.shift_map(c.H)
        check(f"smi_features {mode}", corner_dist(c.H, H, lw, lh) < 1.0 and (np.abs(f4).max() == 0) == (mode == "three") and abs(sm.dx) < 2 and abs(sm.dy) < 2,
              f"{corner_dist(c.H, H, lw, lh):.3f} px from the registered pose, map peak {sm.peak:.1f} at ({sm.dx:.1f}, {sm.dy:.1f})")
    reg.configure(search_mode="sweep")
    reg.pose = T @ H
    reg.search()
    ev = reg.events()
    kinds = {e["kind"] for e in ev}
    check("events", {"log", "trail", "progress", "pose", "sweep"} <= kinds, f"{len(ev)} events, kinds {sorted(kinds)}")
    reg.close()
zcmir.close()
print("API", "OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)

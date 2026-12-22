# SPDX-License-Identifier: BSD-3-Clause
"""T11 (#11, R8): side-on video markers -> camera body velocity, start/stop, foot slip, check (d).

Off-robot, CPU only. Needs numpy and the ffmpeg / ffprobe binaries (they decode the video file or
the folder of PNG / JPG frames; no Python image library is used). Frames are tracked in grey.

1. Scales: each scale (floor strip, 1 m body-height stick) is a list of clicked [u, v, reading_m].
   Pixel -> metres along the scale is a 1-D projective map, m = (a s + b) / (c s + 1), s = pixels
   along the fitted scale line (affine, c = 0, with only two points). A 1-D projective map is exact
   for a straight scale seen by a pinhole camera at any yaw, so a camera that is not perpendicular
   only costs the depth error of points off the scale's line. y = pixels across the line x local m/px.
2. Tracking: each marker's template is cut from frame 0 at its clicked point; in every next frame,
   normalised cross-correlation within search_px of the constant-velocity prediction, parabolic
   sub-pixel peak. confidence = peak NCC; samples below CONF_MIN are not used downstream.
3. Body velocity (marker "body", body scale): slope of a centred least-squares line over +-BODY_HALF_S
   (= quadratic Savitzky-Golay derivative; non-causal, zero lag). Forward = the sign of the body's
   net displacement. Walks: vx > MOVE_MPS, gaps <= MERGE_S merged, walks >= MIN_WALK_S (find_walk).
4. Foot slip (markers named foot*, floor scale): stance = dot within STANCE_DZ_M of its ground level
   (5th percentile of its height) and |vz| < STANCE_VZ_MPS (slope over +-FOOT_HALF_S), >= MIN_STANCE_S.
   Slip = forward displacement of the dot over a stance; per walk, summed |slip| of the stance parts
   inside the first and last RAMP_S of the walk.
5. Alignment (--bag): video time -> /lowstate tick by a line through the tap pairs (frames marked in
   the calibration JSON, contact half a frame before; isolated /lowstate accelerometer spikes in the bag), then tick -> the bag's
   receive clock through the lower envelope of recv - tick (t11_base_velocity.envelope_fit).
   t_bag_s = seconds from the first /lowstate receive time: the time base of walk_eval.
6. Check (d) (--bag): per camera walk (+-1 s), t11_base_velocity.metrics of the causal 50 Hz pl_hold,
   the non-causal Point-LIO reference, /sportmodestate and the stance legs, each projected on the
   walking line (IMU yaw relative to the 0.5 s before the first start), against the camera vx.

Run: python go2_video_markers.py VIDEO_OR_FRAME_DIR calib.json --fps 120 --out OUT_DIR [--bag BAG_DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_base_velocity as bv  # noqa: E402
from t11_v_check import _segments, find_walk  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".pgm", ".bmp", ".tif", ".tiff"}
TEMPLATE_PX, SEARCH_PX = 31, 30  # defaults; calib JSON "template_px" / "search_px" override
CONF_MIN = 0.6
BODY_HALF_S, FOOT_HALF_S = 0.10, 0.025
MOVE_MPS, MERGE_S, MIN_WALK_S = 0.05, 0.3, 0.5
STANCE_DZ_M, STANCE_VZ_MPS, MIN_STANCE_S = 0.01, 0.05, 0.08
RAMP_S = 0.5
TAP_K, TAP_QUIET_S, TAP_MERGE_S = 10.0, (0.2, 1.0), 0.05
RATE_TOL = 0.01  # video-vs-tick rate must be 1 +- this: catches a wrong --fps or a slow-motion file


# --- frames ------------------------------------------------------------------------
def frames(src):
    """Grey uint8 frames (h, w) in order, from a video file or a folder of same-type images."""
    p = Path(src)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        if not files or len({f.suffix for f in files}) != 1:
            raise ValueError(f"{p}: needs image files of one type ({sorted(IMG_EXT)})")
        inp, probe = ["-pattern_type", "glob", "-i", str(p / f"*{files[0].suffix}")], files[0]
    else:
        inp, probe = ["-i", str(p)], p
    w, h = map(int, subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(probe)], check=True, capture_output=True, text=True).stdout.split(",")[:2])
    # -noautorotate: frames as stored, the same pixels as `ffmpeg -noautorotate ... frame0.png`;
    # -vsync 0: no frame duplicated or dropped to fake a constant rate
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-noautorotate", *inp, "-vsync", "0", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    n = w * h
    while len(buf := proc.stdout.read(n)) == n:
        yield np.frombuffer(buf, np.uint8).reshape(h, w)
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {p}")


# --- calibration -------------------------------------------------------------------
def fit_scale(pts) -> dict:
    """pts: [[u, v, reading_m], ...] on one straight scale (>= 2 readings, >= 3 for the projective term)."""
    P = np.asarray(pts, np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2 or np.ptp(P[:, 2]) <= 0:
        raise ValueError(f"scale needs >= 2 points [u, v, m] with different readings, got {pts}")
    uv, m = P[:, :2], P[:, 2]
    p0 = uv.mean(0)
    d = np.linalg.svd(uv - p0)[2][0]
    if np.polyfit((uv - p0) @ d, m, 1)[0] < 0:
        d = -d  # along increasing readings
    n = np.array([d[1], -d[0]])
    n = -n if n[1] > 0 else n  # image up (v grows downwards)
    s = (uv - p0) @ d
    A = np.c_[s, np.ones_like(s), -s * m] if len(P) >= 3 else np.c_[s, np.ones_like(s)]
    h = np.r_[np.linalg.lstsq(A, m, rcond=None)[0], 0.0][:3]
    sc = {"p0": p0, "d": d, "n": n, "h": h}
    res = to_metric(sc, uv)[0] - m
    sc.update(n_points=len(P), rms_mm=float(1e3 * np.sqrt(np.mean(res ** 2))), max_mm=float(1e3 * np.abs(res).max()),
              off_line_px=float(np.abs((uv - p0) @ n).max()), mm_per_px=float(1e3 * (h[0] - h[1] * h[2])))
    return sc


def to_metric(sc: dict, uv) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (n, 2) -> (scale reading x in m, height above the scale line y in m)."""
    q = np.atleast_2d(np.asarray(uv, np.float64)) - sc["p0"]
    s, e = q @ sc["d"], q @ sc["n"]
    a, b, c = sc["h"]
    return (a * s + b) / (c * s + 1), e * (a - b * c) / (c * s + 1) ** 2


# --- tracking ----------------------------------------------------------------------
def _peak(c_m, c_0, c_p) -> float:
    den = c_m - 2 * c_0 + c_p
    return 0.5 * (c_m - c_p) / den if den < 0 else 0.0


def ncc_match(img, tpl, centre, r) -> tuple[float, float, float]:
    """Best NCC position (u, v) of tpl's centre within r px of centre, sub-pixel; and the peak NCC."""
    k = tpl.shape[0] // 2
    cu, cv = int(round(centre[0])), int(round(centre[1]))
    H, W = img.shape
    u0, u1, v0, v1 = max(k, cu - r), min(W - k - 1, cu + r), max(k, cv - r), min(H - k - 1, cv + r)
    if u0 > u1 or v0 > v1:
        return np.nan, np.nan, 0.0
    V = sliding_window_view(img[v0 - k:v1 + k + 1, u0 - k:u1 + k + 1].astype(np.float64), tpl.shape)
    t = tpl - tpl.mean()
    t /= np.linalg.norm(t)
    var = np.einsum("ijkl,ijkl->ij", V, V) - V.sum((2, 3)) ** 2 / t.size
    c = np.einsum("ijkl,kl->ij", V, t) / np.sqrt(np.maximum(var, 1e-9))
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)
    du = _peak(c[i, j - 1], c[i, j], c[i, j + 1]) if 0 < j < c.shape[1] - 1 else 0.0
    dv = _peak(c[i - 1, j], c[i, j], c[i + 1, j]) if 0 < i < c.shape[0] - 1 else 0.0
    return u0 + j + du, v0 + i + dv, float(c[i, j])


def track(frame_iter, init_uv: dict, tpl_px=TEMPLATE_PX, search_px=SEARCH_PX) -> dict[str, np.ndarray]:
    """marker -> (n_frames, 3) u, v, confidence. Template from frame 0, never updated (no drift)."""
    it = iter(frame_iter)
    f0 = next(it)
    k = tpl_px // 2
    tpl, out = {}, {}
    for name, uv in init_uv.items():
        cu, cv = (int(round(x)) for x in uv)
        T = f0[cv - k:cv + k + 1, cu - k:cu + k + 1].astype(np.float64)
        if T.shape != (2 * k + 1, 2 * k + 1) or T.std() == 0:
            raise ValueError(f"marker {name} at {uv}: template off the image or without contrast")
        tpl[name], out[name] = T, [(float(cu), float(cv), 1.0)]
    for f in it:
        for name, hist in out.items():
            good = [h for h in hist[-2:] if h[2] >= CONF_MIN]
            if len(good) == 2:
                pred = (2 * good[1][0] - good[0][0], 2 * good[1][1] - good[0][1])
            else:  # last confident position, no velocity
                pred = next((h for h in reversed(hist) if h[2] >= CONF_MIN), hist[0])[:2]
            hist.append(ncc_match(f, tpl[name], pred, search_px))
    return {k_: np.array(v) for k_, v in out.items()}


# --- derived quantities --------------------------------------------------------------
def slope(x, fps: float, half_s: float) -> np.ndarray:
    """Centred least-squares slope over +-half_s, per second. NaN where the window holds a NaN."""
    h = max(1, int(round(half_s * fps)))
    k = np.arange(-h, h + 1, dtype=np.float64)
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    i = np.arange(len(x))
    v = np.convolve(np.interp(i, i[ok], x[ok]), k[::-1] / (k @ k), "same") * fps
    bad = np.convolve(~ok, np.ones(2 * h + 1), "same") > 0
    bad[:h] = bad[-h:] = True
    v[bad] = np.nan
    return v


def find_walks(t, vx) -> list[tuple[int, int]]:
    try:
        n = find_walk(t, vx, MOVE_MPS, MERGE_S, min_walk_s=MIN_WALK_S)[2]
    except ValueError:
        return []
    return [find_walk(t, vx, MOVE_MPS, MERGE_S, leg=i, min_walk_s=MIN_WALK_S)[:2] for i in range(1, n + 1)]


def stances(t, x, y, fps) -> tuple[float, list[tuple[int, int]]]:
    """Ground level and [start, end) stance index pairs of one foot dot (x forward, y up, m)."""
    h = max(1, int(round(FOOT_HALF_S * fps)))
    vz = slope(y, fps, FOOT_HALF_S)
    ok = np.isfinite(x) & np.isfinite(y)
    ground = float(np.percentile(y[ok], 5))
    low = ok & (y - ground <= STANCE_DZ_M)
    still = low & (np.abs(vz) <= STANCE_VZ_MPS)
    m = low & (np.convolve(still, np.ones(2 * h + 1), "same") > 0)  # undo the slope window's +-h smear
    return ground, [(int(s), int(e)) for s, e in _segments(m) if t[e - 1] - t[s] >= MIN_STANCE_S]


def window_slip(t, x, segs, lo, hi) -> float:
    """Summed |forward displacement| of the stance parts inside [lo, hi]."""
    tot = 0.0
    for s, e in segs:
        a, b = max(lo, t[s]), min(hi, t[e - 1])
        if b > a:
            tot += abs(float(np.interp(b, t[s:e], x[s:e]) - np.interp(a, t[s:e], x[s:e])))
    return tot


# --- alignment -----------------------------------------------------------------------
def bag_taps(tick_ms, acc) -> list[tuple[float, float]]:
    """(tick at the peak, peak / standing noise) of isolated /lowstate accelerometer spikes.

    Spike: |acc - its 0.5 s moving mean| above TAP_K x the noise (20th percentile of 0.5 s block RMS).
    Isolated: nothing above that level from TAP_QUIET_S[0] to [1] s on either side (footfalls are not)."""
    tick = np.asarray(tick_ms, np.float64)
    acc = np.asarray(acc, np.float64)
    n = max(1, int(round(500.0 / np.median(np.diff(tick)))))
    w = np.convolve(np.ones(len(acc)), np.ones(n), "same")
    dev = np.linalg.norm(acc - np.stack([np.convolve(acc[:, i], np.ones(n), "same") / w for i in range(3)], 1), axis=1)
    blocks = [np.sqrt(np.mean(dev[i:i + n] ** 2)) for i in range(0, len(dev) - n + 1, n)]
    thr = TAP_K * float(np.percentile(blocks, 20))
    hot = np.flatnonzero(dev > thr)
    out = []
    if not len(hot):
        return out
    cut = np.flatnonzero(np.diff(tick[hot]) > 1e3 * TAP_MERGE_S) + 1
    for grp in np.split(hot, cut):
        i = grp[np.argmax(dev[grp])]
        near = np.abs(tick[hot] - tick[i])
        if not ((near >= 1e3 * TAP_QUIET_S[0]) & (near <= 1e3 * TAP_QUIET_S[1])).any():
            out.append((float(tick[i]), float(dev[i] / thr * TAP_K)))
    return out


def fit_video_tick(tap_frames, fps: float, tick_taps) -> dict:
    """tick_ms = a t_video + b through the tap pairs (offset only with one pair).

    tap_frames: first frame showing the contact; the contact is taken half a frame earlier."""
    tv, tk = (np.asarray(tap_frames, np.float64) - 0.5) / fps, np.asarray(tick_taps, np.float64)
    if len(tv) != len(tk) or not len(tv):
        raise ValueError(f"{len(tv)} video taps vs {len(tk)} bag taps")
    a, b = np.polyfit(tv, tk, 1) if len(tv) >= 2 else (1000.0, float(tk[0] - 1000.0 * tv[0]))
    if abs(a / 1000.0 - 1) > RATE_TOL:
        raise ValueError(f"video runs at {a / 1000:.4f} x the tick: wrong --fps, a slow-motion file, or mispaired taps")
    res = tk - (a * tv + b)
    return {"a_ms_per_s": float(a), "b_ms": float(b), "rate_ppm": float((a / 1000 - 1) * 1e6),
            "resid_ms": res.round(2).tolist(), "n_taps": int(len(tv))}


def tick_to_bag_s(ls, tick_ms):
    """/lowstate tick (ms) -> seconds from the first /lowstate receive time (walk_eval's time base)."""
    tk = ls.cols["tick"].astype(np.int64)
    f = bv.envelope_fit(tk, (ls.t_ns - ls.t_ns[0]) * 1e-6 - tk)
    tick_ms = np.asarray(tick_ms, np.float64)
    return (tick_ms + f["offset_ms"] + f["slew_ms_per_min"] * (tick_ms - f["tick0"]) / 60_000) * 1e-3


# --- check (d) -----------------------------------------------------------------------
def score_d(d: dict, t_cam, vx_cam, walk_windows) -> dict:
    """Each source's along-line velocity vs the camera vx per walk window (bag seconds)."""
    ls = d[bv.LS_TOPIC]
    t0 = ls.t_ns[0]
    tl = (ls.t_ns - t0) * 1e-9
    tv, tavail, tstamp, pb, R = bv.pl_base(d, t0)
    steps = np.arange(tl[0], tl[-1], bv.STEP_S)
    c = ls.cols
    src = {"pl_hold": (steps, bv.causal_velocity(steps, tl, c["accelerometer"], c["gyroscope"], c["quaternion"],
                                                 tavail, tv, tstamp, pb, R, **bv.VARIANTS["pl_hold"])),
           "pointlio_ref": (tv, bv.reference_velocity(tstamp, pb, R))}
    if bv.SP_TOPIC in d:
        src["sportmodestate"] = ((d[bv.SP_TOPIC].t_ns - t0) * 1e-9, d[bv.SP_TOPIC].cols["velocity"])
    if "q" in c:
        src["legs"] = (steps, bv.step_mean(steps, tl, bv.leg_velocity(c["q"], c["dq"], c["gyroscope"], c["quaternion"])[0]))
    yaw = bv.yaw_of(bv.quat_rot(c["quaternion"]))
    t_first = walk_windows[0][0] + 1.0
    yaw_line = float(np.median(yaw[(tl >= t_first - 0.5) & (tl < t_first)]))
    ref = np.c_[vx_cam, np.full(len(vx_cam), np.nan)]
    out = []
    for win in walk_windows:
        row = {"window_bag_s": [round(win[0], 3), round(win[1], 3)]}
        for name, (t, v) in src.items():
            th = np.interp(t, tl, yaw) - yaw_line
            along = np.cos(th) * v[:, 0] - np.sin(th) * v[:, 1]
            try:
                row[name] = bv.metrics(t_cam, ref, t, np.c_[along, np.full(len(t), np.nan)], win)
            except (IndexError, ValueError) as ex:  # walk too short for ramp_lag's 2 s margins
                row[name] = {"error": repr(ex)}
        out.append(row)
    return {"yaw_line_deg": float(np.degrees(yaw_line)), "walks": out}


# --- main ------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="video file, or folder of frames (one image type, names sort in time order)")
    ap.add_argument("calib", help="calibration JSON (see video-markers.md)")
    ap.add_argument("--fps", type=float, required=True, help="capture frame rate: t_video = frame / fps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bag", help="bag folder of the same run: tap alignment and check (d)")
    a = ap.parse_args(argv)
    cal = json.loads(Path(a.calib).read_text())
    scales = {k: fit_scale(v) for k, v in cal["scales"].items()}
    mk = cal["markers"]
    if "body" not in mk:
        raise ValueError("calibration needs a marker named 'body'")
    for name, m in mk.items():
        if m["scale"] not in scales:
            raise ValueError(f"marker {name}: unknown scale {m['scale']}")
    tr = track(frames(a.src), {k: m["uv"] for k, m in mk.items()},
               cal.get("template_px", TEMPLATE_PX), cal.get("search_px", SEARCH_PX))
    nf = len(tr["body"])
    t = np.arange(nf) / a.fps
    xy = {}
    for name, uvc in tr.items():
        x, y = to_metric(scales[mk[name]["scale"]], uvc[:, :2])
        good = uvc[:, 2] >= CONF_MIN
        xy[name] = (np.where(good, x, np.nan), np.where(good, y, np.nan))
    xb = xy["body"][0]
    okb = np.flatnonzero(np.isfinite(xb))
    if len(okb) < 2:
        raise ValueError(f"body marker tracked with NCC >= {CONF_MIN} in {len(okb)} frames: check its click and template_px")
    sign = 1.0 if xb[okb[-1]] >= xb[okb[0]] else -1.0
    vx = sign * slope(xb, a.fps, BODY_HALF_S)
    walks = find_walks(t, vx)
    feet = {}
    for name in (k for k in xy if k.startswith("foot")):
        x, y = sign * xy[name][0], xy[name][1]
        ground, segs = stances(t, x, y, a.fps)
        feet[name] = {"x": x, "segs": segs, "ground_m": ground}

    summary = {"frames": nf, "fps": a.fps, "forward_sign": sign,
               "settings": {"conf_min": CONF_MIN, "body_half_s": BODY_HALF_S, "foot_half_s": FOOT_HALF_S,
                            "move_mps": MOVE_MPS, "merge_s": MERGE_S, "min_walk_s": MIN_WALK_S,
                            "stance_dz_m": STANCE_DZ_M, "stance_vz_mps": STANCE_VZ_MPS, "min_stance_s": MIN_STANCE_S,
                            "ramp_s": RAMP_S},
               "scales": {k: {kk: sc[kk] for kk in ("n_points", "rms_mm", "max_mm", "off_line_px", "mm_per_px")}
                          for k, sc in scales.items()},
               "confidence": {k: {"median": float(np.median(v[:, 2])), "frac_below_min": float(np.mean(v[:, 2] < CONF_MIN))}
                              for k, v in tr.items()},
               "stances": {k: [{"t0_s": float(t[s]), "t1_s": float(t[e - 1]), "slip_m": float(f["x"][e - 1] - f["x"][s])}
                               for s, e in f["segs"]] for k, f in feet.items()},
               "walks": []}
    for s, e in walks:
        w = {"start_s": float(t[s]), "stop_s": float(t[e - 1]), "mean_vx_mps": float(np.nanmean(vx[s:e])),
             "disp_m": float(sign * (xb[e - 1] - xb[s]))}
        for k, f in feet.items():
            w[k + "_slip_first_m"] = window_slip(t, f["x"], f["segs"], t[s], t[s] + RAMP_S)
            w[k + "_slip_last_m"] = window_slip(t, f["x"], f["segs"], t[e - 1] - RAMP_S, t[e - 1])
        summary["walks"].append(w)

    t_bag = np.full(nf, np.nan)
    if a.bag:
        d = bv.load(a.bag)
        ls = d[bv.LS_TOPIC]
        taps = bag_taps(ls.cols["tick"], ls.cols["accelerometer"])
        summary["bag_taps_found"] = taps
        ticks = cal.get("bag_tap_ticks") or [tk for tk, _ in taps]
        if "tap_frames" not in cal:
            raise ValueError("--bag needs 'tap_frames' (video frame of each tap contact) in the calibration")
        fit = fit_video_tick(cal["tap_frames"], a.fps, ticks)
        summary["alignment"] = fit
        t_bag = tick_to_bag_s(ls, fit["a_ms_per_s"] * t + fit["b_ms"])
        for w, (s, e) in zip(summary["walks"], walks):
            w["start_bag_s"], w["stop_bag_s"] = float(t_bag[s]), float(t_bag[e - 1])
        if walks:
            summary["check_d"] = score_d(d, t_bag, vx, [(t_bag[s] - 1.0, t_bag[e - 1] + 1.0) for s, e in walks])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "markers.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "t_video_s", "t_bag_s", "marker", "x_m", "y_m", "confidence"])
        for name, uvc in tr.items():
            x, y = to_metric(scales[mk[name]["scale"]], uvc[:, :2])
            for i in range(nf):
                wr.writerow([i, f"{t[i]:.6f}", f"{t_bag[i]:.6f}", name, f"{x[i]:.5f}", f"{y[i]:.5f}", f"{uvc[i, 2]:.3f}"])
    with open(out / "velocity.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "t_video_s", "t_bag_s", "vx_mps"])
        for i in range(nf):
            wr.writerow([i, f"{t[i]:.6f}", f"{t_bag[i]:.6f}", f"{vx[i]:.5f}"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    for k, sc in summary["scales"].items():
        print(f"scale {k}: {sc['n_points']} points, rms {sc['rms_mm']:.1f} mm, max {sc['max_mm']:.1f} mm, "
              f"{sc['mm_per_px']:.2f} mm/px, off line {sc['off_line_px']:.1f} px")
    for k, c in summary["confidence"].items():
        print(f"marker {k}: median NCC {c['median']:.2f}, {100 * c['frac_below_min']:.1f} % frames below {CONF_MIN}")
    for i, w in enumerate(summary["walks"], 1):
        print(f"walk {i}: {w['start_s']:.3f}-{w['stop_s']:.3f} s video, {w['disp_m']:.3f} m, mean vx {w['mean_vx_mps']:.3f} m/s; "
              + ", ".join(f"{k} slip first/last {1e3 * w[k + '_slip_first_m']:.1f}/{1e3 * w[k + '_slip_last_m']:.1f} mm" for k in feet))
    if "alignment" in summary:
        f = summary["alignment"]
        print(f"alignment: {f['n_taps']} taps, rate {f['rate_ppm']:+.0f} ppm, residuals {f['resid_ms']} ms")
    for i, row in enumerate(summary.get("check_d", {}).get("walks", []), 1):
        for name, m in row.items():
            if isinstance(m, dict) and "error" not in m:
                print(f"check (d) walk {i} {name:14s} vs camera: rmse vx {m['rmse_vx_vy'][0]:.3f}, 1 s {m['rmse_1s_vx_vy'][0]:.3f} m/s,"
                      f" lag rise/fall {m['lag_rise_ms']:+.0f}/{m['lag_fall_ms']:+.0f} ms")
            elif isinstance(m, dict):
                print(f"check (d) walk {i} {name}: {m['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

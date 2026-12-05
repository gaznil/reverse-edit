"""reverse-edit / curve.py - measure ONE move and name its ease.

Track something in a video:
  python scripts/curve.py VIDEO --from 120 --to 150 --roi 300,600,200,80 --prop x|y|scale|rotate|opacity
Or fit numbers you already have (one value per frame):
  python scripts/curve.py --values 0,2,9,20,34,47,58,66,71,74,75

Prints: start/end frame, duration in frames, from->to, t10/t50/t90, overshoot, the shape by the midpoint rule,
the 3 closest GSAP eases (+ CSS cubic-bezier) and a free cubic-bezier fit. Two estimators (named-ease fit and
midpoint rule) must agree; if they disagree or the error is high, write "ease: not recoverable", never a guess.
"""
import argparse, json, math, sys
import numpy as np


def _pw(p):
    return (lambda t: t ** p, lambda t: 1 - (1 - t) ** p,
            lambda t: np.where(t < .5, (2 * t) ** p / 2, 1 - (2 - 2 * t) ** p / 2))


def _back(c=1.70158):
    i = lambda t: (c + 1) * t ** 3 - c * t ** 2
    o = lambda t: 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2
    io = lambda t: np.where(t < .5, i(2 * t) / 2, 0.5 + o(2 * t - 1) / 2)
    return i, o, io


def _expo():
    i = lambda t: np.where(t <= 0, 0, 2 ** (10 * t - 10))
    o = lambda t: np.where(t >= 1, 1, 1 - 2 ** (-10 * t))
    io = lambda t: np.where(t < .5, i(2 * t) / 2, 0.5 + o(2 * t - 1) / 2)
    return i, o, io


def _sine():
    return (lambda t: 1 - np.cos(t * np.pi / 2), lambda t: np.sin(t * np.pi / 2),
            lambda t: -(np.cos(np.pi * t) - 1) / 2)


def _circ():
    i = lambda t: 1 - np.sqrt(np.clip(1 - t ** 2, 0, 1))
    o = lambda t: np.sqrt(np.clip(1 - (t - 1) ** 2, 0, 1))
    io = lambda t: np.where(t < .5, i(2 * t) / 2, 0.5 + o(2 * t - 1) / 2)
    return i, o, io


# GSAP name -> (function, CSS cubic-bezier equivalent; easings.net values)
EASES = {}
for name, fns, bz in [
    ("power1", _pw(2), ["0.11,0,0.5,0", "0.5,1,0.89,1", "0.45,0,0.55,1"]),
    ("power2", _pw(3), ["0.32,0,0.67,0", "0.33,1,0.68,1", "0.65,0,0.35,1"]),
    ("power3", _pw(4), ["0.5,0,0.75,0", "0.25,1,0.5,1", "0.76,0,0.24,1"]),
    ("power4", _pw(5), ["0.64,0,0.78,0", "0.22,1,0.36,1", "0.83,0,0.17,1"]),
    ("sine", _sine(), ["0.12,0,0.39,0", "0.61,1,0.88,1", "0.37,0,0.63,1"]),
    ("expo", _expo(), ["0.7,0,0.84,0", "0.16,1,0.3,1", "0.87,0,0.13,1"]),
    ("circ", _circ(), ["0.55,0,1,0.45", "0,0.55,0.45,1", "0.85,0,0.15,1"]),
    ("back", _back(), ["0.36,0,0.66,-0.56", "0.34,1.56,0.64,1", "0.68,-0.6,0.32,1.6"]),
]:
    for kind, f, b in zip(("in", "out", "inOut"), fns, bz):
        EASES[f"{name}.{kind}"] = (f, b)
EASES["none (linear)"] = (lambda t: t, "0,0,1,1")


# ---------- fitter v2 (5 Dec 2026): sub-frame start/end, all families incl. back(s), BIC gap, weights ----------
def _back_out(c):
    return lambda t: 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


def _back_in(c):
    return lambda t: (c + 1) * t ** 3 - c * t ** 2


FAMILIES = {k: f for k, (f, _) in EASES.items() if not k.startswith("back")}
for _c in (1.0, 1.7, 2.5):
    FAMILIES[f"back.out({_c})"] = _back_out(_c)
    FAMILIES[f"back.in({_c})"] = _back_in(_c)
CSS = {k: b for k, (_, b) in EASES.items()}
CSS["back.out(1.7)"], CSS["back.in(1.7)"] = CSS["back.out"], CSS["back.in"]


def fit_v2(v, w=None, step=0.25, gap_needed=6.0, t0_fix=None, t1_fix=None):
    """Fit one value series (one value per frame). w = per-frame confidence 0..1 (0 = ignore).
    Returns start/end in fractional frames, ease ranking by BIC, the gap to the runner-up, and whether the best
    and the runner-up are visually the same curve (max difference < 3% of the move)."""
    v = np.asarray(v, float)
    n = len(v)
    w = np.ones(n) if w is None else np.clip(np.asarray(w, float), 0, 1)
    ok = w > 0.05
    idx = np.nonzero(ok)[0]
    if len(idx) < 5:
        return None
    k = max(2, min(4, len(idx) // 6))
    v0, v1 = float(np.median(v[idx[:k]])), float(np.median(v[idx[-k:]]))
    rng = v1 - v0
    if abs(rng) < 1e-9:
        return None
    p = (v - v0) / rng
    i = np.arange(n, dtype=float)
    hi10 = idx[np.nonzero(p[idx] > 0.1)[0][0]] if (p[idx] > 0.1).any() else n - 1
    lo90 = idx[np.nonzero(p[idx] < 0.9)[0][-1]] if (p[idx] < 0.9).any() else 0
    T0 = np.arange(-1.0, hi10 + step, step)
    if t0_fix is not None:
        T0 = np.arange(t0_fix - 0.5, t0_fix + 0.75, step)
    fits = {}
    ww, pp, ii = w[ok], p[ok], i[ok]
    # levels are solved per candidate (closed-form weighted least squares: value = a + b * ease(u)), so a move that
    # ends while the element is invisible, or never settles inside the window, still gets its true from/to
    Sw, Sp, Spp = ww.sum(), (ww * pp).sum(), (ww * pp * pp).sum()
    # a level is solved only when the data does not show it at rest (the element was invisible / the window ended)
    flat = lambda seg: len(seg) >= 2 and np.ptp(seg) < 0.04  # noqa: E731
    free_a = not flat(pp[:k + 1]) or idx[0] > 2
    free_b = not flat(pp[-(k + 1):]) or idx[-1] < n - 3
    for name, f in FAMILIES.items():
        best = None
        for t0 in T0:
            T1 = np.arange(max(t0 + 2, lo90 * 0.5), n + 1 + step, step) if t1_fix is None else \
                np.arange(max(t0 + 2, t1_fix - 0.5), t1_fix + 0.75, step)
            if not len(T1):
                continue
            F = f(np.clip((ii[None, :] - t0) / (T1[:, None] - t0), 0, 1))
            Sf, Sff, Sfp = (ww * F).sum(1), (ww * F * F).sum(1), (ww * F * pp).sum(1)
            if free_a and free_b:
                den = Sw * Sff - Sf ** 2
                b = np.where(np.abs(den) > 1e-9, (Sw * Sfp - Sf * Sp) / np.where(np.abs(den) > 1e-9, den, 1), 0)
                a = (Sp - b * Sf) / Sw
            elif free_b:
                a = np.zeros(len(T1))
                b = Sfp / np.maximum(Sff, 1e-9)
            elif free_a:                                    # p = a + (1 - a) F
                g = (ww * (1 - F) * (pp - F)).sum(1)
                a = g / np.maximum((ww * (1 - F) ** 2).sum(1), 1e-9)
                b = 1 - a
            else:
                a, b = np.zeros(len(T1)), np.ones(len(T1))
            rss = Spp - 2 * a * Sp - 2 * b * Sfp + a * a * Sw + 2 * a * b * Sf + b * b * Sff
            # the move must go the measured way, and a solved level may not run off to infinity (3x the seen move)
            rss = np.where((b > 0.2) & (b < 4) & (a > -3) & (a < 1), rss, np.inf)
            j = int(np.argmin(rss))
            if np.isfinite(rss[j]) and (best is None or rss[j] < best[0]):
                best = (float(max(rss[j], 0)), float(t0), float(T1[j]), float(a[j]), float(b[j]))
        if best:
            m = max(1.0, float(ww.sum()))
            fits[name] = {"bic": m * np.log(max(best[0], 1e-12) / m) + 2 * np.log(m), "t0": best[1], "t1": best[2],
                          "rms": float(np.sqrt(best[0] / m)), "a": best[3], "b": best[4]}
    if len(fits) < 2:
        return None
    ranked = sorted(fits, key=lambda x: fits[x]["bic"])
    b, r = fits[ranked[0]], fits[ranked[1]]
    uu = np.linspace(0, 1, 200)
    same = float(np.abs(FAMILIES[ranked[0]](uu) - FAMILIES[ranked[1]](uu)).max())
    gap = r["bic"] - b["bic"]
    return {"ease": ranked[0], "runner_up": ranked[1], "bic_gap": round(gap, 1),
            "named": bool(gap >= gap_needed or same < 0.03), "runner_up_max_diff_pct": round(same * 100, 1),
            "t0": round(b["t0"], 2), "t1": round(b["t1"], 2), "frames": round(b["t1"] - b["t0"], 2),
            "rms_pct": round(b["rms"] * 100, 2), "from": round(v0 + rng * b["a"], 3),
            "to": round(v0 + rng * (b["a"] + b["b"]), 3),
            "css": f"cubic-bezier({CSS.get(ranked[0], 'n/a')})", "fits": {k: fits[k] for k in ranked[:4]},
            "free_start": bool(free_a), "free_end": bool(free_b)}


def bezier(x1, y1, x2, y2, x):
    t = np.linspace(0, 1, 400)
    bx = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t ** 2 * x2 + t ** 3
    by = 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3
    return np.interp(x, bx, by)


def fit_bezier(t, p, seed=0):
    rng = np.random.default_rng(seed)
    best = (9, None)
    for _ in range(2500):
        c = (rng.uniform(0, 1), rng.uniform(-0.6, 1.6), rng.uniform(0, 1), rng.uniform(-0.6, 1.6))
        e = float(np.sqrt(((bezier(*c, t) - p) ** 2).mean()))
        if e < best[0]:
            best = (e, c)
    e, c = best
    for scale in (0.08, 0.03, 0.01):
        for _ in range(400):
            c2 = tuple(np.clip(np.array(c) + rng.normal(0, scale, 4), [0, -1, 0, -1], [1, 2, 1, 2]))
            e2 = float(np.sqrt(((bezier(*c2, t) - p) ** 2).mean()))
            if e2 < e:
                e, c = e2, c2
    return e, c


def analyse(v, fps=30.0):
    v = np.asarray(v, float)
    n = len(v)
    if n < 4:
        sys.exit("need at least 4 values")
    v0, v1 = float(np.median(v[:2])), float(np.median(v[-3:]))
    rng = v1 - v0
    if abs(rng) < 1e-9:
        sys.exit("no movement between first and last values")
    # find the move's real start + end: try every start/end window and every named ease, keep the best fit
    # (a fixed "moved 2%" threshold cuts off the long tail of out-eases and the slow start of in-eases)
    first = np.nonzero(np.abs(v - v0) > 0.05 * abs(rng))[0]
    last = np.nonzero(np.abs(v - v1) > 0.05 * abs(rng))[0]
    s_hi = int(first[0]) if len(first) else 0
    e_lo = int(last[-1]) if len(last) else n - 1
    idx = np.arange(n)
    best_all = (9, 0, n - 1, None)
    for s_ in range(0, s_hi + 1):
        for e_ in range(max(e_lo, s_ + 2), n):
            tt = np.clip((idx - s_) / (e_ - s_), 0, 1)
            for k, (f, _) in EASES.items():
                err = float(np.sqrt(((v0 + rng * f(tt) - v) ** 2).mean()) / abs(rng))
                if err < best_all[0]:
                    best_all = (err, s_, e_, k)
    s, e = best_all[1], best_all[2]
    seg = v[s:e + 1]
    p = (seg - v0) / rng
    t = np.linspace(0, 1, len(p))
    over = float(max(0, (p.max() - 1))) * 100
    under = float(max(0, -p.min())) * 100

    def cross(x):
        i = int(np.argmax(p >= x))
        if i == 0:
            return 0.0
        return float((i - 1 + (x - p[i - 1]) / (p[i] - p[i - 1] + 1e-12)) / (len(p) - 1))
    t10, t50, t90 = cross(.1), cross(.5), cross(.9)
    # estimator 1: midpoint rule (progress at 1/3 of the time)
    p13 = float(np.interp(1 / 3, t, p))
    mid = "ease-out (fast start, long settle)" if p13 > 0.5 else "ease-in (slow start)" if p13 < 0.25 \
        else "ease-in-out or linear"
    if over > 2:
        mid += f" + overshoot {over:.0f}% (back/spring)"
    # estimator 2: named-ease least squares
    fits = sorted(((float(np.sqrt(((f(t) - p) ** 2).mean())), k, b) for k, (f, b) in EASES.items()))
    be, bc = fit_bezier(t, p)
    best = fits[0]
    agree = (("out" in best[1] and "out" in mid) or (".in" in best[1] and "in (" in mid and "out" not in best[1])
             or (("inOut" in best[1] or "linear" in best[1]) and "in-out" in mid))
    verdict = "fitted" if best[0] < 0.05 and agree else "estimated (estimators disagree - check frames)" \
        if best[0] < 0.08 else "not recoverable - write the keyframes, not an ease"
    return {"start_frame": s, "end_frame": e, "frames": e - s + 1, "ms": round((e - s + 1) / fps * 1000),
            "from": round(v0, 2), "to": round(v1, 2), "t10": round(t10, 2), "t50": round(t50, 2),
            "t90": round(t90, 2), "overshoot_pct": round(over, 1), "anticipation_pct": round(under, 1),
            "midpoint_rule": mid,
            "closest_gsap": [{"ease": k, "rms": round(err, 3), "css": f"cubic-bezier({b})"} for err, k, b in fits[:3]],
            "free_bezier": {"css": "cubic-bezier(%.2f,%.2f,%.2f,%.2f)" % bc, "rms": round(be, 3)},
            "verdict": verdict}


def track(video, f0, f1, roi, prop):
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x, y, w, h = roi
    vals, i, tmpl, kp0 = [], 0, None, None
    orb = cv2.ORB_create(400)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    while True:
        ok, f = cap.read()
        if not ok or i > f1:
            break
        if i >= f0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if prop == "opacity":
                vals.append(float(g[y:y + h, x:x + w].mean()))
            elif prop in ("x", "y"):
                if tmpl is None:
                    tmpl = g[y:y + h, x:x + w].copy()
                r = cv2.matchTemplate(g, tmpl, cv2.TM_CCOEFF_NORMED)
                _, conf, _, loc = cv2.minMaxLoc(r)
                vals.append(float(loc[0] if prop == "x" else loc[1]))
            else:
                pad = max(w, h)
                box = (max(0, x - pad), max(0, y - pad), min(g.shape[1], x + w + pad), min(g.shape[0], y + h + pad))
                mask = np.zeros_like(g)
                mask[box[1]:box[3], box[0]:box[2]] = 255
                kp, des = orb.detectAndCompute(g, mask)
                if kp0 is None:
                    kp0 = (kp, des)
                    vals.append(1.0 if prop == "scale" else 0.0)
                else:
                    m = bf.match(kp0[1], des) if des is not None else []
                    if len(m) >= 8:
                        A, _ = cv2.estimateAffinePartial2D(np.float32([kp0[0][a.queryIdx].pt for a in m]),
                                                           np.float32([kp[a.trainIdx].pt for a in m]),
                                                           method=cv2.RANSAC)
                        if A is not None:
                            vals.append(math.hypot(A[0, 0], A[1, 0]) if prop == "scale"
                                        else math.degrees(math.atan2(A[1, 0], A[0, 0])))
                            i += 1
                            continue
                    vals.append(vals[-1])
        i += 1
    cap.release()
    return vals, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--from", dest="f0", type=int)
    ap.add_argument("--to", dest="f1", type=int)
    ap.add_argument("--roi", help="x,y,w,h in pixels of the FIRST frame")
    ap.add_argument("--prop", default="y", choices=["x", "y", "scale", "rotate", "opacity"])
    ap.add_argument("--values", help="comma list, one value per frame")
    ap.add_argument("--fps", type=float, default=30)
    a = ap.parse_args()
    if a.values:
        vals, fps = [float(x) for x in a.values.split(",")], a.fps
    elif a.video and a.roi and a.f0 is not None and a.f1 is not None:
        vals, fps = track(a.video, a.f0, a.f1, [int(x) for x in a.roi.split(",")], a.prop)
    else:
        sys.exit(__doc__)
    r = analyse(vals, fps)
    if a.f0:
        r["start_frame"] += a.f0
        r["end_frame"] += a.f0
    r["values"] = [round(x, 2) for x in vals]
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()

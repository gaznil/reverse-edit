"""reverse-edit / element.py - one element's own motion, camera removed, no masks from the cloud.

  python scripts/element.py VIDEO --from 20 --to 60 --roi x,y,w,h [--roi-at 60] [--json out.json]
  python scripts/element.py VIDEO --from 20 --to 60 --auto          # find every moving element in the window

--roi is the element's box on frame --roi-at (default: --to, where entrances have settled; use --from for exits).

Steps (all CPU, OpenCV only):
  1. camera: every frame registered STRAIGHT to the reference frame (never chained) with SIFT + RANSAC on the
     background, the element's box excluded; flat backgrounds with no texture -> camera "unknown", not guessed
  2. stabilise every frame into the reference frame's coordinates
  3. element mask on the reference frame (GrabCut inside the box), template = masked element
  4. track: predicted position -> multi-scale template search -> ECC affine refine (contrast-invariant, so fades
     do not break it); each frame keeps its ECC correlation as a confidence
  5. opacity: clean background plate from frames where the element is elsewhere; alpha = projection of
     (frame - plate) on (element - plate)
  6. every property that moves (x, y, scale, rotate, opacity) is fitted with curve.fit_v2: sub-frame start/end,
     all GSAP families incl. back(s), BIC gap -> named or "family unclear (curves within X%)"
Output: per-frame values + per-property fits. Values are in the reference frame's pixels (camera removed).
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curve  # noqa: E402

MAXW = 540


def read(path, f0, f1):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok or i > f1:
            break
        if i >= f0:
            out.append(f)
        i += 1
    cap.release()
    sf = 1.0
    if out and out[0].shape[1] > MAXW:
        sf = MAXW / out[0].shape[1]
        out = [cv2.resize(f, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA) for f in out]
    return out, fps, sf


# ---------- 1. camera ----------
def camera(frames, r, exclude_boxes):
    """2x3 similarity per frame mapping frame t -> reference frame r. None where it cannot be measured."""
    sift = cv2.SIFT_create(1000)
    q = 0.5                                       # features on half-size frames: 4x faster, scaled back below
    grey = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
            for f in frames]
    h, w = grey[0].shape

    def mask_for(t):
        m = np.full((h, w), 255, np.uint8)
        b = exclude_boxes.get(t)
        if b is not None:
            x, y, bw, bh = [int(v * q) for v in b]
            pad = int(0.25 * max(bw, bh)) + 8
            m[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad] = 0
        return m
    kr, dr = sift.detectAndCompute(grey[r], mask_for(r))
    if dr is None or len(kr) < 30:
        return [np.eye(2, 3) for _ in frames], "unknown (background has no texture - camera not measurable)"
    bf = cv2.BFMatcher(cv2.NORM_L2)
    Ms, inl = [], []
    for t in range(len(frames)):
        if t == r:
            Ms.append(np.eye(2, 3))
            inl.append(1.0)
            continue
        kt, dt = sift.detectAndCompute(grey[t], mask_for(t))
        M = None
        if dt is not None and len(kt) >= 20:
            good = [m for m, nn in (x for x in bf.knnMatch(dt, dr, k=2) if len(x) == 2) if m.distance < 0.75 * nn.distance]
            if len(good) >= 15:
                pt = np.float32([kt[m.queryIdx].pt for m in good])
                pr = np.float32([kr[m.trainIdx].pt for m in good])
                M, mk = cv2.estimateAffinePartial2D(pt, pr, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if M is not None and int(mk.sum()) < 12:
                    M = None
                elif M is not None:
                    M[:, 2] /= q                          # back to full-size pixels
                    inl.append(float(mk.mean()))
        Ms.append(M)
    good = [m for m in Ms if m is not None]
    if len(good) < 0.6 * len(Ms):
        return [np.eye(2, 3) for _ in frames], "unknown (too few background matches)"
    for t in range(len(Ms)):                         # fill gaps from the nearest measured frame
        if Ms[t] is None:
            near = min((abs(t - u), u) for u in range(len(Ms)) if Ms[u] is not None)[1]
            Ms[t] = Ms[near]
    moved = max(abs(math.hypot(m[0, 0], m[1, 0]) - 1) * 100 + abs(m[0, 2]) / w * 100 + abs(m[1, 2]) / w * 100 for m in Ms)
    return Ms, ("still" if moved < 0.5 else "measured (removed)")


# ---------- 3. mask ----------
def element_mask(img, roi):
    x, y, w, h = roi
    m = np.zeros(img.shape[:2], np.uint8)
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img, m, (x, y, w, h), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        mm = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)[y:y + h, x:x + w]
    except cv2.error:
        mm = np.full((h, w), 255, np.uint8)
    share = (mm > 0).mean()
    if share < 0.25 or share > 0.97:
        mm = np.full((h, w), 255, np.uint8)
    return mm


# ---------- 4. track ----------
def affine_about(s, rot_deg, cx, cy, tx, ty):
    a = math.radians(rot_deg)
    c, si = s * math.cos(a), s * math.sin(a)
    return np.array([[c, -si, tx + cx - c * cx + si * cy], [si, c, ty + cy - si * cx - c * cy]], np.float32)


def decompose(A):
    s = math.hypot(A[0, 0], A[1, 0])
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    return s, rot


def track(stab, r, roi, mask):
    """Affine A_t (template coords -> stabilised frame t coords) for every frame, + ECC confidence."""
    x, y, w, h = roi
    T = cv2.cvtColor(stab[r], cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w].astype(np.float32)
    n = len(stab)
    A = [None] * n
    conf = np.zeros(n)
    A[r] = np.array([[1, 0, x], [0, 1, y]], np.float32)
    conf[r] = 1.0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    full = np.full(stab[0].shape[:2], 255, np.uint8)
    cx, cy = w / 2, h / 2
    for order in (range(r - 1, -1, -1), range(r + 1, n)):
        hist = [r]
        for t in order:
            G = cv2.cvtColor(stab[t], cv2.COLOR_BGR2GRAY).astype(np.float32)
            p1 = A[hist[-1]]
            if len(hist) >= 2 and conf[hist[-2]] > 0.5:   # constant-velocity prediction
                p0 = A[hist[-2]]
                pred = p1.copy()
                pred[:, 2] = p1[:, 2] + (p1[:, 2] - p0[:, 2])
                s1, _ = decompose(p1)
                s0, _ = decompose(p0)
                k = (s1 / max(s0, 1e-3))
                pred[:, :2] = p1[:, :2] * k
            else:
                pred = p1.copy()
            cands = [pred, p1]
            # coarse multi-scale search around the prediction (handles fast moves the ECC basin would miss)
            s_p, rot_p = decompose(pred)
            best = (-2, None)
            for ds in (0.8, 0.9, 1.0, 1.12, 1.25):
                s = max(0.05, s_p * ds)
                tw, th = max(8, int(w * s)), max(8, int(h * s))
                tpl = cv2.resize(T, (tw, th), interpolation=cv2.INTER_AREA)
                ctr = pred @ np.array([cx, cy, 1.0])
                rad = int(max(w, h) * s * 0.9 + 60)
                X0, Y0 = int(max(0, ctr[0] - tw / 2 - rad)), int(max(0, ctr[1] - th / 2 - rad))
                X1, Y1 = int(min(G.shape[1], ctr[0] + tw / 2 + rad)), int(min(G.shape[0], ctr[1] + th / 2 + rad))
                if X1 - X0 <= tw or Y1 - Y0 <= th:
                    continue
                res = cv2.matchTemplate(G[Y0:Y1, X0:X1], tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, loc = cv2.minMaxLoc(res)
                if mv > best[0]:
                    best = (mv, affine_about(s, rot_p, 0, 0, X0 + loc[0], Y0 + loc[1]))
            if best[1] is not None:
                cands.insert(0, best[1])
            got = None
            for c0 in cands:
                # ECC only on the area around this candidate (a full frame costs ~10x more for the same answer)
                pts = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ np.asarray(c0, float).T
                m_ = 0.6 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + 40
                X0, Y0 = int(max(0, pts[:, 0].min() - m_)), int(max(0, pts[:, 1].min() - m_))
                X1, Y1 = int(min(G.shape[1], pts[:, 0].max() + m_)), int(min(G.shape[0], pts[:, 1].max() + m_))
                if X1 - X0 < 16 or Y1 - Y0 < 16:
                    continue
                Gc = np.ascontiguousarray(G[Y0:Y1, X0:X1])
                wc = c0.astype(np.float32).copy()
                wc[0, 2] -= X0
                wc[1, 2] -= Y0
                try:
                    if hasattr(cv2, "findTransformECCWithMask"):     # OpenCV 5: template mask has its own slot
                        cc, Wm = cv2.findTransformECCWithMask(T, Gc, mask, full[:Y1 - Y0, :X1 - X0], wc,
                                                              cv2.MOTION_AFFINE, crit, 5)
                    else:
                        cc, Wm = cv2.findTransformECC(T, Gc, wc, cv2.MOTION_AFFINE, crit, None, 5)
                except cv2.error:
                    continue
                Wm[0, 2] += X0
                Wm[1, 2] += Y0
                if got is None or cc > got[0]:
                    got = (cc, Wm)
                if cc > 0.9:
                    break
            if got is None:
                A[t], conf[t] = pred, 0.0
            else:
                A[t], conf[t] = got[1], max(0.0, float(got[0]))
            hist.append(t)
    return A, conf


# ---------- 5. opacity ----------
def opacity(stab, A, r, roi, mask, conf):
    x, y, w, h = roi
    n = len(stab)
    Hh, Ww = stab[0].shape[:2]
    foot = []
    for t in range(n):
        m = cv2.warpAffine(mask, A[t], (Ww, Hh), flags=cv2.INTER_NEAREST)
        foot.append(cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0)
    anyf = np.any(np.array(foot), axis=0)
    ys, xs = np.nonzero(anyf)
    plate = np.zeros(stab[0].shape, np.float32)
    known = np.zeros(stab[0].shape[:2], bool)
    if len(ys):
        y0, y1 = max(0, ys.min() - 8), min(Hh, ys.max() + 9)
        x0, x1 = max(0, xs.min() - 8), min(Ww, xs.max() + 9)
        stack = np.array([f[y0:y1, x0:x1].astype(np.float32) for f in stab])
        cover = np.array([f[y0:y1, x0:x1] for f in foot])
        data = np.where(cover[..., None], np.nan, stack)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sub = np.nanmedian(data, axis=0)
        known[y0:y1, x0:x1] = ~np.isnan(sub[..., 0])
        plate[y0:y1, x0:x1] = np.nan_to_num(sub)
        outside = np.ones_like(known)
        outside[y0:y1, x0:x1] = False
        known |= outside
        plate[outside] = np.median(np.array([f.astype(np.float32) for f in stab[::max(1, n // 8)]]), axis=0)[outside]
    flags = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    E = cv2.warpAffine(stab[r].astype(np.float32), A[r], (w, h), flags=flags)
    Br = cv2.warpAffine(plate, A[r], (w, h), flags=flags)
    Kr = cv2.warpAffine(known.astype(np.uint8), A[r], (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
    diff = E - Br
    wgt = (mask > 0) & Kr & (np.abs(diff).sum(-1) > 25)
    if wgt.mean() < 0.12:
        return None, "not recoverable (no clean background under the element)"
    den = float((diff[wgt] ** 2).sum())
    LAST.update(plate=plate, known=known, K=diff, wgt=wgt)
    vals = []
    kn = known.astype(np.uint8)
    for t in range(n):
        P = cv2.warpAffine(stab[t].astype(np.float32), A[t], (w, h), flags=flags)
        Bt = cv2.warpAffine(plate, A[t], (w, h), flags=flags)
        Kt = wgt & (cv2.warpAffine(kn, A[t], (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0)
        if Kt.sum() < 0.3 * wgt.sum():                 # plate unknown under the element here: cannot read it
            vals.append(np.nan)
            continue
        vals.append(float(((P - Bt)[Kt] * diff[Kt]).sum() / float((diff[Kt] ** 2).sum())))
    vals = np.array(vals)
    if np.isnan(vals).all():
        return None, "not recoverable"
    good = ~np.isnan(vals)
    vals = np.interp(np.arange(n), np.nonzero(good)[0], vals[good])
    return np.clip(vals, -0.2, 1.3), "measured"


LAST = {}


def faint_track(stab, A, roi, which, sure):
    """Find the element where it is too faint for ECC: subtract the clean plate, then match the element's own
    difference pattern (frame - plate ~ opacity * (element - plate)); normalised correlation ignores the opacity."""
    plate, K, wgt = LAST["plate"], LAST["K"], LAST["wgt"]
    w, h = roi[2], roi[3]
    Kg = cv2.cvtColor(K, cv2.COLOR_BGR2GRAY) if K.ndim == 3 else K
    msk = wgt.astype(np.uint8) * 255
    idx_sure = np.nonzero(sure)[0]
    out = {}
    for t in which:
        near = idx_sure[np.argmin(np.abs(idx_sure - t))] if len(idx_sure) else None
        s0, rot0 = decompose(A[near]) if near is not None else (1.0, 0.0)
        D = cv2.cvtColor(stab[t].astype(np.float32) - plate, cv2.COLOR_BGR2GRAY)
        best = (0.0, None)
        for k in (0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6):
            sc = s0 * k
            tw, th = int(w * sc), int(h * sc)
            if tw < 10 or th < 8 or tw >= D.shape[1] or th >= D.shape[0]:
                continue
            Ks = cv2.resize(Kg, (tw, th))
            Ms = cv2.resize(msk, (tw, th), interpolation=cv2.INTER_NEAREST)
            if Ms.sum() == 0:
                continue
            res = cv2.matchTemplate(D, Ks, cv2.TM_CCORR_NORMED, mask=Ms)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, mv, _, loc = cv2.minMaxLoc(res)
            if mv > best[0]:
                best = (mv, affine_about(sc, -rot0 * 0 + decompose(A[near])[1] if near is not None else 0, 0, 0,
                                         loc[0], loc[1]))
        out[t] = best
    return out


# ---------- 6. fit ----------
THRESH = {"x": 0.02, "y": 0.02, "scale": 0.03, "rotate": 2.0, "opacity": 0.15}


def run(video, f0, f1, roi, roi_at=None, props=None):
    frames, fps, sf = read(video, f0, f1)
    if not frames:
        sys.exit("no frames in that window")
    r = (len(frames) - 1) if roi_at is None else int(roi_at) - f0
    roi = [int(round(v * sf)) for v in roi]
    Hh, Ww = frames[0].shape[:2]
    # pass 1 camera (element box excluded on the reference only), track, pass 2 camera with the box excluded everywhere
    Ms, cam_note = camera(frames, r, {r: roi})
    stab = [cv2.warpAffine(f, M, (Ww, Hh), borderMode=cv2.BORDER_REPLICATE) for f, M in zip(frames, Ms)]
    mask = element_mask(stab[r], roi)
    A, conf = track(stab, r, roi, mask)
    if cam_note.startswith("measured"):
        boxes = {}
        for t in range(len(frames)):
            Minv = cv2.invertAffineTransform(Ms[t])
            pts = np.array([[0, 0, 1], [roi[2], 0, 1], [0, roi[3], 1], [roi[2], roi[3], 1]], float) @ A[t].T
            pts = np.hstack([pts, np.ones((4, 1))]) @ Minv.T
            boxes[t] = [pts[:, 0].min(), pts[:, 1].min(), np.ptp(pts[:, 0]), np.ptp(pts[:, 1])]
        Ms, cam_note = camera(frames, r, boxes)
        stab = [cv2.warpAffine(f, M, (Ww, Hh), borderMode=cv2.BORDER_REPLICATE) for f, M in zip(frames, Ms)]
        A, conf = track(stab, r, roi, mask)
    cx, cy = roi[2] / 2, roi[3] / 2
    vals = {"x": [], "y": [], "scale": [], "rotate": []}
    for t in range(len(frames)):
        c = A[t] @ np.array([cx, cy, 1.0])
        s, rot = decompose(A[t])
        vals["x"].append(float(c[0]) / sf)
        vals["y"].append(float(c[1]) / sf)
        vals["scale"].append(s)
        vals["rotate"].append(-rot)
    # a frame counts for position only when the tracker is sure AND the element is actually visible there
    wconf = np.clip((conf - 0.6) / 0.3, 0, 1)
    op, op_note = opacity(stab, A, r, roi, mask, conf)
    if op is not None:
        wconf = wconf * np.clip((op - 0.12) / 0.2, 0, 1)
        # faint frames: find the element on the plate-subtracted frame, then read its opacity there
        weak = [t for t in range(len(frames)) if wconf[t] < 0.5]
        found = faint_track(stab, A, roi, weak, wconf >= 0.5) if weak and (wconf >= 0.5).any() else {}
        A = list(A)
        A0 = list(A)
        for t, (cc, M) in found.items():
            if M is not None and cc > 0.7:
                A[t] = M
        op2, _ = opacity(stab, A, r, roi, mask, conf)
        if op2 is not None:
            # walk outward from the confident frames; a faint match counts only while it stays next to the last good
            # position and the element is still really there - the first miss ends that side
            ok = wconf >= 0.5
            ctr = lambda M_: M_ @ np.array([roi[2] / 2, roi[3] / 2, 1.0])  # noqa: E731
            lim = 1.2 * max(roi[2], roi[3])
            for step in (-1, 1):
                good = [t for t in range(len(frames)) if ok[t]]
                start = (min(good) if step < 0 else max(good)) if good else None
                if start is None:
                    continue
                last = start
                t = start + step
                while 0 <= t < len(frames) and not ok[t]:
                    cc, M = found.get(t, (0.0, None))
                    if M is None or cc <= 0.7 or op2[t] < 0.15 or np.hypot(*(ctr(M) - ctr(A[last]))) > lim:
                        break
                    wconf[t] = float(np.clip((cc - 0.7) / 0.2, 0, 1) * np.clip((op2[t] - 0.15) / 0.2, 0, 1))
                    cpt = ctr(M)
                    s_, rot_ = decompose(M)
                    vals["x"][t], vals["y"][t] = float(cpt[0]) / sf, float(cpt[1]) / sf
                    vals["scale"][t], vals["rotate"][t] = s_, -rot_
                    last = t
                    t += step
            for t in range(len(frames)):
                if wconf[t] < 0.5 and not (found.get(t, (0, None))[1] is not None and A[t] is not A0[t] and wconf[t] > 0):
                    A[t] = A0[t]
            op = op2
    out = {"video": str(video), "from": f0, "to": f1, "fps": fps, "reference_frame": f0 + r, "camera": cam_note,
           "confidence": [round(float(c), 3) for c in conf], "props": {}}
    sure = wconf > 0.5
    moving = [k for k in ("x", "y", "scale", "rotate")
              if np.ptp(np.array(vals[k])[sure]) > THRESH[k] * (Ww / sf if k in "xy" else 1)]         if sure.sum() >= 3 else []
    # positions where the element is too faint to track come from the fitted motion; then opacity is read again there
    if moving:
        for k in ("x", "y", "scale", "rotate"):
            v = np.array(vals[k])
            if k in moving:
                fr = curve.fit_v2(vals[k], wconf)
                if fr:
                    v[~sure] = model_values(fr, len(frames))[~sure]
            elif sure.any():
                v[~sure] = np.median(v[sure])
            vals[k] = list(v)
        A = rebuild_affines(vals, sf, roi, A, np.where(sure, 1.0, 0.0))
        op, op_note = opacity(stab, A, r, roi, mask, conf)
    if op is not None:
        vals["opacity"] = list(op)
        if np.ptp(op) > THRESH["opacity"]:
            moving.append("opacity")
    out["opacity"] = op_note
    want = props or moving
    opfit = curve.fit_v2(vals["opacity"]) if "opacity" in want and "opacity" in vals else None
    want = sorted(want, key=lambda k: k != "opacity")
    for k in want:
        if k not in vals:
            continue
        w = np.ones(len(frames)) if k == "opacity" else wconf
        fr = curve.fit_v2(vals[k], w)
        # the side of a move hidden by a fade: one GSAP tween usually drives both, so take the fade's start/end
        # there - only when that still fits the visible frames about as well
        if k != "opacity" and fr and opfit and (fr["free_start"] or fr["free_end"]):
            alt = curve.fit_v2(vals[k], w, t0_fix=opfit["t0"] if fr["free_start"] else None,
                               t1_fix=opfit["t1"] if fr["free_end"] else None)
            if alt and alt["rms_pct"] <= max(1.5 * fr["rms_pct"], fr["rms_pct"] + 0.5):
                alt["note"] = "hidden side of the move taken from the fade (same tween) - check the strip"
                fr = alt
        if fr is None:
            out["props"][k] = {"verdict": "not recoverable (too few confident frames)"}
            continue
        fr["t0"] = round(fr["t0"] + f0, 2)
        fr["t1"] = round(fr["t1"] + f0, 2)
        fr["ms"] = round(fr["frames"] / fps * 1000)
        fr["verdict"] = ("named" if fr["named"] else
                         f"family unclear ({fr['ease']} or {fr['runner_up']}, curves differ up to "
                         f"{fr['runner_up_max_diff_pct']}%) - use the keyframes")
        fr.pop("fits", None)
        out["props"][k] = fr
    out["values"] = {k: [round(float(x), 3) for x in v] for k, v in vals.items()}
    return out


def model_values(fr, n):
    f = curve.FAMILIES[fr["ease"]]
    u = np.clip((np.arange(n) - fr["t0"]) / max(1e-6, fr["t1"] - fr["t0"]), 0, 1)
    return fr["from"] + (fr["to"] - fr["from"]) * f(u)


def rebuild_affines(vals, sf, roi, A, wconf):
    cx, cy = roi[2] / 2, roi[3] / 2
    out = []
    for t in range(len(A)):
        if wconf[t] >= 0.3:
            out.append(A[t])
            continue
        s, rot = vals["scale"][t], -vals["rotate"][t]
        M = affine_about(s, rot, cx, cy, 0, 0)
        c = M @ np.array([cx, cy, 1.0])
        M[0, 2] += vals["x"][t] * sf - c[0]
        M[1, 2] += vals["y"][t] * sf - c[1]
        out.append(M)
    return out


def auto_boxes(video, f0, f1, maxn=5):
    """Moving elements in the window: stabilise to the last frame, find regions that change, box them there."""
    frames, fps, sf = read(video, f0, f1)
    r = len(frames) - 1
    Ms, _ = camera(frames, r, {})
    Hh, Ww = frames[0].shape[:2]
    stab = np.array([cv2.cvtColor(cv2.warpAffine(f, M, (Ww, Hh), borderMode=cv2.BORDER_REPLICATE),
                                  cv2.COLOR_BGR2GRAY) for f, M in zip(frames, Ms)], np.float32)
    act = np.abs(stab - stab[r]).max(axis=0)
    m = (cv2.GaussianBlur(act, (9, 9), 0) > 30).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # boxes on the reference frame: where the moving thing ENDS (its changed pixels that differ from the first frame)
    end = (cv2.GaussianBlur(np.abs(stab[r] - stab[0]), (9, 9), 0) > 30).astype(np.uint8) & m
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(end, np.ones((15, 15), np.uint8)))
    boxes = sorted((stats[i] for i in range(1, nlab) if stats[i][4] > 300), key=lambda s: -s[4])[:maxn]
    return [[int(b[0] / sf), int(b[1] / sf), int(b[2] / sf), int(b[3] / sf)] for b in boxes]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--from", dest="f0", type=int, required=True)
    ap.add_argument("--to", dest="f1", type=int, required=True)
    ap.add_argument("--roi", help="x,y,w,h of the element on frame --roi-at")
    ap.add_argument("--roi-at", type=int)
    ap.add_argument("--auto", action="store_true", help="find and measure every moving element")
    ap.add_argument("--props", help="comma list to force, e.g. y,opacity")
    ap.add_argument("--json")
    a = ap.parse_args()
    props = a.props.split(",") if a.props else None
    if a.auto:
        res = [run(a.video, a.f0, a.f1, b, None, props) | {"box": b} for b in auto_boxes(a.video, a.f0, a.f1)]
    elif a.roi:
        res = run(a.video, a.f0, a.f1, [int(v) for v in a.roi.split(",")], a.roi_at, props)
    else:
        sys.exit("give --roi x,y,w,h or --auto")
    txt = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(txt, encoding="utf-8")
    slim = res if isinstance(res, list) else [res]
    for r_ in slim:
        print(f"camera: {r_['camera']} | opacity: {r_['opacity']}")
        for k, v in r_["props"].items():
            if "ease" in v:
                print(f"  {k:8s} {v['ease']:16s} frames {v['t0']}->{v['t1']} ({v['frames']} f, {v['ms']} ms) "
                      f"{v['from']}->{v['to']}  {v['verdict']}  {v['css']}")
            else:
                print(f"  {k:8s} {v['verdict']}")
    if not a.json:
        print(txt if len(txt) < 4000 else "(full numbers: add --json FILE)")


if __name__ == "__main__":
    main()

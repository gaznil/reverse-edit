"""reverse-edit / shots.py - shot boundaries and transition KINDS, frame-exact, CPU only.

  python scripts/shots.py VIDEO            # prints the transitions as JSON

How (v2, 5 Dec 2026; benchmarked against TransNetV2 in bench/):
  1. Every frame is shrunk to 96 px wide and normalised (mean 0, contrast 1) so a light flicker is not a cut.
  2. Motion-compensated difference: DIS optical flow warps one frame onto the other; what the flow cannot explain
     is the residual. Camera pans, push-ins and elements flying in are explained; a new shot is not.
  3. Hard cut = a one-frame residual spike that the frames either side confirm (i-2 vs i+1 also unexplained).
  4. Soft change = the residual between frames L apart (several L) rises over a run of frames with no spike.
  5. Each change gets a kind by testing models, not by guessing:
       flash / dip  the light path peaks / drops between the two shots
       invert       the frames right after the cut are a negative of the frames after them
       zoom         strong radial flow (expansion) on both sides of the cut
       dissolve     middle frames = (1-a)*before + a*after, a rising
       wipe         every pixel is either before or after, and the after-region grows
       other        none of the models fits (morph, mask reveal, page turn...) - check the strip
Output per change: a (first changed frame), b (last), kind, evidence numbers.
"""
import json, sys
import numpy as np
import cv2

WIDTH = 96


def load(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    g, lum, col = [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = int(round(f.shape[0] * WIDTH / f.shape[1]))
        s = cv2.resize(f, (WIDTH, h), interpolation=cv2.INTER_AREA)
        gg = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
        g.append(gg)
        lum.append(float(gg.mean()))
        col.append(s.reshape(-1, 3).mean(0))
    cap.release()
    load.col = np.array(col)
    return np.array(g), np.array(lum), fps


class Res:
    """Motion-compensated, contrast-normalised residual between two frames (cached)."""

    def __init__(self, g):
        self.g = g
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        h, w = g.shape[1:]
        self.grid = np.dstack(np.meshgrid(np.arange(w), np.arange(h))).astype(np.float32)
        self.std = np.array([float(x.std()) for x in g])
        self.z = [((x.astype(np.float32) - x.mean()) / (x.std() + 1e-3)).astype(np.float32) for x in g]
        self.cache = {}
        self.flows = {}
        self.punch = {}
        self.scales = {}
        self.maps = {}
        self.shift = {}
        self.win = cv2.createHanningWindow((w, h), cv2.CV_32F)

    def zoom_jump(self, i, j):
        """Scale that aligns frame j to frame i (ECC, similarity) if it fits much better than no zoom, else None."""
        A, B = self.z[i].astype(np.float32), self.z[j].astype(np.float32)
        h, w = A.shape
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        best = (-1.0, 1.0)
        for s0 in (1.0, 1.2, 1.35, 1.5, 1 / 1.2, 1 / 1.35, 1 / 1.5):
            M = np.array([[s0, 0, w / 2 * (1 - s0)], [0, s0, h / 2 * (1 - s0)]], np.float32)
            try:
                cc, M = cv2.findTransformECC(A, B, M, cv2.MOTION_EUCLIDEAN if s0 == 1.0 else cv2.MOTION_AFFINE,
                                             crit, None, 3)
            except cv2.error:
                continue
            sc = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
            if cc > best[0]:
                best = (float(cc), sc)
        try:
            cc0 = float(cv2.computeECC(A, B))
        except cv2.error:
            cc0 = 0.0
        if best[0] > 0.85 and abs(np.log(best[1])) > 0.08 and best[0] - cc0 > 0.1:
            return round(1 / best[1], 3)
        return None

    def logscale(self, i, j):
        """Global zoom between two frames from the flow field (log of the scale; 0 = none)."""
        if (i, j) in self.scales:
            return self.scales[(i, j)]
        self(i, j)
        fl = self.flows.get((i, j))
        val = 0.0
        if fl is not None:
            h, w = fl.shape[:2]
            ys, xs = np.mgrid[4:h - 4:4, 4:w - 4:4]
            p0 = np.float32(np.dstack([xs, ys]).reshape(-1, 2))
            p1 = p0 + fl[ys, xs].reshape(-1, 2)
            M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if M is not None and inl.mean() > 0.5:
                val = float(np.log(max(1e-3, np.hypot(M[0, 0], M[1, 0]))))
        self.scales[(i, j)] = val
        return val

    def __call__(self, i, j):
        if (i, j) in self.cache:
            return self.cache[(i, j)]
        if min(self.std[i], self.std[j]) < 5:          # near-flat frame (one colour, black, white)
            ci, cj = load.col[i], load.col[j]
            if min(ci.mean(), cj.mean()) < 20:         # black: the light path decides, not this
                r = 0.0
            else:                                      # hue change (brightness-scaling invariant) + structure change
                chroma = np.abs(ci / ci.sum() - cj / cj.sum()).sum() * 6
                zi = self.g[i].astype(np.float32) - self.g[i].mean()
                zj = self.g[j].astype(np.float32) - self.g[j].mean()
                r = float(chroma + np.abs(zi - zj).mean() / 10)
            self.cache[(i, j)] = min(r, 1.5)
            return self.cache[(i, j)]
        # big camera moves: find the overall shift first (phase correlation), pre-shift, then let the flow do the rest
        (dx, dy), resp = cv2.phaseCorrelate(self.z[i], self.z[j], self.win)
        gj, zj = self.g[j], self.z[j]
        self.shift[(i, j)] = float(np.hypot(dx, dy)) if resp > 0.05 else 0.0
        if resp > 0.05 and np.hypot(dx, dy) > 2:
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            gj = cv2.warpAffine(gj, M, gj.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            zj = cv2.warpAffine(zj, M, zj.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        fl = self.dis.calc(self.g[i], gj, None)
        self.flows[(i, j)] = fl
        warped = cv2.remap(zj, self.grid + fl, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(self.z[i] - warped)
        self.maps[(i, j)] = d
        r = float(np.mean(np.minimum(d[4:-4, 4:-4], 3.0)))
        self.cache[(i, j)] = r
        return r

    def divergence(self, i, j):
        self(i, j)
        fl = self.flows.get((i, j))
        if fl is None:
            return 0.0
        h, w = fl.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rx, ry = xx - w / 2, yy - h / 2
        rr = np.sqrt(rx ** 2 + ry ** 2) + 1e-3
        radial = (fl[..., 0] * rx + fl[..., 1] * ry) / rr       # px of outward motion
        return float(np.median(radial / (rr / (w / 2))))        # scaled to the half-width


def local_med(x, i, k):
    lo, hi = max(0, i - k), min(len(x), i + k + 1)
    nb = np.concatenate([x[lo:i], x[i + 1:hi]])
    return float(np.median(nb)) if len(nb) else 0.0


def hard_cuts(R, n, fps):
    r1 = np.zeros(n)
    for i in range(1, n):
        r1[i] = R(i - 1, i)
    k = max(4, int(fps / 3))
    cuts = []
    for i in range(1, n):
        med = local_med(r1, i, k)
        if r1[i] < 0.28 or r1[i] < 2.6 * med + 0.08:
            continue
        if not (r1[i] >= r1[max(0, i - 1)] and (i + 1 >= n or r1[i] >= r1[i + 1])):
            continue
        # confirm with two pairs OUTSIDE the change (a 1-2 frame flicker or glitch is not a new shot)
        conf = min(R(max(0, i - 2), min(n - 1, i + 1)), R(max(0, i - 3), min(n - 1, i + 2)))
        if conf < 0.6 * r1[i]:
            continue
        if coverage(R, i - 1, i) < 0.25:                 # only part of the frame changed: an element, not a shot
            continue
        cuts.append(i)
    # punch-in / punch-out on the same place: flow half-explains it, but one zoom aligns the frames far better
    for i in range(2, n - 1):
        if any(abs(i - c) <= 1 for c in cuts):
            continue
        med = local_med(r1, i, k)
        if r1[i] < 0.08 or r1[i] < 4 * med + 0.03 or r1[i] < max(r1[i - 1], r1[i + 1]):
            continue
        z = R.zoom_jump(i - 1, i)
        if z:
            cuts.append(i)
            R.punch[i] = z
    return sorted(cuts), r1


def coverage(R, i, j):
    """Share of the frame that differs between frames i and j after motion compensation (a new shot ~ most of it)."""
    R(i, j)
    if (i, j) not in R.maps:
        return 1.0 if R(i, j) > 0.3 else 0.0
    d = cv2.GaussianBlur(R.maps[(i, j)], (7, 7), 0)[4:-4, 4:-4]
    return float((d > 0.45).mean())


def soft_runs(R, n, fps, r1, taken):
    """Runs of frames whose one-step residual stays above the local noise floor: a change spread over frames."""
    k = int(fps)
    floor = np.array([np.median(r1[max(1, i - k):min(n, i + k + 1)]) for i in range(n)])
    up = (r1 > np.maximum(0.07, 1.8 * floor)) & ~taken
    for i in range(1, n - 1):                    # bridge one-frame gaps
        if not up[i] and up[i - 1] and up[i + 1] and not taken[i]:
            up[i] = True
    runs, i = [], 1
    while i < n:
        if up[i]:
            j = i
            while j + 1 < n and up[j + 1]:
                j += 1
            if j - i >= 1:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def light_event(lum, c, fps, n):
    """Flash or dip around frame c: extent where light leaves the two shots' levels."""
    w = max(4, int(0.45 * fps))
    a0, b0 = max(0, c - w), min(n - 1, c + w)
    seg = lum[a0:b0 + 1]
    lo_ref = float(np.median(lum[max(0, a0 - 4):a0 + 1]))
    hi_ref = float(np.median(lum[b0:min(n, b0 + 5)]))
    peak, trough = int(np.argmax(seg)) + a0, int(np.argmin(seg)) + a0
    kind = None
    if lum[peak] > max(lo_ref, hi_ref) + 45 and lum[peak] > 175 and abs(peak - c) <= w:
        kind, p = "flash", peak
    elif lum[trough] < min(lo_ref, hi_ref) - 35 and lum[trough] < 40 and abs(trough - c) <= w:
        kind, p = "dip", trough
    if not kind:
        return None
    ex = lum[p]
    a = p
    while a - 1 >= a0 and abs(lum[a - 1] - lo_ref) > 0.12 * abs(ex - lo_ref) and \
            (lum[a - 1] <= lum[a] if kind == "flash" else lum[a - 1] >= lum[a]):
        a -= 1
    b = p
    while b + 1 <= b0 and abs(lum[b + 1] - hi_ref) > 0.12 * abs(ex - hi_ref) and \
            (lum[b + 1] <= lum[b] if kind == "flash" else lum[b + 1] >= lum[b]):
        b += 1
    return {"a": a, "b": b, "kind": kind, "peak": p, "light": [round(lo_ref), round(ex), round(hi_ref)]}


def scan_light(lum, fps, n):
    """Every flash (light peak) and dip (dark trough) in the video, as events."""
    out, used = [], np.zeros(n, bool)
    w = max(4, int(0.45 * fps))
    for c in range(1, n - 1):
        if used[c]:
            continue
        lo_n = lum[max(0, c - w):c + w + 1]
        if lum[c] == lo_n.max() or lum[c] == lo_n.min():
            le = light_event(lum, c, fps, n)
            if le and le["peak"] == c:          # 1-frame dips count: a cut through one black frame
                out.append(le)
                used[le["a"]:le["b"] + 1] = True
    return out


def is_invert(g, c, n):
    """Frames right after cut c are a negative of the frames a few later?"""
    for k in (2, 3, 4, 5):
        if c + k >= n:
            break
        x = g[c].astype(np.float32).ravel()
        y = g[c + k].astype(np.float32).ravel()
        if np.corrcoef(x, y)[0, 1] < -0.4:
            return c + k
    return None


def blend_models(g, a, b):
    """Endpoint models over frames a..b, with A = a-1, B = b+1 (48 px, blurred). Returns dissolve/wipe errors + alphas."""
    small = lambda i: cv2.GaussianBlur(cv2.resize(g[i], (48, int(48 * g.shape[1] / g.shape[2]))).astype(np.float32),  # noqa: E731
                                       (5, 5), 0)
    A, B = small(max(0, a - 1)), small(min(len(g) - 1, b + 1))
    D = B - A
    dd = float((D ** 2).sum()) + 1e-6
    e_dis, e_wipe, alphas, fracs, coher = [], [], [], [], []
    scale = float(np.abs(D).mean()) + 1e-6
    for i in range(a, b + 1):
        F = small(i)
        al = float(((F - A) * D).sum() / dd)
        alphas.append(al)
        e_dis.append(float(np.abs(F - (A + np.clip(al, 0, 1) * D)).mean()) / scale)
        da, db = np.abs(F - A), np.abs(F - B)
        e_wipe.append(float(np.minimum(da, db).mean()) / scale)
        m = (db < da).astype(np.float32)
        fracs.append(float(m.mean()))
        # a wipe's after-region is one solid area: few label changes along rows/cols
        edges = np.abs(np.diff(m, axis=0)).mean() + np.abs(np.diff(m, axis=1)).mean()
        coher.append(float(edges))
    return np.array(e_dis), np.array(e_wipe), np.array(alphas), np.array(fracs), np.array(coher)


def classify_soft(g, R, a, b, n):
    ed, ew, al, fr, co = blend_models(g, a, b)
    mid = slice(max(0, len(al) // 4), max(1, len(al) - len(al) // 4))
    dis, wip = float(np.median(ed[mid])), float(np.median(ew[mid]))
    # zoom: radial flow in the frames of the change
    divs = [R.divergence(i - 1, i) for i in range(max(1, a), min(n, b + 1))]
    zoom = float(np.median(np.abs(divs))) if divs else 0
    ev = {"dissolve_err": round(dis, 3), "wipe_err": round(wip, 3), "radial_px": round(zoom, 2)}
    if zoom > 1.6:
        return "zoom", ev, al
    if wip < 0.55 * dis and float(np.median(co[mid])) < 0.12:
        return "wipe", ev, fr
    if dis < 0.45:
        return "dissolve", ev, al
    return "other", ev, al


def refine(curve, a, b, lo=0.04, hi=0.96):
    """Trim the run to the frames where the progress curve is really between the two shots."""
    idx = [k for k, v in enumerate(curve) if lo < v < hi]
    if not idx:
        return a, b
    return a + idx[0], a + idx[-1]


def step_run(R, c, n, fps, r1):
    """Frames around c whose one-step residual stands above the noise floor (the change is still running)."""
    floor = float(np.median(r1[1:])) if n > 2 else 0
    thr = max(0.06, 1.8 * floor)
    a = b = c
    lim = int(1.1 * fps)
    while a - 1 >= max(1, c - lim) and r1[a - 1] > thr:
        a -= 1
    while b + 1 < min(n, c + lim) and r1[b + 1] > thr:
        b += 1
    return max(1, a - 1), b            # r1[i] is the change INTO frame i, so the change starts one frame earlier


def detect(path):
    g, lum, fps = load(path)
    n = len(g)
    R = Res(g)
    cuts, r1 = hard_cuts(R, n, fps)
    events = []
    taken = np.zeros(n, bool)
    # 1. light events (flash / dip) own any cut inside them
    for le in scan_light(lum, fps, n):
        a, b = le["a"], le["b"]
        changed = R(max(0, a - 1), min(n - 1, b + 1)) > 0.3 or any(a <= c <= b + 1 for c in cuts)
        if not changed:
            continue                                  # light pulse inside one shot: not a transition
        cut = next((c for c in cuts if a <= c <= b + 1), None)
        events.append({"a": a, "b": b, "kind": le["kind"], "cut": cut, "evidence": {"light": le["light"]}})
        taken[max(0, a - 1):b + 3] = True
    # 2. hard cuts: invert, zoom or plain
    skip = set()
    for c in cuts:
        if c in skip or taken[c]:
            continue
        inv = is_invert(g, c, n)
        if inv:
            events.append({"a": c, "b": c, "kind": "invert", "cut": c, "evidence": {"negative_until": inv}})
            skip.update(x for x in cuts if c < x <= inv + 1)
            taken[c - 1:inv + 3] = True
            continue
        w = max(2, int(0.1 * fps))
        before = [R.divergence(i - 1, i) for i in range(max(1, c - w), c)]
        after = [R.divergence(i - 1, i) for i in range(c + 1, min(n, c + w + 1))]
        if before and after and min(np.median(np.abs(before)), np.median(np.abs(after))) > 1.2:
            a = c
            while a - 1 > 0 and abs(R.divergence(a - 2, a - 1)) > 0.8 and c - a < fps / 3:
                a -= 1
            b = c
            while b + 1 < n and abs(R.divergence(b, b + 1)) > 0.8 and b - c < fps / 3:
                b += 1
            events.append({"a": a, "b": b, "kind": "zoom", "cut": c,
                           "evidence": {"radial_px": [round(float(np.median(before)), 2), round(float(np.median(after)), 2)]}})
            taken[max(0, a - 1):b + 3] = True
            continue
        ev = {"residual": round(float(r1[c]), 3)}
        if c in R.punch:
            ev["punch_scale"] = R.punch[c]
        events.append({"a": c, "b": c, "kind": "hard", "cut": c, "evidence": ev})
        taken[max(0, c - 1):c + 2] = True
    # 3. soft changes: runs of unexplained steps where most of the frame ends up different
    for (s0, e0) in soft_runs(R, n, fps, r1, taken):
        A, B = max(0, s0 - 1), min(n - 1, e0)
        if R(A, B) < 0.3 or coverage(R, A, B) < 0.45:
            continue                                   # an element moved / a light flicker - not a new shot
        if np.median([R.shift.get((i - 1, i), 0.0) for i in range(s0, e0 + 1)]) > 2.5:
            continue                                   # every step is a big camera shift: a pan / whip, not a cut
        a, b = s0, max(s0, e0 - 1)
        kind, ev, curve = classify_soft(g, R, a, b, n)
        if kind in ("dissolve", "wipe"):
            a, b = refine(curve, a, b)
        ev["coverage"] = round(coverage(R, A, B), 2)
        events.append({"a": int(a), "b": int(b), "kind": kind, "evidence": ev})
    events.sort(key=lambda e: e["a"])
    merged = []
    for e in events:
        if merged and e["a"] <= merged[-1]["b"] + 1:
            if (e["b"] - e["a"]) > (merged[-1]["b"] - merged[-1]["a"]):
                merged[-1] = e
            continue
        merged.append(e)
    for e in merged:
        e["a"], e["b"] = int(e["a"]), int(e["b"])
        e["frames"] = e["b"] - e["a"] + 1
    return {"fps": fps, "frames": n, "transitions": merged}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(detect(sys.argv[1]), indent=1))

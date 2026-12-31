#!/usr/bin/env python3
"""reverse-edit / flatten.py - a video of a SCREEN (phone filming a laptop, TV, monitor) -> the film on that screen, flat.

  python scripts/flatten.py REF.mp4 --anchors "14:-27,491,697,483,697,890,-27,903; 310:..." [--ui 14-300] [--size 1280x720]

Run this BEFORE breakdown.py on any filmed screen: hand shake and perspective otherwise pollute every number.
--anchors  frame:x,y of the screen's four corners TL,TR,BR,BL in source pixels (read them off a gridded frame; corners may
           lie outside the picture). Give one per very different camera position.
--ui A-B   frames where a mostly static interface is on the screen: registered by features (most accurate).
Other frames follow the bezel->screen edges (top, bottom, left line fits), gaps are interpolated, the path is smoothed.
Writes REF_flat.mp4 (sound copied), REF_flat.json (quad + method per frame) and REF_flat_check.jpg - OPEN THE CHECK SHEET.
"""
import argparse, json, os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def line(p, w, maxslope):
    p, w = np.array(p, float), np.array(w, float)
    if len(p) < 14: return None
    rng, best = np.random.default_rng(1), (0, None)
    for _ in range(70):
        i, j = rng.choice(len(p), 2, replace=False)
        if abs(p[i, 0] - p[j, 0]) < 50: continue
        m = (p[j, 1] - p[i, 1]) / (p[j, 0] - p[i, 0])
        if abs(m) > maxslope: continue
        ok = np.abs(p[:, 1] - m * (p[:, 0] - p[i, 0]) - p[i, 1]) < 2
        s = (w * ok).sum()
        if s > best[0]: best = (s, ok)
    if best[1] is None or best[1].mean() < .8: return None
    return np.polyfit(p[best[1], 0], p[best[1], 1], 1)


def edges(f, q, aspect):
    """quad from the lit screen's edges, searched round the last quad q; None if top or bottom is unsure"""
    H, W = f.shape[:2]
    g = cv2.GaussianBlur(np.sqrt(f.astype(np.float32) / 255) @ np.array([.6, .3, .1], np.float32), (0, 0), 1.2)
    gy, gx = np.abs(np.gradient(g, axis=0)), np.abs(np.gradient(g, axis=1))
    def horiz(a, b, r=14):
        P, K = [], []
        for x in range(12, W - 12, 8):
            y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]); lo, hi = int(max(1, y - r)), int(min(H - 2, y + r))
            s = gy[lo:hi, x-2:x+3].mean(1); k = int(s.argmax())
            if s[k] > .006: P.append((x, lo + k)); K.append(min(s[k], .05))
        return line(P, K, .13)
    t, b = horiz(q[0], q[1]), horiz(q[3], q[2])
    if t is None or b is None: return None, None
    P, K = [], []
    for y in range(int(q[0][1]) + 14, int(q[3][1]) - 14, 6):
        x = q[0][0] + (q[3][0] - q[0][0]) * (y - q[0][1]) / (q[3][1] - q[0][1]); lo, hi = int(max(1, x - 12)), int(min(W - 2, x + 12))
        if hi - lo < 6: continue
        s = gx[y-2:y+3, lo:hi].mean(0); k = int(s.argmax())
        if s[k] > .006: P.append((y, lo + k)); K.append(min(s[k], .05))
    return (t, b), line(P, K, .15)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--anchors", required=True); ap.add_argument("--ui", default="")
    ap.add_argument("--size", default="1280x720"); ap.add_argument("--smooth", type=float, default=2.5)
    a = ap.parse_args(); OW, OH = map(int, a.size.split("x"))
    anc = {}
    for s in a.anchors.split(";"):
        f, c = s.split(":"); anc[int(f)] = np.array(list(map(float, c.split(",")))).reshape(4, 2)
    ui = [tuple(map(int, r.split("-"))) for r in a.ui.split(",") if r]
    cap = cv2.VideoCapture(a.video); fps = cap.get(5); fr = []
    while True:
        r, f = cap.read()
        if not r: break
        fr.append(cv2.imencode('.jpg', f, [1, 97])[1])                    # compressed: a long ref does not fit in memory raw
    get = lambda i: cv2.imdecode(fr[i], 1)
    n = len(fr); H, W = get(0).shape[:2]; sift = cv2.SIFT_create(2200); feats = {}
    def feat(i):
        q = anc[i] if i in anc else None; g = cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(get(i), cv2.COLOR_BGR2GRAY))
        y0, y1 = int(min(v[:, 1].min() for v in anc.values()) - 30), int(max(v[:, 1].max() for v in anc.values()) + 30)
        m = np.zeros_like(g); m[max(0, y0):y1] = 255
        return sift.detectAndCompute(g, m)
    for i in anc: feats[i] = feat(i)
    Q, how = [None] * n, [""] * n
    for i in range(n):
        if i in anc: Q[i] = anc[i]; how[i] = "anchor"; continue
        if any(x <= i <= y for x, y in ui):
            k = min((j for j in anc if any(x <= j <= y for x, y in ui)), key=lambda j: abs(j - i)); kp, d = feat(i)
            mt = [p[0] for p in cv2.BFMatcher().knnMatch(d, feats[k][1], 2) if len(p) == 2 and p[0].distance < .72 * p[1].distance]
            if len(mt) >= 25:
                s = np.float32([feats[k][0][q.trainIdx].pt for q in mt]); t = np.float32([kp[q.queryIdx].pt for q in mt])
                M, ok = cv2.findHomography(s, t, cv2.RANSAC, 2.0)
                if M is not None and ok.sum() >= 22 and np.ptp(s[ok[:, 0] > 0][:, 0]) > W * .5:
                    Q[i] = cv2.perspectiveTransform(anc[k][None].astype(np.float32), M)[0]; how[i] = "ui"
    # film part: walk out from known quads with the edge fits
    aspect = np.mean([(q[1][0] - q[0][0]) / ((q[3][1] - q[0][1] + q[2][1] - q[1][1]) / 2) for q in anc.values()])
    for order in (range(n), range(n - 1, -1, -1)):
        last = None
        for i in order:
            if Q[i] is not None: last = Q[i]; continue
            if last is None: continue
            tb, L = edges(get(i), last, aspect)
            if tb is None: continue
            t, b = tb
            if L is None: xl0, xl1 = last[0][0], last[3][0]
            else: xl0, xl1 = np.polyval(L, last[0][1]), np.polyval(L, last[3][1])
            y0, y3 = np.polyval(t, xl0), np.polyval(b, xl1); hx = lambda x: np.polyval(b, x) - np.polyval(t, x)
            w = aspect * hx((xl0 + xl1) / 2 + aspect * (y3 - y0) / 2); dx = last[2][0] - last[3][0] - (last[1][0] - last[0][0])
            x1, x2 = xl0 + w - dx / 2, xl1 + w + dx / 2
            q = np.array([[xl0, y0], [x1, np.polyval(t, x1)], [x2, np.polyval(b, x2)], [xl1, y3]])
            if np.abs(q - last).max() < 16: Q[i] = q; how[i] = "edge"; last = q
    known = [i for i in range(n) if Q[i] is not None]; A = np.stack([Q[i] for i in known]).reshape(len(known), 8)
    P = np.stack([np.interp(range(n), known, A[:, k]) for k in range(8)], 1)
    from collections import Counter
    for k in range(8):                                                    # median then gaussian: hand drift is slow
        v = np.pad(P[:, k], 4, mode="edge"); v = np.median(np.lib.stride_tricks.sliding_window_view(v, 9), axis=1)
        P[:, k] = cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float64), (1, 2 * int(3 * a.smooth) + 1), sigmaX=0.01, sigmaY=a.smooth, borderType=cv2.BORDER_REPLICATE)[:, 0]
    base = os.path.splitext(a.video)[0]; ff = os.environ.get("FFMPEG", "ffmpeg")
    p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", str(fps), "-i", "-",
        "-i", a.video, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy", base + "_flat.mp4"], stdin=subprocess.PIPE)
    dst = np.float32([[0, 0], [OW, 0], [OW, OH], [0, OH]]); tiles = []; pick = set(np.linspace(0, n - 1, 20).astype(int))
    for i in range(n):
        o = cv2.warpPerspective(get(i), cv2.getPerspectiveTransform(np.float32(P[i].reshape(4, 2)), dst), (OW, OH), flags=cv2.INTER_CUBIC)
        p.stdin.write(o.tobytes())
        if i in pick:
            s = cv2.resize(o, (400, 225), interpolation=cv2.INTER_AREA); s = (np.sqrt(s / 255.) * 255).astype(np.uint8)
            cv2.putText(s, f"{i} {how[i] or 'interp'}", (6, 18), 0, .5, (0, 255, 255), 1); tiles.append(s)
    p.stdin.close(); p.wait()
    cv2.imwrite(base + "_flat_check.jpg", np.vstack([np.hstack(tiles[k:k+4]) for k in range(0, 20, 4)]), [1, 88])
    json.dump({"fps": fps, "frames": n, "quads": np.round(P, 2).tolist(), "how": how}, open(base + "_flat.json", "w"))
    print(base + "_flat.mp4", dict(Counter(h or "interp" for h in how)))


if __name__ == "__main__": main()

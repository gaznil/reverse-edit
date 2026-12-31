#!/usr/bin/env python3
"""reverse-edit / events.py - the in / move / out inventory: everything that enters, changes, moves or leaves, listed.

  python scripts/events.py REF.mp4            # -> REF_breakdown/events.md, events.json, sheets/events_NN.jpg

Nobody can write down a move they did not notice. This lists them: whole-frame drift is removed, what still differs between
consecutive frames is grouped into blobs, blobs are linked over time, each becomes one event with first/peak/last frame, box,
travel, growth and an ease hint (where in its life it moved most: early = out, late = in, middle = in-out).
Every BIG event must end up in SPEC.md as a move, a part of a named system, or "ignored because ..." (coverage.py checks).
Dense sections (most of the frame alive at once) are reported as ONE entry with a blob count: study those frame by frame.
The kind is a comparison of before/after detail, not understanding: open the sheet row before writing it down.
"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import rlib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--out"); ap.add_argument("--thr", type=float, default=0); ap.add_argument("--max", type=int, default=90)
    a = ap.parse_args(); v = Path(a.video); out = Path(a.out) if a.out else v.parent / f"{v.stem}_breakdown"; (out / "sheets").mkdir(parents=True, exist_ok=True)
    info = rlib.probe(v); fps = info["fps"]; W = 384; H = int(round(W * info["height"] / info["width"])); cap = cv2.VideoCapture(str(v)); F = []
    while True:
        r, f = cap.read()
        if not r: break
        F.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    n = len(F); han = cv2.createHanningWindow((W, H), cv2.CV_32F); gy = lambda i: cv2.cvtColor(F[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
    D, shift = [None], [(0, 0)]; p = gy(0)
    for i in range(1, n):
        g = gy(i); (dx, dy), rsp = cv2.phaseCorrelate(p, g, han); A = F[i-1]
        if rsp > .15 and .15 < abs(dx) + abs(dy) < 40:
            w = cv2.warpAffine(F[i-1], np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
            if cv2.absdiff(w, F[i]).mean() < cv2.absdiff(A, F[i]).mean() * .85: A = w
            else: dx = dy = 0
        else: dx = dy = 0
        D.append(cv2.blur(cv2.absdiff(A, F[i]).max(2), (3, 3))); shift.append((dx, dy)); p = g
    thr = a.thr or max(9, 3.5 * float(np.median([np.percentile(d, 60) for d in D[1:]])))
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); live, done, cover, count = [], [], [0], [0]
    for i in range(1, n):
        m = (D[i] > thr).astype(np.uint8); cover.append(float(m.mean())); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K); nc, lab, st, _ = cv2.connectedComponentsWithStats(m)
        B = [(x, y, x + w, y + h, ar) for x, y, w, h, ar in st[1:] if ar > .0006 * W * H]; count.append(len(B)); used = set()
        dense = cover[-1] > .42
        for t in live:
            x0, y0, x1, y1 = t["box"][-1]; hit = [j for j, b in enumerate(B) if j not in used and b[0] < x1 + 9 and b[2] > x0 - 9 and b[1] < y1 + 9 and b[3] > y0 - 9 and (dense == t["dense"])]
            if hit:
                used.update(hit); bx = [B[j] for j in hit]; b = (min(q[0] for q in bx), min(q[1] for q in bx), max(q[2] for q in bx), max(q[3] for q in bx))
                t["box"].append(b); t["f"].append(i); t["e"].append(float(D[i][b[1]:b[3], b[0]:b[2]].sum())); t["n"].append(len(B))
        for j, b in enumerate(B):
            if j not in used: live.append({"box": [b[:4]], "f": [i], "e": [float(D[i][b[1]:b[3], b[0]:b[2]].sum())], "n": [len(B)], "dense": dense})
        done += [t for t in live if i - t["f"][-1] > 2]; live = [t for t in live if i - t["f"][-1] <= 2]
    done += live; lap = lambda im: float(np.abs(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)).mean()); E = []
    for t in done:
        s, e = t["f"][0], t["f"][-1]
        if e - s < 1 and sum(t["e"]) < 60000: continue
        b = np.array(t["box"]); u = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()); pre, post = F[max(0, s-1)], F[min(n-1, e+1)]; c = lambda im: im[u[1]:u[3], u[0]:u[2]]
        la, lb = lap(c(pre)) + .4, lap(c(post)) + .4; dif = float(cv2.absdiff(c(pre), c(post)).mean()); en = np.array(t["e"]); cum = np.cumsum(en) / en.sum(); mid = float(np.interp(.5, cum, np.linspace(0, 1, len(cum)))) if len(cum) > 3 else .5
        kind = "dense section" if t["dense"] and e - s > fps * .6 else "passes through / blinks" if dif < thr * .6 else "enters" if lb > la * 1.35 else "leaves" if la > lb * 1.35 else "changes / moves"
        c0, c1 = (b[0][:2] + b[0][2:]) / 2, (b[-1][:2] + b[-1][2:]) / 2; wh = lambda q: np.array([q[2] - q[0], q[3] - q[1]], float)
        E.append({"start": int(s), "peak": int(t["f"][int(en.argmax())]), "end": int(e), "span_f": int(e - s + 1), "kind": kind, "box_pct": [round(float(q), 1) for q in (u[0] / W * 100, u[1] / H * 100, (u[2]-u[0]) / W * 100, (u[3]-u[1]) / H * 100)],
                  "travel_pct_w": [round(float((c1 - c0)[0] / W * 100), 1), round(float((c1 - c0)[1] / W * 100), 1)], "grow_x": round(float(wh(b[-1]).max() / max(1, wh(b[0]).max())), 2),
                  "ease_hint": "out" if mid < .4 else "in" if mid > .6 else "in-out/linear", "blobs": int(np.median(t["n"])), "weight": round(float(en.sum()) / 1000)})
    E.sort(key=lambda q: (q["start"], -q["weight"])); top = sorted(E, key=lambda q: -q["weight"])[:a.max]; floor = max(top[0]["weight"] * .002, 25) if top else 0
    for k, q in enumerate(E): q["id"] = f"E{k+1}"; q["big"] = bool(q in top and q["weight"] >= floor)
    big = [q for q in E if q["big"]]; still = [i for i in range(1, n) if cover[i] < .001]
    runs = []
    for i in still:
        if runs and i == runs[-1][1] + 1: runs[-1][1] = i
        else: runs.append([i, i])
    runs = [r for r in runs if r[1] - r[0] >= 5]
    rlib.save_json({"tool": "reverse-edit events.py", "fps": fps, "threshold": round(thr, 1), "events": E, "still_runs": runs, "alive_pct_per_frame": [round(c * 100, 1) for c in cover], "blobs_per_frame": count, "drift_px_of_384": [[round(float(x), 2), round(float(y), 2)] for x, y in shift]}, out / "events.json")
    M = ["# In / move / out inventory (measured; open the sheet before naming a move)", "", f"{len(E)} events, {len(big)} BIG (each must be accounted for in SPEC.md). Boxes = x, y, w, h in % of the frame.", f"dead-still runs (first-last frame): {[tuple(r) for r in runs]}", "",
         "| id | first | peak | last | span f | kind | box % | travel % of width | grows x | ease hint | blobs |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    M += [f"| {q['id']} | {q['start']} | {q['peak']} | {q['end']} | {q['span_f']} | {q['kind']} | {q['box_pct']} | {q['travel_pct_w']} | {q['grow_x']} | {q['ease_hint']} | {q['blobs']} |" for q in big]
    M += ["", "Small ones (check them for sparkle, ticks, blinking carets, counters): " + ", ".join(f"{q['id']} f{q['start']}-{q['end']} {q['kind']} at {q['box_pct'][0]:.0f},{q['box_pct'][1]:.0f}" for q in E if not q["big"])]
    (out / "events.md").write_text("\n".join(M), encoding="utf-8")
    for p in (out / "sheets").glob("events_*.jpg"): p.unlink()
    for pg in range(0, len(big), 12):                                              # one row per event: 8 frames across its life
        R = []
        for q in big[pg:pg+12]:
            fr = np.unique(np.linspace(max(0, q["start"] - 1), min(n - 1, q["end"] + 1), 8).astype(int)); x, y, w, h = [z / 100 for z in q["box_pct"]]; T = []
            for f in list(fr) + [fr[-1]] * (8 - len(fr)):
                im = F[f].copy(); cv2.rectangle(im, (int(x * W), int(y * H)), (int((x + w) * W) - 1, int((y + h) * H) - 1), (80, 255, 80), 1); im = cv2.resize(im, (230, int(230 * H / W)), interpolation=cv2.INTER_AREA); cv2.putText(im, f"{q['id']} f{f}", (4, 13), 0, .4, (0, 255, 255), 1); T.append(im)
            R.append(np.hstack(T))
        cv2.imwrite(str(out / "sheets" / f"events_{pg // 12 + 1:02d}.jpg"), np.vstack(R), [1, 85])
    print(f"{len(E)} events, {len(big)} big, {len(runs)} still runs -> {out / 'events.md'}")


if __name__ == "__main__": main()

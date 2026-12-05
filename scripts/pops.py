"""reverse-edit / pops.py - find things that appear, vanish or jump in ONE frame with no animation.

  python scripts/pops.py VIDEO [--start S --end E]

A grid cell whose picture jumps in a single frame while the frames before and after are still = an element
popped with no in-between frames. Planned hard cuts show too (marked). Run it on every rebuild before showing it.
"""
import argparse
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--gx", type=int, default=6)
    ap.add_argument("--gy", type=int, default=10)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    grids, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok or i / fps > a.end:
            break
        if i / fps >= a.start:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (a.gx * 16, a.gy * 16), interpolation=cv2.INTER_AREA)
            grids.append(g.astype(np.float32).reshape(a.gy, 16, a.gx, 16).mean(axis=(1, 3)))
        i += 1
    d = [np.abs(grids[k + 1] - grids[k]) for k in range(len(grids) - 1)]
    hits = []
    for k in range(1, len(d) - 1):
        jump = (d[k] > 18) & (d[k - 1] < 3) & (d[k + 1] < 3)
        if jump.any():
            frac = jump.sum() / jump.size
            hits.append((round(a.start + (k + 1) / fps, 2), int(jump.sum()), "hard cut?" if frac > 0.6 else "POP"))
    if not hits:
        print("POP CHECK: clean - every change has in-between frames"); return
    print(f"POP CHECK: {sum(h[2]=='POP' for h in hits)} pops, {sum(h[2]!='POP' for h in hits)} full-frame changes")
    for t, n, kind in hits:
        print(f"  {t:7.2f}s  {kind:9}  {n} grid cells")


if __name__ == "__main__":
    main()

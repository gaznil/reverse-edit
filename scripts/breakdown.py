"""reverse-edit / breakdown.py - measure a video before anyone describes it.

  python scripts/breakdown.py VIDEO [--out DIR] [--hook 3]

Writes to DIR (default: <video>_breakdown/):
  measured.json   every number below, each tagged measured / estimated
  measured.md     the same, readable, plus the spec skeleton to fill in
  sheets/hook.jpg        first --hook seconds at 0.25 s steps
  sheets/shots.jpg       one frame per shot (middle)
  sheets/strip_NN.jpg    14 frames in a row around every change (7 before, 7 after)
Numbers: cuts + soft transitions (frame-exact), shot lengths + CV, still share, bursts, longest quiet,
energy map (1 char per 1/12 s), camera per shot (pan %w/s, zoom x, roll deg, shake, parallax hint),
brightness curve, palette per shot (Oklab-ish Lab k-means), sound onsets, cut/sound sync vs chance.
Needs: numpy, opencv-python. ffmpeg optional (sound).
"""
import argparse, math
from pathlib import Path
import numpy as np
import cv2
import rlib
import shots as shots_v2


def KIND_WORDS(e):
    n = e["b"] - e["a"] + 1
    k, ev = e["kind"], e.get("evidence") or {}
    if k == "hard":
        return f"cut (punch-in x{ev['punch_scale']}, same place)" if "punch_scale" in ev else "cut"
    return {"invert": "invert cut (negative frames, then the new shot)", "flash": f"flash (white peak) {n} f",
            "dip": f"dip to black {n} f", "dissolve": f"dissolve {n} f", "wipe": f"wipe {n} f",
            "zoom": f"zoom transition {n} f"}.get(k, f"soft {n} f (other: morph / mask / page - check strip)")

STILL = 1.2      # mean abs diff (0-255, small grey) below this = still frame
HARD = 0.32      # histogram distance for a hard cut (with adaptive check)


def frame_diffs(greys, hists):
    d = np.abs(np.diff(greys.astype(np.int16), axis=0)).mean(axis=(1, 2))
    hd = 0.5 * np.abs(np.diff(hists, axis=0)).sum(axis=1)          # 0..1 histogram distance
    return np.concatenate([[0], d]), np.concatenate([[0], hd])


def find_cuts(d, hd, fps, hists, greys):
    """Hard cuts: one-frame spike far above the local median. Soft: big change spread over 3-20 frames."""
    n = len(d)
    cuts = []
    k = max(4, int(fps / 2))
    for i in range(1, n):
        lo, hi = max(1, i - k), min(n, i + k + 1)
        local = np.median(np.concatenate([hd[lo:i], hd[i + 1:hi]])) if hi - lo > 2 else 0
        if hd[i] > HARD and hd[i] > 4 * local + 0.08 and d[i] > 6:
            if not cuts or i - cuts[-1][0] >= 4:
                cuts.append((i, "hard", 1))
    hard = {c[0] for c in cuts}
    # soft changes: compare frame i-L with i for L frames; big total change, no hard cut inside
    soft = []
    for secs in (0.2, 0.4):                       # windows in time, not frames (fps-independent)
        L = max(3, int(round(secs * fps)))
        for i in range(L, n):
            if any(i - L < c <= i for c in hard) or any(abs(i - s[0]) < L for s in soft):
                continue
            direct = 0.5 * np.abs(hists[i] - hists[i - L]).sum()       # start vs end of the window
            pix = np.abs(greys[i].astype(np.int16) - greys[i - L]).mean()
            steps = hd[i - L + 1:i + 1]
            if direct > 0.3 and pix > 12 and steps.max() < 0.6 * steps.sum():
                c = np.cumsum(steps)
                mid = i - L + 1 + int(np.searchsorted(c, c[-1] / 2))
                # a cut followed by a fast animated settle is ONE change, not a cut + a soft change
                if any(abs(mid - h) <= L + int(0.15 * fps) for h in hard):
                    continue
                soft.append((mid, "soft", L))
    allc = sorted(cuts + soft)
    merged = []
    for c in allc:
        if merged and c[0] - merged[-1][0] < 4:
            continue
        merged.append(c)
    return merged


def transition_kind(luma, i, span):
    """Name a change from the brightness path around it (estimated)."""
    a, b = max(0, i - span - 2), min(len(luma) - 1, i + span + 2)
    seg = luma[a:b + 1]
    if len(seg) < 3:
        return "cut"
    lo, hi, a0, a1 = seg.min(), seg.max(), seg[0], seg[-1]
    if hi > max(a0, a1) + 60 and hi > 200:
        return "flash (white peak, returns)"
    if lo < min(a0, a1) - 50 and lo < 25:
        return "dip to black"
    if abs(a1 - a0) > 90:
        return "cut + brightness flip (" + ("dark->light" if a1 > a0 else "light->dark") + ", invert?)"
    return "cut" if span == 1 else f"soft ~{span} f (dissolve / wipe / morph - check strip)"


def cam_indices(start, end, fps):
    step = max(1, int(round(fps / 10)))
    return list(range(start, end, step))


def camera(frames, start, end, fps):
    """Global motion per shot from ORB + RANSAC similarity. Returns pan %w/s, zoom x, roll deg, shake, parallax hint."""
    idx = cam_indices(start, end, fps)
    if len(idx) < 3:
        return None
    orb = cv2.ORB_create(600)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    tx = ty = rot = 0.0
    logs = 0.0
    per, inl = [], []
    tried = 0
    prev = None
    for i in idx:
        f = frames.get(i)
        if f is None:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(g, None)
        if prev is not None and des is not None and prev[1] is not None and len(kp) > 12 and len(prev[0]) > 12:
            m = bf.match(prev[1], des)
            if len(m) >= 10:
                p0 = np.float32([prev[0][x.queryIdx].pt for x in m])
                p1 = np.float32([kp[x.trainIdx].pt for x in m])
                A, mask = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and int(mask.sum()) >= 15:
                    s = math.hypot(A[0, 0], A[1, 0])
                    r = math.degrees(math.atan2(A[1, 0], A[0, 0]))
                    # a real camera cannot jump this much in 1/10 s - those are tracking errors, drop them
                    if abs(math.log(max(s, 1e-6))) < 0.12 and abs(r) < 6 and float(mask.mean()) > 0.3:
                        per.append((A[0, 2], A[1, 2], math.log(max(s, 1e-6)), r))
                        inl.append(float(mask.mean()))
                    tried += 1
                elif A is not None:
                    tried += 1
        prev = (kp, des)
    if len(per) < 3 or len(per) < 0.6 * max(tried, 1):
        return {"note": "too dark / too little texture to track - not recoverable"}
    a = np.array(per)
    dur = (end - start) / fps
    W = 320
    pan_x = -a[:, 0].sum() / W * 100 / max(dur, 1e-6)
    pan_y = -a[:, 1].sum() / W * 100 / max(dur, 1e-6)
    zoom = math.exp(a[:, 2].sum())
    roll = a[:, 3].sum()
    # shake = high-frequency part of the per-step translation
    jx = a[:, 0] - np.convolve(a[:, 0], np.ones(3) / 3, mode="same")
    jy = a[:, 1] - np.convolve(a[:, 1], np.ones(3) / 3, mode="same")
    shake = float(np.sqrt((jx ** 2 + jy ** 2).mean()) / W * 100)
    moving = abs(pan_x) > 2 or abs(pan_y) > 2 or abs(zoom - 1) > 0.03
    parallax = None
    if moving:
        parallax = "likely (low fit - depth moves: push-in / dolly / orbit)" if np.mean(inl) < 0.55 \
            else "unlikely (fits one plane: digital zoom / pan of a flat layer)"
    label = []
    if abs(zoom - 1) > 0.03:
        label.append(("push in" if zoom > 1 else "pull out") + f" x{zoom:.2f}")
    if abs(pan_x) > 2:
        label.append(f"pan {'left' if pan_x < 0 else 'right'} {abs(pan_x):.0f}%w/s")
    if abs(pan_y) > 2:
        label.append(f"tilt {'up' if pan_y < 0 else 'down'} {abs(pan_y):.0f}%w/s")
    if abs(roll) > 1.5:
        label.append(f"roll {roll:+.1f} deg")
    if shake > 0.4:
        label.append(f"shake {shake:.1f}%")
    return {"label": ", ".join(label) or "locked off", "pan_x_pct_w_s": round(pan_x, 1),
            "pan_y_pct_w_s": round(pan_y, 1), "zoom": round(zoom, 3), "roll_deg": round(roll, 2),
            "shake_pct": round(shake, 2), "parallax": parallax, "fit": round(float(np.mean(inl)), 2),
            "tag": "estimated (OpenCV RANSAC; zoom vs push-in from fit quality - confirm on strip)"}


def palette(frame, k=5):
    lab = cv2.cvtColor(cv2.resize(frame, (80, int(80 * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2LAB)
    px = lab.reshape(-1, 3).astype(np.float32)
    _, lbl, cen = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3,
                             cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.flatten(), minlength=k) / len(lbl)
    bgr = cv2.cvtColor(cen.reshape(1, k, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)[0]
    order = np.argsort(-share)
    return [{"hex": "#%02x%02x%02x" % (int(bgr[i][2]), int(bgr[i][1]), int(bgr[i][0])), "share": round(float(share[i]), 2)}
            for i in order]


def energy_map(d, cut_frames, fps):
    step = fps / 12
    chars = []
    for b in range(int(len(d) / step)):
        a, z = int(b * step), int((b + 1) * step)
        if any(a <= c < z for c in cut_frames):
            chars.append("|")
            continue
        m = d[a:z].mean() if z > a else 0
        chars.append(" " if m < STILL else "." if m < 4 else ":" if m < 10 else "#")
    return "".join(chars)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--hook", type=float, default=3.0)
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    v = Path(a.video)
    out = Path(a.out) if a.out else v.with_name(v.stem + "_breakdown")
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    info = rlib.probe(v)
    fps = info["fps"]
    print(f"reading {v.name}: {info['width']}x{info['height']} {fps} fps {info['duration']} s")
    greys, hists, luma = rlib.read_small(v)
    n = len(greys)
    info["frames"] = n
    d, hd = frame_diffs(greys, hists)
    # motion per 1/30 s, so still / energy thresholds mean the same at any fps: compare frames 1/30 s apart.
    # (was d * 30/fps: that HALVED motion at 60 fps - a 60 fps rebuild read 81% still when it was 10%. Fixed 5 Dec 2026.)
    st = max(1, int(round(fps / 30.0)))
    if st > 1:
        g = greys.astype(np.int16)
        dn = np.concatenate([np.zeros(st), np.abs(g[st:] - g[:-st]).mean(axis=(1, 2))])
    else:
        dn = d * (30.0 / fps)
    # shots.py v2: motion-compensated, kinds tested by models; beat TransNetV2 on the bench (bench/RESULTS.md)
    det = shots_v2.detect(v)["transitions"]
    changes = [((e["cut"] if e.get("cut") is not None else (e["a"] + e["b"] + 1) // 2),
                "hard" if e["a"] == e["b"] else "soft", e["b"] - e["a"] + 1) for e in det]
    kinds = {c[0]: e for c, e in zip(changes, det)}
    cut_frames = [c[0] for c in changes]
    bounds = [0] + cut_frames + [n]
    shots = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 1:
            continue
        shots.append({"start_f": s, "end_f": e - 1, "frames": e - s, "start_s": round(s / fps, 3),
                      "len_s": round((e - s) / fps, 3)})
    lens = np.array([s["frames"] for s in shots], float)
    still = float((dn[1:] < STILL).mean())
    # bursts: >= 3 changes (cuts or big in-shot pops) inside 1.5 s
    pops = [i for i in range(2, n - 1) if d[i] > 12 and d[i - 1] < 3 and d[i + 1] < 3 and i not in cut_frames]
    events = sorted(cut_frames + pops)
    win = int(1.5 * fps)
    bursts, i = [], 0
    while i < len(events):
        j = i
        while j + 1 < len(events) and events[j + 1] - events[i] <= win:
            j += 1
        if j - i + 1 >= 3:
            bursts.append(round(events[i] / fps, 2))
            i = j + 1
        else:
            i += 1
    quiet, run, best = 0, 0, (0, 0)
    for k in range(1, n):
        run = run + 1 if dn[k] < STILL else 0
        if run > best[0]:
            best = (run, k - run + 1)
    numbers = {
        "cuts_total": len([c for c in changes if c[1] == "hard"]),
        "soft_changes": len([c for c in changes if c[1] == "soft"]),
        "cuts_per_min": round(len(changes) / max(info["duration"], 1e-6) * 60, 1),
        "shot_len_median_s": round(float(np.median(lens)) / fps, 2) if len(lens) else None,
        "shot_len_cv": round(float(lens.std() / lens.mean()), 2) if len(lens) > 1 else None,
        "shot_len_range_x": round(float(lens.max() / max(lens.min(), 1)), 1) if len(lens) > 1 else None,
        "hook_cut_rate_vs_body": None,
        "still_share": round(still, 2),
        "in_shot_pops": len(pops),
        "builds_per_shot": round(len(pops) / max(len(shots), 1), 1),
        "bursts_at_s": bursts,
        "longest_still_s": round(best[0] / fps, 2), "longest_still_at_s": round(best[1] / fps, 2),
        "tag": "measured",
    }
    hook_f = int(a.hook * fps)
    hc = len([c for c in cut_frames if c < hook_f])
    bc = len([c for c in cut_frames if c >= hook_f])
    if n > hook_f and bc:
        numbers["hook_cut_rate_vs_body"] = round((hc / a.hook) / (bc / ((n - hook_f) / fps)), 2)
    print(f"{len(changes)} changes, {len(shots)} shots - measuring camera + colour per shot")
    need = {(s["start_f"] + s["end_f"]) // 2 for s in shots}
    for s in shots:
        if s["frames"] >= 6:
            need |= set(cam_indices(s["start_f"], s["end_f"] + 1, fps))
    frames = rlib.grab(v, need, width=320)          # one pass over the video for camera + colour
    for s in shots:
        s["camera"] = camera(frames, s["start_f"], s["end_f"] + 1, fps) if s["frames"] >= 6 else None
        f = frames.get((s["start_f"] + s["end_f"]) // 2)
        s["palette"] = palette(f) if f is not None else None
        s["brightness"] = round(float(luma[s["start_f"]:s["end_f"] + 1].mean()), 1)
    trans = []
    for (i, kind, span) in changes:
        e = kinds[i]
        trans.append({"frame": i, "t": round(i / fps, 3), "kind": KIND_WORDS(e), "first_f": e["a"], "last_f": e["b"],
                      "span_f": span, "evidence": e.get("evidence"),
                      "tag": "measured frames; kind measured by model test (shots.py) - still open its strip"})
    # sound
    sound = {"available": False}
    y = rlib.audio_mono(v)
    if y is not None and len(y) > 4096:
        allons, db, hop_s = rlib.onsets(y)
        # only STRONG hits count for sync (music has soft onsets everywhere, which makes any cut look synced)
        cut_at = np.percentile([st for _, st in allons], 70) if allons else 0
        ons = [t for t, st in allons if st >= cut_at]
        tol = 3 / fps
        hit, lead = 0, []
        for t in trans:
            near = [o for o in ons if abs(o - t["t"]) <= tol]
            if near:
                hit += 1
                o = min(near, key=lambda o: abs(o - t["t"]))
                lead.append(round((t["t"] - o) * fps, 1))
                t["sound_onset_s"] = o
        # chance = share of the timeline within +-tol of a strong onset (what a random cut would hit)
        grid = np.arange(0, info["duration"], 1 / fps)
        oa = np.array(ons) if ons else np.array([-99.0])
        chance = float(np.mean(np.min(np.abs(grid[:, None] - oa[None, :]), axis=1) <= tol)) if len(grid) else 0
        dbs = db[::max(1, int(0.1 / hop_s))]
        sound = {"available": True, "onsets": len(allons), "strong_onsets": len(ons),
                 "onsets_per_s": round(len(allons) / info["duration"], 2),
                 "changes_on_a_sound": f"{hit}/{len(trans)}",
                 "chance_rate": round(chance, 2),
                 "sync_is_real": bool(trans) and hit / len(trans) > chance + 0.2,
                 "sound_leads_picture_by_f_median": float(np.median(lead)) if lead else None,
                 "rms_db_per_0.1s": [round(float(x), 1) for x in dbs],
                 "onset_times_s": ons,
                 "tag": "measured (spectral flux on the full mix, strongest 30% for sync; split stems first for SFX-only cues)"}
    lum = [round(float(x), 1) for x in luma[::max(1, int(fps / 10))]]
    emap = energy_map(dn, cut_frames, fps)
    result = {"tool": "reverse-edit breakdown.py", "video": v.name, "probe": info, "numbers": numbers,
              "transitions": trans, "shots": shots, "sound": sound, "energy_map": emap,
              "energy_legend": "1 char = 1/12 s: ' ' still  . low  : mid  # high  | change",
              "brightness_per_0.1s": lum,
              "motion_per_frame": [round(float(x), 2) for x in dn]}
    rlib.save_json(result, out / "measured.json")
    if not a.no_sheets:
        make_sheets(v, out / "sheets", fps, n, shots, trans, a.hook)
    write_md(result, out / "measured.md")
    print(f"done -> {out}")


def make_sheets(v, sd, fps, n, shots, trans, hook):
    hk = [int(t * fps) for t in np.arange(0, min(hook, n / fps), 0.25)]
    mids = [(s["start_f"] + s["end_f"]) // 2 for s in shots]
    strip_idx = {}
    for k, t in enumerate(trans):
        strip_idx[k] = [i for i in range(t["frame"] - 7, t["frame"] + 7) if 0 <= i < n]
    allidx = set(hk) | set(mids) | {i for l in strip_idx.values() for i in l}
    fr = rlib.grab(v, allidx, width=360)
    rlib.sheet([fr[i] for i in hk if i in fr], [f"{i/fps:.2f}s f{i}" for i in hk if i in fr], 6, sd / "hook.jpg")
    rlib.sheet([fr[i] for i in mids if i in fr],
               [f"#{k+1} {s['start_s']}s {s['len_s']}s" for k, (i, s) in enumerate(zip(mids, shots)) if i in fr],
               6, sd / "shots.jpg")
    for k, idx in strip_idx.items():
        rlib.sheet([fr[i] for i in idx if i in fr],
                   [("> " if i == trans[k]["frame"] else "") + f"f{i}" for i in idx if i in fr],
                   7, sd / f"strip_{k+1:02d}.jpg", cell_w=160)


def write_md(r, path):
    p, nb, s = r["probe"], r["numbers"], r["sound"]
    L = [f"# Breakdown: {r['video']}", "",
         f"{p['width']}x{p['height']}, {p['fps']} fps, {p['frames']} frames, {p['duration']} s", "",
         "Tags: **measured** = counted from pixels/samples. **estimated** = inferred, confirm on a strip. "
         "Anything else you write must say **seen** (from sheets) or **not recoverable**.", "",
         "## Reference numbers (measured)", "",
         f"- changes: {nb['cuts_total']} hard + {nb['soft_changes']} soft = {nb['cuts_per_min']}/min",
         f"- shot length: median {nb['shot_len_median_s']} s, CV {nb['shot_len_cv']} (< 0.25 = metronome), "
         f"longest/shortest x{nb['shot_len_range_x']}",
         f"- hook cut rate vs body: x{nb['hook_cut_rate_vs_body']}",
         f"- still share: {int(nb['still_share']*100)}%  longest still: {nb['longest_still_s']} s at {nb['longest_still_at_s']} s",
         f"- in-shot pops (builds): {nb['in_shot_pops']} ({nb['builds_per_shot']}/shot) - perceived pace = cuts + builds",
         f"- bursts (>=3 changes in 1.5 s) at: {nb['bursts_at_s'] or 'none'}", "",
         "## Energy map (1 char = 1/12 s)", "", "```", r["energy_map"], "```", "",
         "## Changes", "", "| # | frame | time | kind (model-tested, open the strip) | sound onset |", "|---|---|---|---|---|"]
    for k, t in enumerate(r["transitions"]):
        L.append(f"| {k+1} | {t['frame']} | {t['t']} | {t['kind']} | {t.get('sound_onset_s', '-')} |")
    L += ["", "## Shots", "", "| # | start | len | camera (estimated) | brightness | palette |", "|---|---|---|---|---|---|"]
    for k, sh in enumerate(r["shots"]):
        cam = (sh.get("camera") or {}).get("label") or (sh.get("camera") or {}).get("note") or "-"
        if sh.get("camera") and sh["camera"].get("parallax"):
            cam += f"; parallax {sh['camera']['parallax'].split(' ')[0]}"
        pal = " ".join(c["hex"] for c in (sh.get("palette") or [])[:4])
        L.append(f"| {k+1} | {sh['start_s']} | {sh['len_s']} | {cam} | {sh['brightness']} | {pal} |")
    L += ["", "## Sound", ""]
    if s.get("available"):
        L += [f"- onsets: {s['onsets']} ({s['onsets_per_s']}/s), strong: {s['strong_onsets']}",
              f"- changes landing on a strong sound (+-3 f): {s['changes_on_a_sound']} vs chance {int(s['chance_rate']*100)}% "
              f"-> sync is {'REAL' if s['sync_is_real'] else 'NOT proven'}",
              f"- sound leads picture by {s['sound_leads_picture_by_f_median']} f (median)"]
    else:
        L.append("- no audio (or no ffmpeg found) - sound not measured")
    L += ["", "## Now fill the spec (see references/spec.md)", "",
          "Open sheets/hook.jpg, sheets/shots.jpg and every sheets/strip_NN.jpg. "
          "Never judge motion from the shots sheet - only from strips and curve.py."]
    Path(path).write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

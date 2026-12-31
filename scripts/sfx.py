#!/usr/bin/env python3
"""reverse-edit / sfx.py - every sound in the reference: when, what it is like, how loud, how long, tied to which picture move.

  python scripts/sfx.py REF.mp4 [--stem no_vocals.wav] [--bpm 125]     # -> REF_breakdown/sound.md, sound.json, sound.png

Reads REF_breakdown/events.json and measured.json when they exist (run events.py + breakdown.py first) to tie each sound to a move.
Measured per sound: attack frame, level over the 400 ms before it, decay to -30 dB, brightness (centroid), band shares,
stable pitch or not, brightness sweep, stereo side. "like" is a LABEL GUESS from those numbers - listen before trusting it.
"music?" = nearly the same sound also sits one beat / one bar away, so it is probably the track, not an effect.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import rlib
SR, N, HOP = 44100, 2048, 256


def stereo(path):
    import subprocess
    raw = subprocess.run([rlib.find_ffmpeg() or "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.float32) / 32768 if raw else None


def spec(x):
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, N // 2), N)[::HOP]; w = np.hanning(N).astype(np.float32)
    return np.concatenate([np.abs(np.fft.rfft(fr[i:i+2000] * w, axis=1)).astype(np.float32) for i in range(0, len(fr), 2000)])


def like(d):
    b, dur, cen = d["bands"], d["decay_ms"], d["centroid_hz"]
    if d["swell_ms"] > 350: return "riser / swell" if d["sweep"] >= 0 else "reverse swell"
    if d["pitched"] and dur > 180 and cen > 900: return "chime / tone"
    if b[0] > .55: return "sub hit / kick" if dur < 350 else "boom"
    if dur >= 170 and cen > 900 and d["swell_ms"] > 60: return "whoosh / air"
    if dur < 70: return "tick" if cen > 3500 else "click / tap"
    if dur < 170: return "click / tap" if cen > 1500 else "thud / knock"
    return "impact with tail" if b[0] + b[1] > .5 else "noise burst / sweep"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--stem"); ap.add_argument("--bpm", type=float); ap.add_argument("--out")
    a = ap.parse_args(); v = Path(a.video); out = Path(a.out) if a.out else v.parent / f"{v.stem}_breakdown"; out.mkdir(exist_ok=True)
    fps = rlib.probe(v)["fps"]; y = stereo(a.stem or v)
    if y is None: sys.exit("no sound in this file (or no ffmpeg) - write 'no sound' in the spec")
    S = spec(y.mean(1)); hz = np.fft.rfftfreq(N, 1 / SR); ht = HOP / SR; P = S ** 2
    db = 10 * np.log10(P.sum(1) + 1e-9); logS = np.log1p(20 * S)
    flux = np.concatenate([[0], np.maximum(0, np.diff(logS, axis=0)).sum(1)])
    k = 34; loc = np.array([np.median(flux[max(0, i-k):i+k]) for i in range(len(flux))]); spread = np.median(np.abs(flux - loc)) + 1e-9
    pk = [i for i in range(2, len(flux) - 2) if flux[i] == flux[i-2:i+3].max() and flux[i] > loc[i] + 5 * spread]
    on = []
    for p in pk:
        if on and (p - on[-1]) * ht < .045:
            if flux[p] > flux[on[-1]]: on[-1] = p
        else: on.append(p)
    # tempo from the flux autocorrelation, 70-180 bpm
    f0 = flux - loc; f0 = np.maximum(f0, 0); ac = np.correlate(f0, f0, "full")[len(f0)-1:]
    lags = np.arange(int(60 / 180 / ht), int(60 / 70 / ht)); sc = ac[lags] + .5 * ac[np.minimum(2 * lags, len(ac)-1)]
    bpm = a.bpm or 60 / (lags[int(sc.argmax())] * ht); beat = 60 / bpm; conf = float(sc.max() / (np.median(sc) + 1e-9))
    phase = max(np.arange(0, beat, .004), key=lambda q: f0[np.clip(((np.arange(q, len(y) / SR, beat)) / ht).astype(int), 0, len(f0)-1)].sum())
    bd = [(0, 120), (120, 500), (500, 2000), (2000, 6000), (6000, 22050)]; idx = [np.where((hz >= l) & (hz < h))[0] for l, h in bd]
    def patch(i): return logS[max(0, i):i + 12].mean(0)
    rows = []
    for n, i in enumerate(on):
        nxt = on[n+1] if n + 1 < len(on) else len(db); pre = slice(max(0, i - int(.4 / ht)), max(1, i - 3))
        base = np.median(P[pre], 0) if i > 4 else np.zeros(P.shape[1]); ev = np.maximum(P[i:i+int(1.2 / ht)] - base, 0)
        e = ev.sum(1); pi = int(e[:max(2, min(len(e), 14))].argmax()); peak = e[pi] + 1e-12; ed = 10 * np.log10(e / peak + 1e-9)
        lim = min(len(ed), max(pi + 4, nxt - i)); below = np.where(ed[pi:lim] < -30)[0]; buried = len(below) == 0; dec = (below[0] if len(below) else pi + int(ed[pi:lim].argmin()) - pi) * ht * 1000
        sp = ev[max(0, pi-2):pi+4].sum(0) + 1e-12; bands = [round(float(sp[j].sum() / sp.sum()), 2) for j in idx]; cen = float((sp * hz).sum() / sp.sum())
        # swell: how long the level had been climbing into this onset
        j = i; run = cv2.blur(db.reshape(-1, 1).astype(np.float32), (1, 9))[:, 0]
        while j > 1 and run[j-6 if j > 6 else 0] < run[j] - .25 and i - j < 260: j -= 6
        sw = (i - j) * ht * 1000
        l = ev[pi:pi+10]; t = ev[pi+10:pi+30]; c = lambda q: float((q.sum(0) * hz).sum() / (q.sum() + 1e-12)); sweep = np.sign(c(t) - c(l)) if len(t) > 5 and t.sum() > 0 else 0
        late = ev[pi+8:pi+30].sum(0) if len(ev) > pi + 12 else sp; q = late[(hz > 200) & (hz < 8000)]; pitched = bool(q.max() > 40 * (np.median(q) + 1e-12) and q.max() > .16 * q.sum())
        A = patch(i); A = A - A.mean(); rep = 0
        for m in (1, 2, 4, 8):
            for sgn in (-1, 1):
                z = i + int(round(sgn * m * beat / ht))
                for o in (-3, 0, 3):
                    if 0 <= z + o < len(S) - 12:
                        B = patch(z + o); B = B - B.mean(); rep = max(rep, float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9)))
        s0 = int(i * HOP); L = np.sqrt((y[s0:s0+4000] ** 2).mean(0) + 1e-10); pan = float((L[1] - L[0]) / (L[1] + L[0]))
        d = {"id": f"S{n+1}", "t": round(i * ht, 3), "frame": round(i * ht * fps, 1), "over_bed_db": round(float(10 * np.log10(P[i:i+8].sum(1).max() / (np.median(P[pre].sum(1)) + 1e-9) + 1e-9)), 1) if i > 4 else 0,
             "level_db": round(float(db[i:i+8].max() - db.max()), 1), "decay_ms": round(float(dec)), "decay_buried": bool(buried), "centroid_hz": round(cen), "bands": bands, "pitched": pitched,
             "sweep": int(sweep), "swell_ms": round(float(sw)), "pan": round(pan, 2), "beat": round((i * ht - phase) / beat, 2), "repeat": round(rep, 2)}
        d["like"] = like(d); d["music"] = bool(rep > .93 and (bands[0] + bands[1] > .45 or pitched)); rows.append(d)
    # runs: the same kind of short sound at an even gap = typing, ticks, counters
    runs, k0 = [], 0
    short = [r for r in rows if r["bands"][0] < .4 and not r["music"]]
    while k0 < len(short) - 3:
        k1, g0 = k0 + 1, short[k0+1]["t"] - short[k0]["t"]
        while k1 < len(short) and abs(short[k1]["t"] - short[k1-1]["t"] - g0) < .022 and g0 < .36 and abs(np.log(short[k1]["centroid_hz"] / short[k0]["centroid_hz"])) < .8: k1 += 1
        if k1 - k0 >= 4: runs.append({"from": short[k0]["id"], "to": short[k1-1]["id"], "count": k1 - k0, "first_f": short[k0]["frame"], "last_f": short[k1-1]["frame"], "gap_f": round((short[k1-1]["t"] - short[k0]["t"]) / (k1 - k0 - 1) * fps, 2)}); k0 = k1
        else: k0 += 1
    strong = np.percentile([r["over_bed_db"] for r in rows], 60) if rows else 0
    for r in rows: r["big"] = bool(r["over_bed_db"] >= max(6, strong) and not r["music"]) or r["over_bed_db"] >= 14
    ev = json.loads((out / "events.json").read_text())["events"] if (out / "events.json").exists() else []
    ch = json.loads((out / "measured.json").read_text())["transitions"] if (out / "measured.json").exists() else []
    for r in rows:
        c = [(abs(r["frame"] - f), f, nm) for nm, f in [(f"change f{t['frame']}", t["frame"]) for t in ch] + [(f"{e['id']} {e['kind']} {w}", e[w]) for e in ev for w in ("start", "peak", "end")] if abs(r["frame"] - f) <= 4]
        r["with"] = "; ".join(f"{x[2]} ({x[1] - r['frame']:+.0f}f)" for x in sorted(c)[:2])
    sec = [round(float(db[int(t / ht):int((t + .5) / ht)].mean() - db.max()), 1) for t in np.arange(0, len(y) / SR - .25, .5)]
    q = [t * .5 for t in range(1, len(sec)) if sec[t] < np.median(sec) - 7]
    rlib.save_json({"tool": "reverse-edit sfx.py", "fps": fps, "bpm": round(float(bpm), 2), "bpm_confidence": round(conf, 2), "beat_zero_s": round(float(phase), 3), "level_per_half_s": sec, "quiet_s": q, "runs": runs, "sounds": rows}, out / "sound.json")
    M = ["# Sound map (measured; 'like' is a guess - listen)", "", f"tempo {bpm:.1f} bpm (confidence {conf:.1f}x the median lag{', WEAK' if conf < 2 else ''}), beat zero {phase:.3f} s = every {beat * fps:.2f} f",
         f"level per 0.5 s (dB under the peak): {sec}", f"quiet stretches (s): {q}", f"even runs (typing, ticks, counters): {runs}", f"{len(rows)} sounds, {sum(r['big'] for r in rows)} BIG (must be in the spec), {sum(r['music'] for r in rows)} probably the music", "",
         "| id | frame | t | like | over bed dB | decay ms | bright Hz | sub/low/mid/high/air | pitched | beat | music? | BIG | with the picture |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows: M.append(f"| {r['id']} | {r['frame']} | {r['t']} | {r['like']} | {r['over_bed_db']} | {r['decay_ms']}{'+' if r['decay_buried'] else ''} | {r['centroid_hz']} | {'/'.join(map(str, r['bands']))} | {'yes' if r['pitched'] else ''} | {r['beat']} | {'yes' if r['music'] else ''} | {'BIG' if r['big'] else ''} | {r['with']} |")
    (out / "sound.md").write_text("\n".join(M), encoding="utf-8")
    # spectrogram with every BIG sound marked: rows of 10 s
    mel = np.geomspace(40, 16000, 150); col = np.searchsorted(hz, mel); G = np.log1p(200 * S[:, col]); G = (255 * np.clip(G / np.percentile(G, 99.7), 0, 1)).astype(np.uint8)
    rowsim = []
    for t0 in np.arange(0, len(y) / SR, 10):
        g = G[int(t0 / ht):int((t0 + 10) / ht)].T[::-1]; g = np.pad(g, ((0, 0), (0, max(0, int(10 / ht) - g.shape[1])))); im = cv2.applyColorMap(cv2.resize(g, (1600, 170), interpolation=cv2.INTER_AREA), cv2.COLORMAP_MAGMA)
        im = np.vstack([np.full((26, 1600, 3), 18, np.uint8), im])
        for s in range(11): cv2.putText(im, f"{t0+s:.0f}s", (int(s * 160) + 2, 192), 0, .35, (200, 200, 200), 1)
        for n, r in enumerate(x for x in rows if x["big"] and t0 <= x["t"] < t0 + 10):
            X = int((r["t"] - t0) * 160); cv2.line(im, (X, 22), (X, 40), (90, 255, 90), 1); cv2.putText(im, r["id"], (X - 8, 10 + 11 * (n % 2)), 0, .33, (90, 255, 90), 1)
        rowsim.append(im)
    cv2.imwrite(str(out / "sound.png"), np.vstack(rowsim)); print(f"{len(rows)} sounds, {sum(r['big'] for r in rows)} big, {bpm:.1f} bpm x{conf:.1f} -> {out / 'sound.md'}")


if __name__ == "__main__": main()

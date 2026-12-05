"""Make benchmark videos with KNOWN answers (ground truth in truth.json).

  python bench/make_bench.py [--out bench/data] [--seed 7] [--fps 30]

Two suites, each written clean (crf 16) and as an Instagram-like copy (downscaled, crf 30, upscaled back):
  shots/   edits with known hard cuts, dissolves, wipes, flashes, dips to black, invert cuts, zoom transitions,
           push-in jump cuts, plus in-shot distractors (fast camera pans, elements flying in, a light flicker)
  motion/  one element (card or word) animating with a known GSAP ease on x / y / scale / opacity / rotate,
           on flat and on busy photo-like backgrounds, with and without a camera move on top

Truth is stored in the element's WORLD coordinates (the background's), the way REM and element.py report it,
plus the element's screen-space centre per frame (what a perfect mask would give) for the REM-ceiling run.
"""
import argparse, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rlib  # noqa: E402
from curve import EASES  # noqa: E402

W, H = 540, 960


def ease_fn(name):
    if name.startswith("back.out("):
        c = float(name[9:-1])
        return lambda t: 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2
    return EASES[name][0]


# ---------- backgrounds ----------
def busy_canvas(rng, scale=2.0):
    """Photo-like texture: multi-octave noise in a random palette + shapes + text lines. 2x the frame for camera room."""
    cw, ch = int(W * scale), int(H * scale)
    acc = np.zeros((ch, cw), np.float32)
    for octv, amp in ((8, 1.0), (24, 0.5), (80, 0.25), (240, 0.12)):
        small = rng.random((max(2, ch // (ch // octv)), max(2, cw // (ch // octv)))).astype(np.float32)
        acc += amp * cv2.resize(small, (cw, ch), interpolation=cv2.INTER_CUBIC)
    acc = (acc - acc.min()) / (np.ptp(acc) + 1e-6)
    c0, c1 = rng.integers(20, 235, 3), rng.integers(20, 235, 3)
    img = (c0[None, None] * (1 - acc[..., None]) + c1[None, None] * acc[..., None]).astype(np.uint8)
    for _ in range(int(rng.integers(25, 50))):
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, cw)), int(rng.integers(0, ch))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(10, 120)), col, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 260)), y + int(rng.integers(10, 160))), col, -1)
    for _ in range(int(rng.integers(6, 14))):
        cv2.putText(img, "".join(rng.choice(list("ABCDEFGHKLMNPRSTUVWXYZ0123456789 "), 10)),
                    (int(rng.integers(0, cw - 300)), int(rng.integers(40, ch))), cv2.FONT_HERSHEY_DUPLEX,
                    float(rng.uniform(0.8, 2.2)), tuple(int(v) for v in rng.integers(0, 255, 3)), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (3, 3), 0)


def flat_canvas(rng, scale=2.0):
    cw, ch = int(W * scale), int(H * scale)
    c0, c1 = rng.integers(15, 240, 3).astype(np.float32), rng.integers(15, 240, 3).astype(np.float32)
    g = np.linspace(0, 1, ch, dtype=np.float32)[:, None, None]
    c1 = c0 + (c1 - c0) * 0.25                                   # gentle gradient only
    return np.broadcast_to(c0 * (1 - g) + c1 * g, (ch, cw, 3)).astype(np.uint8).copy()


def sprite(rng, kind):
    """RGBA element: a card with a label, or a bold word."""
    if kind == "card":
        w, h = int(rng.integers(170, 280)), int(rng.integers(80, 140))
        img = np.zeros((h, w, 4), np.uint8)
        col = tuple(int(v) for v in rng.integers(30, 255, 3)) + (255,)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, -1)
        cv2.rectangle(img, (6, 6), (w - 7, h - 7), (255, 255, 255, 255), 3)
        cv2.putText(img, "CARD %d" % rng.integers(10, 99), (16, h // 2 + 12), cv2.FONT_HERSHEY_DUPLEX, 1.1,
                    (20, 20, 20, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (w - 30, 28), 14, (250, 250, 250, 255), -1, cv2.LINE_AA)
        return img
    word = str(rng.choice(["MOTION", "LAUNCH", "STYLE", "TIMING", "REEL"]))
    (tw, th), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_TRIPLEX, 2.2, 6)
    img = np.zeros((th + 30, tw + 20, 4), np.uint8)
    col = tuple(int(v) for v in rng.integers(0, 256, 3))
    cv2.putText(img, word, (10, th + 10), cv2.FONT_HERSHEY_TRIPLEX, 2.2, (0, 0, 0, 255), 12, cv2.LINE_AA)
    cv2.putText(img, word, (10, th + 10), cv2.FONT_HERSHEY_TRIPLEX, 2.2, col + (255,), 6, cv2.LINE_AA)
    return img


# ---------- geometry ----------
def sim(s, rot_deg, tx, ty, cx=0.0, cy=0.0):
    """2x3 similarity: scale s and rotate about (cx, cy), then translate."""
    a = math.radians(rot_deg)
    c, si = s * math.cos(a), s * math.sin(a)
    return np.array([[c, -si, tx + cx - c * cx + si * cy], [si, c, ty + cy - si * cx - c * cy]], np.float64)


def compose(A, B):
    """A after B (both 2x3)."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def camera_matrix(canvas_shape, zoom, rot, panx, pany):
    """Screen <- canvas: centre crop of the canvas, zoomed and panned (pan in screen px)."""
    ch, cw = canvas_shape[:2]
    to_screen = np.array([[1, 0, W / 2 - cw / 2], [0, 1, H / 2 - ch / 2]], np.float64)   # canvas centre -> screen centre
    return compose(sim(zoom, rot, panx, pany, W / 2, H / 2), to_screen)


def over(dst, rgba, M):
    """Alpha-composite an RGBA sprite warped by M (2x3) onto dst (uint8 BGR). Returns the alpha used."""
    warped = cv2.warpAffine(rgba, M, (dst.shape[1], dst.shape[0]), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:4].astype(np.float32) / 255
    dst[:] = (dst * (1 - a) + warped[..., :3] * a).astype(np.uint8)
    return a[..., 0]


def encode(frames_dir, fps, out, crf, ig=False):
    ff = rlib.find_ffmpeg()
    vf = "scale=360:-2:flags=bicubic,scale=540:960:flags=bicubic" if ig else "null"
    subprocess.run([ff, "-y", "-v", "error", "-framerate", str(fps), "-i", str(frames_dir / "%05d.png"),
                    "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    str(out)], check=True)


def write_frames(frames, d):
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()
    for i, f in enumerate(frames):
        cv2.imwrite(str(d / f"{i:05d}.png"), f, [cv2.IMWRITE_PNG_COMPRESSION, 1])


# ---------- motion suite ----------
MOTION_EASES = ["power1.out", "power2.out", "power3.out", "power4.out", "power1.in", "power2.in", "power3.in",
                "power1.inOut", "power2.inOut", "power3.inOut", "power4.inOut", "sine.out", "sine.inOut",
                "expo.out", "expo.inOut", "circ.out", "back.out(1.7)", "none (linear)"]


def motion_clip(rng, idx, fps, bg_kind, cam_kind):
    n = int(2.0 * fps)
    canvas = busy_canvas(rng) if bg_kind == "busy" else flat_canvas(rng)
    spr = sprite(rng, "card" if rng.random() < 0.65 else "word")
    sh, sw = spr.shape[:2]
    ease = MOTION_EASES[idx % len(MOTION_EASES)]
    props_pool = [["y"], ["x"], ["y", "opacity"], ["scale"], ["scale", "opacity"], ["x", "opacity"], ["rotate"],
                  ["opacity"], ["x", "y"]]
    props = props_pool[(idx // len(MOTION_EASES) + idx) % len(props_pool)]
    dur = int(rng.integers(max(6, int(0.25 * fps)), int(0.95 * fps)))          # 8-28 f at 30 fps
    start = int(rng.integers(int(0.2 * fps), n - dur - int(0.25 * fps)))
    ch, cw = canvas.shape[:2]
    cx0, cy0 = cw / 2 + rng.uniform(-80, 80), ch / 2 + rng.uniform(-200, 200)      # rest position (world)
    frm = {"x": cx0 + float(rng.choice([-1, 1])) * rng.uniform(120, 260), "y": cy0 + float(rng.choice([-1, 1])) * rng.uniform(120, 300),
           "scale": float(rng.choice([0.35, 0.55, 1.6])), "opacity": 0.0, "rotate": float(rng.choice([-25, 20, 35]))}
    to = {"x": cx0, "y": cy0, "scale": 1.0, "opacity": 1.0, "rotate": 0.0}
    exit_ = rng.random() < 0.3
    if exit_:                                   # an exit instead of an entrance
        frm, to = to, frm
        if "opacity" in props:
            frm["opacity"], to["opacity"] = 1.0, 0.0
    rest = {"x": cx0, "y": cy0, "scale": 1.0, "opacity": 1.0, "rotate": 0.0}
    f = ease_fn(ease)
    cam = {"none": (0, 0, 0, 0), "pan": (0, 0, rng.uniform(-90, 90), rng.uniform(-60, 60)),
           "push": (0.12, 1.5, rng.uniform(-30, 30), 0)}[cam_kind]
    frames, truth_vals, screen = [], {p: [] for p in props}, []
    for i in range(n):
        t = np.clip((i - start) / dur, 0, 1)
        p = float(f(np.array(t)))
        st = dict(rest)
        for k in props:
            st[k] = frm[k] + (to[k] - frm[k]) * p
        for k in ("x", "y", "scale", "rotate", "opacity"):
            if k not in props:
                st[k] = to[k] if k in ("x", "y") else rest[k]
        if "opacity" not in props:
            st["opacity"] = 1.0
        u = i / (n - 1)                                  # camera moves steadily (sine in-out) over the whole clip
        cu = -(math.cos(math.pi * u) - 1) / 2
        C = camera_matrix(canvas.shape, 1 + cam[0] * cu, cam[1] * cu, cam[2] * cu, cam[3] * cu)
        frame = cv2.warpAffine(canvas, C, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        E = sim(st["scale"], -st["rotate"], st["x"] - sw / 2, st["y"] - sh / 2, sw / 2, sh / 2)
        s2 = spr.copy()
        s2[..., 3] = (s2[..., 3].astype(np.float32) * st["opacity"]).astype(np.uint8)
        over(frame, s2, compose(C, E))
        frames.append(frame)
        for k in props:
            truth_vals[k].append(round(st[k], 3))
        sc = C @ np.array([st["x"], st["y"], 1.0])
        screen.append([round(float(sc[0]), 2), round(float(sc[1]), 2)])
    # ROI at the rest frame, in screen px of that frame
    rest_i = start if exit_ else start + dur
    u = rest_i / (n - 1)
    cu = -(math.cos(math.pi * u) - 1) / 2
    C = camera_matrix(canvas.shape, 1 + cam[0] * cu, cam[1] * cu, cam[2] * cu, cam[3] * cu)
    st = {k: (truth_vals[k][rest_i] if k in props else (to[k] if k in ("x", "y") else rest[k]))
          for k in ("x", "y", "scale", "rotate")}
    M = compose(C, sim(st["scale"], -st["rotate"], st["x"] - sw / 2, st["y"] - sh / 2, sw / 2, sh / 2))
    corners = np.array([[0, 0, 1], [sw, 0, 1], [0, sh, 1], [sw, sh, 1]], float) @ M.T
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    roi = [int(max(0, x0)), int(max(0, y0)), int(min(W, x1) - max(0, x0)), int(min(H, y1) - max(0, y0))]
    truth = {"name": f"m{idx:02d}", "fps": fps, "frames": n, "bg": bg_kind, "camera": cam_kind, "ease": ease,
             "props": props, "start": start, "end": start + dur, "dur_frames": dur,
             "from": {k: frm[k] for k in props}, "to": {k: to[k] for k in props}, "values": truth_vals,
             "screen_centre": screen, "roi_frame": rest_i, "roi": roi}
    return frames, truth


# ---------- shots suite ----------
KINDS = ["hard", "hard", "hard", "dissolve", "wipe", "flash", "dip", "invert", "zoom", "pushcut"]


def shot_frames(rng, canvas, n, fps, sprite_fly):
    """A shot over one canvas: slow drift, sometimes a fast pan (distractor) or an element flying in."""
    out = []
    kind = rng.choice(["drift", "drift", "fastpan", "fly", "flicker"])
    z0, z1 = rng.uniform(1.0, 1.15), rng.uniform(1.0, 1.2)
    px, py = rng.uniform(-60, 60), rng.uniform(-60, 60)
    spr = sprite(rng, "card")
    fs = int(rng.integers(0, max(1, n - 6)))
    for i in range(n):
        u = i / max(1, n - 1)
        if kind == "fastpan":
            q = np.clip((i - n * 0.3) / max(3, n * 0.25), 0, 1)
            q = q * q * (3 - 2 * q)
            C = camera_matrix(canvas.shape, z0, 0, px + 380 * q * (1 if px > 0 else -1), py)
        else:
            C = camera_matrix(canvas.shape, z0 + (z1 - z0) * u, 0, px * u, py * u)
        fr = cv2.warpAffine(canvas, C, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if kind == "fly" and sprite_fly:
            q = np.clip((i - fs) / 6, 0, 1)
            q = 1 - (1 - q) ** 4
            sh, sw = spr.shape[:2]
            over(fr, spr, sim(1, 0, W / 2 - sw / 2 + (1 - q) * 420, H * 0.6, 0, 0))
        if kind == "flicker" and fs <= i < fs + 2:
            fr = cv2.convertScaleAbs(fr, alpha=1.0, beta=35)
        out.append(fr)
    return out, kind


def shots_video(rng, vid, fps):
    nshots = int(rng.integers(7, 11))
    canvases = []
    for s in range(nshots):
        if s > 0 and rng.random() < 0.25 and canvases[-1][1] == "busy":
            canvases.append(canvases[-1])                 # same scene again (jump cut / push-in on the same place)
        else:
            canvases.append((busy_canvas(rng, 1.6), "busy") if rng.random() < 0.75 else (flat_canvas(rng, 1.6), "flat"))
    canvases = [c for c in canvases]
    shots = []
    for s in range(nshots):
        n = int(rng.integers(int(0.55 * fps), int(2.0 * fps)))
        fr, kind = shot_frames(rng, canvases[s][0], n, fps, True)
        shots.append((fr, kind))
    frames, truth = list(shots[0][0]), []
    for s in range(1, nshots):
        k = KINDS[int(rng.integers(0, len(KINDS)))]
        if canvases[s][0] is canvases[s - 1][0]:
            k = "pushcut"
        nxt = list(shots[s][0])
        a = len(frames)
        if k in ("hard", "pushcut"):
            if k == "pushcut":                     # same place, punched in 1.35x: a hard cut by framing only
                nxt = [cv2.resize(f[int(H * .13):int(H * .87), int(W * .13):int(W * .87)], (W, H)) for f in nxt]
            frames += nxt
            truth.append({"kind": k, "a": a, "b": a})
        elif k == "invert":
            for j in range(3):
                nxt[j] = 255 - nxt[j]
            frames += nxt
            truth.append({"kind": k, "a": a, "b": a})
        elif k == "dissolve":
            L = int(rng.integers(max(4, int(0.2 * fps)), int(1.0 * fps)))
            L = min(L, len(nxt) - 2, len(frames) - 2)
            A, B = frames[-L:], nxt[:L]
            frames = frames[:-L] + [cv2.addWeighted(A[j], 1 - (j + 1) / (L + 1), B[j], (j + 1) / (L + 1), 0)
                                    for j in range(L)] + nxt[L:]
            truth.append({"kind": k, "a": a - L, "b": a - 1})
        elif k == "wipe":
            L = int(rng.integers(max(4, int(0.2 * fps)), int(0.67 * fps)))
            L = min(L, len(nxt) - 2, len(frames) - 2)
            A, B = frames[-L:], nxt[:L]
            d = rng.choice(["l", "r", "u", "d"])
            mixed = []
            for j in range(L):
                q = (j + 1) / (L + 1)
                m = np.zeros((H, W), np.float32)
                if d == "l":
                    m[:, :int(W * q)] = 1
                elif d == "r":
                    m[:, W - int(W * q):] = 1
                elif d == "u":
                    m[:int(H * q)] = 1
                else:
                    m[H - int(H * q):] = 1
                m = cv2.GaussianBlur(m, (21, 21), 0)[..., None]
                mixed.append((B[j] * m + A[j] * (1 - m)).astype(np.uint8))
            frames = frames[:-L] + mixed + nxt[L:]
            truth.append({"kind": k, "a": a - L, "b": a - 1})
        elif k == "flash":
            L = int(rng.integers(2, 4))
            for j in range(L):                     # outgoing brightens to white, cut at the peak, incoming fades from white
                q = (j + 1) / (L + 1)
                frames[-L + j] = cv2.addWeighted(frames[-L + j], 1 - q, np.full_like(frames[0], 255), q, 0)
            for j in range(L):
                q = 1 - (j + 1) / (L + 1)
                nxt[j] = cv2.addWeighted(nxt[j], 1 - q, np.full_like(nxt[0], 255), q, 0)
            frames += nxt
            truth.append({"kind": k, "a": a - L, "b": a + L - 1})
        elif k == "dip":
            L = int(rng.integers(max(3, int(0.15 * fps)), int(0.4 * fps)))
            for j in range(L):
                q = (j + 1) / (L + 1)
                frames[-L + j] = (frames[-L + j] * (1 - q)).astype(np.uint8)
            for j in range(L):
                q = 1 - (j + 1) / (L + 1)
                nxt[j] = (nxt[j] * (1 - q)).astype(np.uint8)
            frames += nxt
            truth.append({"kind": k, "a": a - L, "b": a + L - 1})
        elif k == "zoom":
            L = int(rng.integers(3, 6))
            for j in range(L):                     # outgoing punches in with blur, incoming settles from zoomed in
                z = 1 + 0.9 * ((j + 1) / L) ** 2
                frames[-L + j] = zoom_blur(frames[-L + j], z)
            for j in range(L):
                z = 1 + 0.9 * (1 - (j + 1) / (L + 1)) ** 2
                nxt[j] = zoom_blur(nxt[j], z)
            frames += nxt
            truth.append({"kind": k, "a": a - L, "b": a + L - 1})
    return frames, {"name": f"s{vid:02d}", "fps": fps, "frames": len(frames), "transitions": truth,
                    "shot_kinds": [s[1] for s in shots]}


def zoom_blur(f, z):
    M = sim(z, 0, 0, 0, W / 2, H / 2)
    acc = np.zeros(f.shape, np.float32)
    for k in range(5):
        zz = 1 + (z - 1) * (0.8 + 0.05 * k)
        acc += cv2.warpAffine(f, sim(zz, 0, 0, 0, W / 2, H / 2), (W, H), borderMode=cv2.BORDER_REFLECT)
    return (acc / 5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--motion", type=int, default=54)
    ap.add_argument("--shots", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out / "_frames"
    rng = np.random.default_rng(a.seed)
    truth = {"motion": [], "shots": []}
    old = out / "truth.json"
    if a.motion == 0 and old.exists():                 # shots only: keep the motion suite
        truth["motion"] = json.loads(old.read_text())["motion"]
        rng = np.random.default_rng(a.seed + 1000)
    for i in range(a.motion):
        bg = "busy" if i % 3 else "flat"
        cam = ["none", "pan", "push"][(i // 3) % 3]
        frames, t = motion_clip(rng, i, a.fps, bg, cam)
        write_frames(frames, tmp)
        for q, crf, ig in (("clean", 16, False), ("ig", 30, True)):
            (out / "motion" / q).mkdir(parents=True, exist_ok=True)
            encode(tmp, a.fps, out / "motion" / q / f"{t['name']}.mp4", crf, ig)
        truth["motion"].append(t)
        print("motion", t["name"], t["ease"], t["props"], bg, cam, flush=True)
    for i in range(a.shots):
        frames, t = shots_video(rng, i, a.fps)
        write_frames(frames, tmp)
        for q, crf, ig in (("clean", 16, False), ("ig", 30, True)):
            (out / "shots" / q).mkdir(parents=True, exist_ok=True)
            encode(tmp, a.fps, out / "shots" / q / f"{t['name']}.mp4", crf, ig)
        truth["shots"].append(t)
        print("shots", t["name"], [x["kind"] for x in t["transitions"]], flush=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    rlib.save_json(truth, out / "truth.json")


if __name__ == "__main__":
    main()

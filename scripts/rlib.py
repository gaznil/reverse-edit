"""Shared helpers for reverse-edit scripts. Needs only numpy + opencv-python (+ ffmpeg for sound)."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import cv2


def find_ffmpeg():
    """ffmpeg from $FFMPEG, PATH, imageio-ffmpeg, or a WinGet install. None if absent (sound is skipped)."""
    if os.environ.get("FFMPEG") and Path(os.environ["FFMPEG"]).exists():
        return os.environ["FFMPEG"]
    exe = shutil.which("ffmpeg")
    if exe and (os.name != "nt" or exe.lower().endswith(".exe")):
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    hits = sorted(Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_*/ffmpeg-*/bin/ffmpeg.exe"))
    return str(hits[-1]) if hits else exe


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": round(fps, 3), "frames": n, "width": w, "height": h, "duration": round(n / fps, 3)}


def read_small(path, width=96):
    """One pass over the video: small grey frames, HSV histograms, mean luma. Returns arrays per frame."""
    cap = cv2.VideoCapture(str(path))
    greys, hists, luma = [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = int(f.shape[0] * width / f.shape[1])
        s = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hists.append(hist / (hist.sum() + 1e-9))
        greys.append(g)
        luma.append(float(g.mean()))
    cap.release()
    return np.array(greys), np.array(hists), np.array(luma)


def grab(path, indices, width=None):
    """Full frames at the given indices, read in order (seeking is unreliable on many codecs)."""
    want = sorted(set(int(i) for i in indices))
    out, cap, i, k = {}, cv2.VideoCapture(str(path)), 0, 0
    while k < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if i == want[k]:
            if width:
                f = cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA)
            out[i] = f
            k += 1
        i += 1
    cap.release()
    return out


def sheet(frames, labels, cols, path, cell_w=180):
    """Grid image of frames with a label under each."""
    if not frames:
        return
    tiles = []
    for f, lab in zip(frames, labels):
        h = int(f.shape[0] * cell_w / f.shape[1])
        t = cv2.resize(f, (cell_w, h), interpolation=cv2.INTER_AREA)
        bar = np.full((22, cell_w, 3), 20, np.uint8)
        cv2.putText(bar, str(lab), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([t, bar]))
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((th - t.shape[0], cell_w, 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def audio_mono(path, sr=22050):
    """Decoded mono float audio, or None when there is no ffmpeg or no audio track."""
    ff = find_ffmpeg()
    if not ff:
        return None
    try:
        raw = subprocess.run([ff, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
    except Exception:
        return None
    if not raw:
        return None
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def onsets(y, sr=22050, hop=256):
    """Spectral-flux onsets (seconds) + RMS dB per hop. Plain numpy, no librosa."""
    n_fft = 1024
    if len(y) < n_fft * 2:
        return [], np.array([]), hop / sr
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    logm = np.log1p(10 * mag)
    flux = np.maximum(0, np.diff(logm, axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    k = 16
    pad = np.pad(flux, k, mode="edge")
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(flux))])
    thr = med + 1.5 * (flux.std() + 1e-9) * 0.5
    peaks = [i for i in range(1, len(flux) - 1)
             if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
    keep, last = [], -10
    for p in peaks:  # at least ~50 ms apart
        if p - last >= int(0.05 * sr / hop):
            keep.append(p)
            last = p
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    strength = flux[keep] if keep else np.array([])
    return [(round(p * hop / sr, 3), float(st)) for p, st in zip(keep, strength)], db, hop / sr


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")

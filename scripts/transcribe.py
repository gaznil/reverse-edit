#!/usr/bin/env python3
"""reverse-edit / transcribe.py - what is said, word by word, with time and frame. Only for videos with talking.

  python scripts/transcribe.py REF.mp4 [--lang en] [--local] [--model small]   # -> REF_breakdown/transcript.md, transcript.json

ELEVENLABS_API_KEY set: ElevenLabs Scribe. This UPLOADS THE AUDIO to ElevenLabs and uses your credits.
No key, or --local: faster-whisper on this computer (pip install faster-whisper; the first run downloads the model).
If ElevenLabs fails the script stops and says why; it never swaps engines silently. Word times are speech times, not caption times.
"""
import argparse, json, os, subprocess, sys, tempfile, urllib.error, urllib.request, uuid, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import rlib


def scribe(wav, key, lang):
    b = uuid.uuid4().hex; f = {"model_id": "scribe_v2", "timestamps_granularity": "word"}
    if lang: f["language_code"] = lang
    body = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in f.items())
    body = (body + f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() + wav.read_bytes() + f"\r\n--{b}--\r\n".encode()
    rq = urllib.request.Request("https://api.elevenlabs.io/v1/speech-to-text", body, {"xi-api-key": key, "Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r: j = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs failed ({e.code}): {e.read().decode('utf-8', 'replace')[:300]}\nFix the key or credits, or run again with --local.")
    except OSError as e:
        sys.exit(f"ElevenLabs could not be reached: {e}\nTry again, or run with --local.")
    return j.get("language_code"), [(x["text"].strip(), x["start"], x["end"]) for x in j.get("words", []) if x.get("type") == "word"]


def whisper(wav, lang, model):
    try: from faster_whisper import WhisperModel
    except ImportError: sys.exit("No ELEVENLABS_API_KEY in use and faster-whisper is missing: pip install faster-whisper")
    with wave.open(str(wav)) as f: x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768   # not the path: some PyAV versions break its file reader
    seg, info = WhisperModel(model, device="cpu", compute_type="int8").transcribe(x, language=lang, word_timestamps=True, vad_filter=True)
    return info.language, [(w.word.strip(), w.start, w.end) for s in seg for w in s.words or []]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--lang"); ap.add_argument("--local", action="store_true"); ap.add_argument("--model", default="small"); ap.add_argument("--out")
    a = ap.parse_args(); v = Path(a.video); out = Path(a.out) if a.out else v.parent / f"{v.stem}_breakdown"
    fps = rlib.probe(v)["fps"]; key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "a.wav"   # first_pts=0 keeps word times on the picture clock when the sound starts late
        r = subprocess.run([rlib.find_ffmpeg() or "ffmpeg", "-v", "error", "-i", str(v), "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", str(wav)], capture_output=True, text=True)
        if r.returncode or not wav.exists(): sys.exit(f"no readable sound in {v}: {r.stderr.strip()[:200]}")
        if key and not a.local: eng = "ElevenLabs scribe_v2"; print("uploading the audio to ElevenLabs"); lang, ws = scribe(wav, key, a.lang)
        else: eng = f"faster-whisper {a.model} (local)"; lang, ws = whisper(wav, a.lang, a.model)
    fr = lambda t: int(round(t * fps))
    W = [{"w": w, "start": round(s, 3), "end": round(e, 3), "f0": fr(s), "f1": fr(e)} for w, s, e in ws if w]
    lines, cur = [], []
    for i, w in enumerate(W):   # a line ends at a sentence mark, a pause of 0.5 s or 14 words
        cur.append(w)
        if i + 1 == len(W) or w["w"][-1] in ".?!।。？！" or W[i + 1]["start"] - w["end"] >= .5 or len(cur) >= 14:
            lines.append({"text": " ".join(x["w"] for x in cur), "start": cur[0]["start"], "end": cur[-1]["end"], "f0": cur[0]["f0"], "f1": cur[-1]["f1"], "words": cur}); cur = []
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.json").write_text(json.dumps({"engine": eng, "language": lang, "fps": fps, "lines": lines}, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Transcript - {v.name}", "", f"{eng}, language {lang}, {len(W)} words, {fps} fps. Machine-made: check names and mixed-language words by ear.", ""]
    if not W: md.append("No speech found.")
    else:
        md += ["| time s | frames | line |", "|---|---|---|"] + [f"| {l['start']:.2f}-{l['end']:.2f} | {l['f0']}-{l['f1']} | {l['text'].replace('|', '/')} |" for l in lines]
        md += ["", "## Words (start frame)", ""] + [" ".join(f"{x['w']}@{x['f0']}" for x in l["words"]) + "  " for l in lines]
    (out / "transcript.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print(f"{len(W)} words, {len(lines)} lines ({eng}) -> {out / 'transcript.md'}")


if __name__ == "__main__": main()

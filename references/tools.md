# Optional heavier tools

The built-in scripts cover most references on a CPU laptop. Reach for these only when a specific reading needs it.
Check each licence before shipping anything built on it.

| need | tool | licence | use when |
|---|---|---|---|
| shot detection, second opinion | PySceneDetect (adaptive + histogram detectors) | BSD-3 | many soft cuts; compare its list with breakdown.py's |
| dissolves / wipes | TransNetV2 (ONNX runs on CPU) | MIT (verify) | long cross-dissolves the built-in soft detector merges |
| element ease curves on third-party video | REM (`sidart10/rem`) | MIT | per-element masks + tracks with camera motion removed, fits GSAP eases and re-measures your rebuild; masks for third-party video use a paid cloud model (about $0.005/frame) |
| HyperFrames-native measuring | HyperFrames CLI `measure` (cuts, curve, events, frames --roi) in newer versions | Apache-2.0 | you rebuild in HyperFrames and your CLI version has `measure` |
| point tracking | OpenCV LK / trackers, EfficientTAM | Apache-2.0 (verify EfficientTAM) | curve.py's template match loses an element that scales or rotates |
| point tracking (research only) | CoTracker3 | CC-BY-NC | ideas only; not in anything you sell |
| burned-in text | PaddleOCR / RapidOCR on changed frames only | Apache-2.0 | counting every word/card; word TIMES come from speech (faster-whisper), not OCR. Tesseract fails on stylised captions |
| SFX vs music | Demucs stem split, then onsets on the non-music stem | MIT (verify) | the mix hides SFX under music |
| sound labels | PANNs (sound event detection) or CLAP | MIT / Apache-2.0 | naming cues (whoosh, click, riser) |
| beats | BeatNet | verify before use | music-led edits; madmom models are non-commercial |
| colour look | ffmpeg `signalstats` + k-means in Lab per shot; LUT extraction tools | various | a grade to match; on recompressed copies treat a LUT as a check, not truth |
| shot description | ShotVL-3B or any vision model on single frames | various | shot size, angle, lighting words. Never for timing or camera motion |

## Methods worth reading (credited in the README)
dissect (frame-exact sheets + rebuild score), OpenMotion recreate (four questions at every change, paired-cut audit),
onetake (energy map, carry, numeric targets first), motion-video-skill (fps-normalised OpenCV gates on ref AND render),
reel-style-clone (switching condition, builds vs cuts, once-per-video tricks), motiscope (two estimators or none),
reanimate (timeline table, what does NOT move), simcraft (zoom vs push-in, chance rate for beat claims),
reelmimic (fresh reviewer per shot), framesmith (fix order: layout, type, colour, motion).

# How reverse-edit compares (5 Dec 2026)

Compared against the published skills and tools for breaking down video edits, from their READMEs, SKILL files and
docs. Cuts and ease curves are also measured on a known-answer benchmark (`bench/RESULTS.md`, below); the rest of
the table is from docs, not a same-video test. ✅ = does it, ◐ = partly / by hand, – = no.

| capability | reverse-edit | dissect | OpenMotion recreate | REM | onetake | motion-video-skill | reel-style-clone | motiscope / reanimate | simcraft |
|---|---|---|---|---|---|---|---|---|---|
| frame-exact cuts, script-measured | ✅ (benchmarked, beats TransNetV2) | ✅ | ✅ (CLI `measure`) | – | ✅ | ✅ | ◐ | – | ◐ |
| soft transitions + kind (flash / dip / brightness flip) | ✅ | ◐ | ◐ | – | ◐ | ◐ | – | – | – |
| 14-frame strips round every change | ✅ | ✅ | ◐ | – | – | – | – | – | – |
| pace numbers (CV, still %, bursts, builds, hook rate) | ✅ | ◐ | – | – | ✅ | ✅ | ◐ (by eye) | – | – |
| energy map | ✅ | – | – | – | ✅ | – | – | – | – |
| camera per shot + zoom vs push-in | ✅ (parallax hint) | – | ◐ | ✅ (removes camera) | – | ◐ (flow) | – | – | ✅ |
| ease curve -> GSAP name + bezier | ✅ (any value series, 2 estimators) | – | ✅ | ✅ (best: per-element masks) | – | – | – | ✅ (web DOM only) | – |
| palette + light per shot | ✅ | ✅ (brightness) | ✅ (`look`) | – | – | – | – | – | – |
| sound onsets + sync vs CHANCE rate | ✅ | ◐ (loudness) | ✅ (`events`) | – | – | – | – | – | ✅ |
| method: carry, switching condition, what it's FOR, avoids, once-per-video | ✅ all | ◐ | ◐ | – | ◐ | – | ✅ | ◐ | – |
| evidence tags (measured / estimated / seen / not recoverable) | ✅ | ◐ | ✅ | ✅ | – | ◐ | ◐ | ✅ | – |
| rebuild score with frame-exact fixes | ✅ | ✅ | ◐ (paired cuts) | ✅ (per claim) | – | ✅ (gates) | – | – | ◐ (side-by-side) |
| style check for a NEW edit (not a copy) | ✅ (`--style`) | – | – | – | ◐ (targets) | ✅ | – | – | – |
| pop check (no-animation appear/vanish) | ✅ | – | – | – | – | – | – | – | – |
| rebuild engine | any | not stated | HyperFrames | any | any | not stated | any | web (DOM) | any |
| runs on a CPU laptop, no paid API | ✅ | ✅ | ✅ | ◐ (cloud masks for 3rd-party video) | ✅ | ✅ | ✅ | ✅ | ✅ |
| licence usable in commercial work | MIT | MIT | Apache-2.0 | MIT | non-commercial | MIT | none stated | MIT | MIT |

## Where reverse-edit wins
It is the only one that measures cuts, soft transitions, pace, camera, light, sound sync and ease curves in one pass
and also carries the full reading method (carry, switching conditions, purpose, what it avoids) and both proofs (a
timing score for copies, a style check for new edits) plus a pop check. CPU only, no account, any engine.

## Benchmark numbers (bench/RESULTS.md, Instagram-like quality)
| | shots.py v2 | TransNetV2 | old v1 |
|---|---|---|---|
| cut F1, main set / held-out set | 0.92 / 0.92 | 0.78 / 0.78 | 0.71 |
| hard cuts on the exact frame, held-out | 37/39 | 30/39 | |
| soft transition start/end error, held-out (frames) | 1.6 | 4.8 | |
| names the transition kind | yes | no | |

## Where others are still better (use them alongside)
- **REM** (per-element ease curves): on our benchmark `element.py` gets 53% of curves visually identical (<5% off) and
  49% of ease names exact; REM's own fitter fed PERFECT masks and camera gets 72% / 72%. That is REM's ceiling, not a
  real REM run (real REM adds mask error, needs a paid key for others' video, and its self-test fails on Windows), but we
  have not beaten it. Our misses are mostly elements that move while fading. If you can run REM, use it for hero elements.
- **OpenMotion / HyperFrames `measure`** is native to HyperFrames compositions; if you rebuild there and your CLI has it,
  use it for paired-cut audits inside the render loop.
- **onetake** has the richest written craft rules for energy and carry, but is non-commercial: ideas only.

# Benchmark results

Videos with KNOWN answers made by `make_bench.py` (synthetic: procedural photo-like and flat backgrounds, real
GSAP ease functions, camera moves, Instagram-like recompression). Regenerate + rescore:
`python bench/make_bench.py; python bench/score_shots.py; python bench/score_motion.py; python bench/results.py`.
Synthetic clips are not real reels: the cut detector was also checked by eye on real reference reels.

## Cuts and transitions (shots.py v2 vs TransNetV2 vs our v1)

### Main set (12 edits, tuned on)

| detector / quality | F1 | precision | recall | hard cuts on the exact frame | kind named right | soft start/end error (frames) | seconds |
|---|---|---|---|---|---|---|---|
| v1/clean | 0.701 | 0.602 | 0.841 | 41/53 | 39/74 | 4.5 | 13.1 |
| v1/ig | 0.712 | 0.617 | 0.841 | 41/53 | 39/74 | 4.6 | 14.9 |
| transnetv2/clean | 0.782 | 0.897 | 0.693 | 42/53 | - | 4.9 | 87.7 |
| transnetv2/ig | 0.782 | 0.897 | 0.693 | 42/53 | - | 4.9 | 102.5 |
| ours/clean | 0.933 | 0.913 | 0.955 | 52/53 | 74/84 | 2.1 | 25.2 |
| ours/ig | 0.922 | 0.902 | 0.943 | 51/53 | 74/83 | 1.9 | 24.7 |

### Held-out set (10 edits, seed 99, never tuned on)

| detector / quality | F1 | precision | recall | hard cuts on the exact frame | kind named right | soft start/end error (frames) | seconds |
|---|---|---|---|---|---|---|---|
| v1/clean | 0.702 | 0.578 | 0.893 | 31/39 | 33/67 | 3.9 | 12.2 |
| v1/ig | 0.705 | 0.583 | 0.893 | 31/39 | 32/67 | 4.0 | 12.1 |
| transnetv2/clean | 0.783 | 0.857 | 0.72 | 30/39 | - | 4.8 | 81.6 |
| transnetv2/ig | 0.783 | 0.857 | 0.72 | 30/39 | - | 4.8 | 93.1 |
| ours/clean | 0.928 | 0.91 | 0.947 | 37/39 | 61/71 | 1.7 | 21.0 |
| ours/ig | 0.922 | 0.899 | 0.947 | 37/39 | 61/71 | 1.6 | 19.4 |

TransNetV2 = the MIT PyTorch port (`transnetv2-pytorch`), CPU, threshold 0.5. It names no transition kinds.

## Per-element motion (element.py vs REM's fitter on perfect data vs old curve.py)

| method / quality | measured | ease name exact | in/out family right | curve error median % | curves < 5% off (look identical) | start/end error (f) | busy bg < 5% | camera moving < 5% |
|---|---|---|---|---|---|---|---|---|
| ours/ig | 73/78 | 48.7% | 66.7% | 3.5 | 52.6% | 2.53 | 26/52 | 25/52 |
| rem_ceiling/ig | 78/78 | 71.8% | 85.9% | 0.0 | 71.8% | 0.97 | 36/52 | 38/52 |

- `rem_ceiling` = REM's own BIC fitter given the TRUE values (= perfect SAM 3 masks + perfect camera, frames
  where the element is invisible hidden). Real REM adds mask and camera error and needs a paid key for others' video.
  It is the bar, not a measured REM run: REM's own self-test does not run on Windows (spawns `ffmpeg` by name).
- `rem_on_ours` = REM's fitter on our tracked values (fitter vs fitter on the same data).
- v1 = curve.py before 5 Dec (template match / ORB, integer-frame fit).

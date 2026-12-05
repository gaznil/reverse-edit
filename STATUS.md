# reverse-edit - STATUS (where we are, what's next)

## Done (5 Dec 2026)
v1 published: breakdown.py, curve.py, compare.py, pops.py + SKILL.md, references/, COMPARISON.md.
Tested on two 30 fps Instagram reels + one 60 fps own render. Fixed during tests: invert-cut mislabelled as flash,
sound sync vs chance (now strongest 30% of onsets + true coverage chance), cut + settle counted twice,
fps-dependent thresholds (motion normalised to 1/30 s, soft windows in seconds), camera drift (impossible jumps dropped).
Known: soft-change detector is heuristic (verify on strips); curve.py tracking = template match / ORB only.

## NEXT: beat REM (per-element motion) and TransNetV2 (shot boundaries) - PROVEN by a benchmark, not claimed
1. **Ground-truth benchmark first** (`bench/`): generate test videos with KNOWN answers - GSAP/HTML or OpenCV-rendered
   elements with known eases (power1-4, expo, back, sine; in/out/inOut), known stagger, opacity + scale + x/y,
   on flat AND busy/photo backgrounds, with a known camera move on top; plus edits with known hard cuts,
   dissolves (6-30 f), wipes, flashes, invert cuts, zoom transitions, morphs. Re-encode a copy at Instagram-like
   quality. `bench/score.py` = accuracy per task (cut F1 within +-1 f, transition type accuracy, ease name hit rate,
   duration error in frames, overshoot error).
2. **Beat REM** (MIT; github.com/sidart10/rem - its edge = per-element masks via SAM 3 cloud + camera removal):
   - remove camera motion first (global RANSAC on background features, warp frames to stabilise);
   - per-element masks locally on CPU: GrabCut / colour+motion segmentation seeded from ROI; optional SAM2-tiny or
     EfficientTAM ONNX on CPU (check licences) - no paid API;
   - track with DIS optical flow + KLT inside the mask -> per-frame x, y, scale, rotation, opacity;
   - fit each property separately (current 2-estimator fitter), detect stagger across several elements;
   - `--all-elements` auto mode: find every moving element in a window, report each;
   - re-measure the rebuild per claim (pass/fail per element), like REM.
   Try running REM itself on the bench (macOS-tested; may fail on Windows - log the result either way).
3. **Beat TransNetV2** (MIT?; neural shot detector, strong on dissolves): ensemble - optional TransNetV2 ONNX on CPU +
   our detector + DIS-flow/edge-change features; our transition-KIND classifier on top (TransNetV2 gives no kind).
   Score both on the bench + one public set if small (e.g. a few BBC Planet Earth / ClipShots clips).
4. Update COMPARISON.md ONLY with bench numbers. If something does not beat them, say so in the table.
5. Commit + push (public repo; his yes for this repo was given 5 Dec in chat).

Constraints: CPU laptop (Iris Xe, no GPU), Python 3.14 (heavy wheels may need a 3.11/3.12 venv), MIT-compatible only,
non-commercial models = ideas only. Keep the repo public-safe (no private names/paths).

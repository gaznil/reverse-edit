# reverse-edit - STATUS (where we are, what's next)

## Done (5 Dec 2026)
v1 published: breakdown.py, curve.py, compare.py, pops.py + SKILL.md, references/, COMPARISON.md.
Tested on two 30 fps Instagram reels + one 60 fps own render. Fixed during tests: invert-cut mislabelled as flash,
sound sync vs chance (now strongest 30% of onsets + true coverage chance), cut + settle counted twice,
fps-dependent thresholds (motion normalised to 1/30 s, soft windows in seconds), camera drift (impossible jumps dropped).
Known: soft-change detector is heuristic (verify on strips); curve.py tracking = template match / ORB only.

## Done 5 Dec 2026 (session 2): benchmark + v2 tools + wired to run by itself
- `bench/make_bench.py` makes videos with KNOWN answers (54 motion clips: 18 eases x x/y/scale/rotate/opacity, flat/busy,
  no camera/pan/push; 12 edits with hard, punch-in, invert, dissolve, wipe, flash, dip, zoom + fast pans, fly-ins, flicker),
  clean + Instagram-quality copies. Held-out set: `--out bench/data_holdout --seed 99 --motion 0`. Data is git-ignored (regenerate).
- `bench/score_shots.py` (vs TransNetV2 PyTorch on CPU + our old v1) and `bench/score_motion.py` (vs REM's own fitter fed
  PERFECT data = REM's ceiling, REM's fitter on our tracks, old curve.py). Frozen old code: bench/breakdown_v1.py, curve_v1.py.
- `scripts/shots.py` v2 (now inside breakdown.py): motion-compensated residual (phase-correlation pre-shift + DIS flow),
  2-pair confirm, coverage gate, punch-in by ECC zoom test, light events (incl. 1-frame black), invert, zoom, soft runs with
  dissolve/wipe model test, pans dropped. RESULT (ig quality): F1 0.92 vs TransNetV2 0.78 (held-out 0.92 vs 0.78), exact-frame
  hard cuts 51/53 vs 42/53 (held-out 37/39 vs 30/39), kinds named 89% (TransNetV2 none), soft timing 1.9 vs 4.9 f off, 3-4x faster.
  Real reels checked by eye (agency ref, preset-learn ref1): all cuts found incl. a cut through 1 black frame + a reframe cut.
- `scripts/element.py` (pass 3, replaces curve.py tracking): camera registered straight to the reference frame (SIFT, element
  excluded), ECC tracking, opacity from a clean plate, faint frames found on the plate-subtracted frame (outward walk),
  fit_v2 in curve.py (sub-frame start/end, all GSAP families + back(s), BIC gap, solves only the hidden level, fade-coupled side).
  RESULT (ig, after the faint-frame fix): 52.6% of curves visually identical (<5% error), ease name exact 48.7%, start/end
  error 2.5 f; old curve.py 9%; REM fed perfect data 71.8% / 71.8% / 1.0 f. Faint fix moved 51.3 -> 52.6 only: REM NOT beaten.
  Re-run after the fix: see bench/RESULTS.md.
- REM itself: needs a paid fal key for masks on others' video; its self-test fails on Windows (spawns `ffmpeg` by name,
  WinError 2). uv venvs are blocked by App Control (known, machine.md) - torch/scipy/transnetv2-pytorch went into system Python 3.14.
- WIRED (in our private prompt workflow): its step 2b measures every ref video first + every Prompt B ends with the proof;
  kit `reel.py ref <reel> REF.mp4` measures refs into reel.json; `reel.py final` runs pops + style check vs every ref by itself
  -> out/proof.txt; AGENTS.md + kit README + motion-library updated; reverse-edit SKILL.md description says "use AUTOMATICALLY".

## Done 31 Dec 2026: "break this down" = everything, checked by a gate
- New: `flatten.py` (filmed screen -> flat film), `events.py` (in / move / out inventory), `sfx.py` (what each sound is, level over
  the bed, decay, beat, matching move), `coverage.py` + `references/coverage.md` (31 layers; exit 1 with the list of gaps).
  Nothing was removed; SKILL.md passes 1-4 and spec.md got the extra steps. Sound measures (attack over the 400 ms before, decay
  to -30 dB, brightness, stable pitch) follow the method described in Cinetic 3.1's sound guide (MIT); code is our own.
- Tested on two phone-filmed launch films (26 s and 37 s): both specs PASS, a spec with rows removed FAILS.
- Known: in a swarm events.py merges everything into full-frame events (use every-frame sheets); `like` in sfx.py is a guess;
  decay is cut short when the next sound comes; shots.py finds no change in films where every scene morphs (read the sheets).

## Done 31 Dec 2026: transcribe.py (speech -> words with frames)
- ElevenLabs scribe_v2 when ELEVENLABS_API_KEY is set, else faster-whisper; no silent engine swap. Tested: local run on a 12 s clip,
  Scribe path with a saved real reply, bad key, no sound. A live Scribe success is still untested.
- faster-whisper gets samples, not a path: its own file reader crashes with some PyAV versions (`metadata_errors`).

## NEXT
1. Motion: remaining misses = moves hidden by fades (exits), flat backgrounds under a camera move (camera not measurable from
   pixels), scale+fade. Ideas: track the fade and the move jointly as one tween; detect "camera unknown" and say so per property.
2. DONE: hooks/ref_trigger.py is registered as a UserPromptSubmit hook in the owner's user settings (video file/link + ref
   word -> "run reverse-edit first"). Anyone can register it the same way (see the script's docstring).
3. Fold in the learn-mode lessons below (--stem no_vocals.wav for sound sync).

Constraints: CPU laptop (Iris Xe, no GPU), Python 3.14 (heavy wheels may need a 3.11/3.12 venv), MIT-compatible only.
Keep the repo public-safe (no private names/paths).

## Lessons from a 3-ref learn-mode run (5 Dec 2026) - fold into the scripts
- Sound sync on the FULL mix said "not proven" on 2 of 3 refs; on a Demucs no-vocals stem it is clearly real (87% vs 57% chance,
  83% vs 56%, 62% vs 47%). Add a `--stem no_vocals.wav` option to breakdown.py (spectral flux, strongest 30%, +-3 f, same chance rule).
- False positives: a letter-spacing settle and slow pushes on a white ground get flagged as soft changes. Keep "open the strip" mandatory
  for every soft change.
- curve.py --prop scale cannot follow a ~4x zoom (correctly says not recoverable). Fallback that worked: 8 keyframes read by eye (face
  width) -> interpolate -> curve.py --values; both estimators agreed (power2.out). Consider a face/body-size tracker.
- Windows: if ffmpeg on PATH is a shell wrapper, Python subprocess fails - set FFMPEG to the real ffmpeg.exe.

- 15 Dec 2026 (endless-showreel): shots.py missed 28 of 36 hard cuts in a fast motion-graphics montage (ref r1-arabic-showreel 44-84 s: flat bright 2D/3D clips, ~1 s each). Found by reading every-frame sheets. Fix idea: lower threshold when both sides are flat graphics / check colour-histogram jumps. Until fixed: on graphics montages, confirm cut counts on every-frame sheets.

## 15 Dec 2026 - miss found (endless-showreel r10 pink desk)
breakdown.py/shots.py reported 0 cuts on a soft, shallow-DOF 3D film that has 14 changes (11 hard cuts). A simple
grey-diff (>4x median and >8) OR colour-histogram Bhattacharyya > 0.35 caught all of them (script:
prompt-guy/videos/endless-showreel/study/r10/cuts.py). Fast camera moves also trigger it (filter runs of consecutive
frames). TODO: add this as a fallback pass inside shots.py and re-bench.

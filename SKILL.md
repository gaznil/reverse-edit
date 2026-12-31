---
name: reverse-edit
description: Reverse-engineer any video edit (reel, ad, launch film, motion graphic, explainer) into a frame-exact, measured spec that can be rebuilt in code (HyperFrames, Remotion, GSAP/CSS, After Effects) - cuts and transitions, shot lengths, pace numbers, camera moves, ease curves as GSAP/CSS names, captions and their switching rules, sound sync - then prove the rebuild with the same measurer. Two modes: clone (remake the edit) or learn (extract its style as rules for new work). Use AUTOMATICALLY, without being asked, whenever a reference video (a file, an Instagram/YouTube/TikTok link, "like this", "this style", "ref") comes with any video, reel, edit, preset or Prompt Guy request - measure it before writing or building anything; also when someone says "break this down", "how was this made", "copy this style", "match this edit", "reverse engineer", "what easing is this", and after rendering any edit made from a reference (prove it).
---

# reverse-edit

Measure first, describe second, rebuild third, prove last. A breakdown is only as good as the evidence under each line:
every number in it is **measured** (counted by a script), **estimated** (inferred, confirmed on a strip), **seen**
(read from frames by eye) or **not recoverable**. Nothing is a guess dressed as a fact.

**"Break this down" always means everything** - how each thing enters, moves, eases, holds and leaves, camera, light, type, effects,
every sound, music, silence, sync, story - also the parts the request never names. The full list is
`references/coverage.md`; the breakdown is finished only when `scripts/coverage.py` prints PASS. No building before that.

Needs: Python 3.9+, `numpy`, `opencv-python`; `ffmpeg` on PATH (or `FFMPEG=...`) for sound. No GPU, no API, no account.

## Two modes - pick one per reference (ask the user when it is not clear)

| | **Clone** - remake this video | **Learn** - take its style into new work |
|---|---|---|
| goal | the same edit, frame for frame | the reference's language, a new idea |
| passes | 1 - 2 - 3 - 4 (SPEC.md, rebuild) | 1 - 2 - 3, then STYLE.md (`references/style.md`) |
| output | shot list, every change, every move with frames | move vocabulary with measured eases + durations, switching conditions (when / when not), pace ranges, sound habits, signature + once-per-video tricks, what it avoids - no shot list, no scene order |
| proof | `compare.py REF REBUILD` >= 90/100 | `compare.py REF NEW --style` + `pops.py`; never the timing score |
| several references | clone one at a time | measure each; the spread of their numbers is the allowed range, mixing their moves is the point |

Both modes measure the same way - only what gets written down and how the result is proven differ.

## The four passes

### Pass 1 - Measure (a few minutes, do it before looking closely)

```bash
python scripts/flatten.py REF.mp4 --anchors "F:x,y,x,y,x,y,x,y" [--ui A-B]   # ONLY when REF films a screen; use REF_flat.mp4 from here on
python scripts/breakdown.py REF.mp4            # -> REF_breakdown/measured.md, measured.json, sheets/
python scripts/events.py REF.mp4               # -> events.md + sheets/events_NN.jpg: everything that enters, moves, leaves
python scripts/sfx.py REF.mp4                  # -> sound.md + sound.png: every sound, its kind, level, decay, move (run last)
```

It writes frame-exact changes with their KIND tested by models (`scripts/shots.py`: cut, punch-in on the same place,
invert, flash, dip, dissolve, wipe, zoom, other; first and last frame of each), shot lengths, the
reference numbers (changes/min, shot-length CV, still share, builds per shot, bursts, hook-vs-body cut rate,
longest still), an energy map (1 char = 1/12 s), camera per shot (pan %w/s, zoom x, roll, shake, parallax hint),
palette + brightness per shot, sound onsets and whether changes land on sound more than chance would.
Sheets: `hook.jpg` (first 3 s at 0.25 s steps), `shots.jpg` (one frame per shot), `strip_NN.jpg` (14 consecutive
frames round every change).

Read `measured.md` top to bottom. Note the recompression state: a phone/Instagram copy -> say "about" on fine numbers.

**Speech (only if the video has talking).** First check for a key without printing it: `[ -n "$ELEVENLABS_API_KEY" ] && echo set`.
- Prints "set": don't ask, run the script; it uses ElevenLabs. Tell the user in one line that the audio is uploaded there and uses their credits.
  If the video is private or they object, add `--local`.
- Otherwise ask once: "Do you have an ElevenLabs API key? It's usually more accurate on accents and mixed languages. If not, I'll use free
  local faster-whisper." Yes: they set ELEVENLABS_API_KEY themselves, never in the chat, and restart the agent if it can't see it. No: run it as is
  (`pip install faster-whisper`).
- If ElevenLabs fails, the script stops and says why. Tell the user and let them choose; don't switch to `--local` silently.

```bash
python scripts/transcribe.py REF.mp4 [--lang en] [--local]   # -> transcript.md + transcript.json: every line and word with time and frame
```

Use it to see which words cuts, captions and moves land on. Word times are when a word is SPOKEN; caption times still come from the frames.

### Pass 2 - Read the evidence

Open `hook.jpg`, `shots.jpg`, EVERY strip and EVERY `events_NN.jpg`, and `sound.png`. A dense section (swarm, montage, particles)
needs every frame looked at in full-size batches: count the objects, their arrival rate, speed, trail length and path shape. Rules that stop the classic mistakes:

- **Motion is judged only from consecutive frames** (strips, curve.py). A one-frame-per-shot sheet is never motion evidence.
- **Read EVERY frame once** (numbered sheets of up to 144 small frames), not only the marked changes: rhythm that speeds up, a light that
  blooms behind an object and order errors only show there. Write in "Sheets read:" that every frame was read.
- **Split the sound when music and effects overlap** (Demucs, `references/tools.md`): it shows which layer carries the build, where the
  drums duck, and where they stop altogether.
- **At every change answer four things:** where the new thing comes from and how; what changes during it; how the old
  thing leaves; the edge type (hard, soft, masked, morph, flash). Describe shapes from the strip, not from a label.
- **Carry:** name what survives the boundary and keeps moving into the next shot. Nothing survives = a slide change.
- **Coupled changes:** what moves WITH the hero (shadow, blur, neighbours making room) and what deliberately does NOT move.
- **What is each element FOR:** proof, emphasis, navigation, pacing, humour, authority. No purpose = do not rebuild it.
- **Is anything else moving?** Small, faint and brief things get missed; scan the strip edges and the background.
- **Switching condition:** when the reference uses two treatments of the same thing (two caption styles, centred vs
  arced text, colour vs mono), find the rule that predicts every instance. **The condition is the style.** Test the
  rule against every instance before writing it down.
- **Once-per-video tricks** and the **signature move:** flag them. A once-per-video trick used twice reads as template.
- **What the reference avoids** is part of its style (no shake, no stock whooshes, never two moves at once...).

### Pass 3 - Measure every big move

For each move with >= 1.2x scale or >= 10% frame travel, and every move that defines the feel:

```bash
python scripts/element.py REF.mp4 --from 120 --to 150 --roi x,y,w,h            # box on the --to frame (settled)
python scripts/element.py REF.mp4 --from 120 --to 150 --roi x,y,w,h --roi-at 120   # exits: box on the first frame
python scripts/element.py REF.mp4 --from 120 --to 150 --auto                   # every moving element in the window
python scripts/curve.py --values 0,3,11,24,...                                 # numbers you read off frames
```

`element.py` removes the camera first (every frame registered straight to the reference frame, element excluded),
tracks the element with contrast-invariant ECC (fades do not break it), reads opacity against a clean background
plate, and fits EVERY property that moves (x, y, scale, rotate, opacity) with sub-frame start/end, all GSAP families
including back(s), and a BIC gap: "named" or "family unclear (curves within X%) - use the keyframes". Frames where the
element is invisible never count for position. On the bench it matches REM fed perfect masks, with no masks and no
API (bench/RESULTS.md). `curve.py VIDEO --roi ... --prop` is the old tracker; keep it only for `--values`.

It returns start/end frame, duration, from/to, the GSAP ease + CSS cubic-bezier and the runner-up. **Two estimators must agree** (named-ease fit + midpoint rule); if they
do not, write the keyframes (frame -> value at start, speed peak, end) and mark the ease "not recoverable". Never average
two disagreeing numbers. Store frames, not seconds: duration = (last - first + 1) / fps.

Camera: trust `breakdown.py`'s per-shot numbers only after checking the strip. Zoom (no parallax) and push-in (near and
far move at different speeds) look alike in stills; the parallax hint and the strip decide. Never ask a vision model for
camera motion or timing - they cannot tell zoom from dolly and cannot count frames.

Sound: `sfx.py` says what each sound is like, how far it sits over the music, how fast it dies and which move it answers; its
`like` column is a guess, so listen or check `sound.png`. The onset list gives the frames; `changes landing on a sound` is only meaningful next to its chance rate. Write
which clock leads (voice, music or picture) and by how many frames sound leads picture.

### Pass 4 - Write the spec, rebuild, prove

Write `SPEC.md` with the template in `references/spec.md`: reference numbers, per-shot table, per-move rows, switching
conditions, carries, sound map, signature + once-per-video flags, what it avoids, feasibility (what code can build, what
needs real footage or screen recordings), and `## 9. Every layer` (one row per line of `references/coverage.md`). Then:

```bash
python scripts/coverage.py REF_breakdown/       # must print PASS; it lists every event, change, sound and layer you skipped
```

Rebuild, then prove it with the same measurer:

```bash
python scripts/compare.py REF.mp4 REBUILD.mp4            # same timing: score /100 + frame-exact fixes
python scripts/compare.py REF.mp4 NEW_EDIT.mp4 --style   # new script in the same style: style numbers pass/fail
python scripts/pops.py REBUILD.mp4                       # anything that appears/vanishes with no in-between frames
```

- A **copy** must score >= 90 and fix every listed frame offset > 3 f.
- A **new edit in the reference's style** must pass `--style` (pace, CV, still share, builds, hook rate, sound sync)
  and must NOT copy the reference's cuts or scenes: *a reference's cuts are not its style; keep its language, change
  its idea.* Match its light (brightness curve, contrast), not its exact hues.
- `pops.py` must show no unplanned POP lines.
- Then a **fresh reviewer** (a new agent or person who did not build it) checks it against the strips, default reject.
- Fix order: layout, then type, then colour, then motion. Two failed fixes on one issue -> change the approach once,
  then log it and move on.

## Files

- `scripts/breakdown.py` - pass 1, all measured numbers + sheets
- `scripts/flatten.py` - a filmed laptop/TV/monitor -> the film on it, flat
- `scripts/events.py` - in / move / out inventory of every element
- `scripts/sfx.py` - sound map: kind, level over the bed, decay, brightness, beat, matching move
- `scripts/transcribe.py` - speech: every line and word with time and frame (ElevenLabs with a key, else local faster-whisper)
- `scripts/coverage.py` + `references/coverage.md` - the completeness gate and its list of layers
- `scripts/shots.py` - cuts + transition kinds (used by breakdown.py; runs alone too)
- `scripts/element.py` - one element's own motion, camera removed, every property fitted (pass 3)
- `scripts/curve.py` - ease fitting (`fit_v2`) and `--values` for numbers read by eye
- `bench/` - the benchmark with known answers, scorers, and RESULTS.md (vs TransNetV2 and REM)
- `scripts/compare.py` - prove a rebuild (timing score or style check)
- `scripts/pops.py` - single-frame pop check
- `references/spec.md` - the SPEC.md template with every field (clone mode)
- `references/style.md` - the STYLE.md template: rules + vocabulary, no shot list (learn mode)
- `references/numbers.md` - typical numbers (durations, eases, staggers, pace) to sanity-check readings
- `references/tools.md` - optional heavier tools (shot detection, OCR, stems, point tracking, element masks) with
  licences, and when each beats the built-in scripts

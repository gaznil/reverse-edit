# reverse-edit

**Turn any video edit into a frame-exact, measured rebuild spec, then prove your rebuild matches it.**

An Agent Skill (Claude Code, Codex, any agent that reads `SKILL.md`) plus a set of small Python scripts. Give it a reel, ad,
launch film or motion graphic and it measures what AI vision models can't: the exact frame of every cut, how long
every shot holds, how fast the edit breathes, where the camera pushes, which ease curve a move uses (as a GSAP name and
a CSS cubic-bezier), and whether the cuts really land on the sound or only look like they do.

Then it checks your copy (or your new edit in the same style) with the **same measurer**, and lists the fixes frame by
frame: *"change 7 (ref f231): yours lands at f235, move it 4 f earlier."*

CPU only. No GPU, no API key or account needed. `numpy` + `opencv-python` (+ `ffmpeg` for sound).

## Why

Asking a vision model "how was this edited?" gets you confident guesses: it can't count frames, can't tell a zoom from a
push-in, and calls every curve "smooth easing". Rebuilds made from guesses look close in a still and wrong in motion.
reverse-edit measures first, tags every line as **measured / estimated / seen / not recoverable**, and only then
describes.

## Install

```bash
git clone https://github.com/gaznil/reverse-edit ~/.claude/skills/reverse-edit
pip install numpy opencv-python
```

Then just say *"break down this reel"*, *"copy this edit's style"* or *"what easing is this?"* with a video path.

## What you get

```bash
python scripts/breakdown.py ref.mp4
```

```
- changes: 27 hard + 2 soft = 46.0/min
- shot length: median 0.15 s, CV 1.66 (< 0.25 = metronome), longest/shortest x80.5
- still share: 51%  longest still: 1.33 s at 36.47 s
- bursts (>=3 changes in 1.5 s) at: [3.7, 6.7, 14.07, 16.47, 21.2, 25.1]
- changes landing on a strong sound (+-3 f): 14/29 vs chance 40% -> sync is NOT proven
| 13 | 330 | 11.0 | cut + brightness flip (dark->light, invert?) | 10.983 |
| 5 | 4.1 | 2.6 | push in x1.82, pan right 12%w/s, tilt down 20%w/s; parallax unlikely |
```
(a real 38 s Instagram reel)

Plus `sheets/`: the hook at 0.25 s steps, one frame per shot, and a **14-frame strip around every change**, which is
the only honest way to read a transition.

```bash
python scripts/curve.py ref.mp4 --from 120 --to 150 --roi 300,600,200,80 --prop y
# e.g. -> 21 frames, ease-out, overshoot 0%, closest power3.out = cubic-bezier(0.25,1,0.5,1), verdict: fitted
python scripts/compare.py ref.mp4 rebuild.mp4            # timing score /100 + frame-exact fixes
python scripts/compare.py ref.mp4 new-edit.mp4 --style   # same style, new script: pace/CV/still/builds/sync pass-fail
python scripts/pops.py rebuild.mp4                        # anything that pops in/out with no animation
```

### Break down everything, not just the cuts

```bash
python scripts/flatten.py ref.mp4 --anchors "F:x,y,x,y,x,y,x,y"  # only if ref films a screen: pulls out the flat film
python scripts/events.py ref.mp4            # everything that enters, moves or leaves, with frames and an ease hint
python scripts/sfx.py ref.mp4               # every sound: when, how loud, how long, which move it goes with
python scripts/transcribe.py ref.mp4        # if someone talks: every word with its time and frame
python scripts/coverage.py ref_breakdown/   # fails and lists what your spec skipped, across 31 layers
```

`transcribe.py` is the one optional extra: it runs locally and free with `pip install faster-whisper`. If `ELEVENLABS_API_KEY` is set it uses
ElevenLabs instead, which uploads the audio and uses your credits; `--local` keeps it on your computer.

Honest limits: the sound names in `sfx.py` are guesses, so listen before trusting them. Very busy sections come out of
`events.py` as one entry, and soft 3D films or fast graphics montages can hide cuts, so check those on the frame sheets.

## The method (in `SKILL.md`)

1. **Measure** before describing (`breakdown.py`).
2. **Read the evidence**: strips only for motion; four questions at every change; what survives each cut (*carry*);
   what moves with the hero and what deliberately doesn't; what every element is *for*; and the **switching condition**:
   when a video uses two caption styles, the rule for which one appears *is* the style.
3. **Measure every big move**: two estimators must agree, or write keyframes and say "not recoverable".
4. **Write the spec, pass the coverage check, rebuild, prove**: copy >= 90/100, or a new edit passes `--style` without copying a single cut.
   *A reference's cuts are not its style. Keep its language, change its idea.*

## Compared with the alternatives

See [COMPARISON.md](COMPARISON.md). In short: it's the only one that measures cuts, soft transitions, pace, camera,
light, sound sync and ease curves in one pass, carries the full reading method, and proves both copies and new edits.
Where another tool is better at one thing (REM for per-element tracking on busy footage, TransNetV2 for long dissolves),
the comparison says so and `references/tools.md` shows how to plug it in.

## License

MIT. If it saved you a day of scrubbing frames, a star helps others find it.

<sub>Ideas learned from, with thanks: [dissect](https://github.com/0xpratzyy/dissect) · [OpenMotion](https://github.com/nexu-io/openmotion) · [REM](https://github.com/sidart10/rem) · [onetake](https://github.com/feitangyuan/onetake) · [motion-video-skill](https://github.com/unclejobs-ai/motion-video-skill) · [reel-style-clone](https://github.com/mrpaidsocial/mrpaidsocial-video-editor-agent) · [motiscope](https://github.com/kumarsashank/motiscope) · [reanimate](https://github.com/niazmorshed2007/reanimate) · [simcraft](https://github.com/dotslashsimran/simcraft) · [reelmimic](https://github.com/edenfunf/reelmimic) · [framesmith](https://github.com/Ar9av/framesmith) · [rea-video](https://github.com/JuneYaooo/rea-video) · [Cinetic](https://github.com/Leonxlnx/cinetic)</sub>

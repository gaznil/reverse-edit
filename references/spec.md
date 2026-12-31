# SPEC.md template

Copy this into the reference's breakdown folder and fill every field. Tag every value:
`[m]` measured, `[e]` estimated, `[s]` seen, `[nr]` not recoverable.

```markdown
# SPEC: <reference name>

## 0. Source
file, resolution, fps, frames, duration [m] | recompressed copy? (yes -> fine numbers are "about")
Feasibility: what code can build / what needs real footage, screen recordings or 3D.

## 1. Reference numbers [m]  (from measured.md)
changes/min | hard vs soft | shot length median, CV (>= 0.25 else metronome), longest/shortest |
hook cut rate vs body | still share | builds per shot | bursts | longest still | energy map line
Which clock leads: voice / music / picture. Sound leads picture by N f.

## 2. Look
Light: brightness curve shape, contrast, where highlights sit [m]. Palette per section (hex) [m].
Type: families, weights, case, tracking, size relative to frame height, line breaks [s].
Layout: safe areas, where text sits relative to the subject (not in pixels) [s].
Texture/grain/blur/glow [s].

## 3. Shots
| # | frames | length | camera (label + numbers) | subject + framing | what it is FOR | carry out |

## 4. Changes (one row per change in measured.md)
| # | frame | kind | span f | comes from / how | changes | leaves how | edge | carry | sound at frame |

## 5. Moves (every big or feel-defining move)
| name (+ E ids) | in: how it enters + frames | trigger (word/beat + why there) | placement | from -> to | ease (GSAP + bezier) |
overshoot / settle | coupled / NOT moving | hold (what keeps moving) | out: how it leaves + frames | sound (+ S ids) | tag |
No empty cells: "none" is an answer. coverage.py needs columns starting with in, ease, hold, out, sound.
Keyframes for big moves: frame -> value at start, speed peak, end.

## 6. Systems
Switching conditions: "<treatment A> when <condition>, <treatment B> when <condition>" - tested on every instance.
Caption system: entry, hold, exit, emphasis rule, max words per line, position rule.
Signature move: ... | Once-per-video tricks: ... | What it avoids: ...

## 7. Sound map
| S id | frame | cue (what it sounds like) | length | level over bed / voice | tied to which move |
Music: tempo, beat zero, sections, drop, silences.

## 8. Rebuild rules
Copy: target compare.py >= 90.  New edit: pass compare.py --style; keep the language, change the idea;
match the light, not the hues; one signature move of your own that is in no reference.

## 9. Every layer
| layer | answer [tag] |   <- one row for every line of references/coverage.md

Sheets read: <every strip, events and sound sheet opened>
```

## Naming moves

Give every move a short reusable name (e.g. "mask-up reveal", "invert cut", "push-through", "per-word crossfade") and
keep a library of names across references. Names are vocabulary for picking moves fast; the measured fields above are
what makes a rebuild match.

# Every layer of a video (the list nobody should have to dictate)

A request such as "break this down" always means all of these, named or not. Answer every row in SPEC.md under
`## 9. Every layer`, first cell = the bold name, each answer tagged `[m]` `[e]` `[s]` `[nr]`. "None `[s]`" is an answer; a missing
row is not. `scripts/coverage.py` fails the breakdown until all are answered.

| layer | answer this |
|---|---|
| **light** | brightness curve, where the highlight sits, glow, vignette, how light changes at each beat |
| **colour** | hexes per section, what each colour means, how it shifts, one accent or many |
| **type** | family/closest match, weight, size as % of height, tracking, case, line breaks, colour, gradient |
| **layout** | position as % of frame, margins, alignment, empty space, does the eye stay in one spot across a change |
| **depth** | layers back to front, parallax, blur by distance, shadows, occlusion, real 3D or flat |
| **texture** | grain, noise, scan lines, paper, glass, compression |
| **camera** | every move: pan, push, tilt, roll, follow, orbit, whip; start, peak, end, ease, what it follows |
| **enters** | for EVERY element: from where, by what (mask, scale, blur, draw, type, assemble), frames, ease |
| **eases** | fitted per move, keyframes where the family is unclear, where the speed peaks, overshoot, settle, anticipation |
| **hold** | what keeps moving while it is read, for how long, amount |
| **secondary** | what reacts to the hero: neighbours making room, trails, sparks, shadow, reflection, ripples |
| **exits** | for EVERY element: how, where to, frames, ease, or what covers it |
| **transitions** | kind, frames, edge, what drives it, what it hides |
| **carry** | what survives each boundary: object, position, colour, direction, speed |
| **stagger** | order and gap in frames: per letter, word, item; accelerating or even |
| **blur** | motion blur length vs speed, focus pulls, zoom blur, afterimages |
| **vfx** | flash, flare, streak, chromatic fringe, shock ring, glow, particles, distortion: frames, size, rise and fall |
| **interface** | each control: hover, press depth, release, ripple, cursor path, caret blink, typing gaps per key, scroll |
| **text content** | every word on screen with first and last frame |
| **pace** | changes/min, still share, bursts, energy curve, how speed builds and rests |
| **story** | job of each section, question it opens, payoff, the turn |
| **attention** | first thing seen in each shot, contrast, what is dimmed, one hero or many |
| **sfx** | every effect: frame, kind, length, brightness, level over the bed, its move (`sound.md`) |
| **music** | tempo, beat zero, sections, drop, instruments, energy, where picture sits on the grid |
| **silence** | dips and stops, their length, what lands after |
| **sync** | which clock leads, by how many frames, share of changes on a sound vs chance |
| **loop** | does the end meet the start, how |
| **once-only** | signature move, tricks used a single time |
| **avoids** | what a lesser version would have done that this one never does |
| **feasibility** | what code can build, what needs footage, how |
| **beat it** | the reference's weak spots and how the new work does better |

Then ask once more: *what in this video have I not written down?* Scrub `events.md` and the frame edges, and add it.

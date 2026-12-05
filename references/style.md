# STYLE.md template (learn mode)

Use after passes 1-3 when the goal is NEW work in a reference's style. Write rules and vocabulary, not a shot list:
nothing here should let someone rebuild the reference's scenes in order. Tag values `[m]` measured, `[e]` estimated,
`[s]` seen, `[nr]` not recoverable. With several references, give each number as a range and say which ref sets each end.

```markdown
# STYLE: <name> (from <ref 1>, <ref 2>, ...)

## 1. Pace (ranges) [m]
changes/min | shot-length CV | longest/shortest | still share | builds per shot | bursts/min | hook vs body rate
Which clock leads (voice / music / picture); sound leads picture by N f.

## 2. Light + colour
brightness curve habits (dark base, bright punches?), contrast, palette families per section [m]

## 3. Type + layout [s]
families, weights, case, size vs frame height, where text sits relative to the subject, max words per line

## 4. Move vocabulary (one row per move type, not per occurrence)
| name | what it looks like | duration range (f) | ease (GSAP + bezier) | overshoot | coupled / still | sound with it | used for |

## 5. Switching conditions (the real style)
"<treatment A> when <condition>; <treatment B> when <condition>" - each tested against every instance in every ref.
Transitions: which kind for which kind of story beat. Captions: which style for which kind of line.

## 6. Carry habits
What usually survives a cut (an object, a colour, motion direction) and how the next shot enters.

## 7. Signature + limits
Signature move(s) | once-per-video tricks (never twice) | what the style avoids

## 8. Room to make it new
Which parts are fixed (the style) and which are free (story, scenes, order, new moves that fit the rules).
```

Prove a new edit: `compare.py REF NEW --style` against each reference (inside the range = in the family) and
`pops.py NEW`. Never score a learn-mode edit with the timing score - a new script should not share the reference's cuts.

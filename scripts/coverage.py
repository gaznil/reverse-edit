#!/usr/bin/env python3
"""reverse-edit / coverage.py - is the breakdown COMPLETE? Fails (exit 1) and lists what is missing. Run it before building.

  python scripts/coverage.py REF_breakdown/ [--spec SPEC.md]

Checks SPEC.md (or STYLE.md) against what was measured: every layer of references/coverage.md answered, every BIG event,
every change and every BIG sound accounted for (its id or its frame appears, or a listed range covers it), every move row
with in, ease, hold, out and sound filled, no empty cells, no "TODO"/"etc". An answer may be "none [s]" - silence may not.
"""
import argparse, json, re, sys
from pathlib import Path
LAYERS = ["light", "colour", "type", "layout", "depth", "texture", "camera", "enters", "eases", "hold", "secondary", "exits", "transitions", "carry",
          "stagger", "blur", "vfx", "interface", "text content", "pace", "story", "attention", "sfx", "music", "silence", "sync", "loop", "once-only", "avoids", "feasibility", "beat it"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("folder"); ap.add_argument("--spec"); a = ap.parse_args()
    d = Path(a.folder); sp = Path(a.spec) if a.spec else next((p for p in (d / "SPEC.md", d / "STYLE.md") if p.exists()), d / "SPEC.md")
    if not sp.exists(): sys.exit(f"FAIL: no spec at {sp}")
    s = sp.read_text(encoding="utf-8"); low = s.lower(); bad = []
    clone = sp.name.upper().startswith("SPEC"); J = lambda n: json.loads((d / n).read_text(encoding="utf-8")) if (d / n).exists() else None
    for n in ("measured.json", "events.json", "sound.json"):
        if J(n) is None: bad.append(f"not measured: {n} missing (run breakdown.py / events.py / sfx.py)")
    sec = re.search(r"##[^\n]*every layer(.*?)(\n## |\Z)", s, re.I | re.S); rows = {}
    for l in (sec.group(1) if sec else "").splitlines():
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) >= 2: rows[re.sub(r"[*`]", "", c[0]).lower()] = " ".join(c[1:]).strip()
    for l in LAYERS:
        v = next((v for k, v in rows.items() if k.startswith(l)), None)
        if not v: bad.append(f"layer not answered: {l}")
        elif not re.search(r"\[(m|e|s|nr)\]", v): bad.append(f"layer has no evidence tag [m]/[e]/[s]/[nr]: {l}")
    ids = set(re.findall(r"\b[ES]\d+\b", s))
    for p, x, y in re.findall(r"\b([ES])(\d+)\s*(?:-|–|to)\s*[ES]?(\d+)\b", s): ids |= {f"{p}{k}" for k in range(int(x), int(y) + 1)}
    fr = [(int(x), int(y)) for x, y in re.findall(r"\bf?(\d+)\s*(?:-|–)\s*f?(\d+)\b", s)]; one = {int(x) for x in re.findall(r"\bf(\d+)\b", s)} | {x for x, _ in fr} | {y for _, y in fr}
    near = lambda f, t=3: any(abs(f - o) <= t for o in one)
    if clone:
        ev = J("events.json"); so = J("sound.json"); me = J("measured.json")
        m = [e["id"] for e in (ev or {"events": []})["events"] if e["big"] and e["id"] not in ids];  m and bad.append(f"{len(m)} BIG events not accounted for: {' '.join(m)}")
        m = [r["id"] for r in (so or {"sounds": []})["sounds"] if r["big"] and r["id"] not in ids];  m and bad.append(f"{len(m)} BIG sounds not accounted for: {' '.join(m)}")
        m = [f"f{t['frame']}" for t in (me or {"transitions": []})["transitions"] if not near(t["frame"])]; m and bad.append(f"changes with no row: {' '.join(m)}")
    mv = re.search(r"##[^\n]*(moves|vocabulary)[^\n]*\n(.*?)(\n## |\Z)", s, re.I | re.S); t = [l for l in (mv.group(2) if mv else "").splitlines() if l.strip().startswith("|")]
    if len(t) < 3: bad.append("no table of moves")
    else:
        head = [c.strip().lower() for c in t[0].strip().strip("|").split("|")]
        for need in (["in", "ease", "hold", "out", "sound"] if clone else ["ease", "sound"]):
            if not any(h.startswith(need) for h in head): bad.append(f"moves table has no '{need}' column")
        for l in t[2:]:
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if len(c) != len(head): bad.append(f"move row has {len(c)} cells, needs {len(head)}: {c[0][:40]}")
            elif any(x in ("", "?", "-") for x in c): bad.append(f"move row with an empty cell ({', '.join(h for h, x in zip(head, c) if x in ('', '?', '-'))}): {c[0][:40]}")
    for w in ("todo", "tbd", " etc", "and so on"):
        if w in low: bad.append(f"vague word in the spec: '{w.strip()}'")
    if clone and "sheets read:" not in low: bad.append("no 'Sheets read:' line - list every strip / events sheet you opened")
    print("COVERAGE " + ("PASS" if not bad else f"FAIL - {len(bad)} gaps")); [print(" -", b) for b in bad]; sys.exit(bool(bad))


if __name__ == "__main__": main()

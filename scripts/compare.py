"""reverse-edit / compare.py - prove the rebuild with the SAME measurer that read the reference.

  python scripts/compare.py REF.mp4 REBUILD.mp4            # timing rebuild: score /100 + frame-exact fixes
  python scripts/compare.py REF.mp4 NEW_EDIT.mp4 --style   # new edit in the ref's style: style numbers only
(measured.json files work too, from breakdown.py)

Timing score: changes 35, brightness curve 20, motion curve 15, pace 10, sound 10, format 10.
Style check: cuts/min, shot-length CV, length range, still share, builds/shot, hook rate, sound sync -
each within a tolerance of the reference, pass/fail per line. A new script will not share the ref's cuts
("a reference's cuts are not its style"), so never use the timing score for a new edit.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent


def load(p):
    p = Path(p)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    out = Path(tempfile.mkdtemp()) / "bd"
    subprocess.run([sys.executable, str(HERE / "breakdown.py"), str(p), "--out", str(out), "--no-sheets"],
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads((out / "measured.json").read_text(encoding="utf-8"))


def corr(a, b, n=200):
    if len(a) < 3 or len(b) < 3:
        return 0.0
    x = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
    y = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
    if x.std() < 1e-6 or y.std() < 1e-6:
        return 1.0 if abs(x.mean() - y.mean()) < 5 else 0.0
    return float(np.corrcoef(x, y)[0, 1])


def smooth(v, k):
    v = np.asarray(v, float)
    return np.convolve(v, np.ones(k) / k, mode="same") if len(v) > k else v


def timing(r, m):
    fps = r["probe"]["fps"]
    fixes, score = [], {}
    rc = [t["frame"] for t in r["transitions"]]
    scale = m["probe"]["frames"] / max(r["probe"]["frames"], 1)
    mc = [t["frame"] for t in m["transitions"]]
    used, pts = set(), 0.0
    for k, f in enumerate(rc):
        target = round(f * scale)
        cand = [(abs(g - target), g) for g in mc if g not in used]
        if cand and min(cand)[0] <= 8:
            dist, g = min(cand)
            used.add(g)
            pts += 1 if dist <= 3 else 0.5
            if dist > 1:
                fixes.append((dist, f"change {k+1} (ref f{f}): yours lands at f{g}, move it to f{target} "
                                    f"({'earlier' if g > target else 'later'} by {dist} f)"))
        else:
            fixes.append((99, f"change {k+1} (ref f{f}, {r['transitions'][k]['kind']}): MISSING near f{target}"))
    extra = [g for g in mc if g not in used]
    for g in extra:
        fixes.append((50, f"extra change at f{g} that the ref does not have"))
    denom = max(len(rc), 1) + 0.5 * len(extra)
    score["changes"] = 35 * pts / denom if rc else (35 if not mc else 20)
    score["brightness"] = 20 * max(0, corr(r["brightness_per_0.1s"], m["brightness_per_0.1s"]))
    lr, lm = np.mean(r["brightness_per_0.1s"]), np.mean(m["brightness_per_0.1s"])
    if abs(lr - lm) > 15:
        score["brightness"] *= 0.7
        fixes.append((40, f"overall brightness {lm:.0f} vs ref {lr:.0f} (0-255): match the LIGHT, not the hues"))
    k = max(3, int(fps / 4))
    score["motion"] = 15 * max(0, corr(smooth(r["motion_per_frame"], k), smooth(m["motion_per_frame"], k)))
    nr, nm = r["numbers"], m["numbers"]
    pace = 1 - min(1, abs(nm["cuts_per_min"] - nr["cuts_per_min"]) / max(nr["cuts_per_min"], 1))
    if nr.get("shot_len_cv") and nm.get("shot_len_cv"):
        pace = (pace + 1 - min(1, abs(nm["shot_len_cv"] - nr["shot_len_cv"]) / nr["shot_len_cv"])) / 2
    score["pace"] = 10 * pace
    sr, sm = r["sound"], m["sound"]
    if sr.get("available") and sm.get("available"):
        score["sound"] = 10 * max(0, corr(sr["rms_db_per_0.1s"], sm["rms_db_per_0.1s"]))
    else:
        score["sound"] = 10 if not sr.get("available") else 0
        if sr.get("available"):
            fixes.append((60, "rebuild has no sound - the ref does"))
    pr, pm = r["probe"], m["probe"]
    f = 10
    if abs(pr["width"] / pr["height"] - pm["width"] / pm["height"]) > 0.01:
        f -= 5; fixes.append((70, f"aspect {pm['width']}x{pm['height']} vs ref {pr['width']}x{pr['height']}"))
    if abs(pr["duration"] - pm["duration"]) / pr["duration"] > 0.03:
        f -= 5; fixes.append((30, f"duration {pm['duration']} s vs ref {pr['duration']} s - build to the measured frame count"))
    score["format"] = f
    return score, [x for _, x in sorted(fixes, key=lambda z: -z[0])]


def style(r, m):
    nr, nm = r["numbers"], m["numbers"]
    rows = []

    def check(name, a, b, tol, rel=True):
        if a is None or b is None:
            rows.append((name, a, b, "n/a")); return
        ok = abs(b - a) <= (tol * abs(a) if rel else tol)
        rows.append((name, a, b, "ok" if ok else "OFF"))
    check("changes per min", nr["cuts_per_min"], nm["cuts_per_min"], 0.3)
    check("shot length CV", nr["shot_len_cv"], nm["shot_len_cv"], 0.35)
    check("still share", nr["still_share"], nm["still_share"], 0.12, rel=False)
    check("builds per shot", nr["builds_per_shot"], nm["builds_per_shot"], 0.5)
    check("hook cut rate vs body", nr["hook_cut_rate_vs_body"], nm["hook_cut_rate_vs_body"], 0.5)
    check("bursts per min", len(nr["bursts_at_s"]) / r["probe"]["duration"] * 60,
          len(nm["bursts_at_s"]) / m["probe"]["duration"] * 60, 0.5)
    sr, sm = r["sound"], m["sound"]
    if sr.get("available"):
        rows.append(("changes land on a sound", sr["changes_on_a_sound"], sm.get("changes_on_a_sound"),
                     "ok" if (not sr["sync_is_real"]) or sm.get("sync_is_real") else "OFF"))
    if nm.get("shot_len_cv") is not None and nm["shot_len_cv"] < 0.25:
        rows.append(("metronome check (CV >= 0.25)", "", nm["shot_len_cv"], "OFF"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("mine")
    ap.add_argument("--style", action="store_true")
    a = ap.parse_args()
    r, m = load(a.ref), load(a.mine)
    if a.style:
        rows = style(r, m)
        print(f"{'number':28} {'ref':>10} {'yours':>10}  result")
        for n, x, y, res in rows:
            fx = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
            print(f"{n:28} {fx(x):>10} {fx(y):>10}  {res}")
        off = sum(1 for *_, res in rows if res == "OFF")
        print("STYLE PASS" if off == 0 else f"STYLE: {off} number(s) off - fix those before showing anyone")
        return
    score, fixes = timing(r, m)
    total = sum(score.values())
    print("  ".join(f"{k} {v:.0f}" for k, v in score.items()))
    print(f"TOTAL {total:.0f}/100")
    for x in fixes[:25]:
        print(" -", x)


if __name__ == "__main__":
    main()

"""Score per-element motion measuring on the benchmark clips (bench/data/motion, truth.json).

  python bench/score_motion.py [--data bench/data] [--only ours,rem_ceiling,rem_on_ours,v1] [--limit N]

Runs per clip and per quality (clean / ig):
  ours          element.py: no masks given, camera removed by registration, ECC tracking, opacity from a plate
  rem_ceiling   REM's own fitter (motionre/fit.py, BIC) on the TRUE values = REM with perfect SAM 3 masks and a
                perfect camera. This is the best REM can possibly score; real REM runs add mask and camera error
  rem_on_ours   REM's fitter on OUR tracked values (separates tracker quality from fitter quality)
  v1            the original curve.py (template match / ORB, integer-frame fitter) on the same ROI

Metrics per property that moves:
  name      ease name exactly right (claimed name only; REM's "unknown" = no name)
  family    right direction class (in / out / inOut / linear / back) - what decides the feel
  curve     max gap between the measured curve and the true curve over the clip, % of the move (timing+shape);
            under 5% looks identical when rebuilt
  start/end mean error of the move's start and end, frames
"""
import argparse, json, sys, time, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import curve  # noqa: E402
import rlib  # noqa: E402

REM = ROOT / "bench" / "_rivals" / "rem" / "skills" / "reverse-engineer-motion" / "scripts"


def true_curve(t, n):
    f = curve.FAMILIES[t["ease"]] if t["ease"] in curve.FAMILIES else curve.EASES[t["ease"]][0]
    u = np.clip((np.arange(n) - t["start"]) / t["dur_frames"], 0, 1)
    return f(u)


def pred_curve(ease, t0, t1, n):
    f = curve.FAMILIES.get(ease) or curve.FAMILIES.get(ease.replace("none", "none (linear)")) \
        or (curve.EASES[ease][0] if ease in curve.EASES else None) or REM_EASES().get(ease)
    u =np.clip((np.arange(n) - t0) / max(1e-6, t1 - t0), 0, 1)
    return f(u)


_rem = None


def REM_EASES():
    rem_fit()
    return _rem.EASES


def rem_fit():
    global _rem
    if _rem is None:
        sys.path.insert(0, str(REM))
        from motionre import fit as F, series as S
        _rem = F
        F._save = lambda *a, **k: None
        _rem._S = S
    return _rem


def rem_fit_values(vals, fps):
    F = rem_fit()
    t = np.arange(len(vals)) / fps
    v = np.array(vals, float)

    class Eff:
        def meta(self):
            return {"fps": fps}
    F.series.get = lambda e, name: (t, v, {"unit": "u"})
    try:
        r = F.fit_move(Eff(), "q")
    except SystemExit:
        return None
    best = r["best"]
    t0, t1 = r["fit"]["t0"] * fps, r["fit"]["t1"] * fps
    return {"ease": r["ease"], "best": best, "t0": t0, "t1": t1}


def family(name):
    if name is None or name == "unknown":
        return None
    if name.startswith("none"):
        return "linear"
    if name.startswith("back"):
        return "back." + ("out" if ".out" in name else "in")
    return name.split(".")[-1]


def norm_name(n):
    if n is None:
        return None
    n = n.replace("none (linear)", "none")
    return {"back.out": "back.out(1.7)", "back.in": "back.in(1.7)"}.get(n, n)


def metrics(t, prop, ease_claimed, ease_best, t0, t1):
    n = t["frames"]
    tc = true_curve(t, n)
    pc = pred_curve(ease_best, t0, t1, n)
    # an exit with a fade or a prop whose truth runs high->low: progress curves are both 0->1, compare directly
    return {"name": int(norm_name(ease_claimed) == norm_name(t["ease"])),
            "family": int(family(ease_best) == family(t["ease"])),
            "curve": float(np.abs(tc - pc).max() * 100),
            "startend": (abs(t0 - t["start"]) + abs(t1 - t["end"])) / 2}


def run_ours(path, t):
    import element
    return element.run(str(path), 0, t["frames"] - 1, t["roi"], t["roi_frame"], props=None)


def run_v1(path, t):
    """Original curve.py: ROI must be on the FIRST frame, so it is shifted there from the rest frame."""
    import curve_v1
    sc, r = t["screen_centre"], t["roi_frame"]
    x, y, w, h = t["roi"]
    dx, dy = sc[0][0] - sc[r][0], sc[0][1] - sc[r][1]
    roi0 = [int(x + dx), int(y + dy), w, h]
    out = {}
    for p in t["props"]:
        try:
            vals, fps = curve_v1.track(str(path), 0, t["frames"] - 1, roi0, p)
            a = curve_v1.analyse(vals, fps)
            out[p] = {"ease": a["closest_gsap"][0]["ease"], "t0": a["start_frame"], "t1": a["end_frame"] + 1}
        except SystemExit:
            out[p] = None
        except Exception:
            out[p] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--only", default="ours,rem_ceiling,rem_on_ours,v1")
    ap.add_argument("--limit", type=int, default=999)
    ap.add_argument("--quality", default="clean,ig")
    a = ap.parse_args()
    data = Path(a.data)
    truth = json.loads((data / "truth.json").read_text())["motion"][:a.limit]
    dets = a.only.split(",")
    cache_p = data / "motion_cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    rows = {f"{d}/{q}": [] for d in dets for q in a.quality.split(",")}
    for q in a.quality.split(","):
        for t in truth:
            path = data / "motion" / q / f"{t['name']}.mp4"
            key = f"{q}/{t['name']}"
            if ("ours" in dets or "rem_on_ours" in dets) and key not in cache:
                t0_ = time.time()
                try:
                    cache[key] = run_ours(path, t)
                except Exception as e:
                    cache[key] = {"error": str(e), "props": {}, "values": {}}
                cache[key]["sec"] = round(time.time() - t0_, 1)
                cache_p.write_text(json.dumps(cache))
            ours = cache.get(key)
            v1 = run_v1(path, t) if "v1" in dets else {}
            for p in t["props"]:
                tv = t["values"][p]
                for d in dets:
                    m = None
                    if d == "ours":
                        fr = ours["props"].get(p)
                        if fr and "ease" in fr:
                            m = metrics(t, p, fr["ease"] if fr["named"] else None, fr["ease"], fr["t0"], fr["t1"])
                    elif d == "rem_ceiling":
                        tvv = np.array(tv, float)
                        if p != "opacity" and "opacity" in t["props"]:   # no mask can see an invisible element
                            tvv[np.array(t["values"]["opacity"]) < 0.15] = np.nan
                        r = rem_fit_values(tvv, t["fps"])
                        if r:
                            m = metrics(t, p, r["ease"], r["best"], r["t0"], r["t1"])
                    elif d == "rem_on_ours":
                        vals = ours.get("values", {}).get(p)
                        r = rem_fit_values(vals, t["fps"]) if vals else None
                        if r:
                            m = metrics(t, p, r["ease"], r["best"], r["t0"], r["t1"])
                    elif d == "v1":
                        r = v1.get(p)
                        if r:
                            m = metrics(t, p, r["ease"], r["ease"], r["t0"], r["t1"])
                    rows[f"{d}/{q}"].append({"clip": t["name"], "prop": p, "ease": t["ease"], "bg": t["bg"],
                                             "camera": t["camera"], "m": m})
            print(q, t["name"], t["ease"], t["props"], t["bg"], t["camera"], "|",
                  {d: [(r_["prop"], None if not r_["m"] else (r_["m"]["name"], round(r_["m"]["curve"], 1)))
                       for r_ in rows[f"{d}/{q}"] if r_["clip"] == t["name"]] for d in dets}, flush=True)
    summary = {}
    for k, rs in rows.items():
        ms = [r["m"] for r in rs]
        got = [m for m in ms if m]
        def pct(x):
            return round(100 * x / max(1, len(ms)), 1)
        summary[k] = {"measured": f"{len(got)}/{len(ms)}",
                      "name_exact_pct": pct(sum(m["name"] for m in got)),
                      "family_pct": pct(sum(m["family"] for m in got)),
                      "curve_err_median_pct": round(float(np.median([m["curve"] for m in got])), 1) if got else None,
                      "curve_under5_pct": pct(sum(m["curve"] < 5 for m in got)),
                      "start_end_err_f": round(float(np.mean([m["startend"] for m in got])), 2) if got else None}
        for cut, lab in ((lambda r: r["bg"] == "busy", "busy"), (lambda r: r["camera"] != "none", "camera"),
                         (lambda r: "back" not in r["ease"], "no_back")):
            sub = [r["m"] for r in rs if cut(r)]
            g2 = [m for m in sub if m]
            summary[k][f"under5_{lab}"] = f"{sum(m['curve'] < 5 for m in g2)}/{len(sub)}"
            summary[k][f"name_{lab}"] = f"{sum(m['name'] for m in g2)}/{len(sub)}"
        print(k, json.dumps(summary[k]))
    rlib.save_json({"summary": summary, "rows": rows}, data / "score_motion.json")


if __name__ == "__main__":
    main()

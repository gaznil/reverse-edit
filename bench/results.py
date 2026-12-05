"""Write bench/RESULTS.md from the score files (run after score_shots.py and score_motion.py).

  python bench/results.py
"""
import json
from pathlib import Path

B = Path(__file__).parent


def load(p):
    p = B / p
    return json.loads(p.read_text()) if p.exists() else None


def shots_table(d, title):
    if not d:
        return f"_{title}: not run_\n"
    rows = [f"### {title}", "", "| detector / quality | F1 | precision | recall | hard cuts on the exact frame | kind named right | "
            "soft start/end error (frames) | seconds |", "|---|---|---|---|---|---|---|---|"]
    for k, v in d.items():
        rows.append(f"| {k} | {v['F1']} | {v['precision']} | {v['recall']} | {v['hard_exact']} | {v['kind']} | "
                    f"{v['soft_extent_err_f']} | {v['sec']} |")
    return "\n".join(rows) + "\n"


def main():
    out = ["# Benchmark results", "",
           "Videos with KNOWN answers made by `make_bench.py` (synthetic: procedural photo-like and flat backgrounds, real",
           "GSAP ease functions, camera moves, Instagram-like recompression). Regenerate + rescore:",
           "`python bench/make_bench.py; python bench/score_shots.py; python bench/score_motion.py; python bench/results.py`.",
           "Synthetic clips are not real reels: the cut detector was also checked by eye on real reference reels.", "",
           "## Cuts and transitions (shots.py v2 vs TransNetV2 vs our v1)", ""]
    s1 = load("data/score_shots_v1_transnetv2_ours.json")
    s1o = load("data/score_shots_ours.json")
    if s1 and s1o:
        s1.update(s1o)                       # latest run of ours
    out.append(shots_table(s1, "Main set (12 edits, tuned on)"))
    h = load("data_holdout/score_shots_v1_transnetv2_ours.json")
    ho = load("data_holdout/score_shots_ours.json")
    if h and ho:
        h.update(ho)
    out.append(shots_table(h, "Held-out set (10 edits, seed 99, never tuned on)"))
    out += ["TransNetV2 = the MIT PyTorch port (`transnetv2-pytorch`), CPU, threshold 0.5. It names no transition kinds.", "",
            "## Per-element motion (element.py vs REM's fitter on perfect data vs old curve.py)", ""]
    m = load("data/score_motion.json")
    if m:
        out += ["| method / quality | measured | ease name exact | in/out family right | curve error median % | "
                "curves < 5% off (look identical) | start/end error (f) | busy bg < 5% | camera moving < 5% |",
                "|---|---|---|---|---|---|---|---|---|"]
        for k, v in m["summary"].items():
            out.append(f"| {k} | {v['measured']} | {v['name_exact_pct']}% | {v['family_pct']}% | {v['curve_err_median_pct']} | "
                       f"{v['curve_under5_pct']}% | {v['start_end_err_f']} | {v['under5_busy']} | {v['under5_camera']} |")
        out += ["", "- `rem_ceiling` = REM's own BIC fitter given the TRUE values (= perfect SAM 3 masks + perfect camera, frames",
                "  where the element is invisible hidden). Real REM adds mask and camera error and needs a paid key for others' video.",
                "  It is the bar, not a measured REM run: REM's own self-test does not run on Windows (spawns `ffmpeg` by name).",
                "- `rem_on_ours` = REM's fitter on our tracked values (fitter vs fitter on the same data).",
                "- v1 = curve.py before 5 Dec (template match / ORB, integer-frame fit)."]
    (B / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", B / "RESULTS.md")


if __name__ == "__main__":
    main()

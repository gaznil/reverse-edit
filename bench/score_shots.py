"""Score shot-boundary detectors on the benchmark edits (bench/data/shots, truth.json).

  python bench/score_shots.py [--data bench/data] [--only ours,v1,transnetv2]

Per detector and per quality (clean / ig):
  F1        a true transition counts as found when a prediction overlaps its frames +-2; extra predictions are false
  exact     hard cuts (hard, push-in jump cut, invert cut) found on the exact frame (+-0)
  +-1       ... within one frame
  kind      found transitions whose KIND is right (hard, dissolve, wipe, flash, dip, invert, zoom); TransNetV2 has no kinds
  extent    soft transitions: mean error of the start and end frame
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rlib  # noqa: E402

SOFT = {"dissolve", "wipe", "flash", "dip", "zoom"}
HARDISH = {"hard", "pushcut", "invert"}


def norm_kind(k):
    return "hard" if k == "pushcut" else k


def det_v1(path):
    """The original breakdown.py detector (v1, 5 Dec)."""
    import breakdown_v1 as bd
    v = rlib.probe(path)
    greys, hists, luma = rlib.read_small(path)
    d, hd = bd.frame_diffs(greys, hists)
    out = []
    for i, typ, span in bd.find_cuts(d, hd, v["fps"], hists, greys):
        k = bd.transition_kind(luma, i, span)
        kind = ("flash" if k.startswith("flash") else "dip" if k.startswith("dip") else
                "invert" if "flip" in k else "hard" if k == "cut" else "dissolve")
        a = i if span == 1 else i - span // 2
        b = i if span == 1 else i + span // 2
        out.append((a, b, kind))
    return out


_TN = None


def det_transnetv2(path):
    """TransNetV2 (MIT, PyTorch port, CPU): frames whose transition probability > 0.5, runs merged."""
    global _TN
    import torch, cv2
    from transnetv2_pytorch import TransNetV2
    if _TN is None:
        _TN = TransNetV2(device="cpu")
        _TN.eval()
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(cv2.resize(f, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    x = torch.from_numpy(np.array(fr))
    single, many = _TN.predict_frames(x, quiet=True)
    p = torch.sigmoid(single).numpy() if single.max() > 1 or single.min() < 0 else single.numpy()
    p = np.asarray(p).reshape(-1)
    hot = p > 0.5
    out, i = [], 0
    while i < len(hot):
        if hot[i]:
            j = i
            while j + 1 < len(hot) and hot[j + 1]:
                j += 1
            # TransNetV2 marks the LAST frame of the old shot; first frame of the new shot = +1 for a hard cut
            out.append((i + 1, j + 1, None) if i == j else (i, j, None))
            i = j + 1
        else:
            i += 1
    return out


def det_ours(path):
    import shots
    return [(t["a"], t["b"], t["kind"]) for t in shots.detect(path)["transitions"]]


DETECTORS = {"v1": det_v1, "transnetv2": det_transnetv2, "ours": det_ours}


def score(truth, preds):
    used, found, exact, pm1, nh, kind_ok, ext = set(), 0, 0, 0, 0, 0, []
    for t in truth:
        best = None
        for j, (a, b, k) in enumerate(preds):
            if j in used:
                continue
            if b >= t["a"] - 2 and a <= t["b"] + 2:
                dist = abs((a + b) / 2 - (t["a"] + t["b"]) / 2)
                if best is None or dist < best[0]:
                    best = (dist, j)
        if t["kind"] in HARDISH:
            nh += 1
        if best is None:
            continue
        j = best[1]
        used.add(j)
        found += 1
        a, b, k = preds[j]
        if t["kind"] in HARDISH:
            exact += int(a == t["a"] and b - a <= 1)
            pm1 += int(abs(a - t["a"]) <= 1 and b - a <= 2)
        else:
            ext.append((abs(a - t["a"]) + abs(b - t["b"])) / 2)
        kind_ok += int(k is not None and norm_kind(k) == norm_kind(t["kind"]))
    fp = len(preds) - len(used)
    prec = found / max(1, found + fp)
    rec = found / max(1, len(truth))
    return {"found": found, "truth": len(truth), "fp": fp, "nh": nh, "exact": exact, "pm1": pm1,
            "kind_ok": kind_ok, "ext": ext, "f1": 2 * prec * rec / max(1e-9, prec + rec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--only", default="v1,transnetv2,ours")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    truth = json.loads((data / "truth.json").read_text())["shots"]
    res = {}
    for det in a.only.split(","):
        for q in ("clean", "ig"):
            tot = {"found": 0, "truth": 0, "fp": 0, "nh": 0, "exact": 0, "pm1": 0, "kind_ok": 0, "ext": []}
            t0 = time.time()
            per_kind = {}
            for t in truth:
                preds = DETECTORS[det](data / "shots" / q / f"{t['name']}.mp4")
                s = score(t["transitions"], preds)
                for k in tot:
                    tot[k] = tot[k] + s[k]
                for tt in t["transitions"]:            # recall per kind
                    hit = any(b >= tt["a"] - 2 and a_ <= tt["b"] + 2 for a_, b, _ in preds)
                    pk = per_kind.setdefault(tt["kind"], [0, 0])
                    pk[0] += hit
                    pk[1] += 1
                if a.verbose:
                    print(det, q, t["name"], "truth", [(x["a"], x["b"], x["kind"]) for x in t["transitions"]])
                    print("   pred", preds)
            prec = tot["found"] / max(1, tot["found"] + tot["fp"])
            rec = tot["found"] / max(1, tot["truth"])
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            row = {"F1": round(f1, 3), "precision": round(prec, 3), "recall": round(rec, 3),
                   "hard_exact": f"{tot['exact']}/{tot['nh']}", "hard_pm1": f"{tot['pm1']}/{tot['nh']}",
                   "kind": f"{tot['kind_ok']}/{tot['found']}" if det != "transnetv2" else "-",
                   "soft_extent_err_f": round(float(np.mean(tot["ext"])), 1) if tot["ext"] else None,
                   "recall_by_kind": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_kind.items())},
                   "sec": round(time.time() - t0, 1)}
            res[f"{det}/{q}"] = row
            print(f"{det:11s} {q:5s}", json.dumps(row), flush=True)
    rlib.save_json(res, data / f"score_shots_{'_'.join(a.only.split(','))}.json")


if __name__ == "__main__":
    main()

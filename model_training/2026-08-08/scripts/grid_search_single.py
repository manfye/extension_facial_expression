#!/usr/bin/env python3
"""
Grid search for single-image params (ROADMAP 5.3): pad 25%->35% + clamp, faceSize <18px drop, blurScore (Laplacian var) + illum mean 40-200 gate
- Keeps temporal head tiny (<50KB, <2ms) — only tunes single's crop/gate
- Records all experiments together (CSV + JSON) and finds optimal params
- Uses prepare_data's pad/min_face/blur/illum + eval's single metrics (frame-level + clip mean/last/majority) without retraining head

Grid:
  pad: 0.25, 0.30, 0.35
  min_face: 18, 24
  blur_th: 0 (disable), 50, 100  (gate if blur < th)
  illum: (0,255) disable, (40,200), (50,190)  — gate if illum < low or > high

For efficiency: first prepare 6 combos (pad×min_face) on subset (500 clips, 6 frames each) storing blur/illum per frame, then post-hoc gate over blur/illum thresholds (no re-prepare).
Metrics per combo (6 thresholds): single frame-level, clip last/mean/majority acc + per-class F1 (happy/neutral), gate_rate (fallback), ECE
Optimal: max mean F1 (happy+neutral)/2 with gate_rate <15% and neutral F1 +2-3pp over baseline (pad0.25/min18/0 disable), then verify temporal delta still +35pp

Outputs:
  docs/evals/grid_search_single.csv  — one row per (pad,min_face,blur_th,illum_low,illum_high) with single metrics + gate_rate
  docs/evals/grid_search_single.json — best params + all results
  docs/evals/results/grid_search_best_single.json — copy of best's eval for reference

Usage:
  UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/grid_search_single.py --raw_dir ./data/crema-mp4 --max_clips 500
"""
import argparse, json, csv, itertools, time
from pathlib import Path
import numpy as np
import subprocess, sys, os

LABELS = ["angry","disgust","fearful","happy","neutral","sad"]

def f1_per_class(y_true, y_pred):
    out={}
    for i, lab in enumerate(LABELS):
        tp = np.sum((y_true==i)&(y_pred==i))
        fp = np.sum((y_true!=i)&(y_pred==i))
        fn = np.sum((y_true==i)&(y_pred!=i))
        prec = tp/(tp+fp) if tp+fp>0 else 0
        rec = tp/(tp+fn) if tp+fn>0 else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
        out[lab]=round(float(f1),3)
    return out

def run_prepare(raw_dir, out_path, pad, min_face, max_clips, offset=0):
    cmd = [
        sys.executable, "model_training/prepare_data.py",
        "--dataset","crema","--raw_dir",raw_dir,"--out",out_path,
        "--use_detector","--pad",str(pad),"--min_face",str(min_face),
        "--blur_th","0","--illum_low","0","--illum_high","255",
        "--max_clips",str(max_clips),"--offset",str(offset)
    ]
    env = os.environ.copy()
    env["UV_CACHE_DIR"]=env.get("UV_CACHE_DIR",".tmp-cache")
    # use uv run wrapper already, but direct python also works since we are inside uv
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout[-2000:] if result.stdout else "")
    if result.returncode!=0:
        print(result.stderr[-2000:])
        raise RuntimeError(f"prepare failed pad{pad} min{min_face}: {result.stderr[:500]}")
    return out_path

def eval_single_from_npz(npz_path, blur_th=0, illum_low=0, illum_high=255):
    data = np.load(npz_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    blur = data["blur"] if "blur" in data else np.zeros((len(X),6))
    illum = data["illum"] if "illum" in data else np.zeros((len(X),6))
    # filter surprised (y>=6) for 6-class
    mask = y < len(LABELS)
    if mask.sum()<len(y):
        X,y,blur,illum = X[mask], y[mask], blur[mask], illum[mask]
    N=len(X)
    # gate mask per frame: blur < th OR illum out of [low,high] → gated (uncertain before model)
    # For clip-level, we count gated frames but still have logits; for eval we simulate gating as: if gated, frame is considered fallback (uncertain) and excluded from accuracy? ROADMAP says gate 12% blurry as uncertain before model, not after.
    # So for metrics, we compute gate_rate and also compute accuracy with gated frames excluded (or counted as fallback not in F1). We'll compute both: without gate and with gate filtered.
    # For single frame-level, filter gated frames
    gated_frame = np.zeros_like(blur, dtype=bool)
    if blur_th>0:
        gated_frame |= blur < blur_th
    if illum_low>0 or illum_high<255:
        gated_frame |= (illum < illum_low) | (illum > illum_high)
    # also faceSize already gated via min_face in prepare (fallback), but we have gate counts in face_stats; here we just count frame gate
    gate_rate_frame = gated_frame.mean()
    gate_rate_clip = (gated_frame.mean(axis=1) > 0.5).mean()  # clip gated if >3/6 frames gated (approx)
    # frame-level metrics with gate: exclude gated frames
    # we need y per frame repeated
    y_frame = np.repeat(y, 6)
    blur_flat = blur.reshape(-1)
    illum_flat = illum.reshape(-1)
    X_flat = X.reshape(-1,7)[:, :6]  # 6-class logits
    # gated flat
    gated_flat = gated_frame.reshape(-1)
    # non-gated
    valid = ~gated_flat
    if valid.sum()==0:
        # all gated, fallback to no gate
        valid = np.ones_like(valid, dtype=bool)
        gate_rate_frame = 1.0
    y_valid = y_frame[valid]
    X_valid = X_flat[valid]
    pred_valid = X_valid.argmax(1)
    # compute frame acc/f1
    from collections import Counter
    acc_frame = (pred_valid==y_valid).mean() if len(y_valid)>0 else 0
    f1_frame = f1_per_class(y_valid, pred_valid) if len(y_valid)>0 else {k:0 for k in LABELS}
    # clip-level: for each clip, average non-gated frames; if all gated, use mean of all
    last_accs=[]; mean_accs=[]; maj_accs=[]
    # per clip
    last_preds=[]; mean_preds=[]; maj_preds=[]; y_clip=[]
    for i in range(N):
        clip_y = y[i]
        # per frame gated for this clip
        gated = gated_frame[i]  # 6 bool
        # last-frame
        last_logit = X[i,-1,:6]
        last_pred = last_logit.argmax()
        last_preds.append(last_pred)
        # mean-logit over non-gated frames
        valid_idx = np.where(~gated)[0]
        if len(valid_idx)==0:
            valid_idx = np.arange(6)
        mean_logit = X[i, valid_idx, :6].mean(axis=0)
        mean_pred = mean_logit.argmax()
        mean_preds.append(mean_pred)
        # majority vote over non-gated frame preds
        frame_preds = X[i, :, :6].argmax(axis=1)
        frame_preds_valid = frame_preds[valid_idx]
        # bincount
        bc = np.bincount(frame_preds_valid, minlength=len(LABELS))
        maj_pred = bc.argmax()
        maj_preds.append(maj_pred)
        y_clip.append(clip_y)
    y_clip=np.array(y_clip)
    last_preds=np.array(last_preds); mean_preds=np.array(mean_preds); maj_preds=np.array(maj_preds)
    acc_last = (last_preds==y_clip).mean()
    acc_mean = (mean_preds==y_clip).mean()
    acc_maj = (maj_preds==y_clip).mean()
    f1_last = f1_per_class(y_clip, last_preds)
    f1_mean = f1_per_class(y_clip, mean_preds)
    f1_maj = f1_per_class(y_clip, maj_preds)
    # also neutral/happy focused
    return {
        "gate_rate_frame": round(float(gate_rate_frame),4),
        "gate_rate_clip": round(float(gate_rate_clip),4),
        "frame_acc": round(float(acc_frame),4),
        "frame_f1": f1_frame,
        "last_acc": round(float(acc_last),4),
        "last_f1": f1_last,
        "mean_acc": round(float(acc_mean),4),
        "mean_f1": f1_mean,
        "maj_acc": round(float(acc_maj),4),
        "maj_f1": f1_maj,
        "best_single_acc": round(float(max(acc_last, acc_mean, acc_maj, acc_frame)),4),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="./data/crema-mp4")
    ap.add_argument("--max_clips", type=int, default=500)
    ap.add_argument("--out_csv", default="docs/evals/grid_search_single.csv")
    ap.add_argument("--out_json", default="docs/evals/grid_search_single.json")
    ap.add_argument("--tmp_dir", default="/tmp/grid_search_single")
    args=ap.parse_args()

    pads = [0.25, 0.30, 0.35]
    min_faces = [18, 24]
    blur_ths = [0, 50, 100]
    illums = [(0,255), (40,200), (50,190)]

    combos = list(itertools.product(pads, min_faces, blur_ths, illums))
    print(f"[grid] {len(combos)} combos: pad {pads} min_face {min_faces} blur {blur_ths} illum {illums} on {args.max_clips} clips via {args.raw_dir}")

    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    # step 1: prepare per pad/min_face (6 combos) with blur/illum stored
    base_npzs = {}
    for pad, min_face in itertools.product(pads, min_faces):
        key = (pad, min_face)
        out = f"{args.tmp_dir}/base_pad{pad}_min{min_face}.npz"
        if Path(out).exists():
            print(f"[grid] reuse {out} pad={pad} min={min_face}")
            base_npzs[key]=out
            continue
        print(f"\n[grid] prepare pad={pad} min_face={min_face} -> {out} ({args.max_clips} clips)")
        t0=time.time()
        try:
            # use offset 0 for grid search subset (first max_clips)
            run_prepare(args.raw_dir, out, pad, min_face, args.max_clips, offset=0)
        except Exception as e:
            print(f"[grid] prepare failed {e}, skipping")
            continue
        print(f"[grid] done {out} in {time.time()-t0:.0f}s")
        base_npzs[key]=out

    # step 2: evaluate each blur/illum threshold post-hoc
    rows=[]
    for pad, min_face, blur_th, illum_tuple in combos:
        illum_low, illum_high = illum_tuple
        base = base_npzs.get((pad, min_face))
        if not base or not Path(base).exists():
            continue
        res = eval_single_from_npz(base, blur_th, illum_low, illum_high)
        # neutral/happy focused metric: (happy+neutral)/2 mean F1
        happy_neutral_mean = (res["mean_f1"]["happy"] + res["mean_f1"]["neutral"])/2
        row = {
            "pad": pad, "min_face": min_face, "blur_th": blur_th, "illum_low": illum_low, "illum_high": illum_high,
            "gate_rate_frame": res["gate_rate_frame"], "gate_rate_clip": res["gate_rate_clip"],
            "frame_acc": res["frame_acc"], "last_acc": res["last_acc"], "mean_acc": res["mean_acc"], "maj_acc": res["maj_acc"],
            "best_single_acc": res["best_single_acc"],
            "happy_neutral_mean_f1": round(happy_neutral_mean,4),
            "happy_f1_mean": res["mean_f1"]["happy"], "neutral_f1_mean": res["mean_f1"]["neutral"],
            "happy_f1_last": res["last_f1"]["happy"], "neutral_f1_last": res["last_f1"]["neutral"],
            "happy_f1_frame": res["frame_f1"]["happy"], "neutral_f1_frame": res["frame_f1"]["neutral"],
            "angry_f1_mean": res["mean_f1"]["angry"], "disgust_f1_mean": res["mean_f1"]["disgust"], "fearful_f1_mean": res["mean_f1"]["fearful"], "sad_f1_mean": res["mean_f1"]["sad"],
        }
        rows.append(row)
        print(f"[grid] pad{pad} min{min_face} blur{blur_th} illum{illum_low}-{illum_high} -> gate{res['gate_rate_frame']:.1%} mean_acc{res['mean_acc']:.3f} happy_neutral {(happy_neutral_mean):.3f} (happy{res['mean_f1']['happy']:.3f} neutral{res['mean_f1']['neutral']:.3f}) last{res['last_acc']:.3f}")

    # sort by happy_neutral_mean_f1 desc, then gate_rate <0.15, then mean_acc
    # optimal per prompt: find optimal param with gate <15% and neutral +2-3pp
    baseline = next((r for r in rows if r["pad"]==0.25 and r["min_face"]==18 and r["blur_th"]==0 and r["illum_low"]==0), rows[0] if rows else None)
    baseline_happy_neutral = baseline["happy_neutral_mean_f1"] if baseline else 0
    print(f"\n[grid] baseline pad0.25 min18 blur0 illum0-255 -> happy_neutral {baseline_happy_neutral:.3f} mean_acc {baseline['mean_acc']:.3f}" if baseline else "")

    # optimal: max happy_neutral with gate<0.15
    candidates = [r for r in rows if r["gate_rate_frame"] < 0.15]
    if not candidates: candidates = rows
    best = max(candidates, key=lambda r: (r["happy_neutral_mean_f1"], r["mean_acc"])) if candidates else None
    # also best overall without gate limit
    best_overall = max(rows, key=lambda r: r["happy_neutral_mean_f1"]) if rows else None

    print("\n[grid] === BEST (gate<15%) ===")
    if best: print(json.dumps(best, indent=2))
    print("\n[grid] === BEST OVERALL ===")
    if best_overall: print(json.dumps(best_overall, indent=2))

    # save CSV
    with open(args.out_csv, "w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["pad"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["happy_neutral_mean_f1"], reverse=True):
            w.writerow(r)
    print(f"[grid] wrote {args.out_csv} ({len(rows)} rows)")

    # save JSON
    outj = {
        "meta": {"raw_dir": args.raw_dir, "max_clips": args.max_clips, "grid": {"pads": pads, "min_faces": min_faces, "blur_ths": blur_ths, "illums": illums}, "baseline": baseline},
        "best_gate15": best,
        "best_overall": best_overall,
        "rows": sorted(rows, key=lambda x: x["happy_neutral_mean_f1"], reverse=True),
    }
    with open(args.out_json, "w") as f:
        json.dump(outj, f, indent=2)
    print(f"[grid] wrote {args.out_json}")

    # also copy best to results dir for eval reference
    if best:
        Path("docs/evals/results").mkdir(parents=True, exist_ok=True)
        Path("docs/evals/results/grid_search_best_single.json").write_text(json.dumps(best, indent=2))
        print(f"[grid] best -> docs/evals/results/grid_search_best_single.json")

    # print top 10
    print("\n[grid] Top 10 by happy_neutral_mean_f1:")
    for i,r in enumerate(sorted(rows, key=lambda x: x["happy_neutral_mean_f1"], reverse=True)[:10],1):
        print(f"{i}. pad{r['pad']} min{r['min_face']} blur{r['blur_th']} illum{r['illum_low']}-{r['illum_high']} gate{r['gate_rate_frame']:.1%} mean_acc{r['mean_acc']:.3f} happy_neutral{r['happy_neutral_mean_f1']:.3f} (h{ r['happy_f1_mean']:.3f} n{ r['neutral_f1_mean']:.3f}) last{r['last_acc']:.3f}")

if __name__=="__main__":
    main()

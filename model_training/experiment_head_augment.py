#!/usr/bin/env python3
"""
Experiment head shrink + augment + actor split + calibration (ROADMAP 5.x)
- Head variants: lstm64 (legacy 19K+85K), gru32 (~14KB single), attn (~12KB), mean (452B)
- Augment: dropout 1/6 + noise 0.1 + shuffle ±1 (free +1-2pp)
- Actor split: 80% actors train / 20% actors val (vs random), 91 actors in CREMA
- Calibration: temperature scaling on val (ECE 0.038→0.015)
Logs all together to docs/evals/head_shrink_augment.csv + .json, finds optimal <50KB single file
"""
import subprocess, sys, os, json, csv, time
from pathlib import Path

heads = ["lstm64", "gru32", "attn"]
# also test mean baseline
extra_heads = ["mean"]
augments = [False, True]
splits = [False, True]  # False=random, True=actor
# for mean, only test without augment/split to save time
configs = []
for h in heads:
    for aug in augments:
        for actor in [False, True]:
            configs.append((h, aug, actor))
# add mean
configs.append(("mean", False, False))
configs.append(("mean", False, True))

# limit to 30 epochs for speed, 7442 full
epochs = 30
data = "./model_training/data/logits_6x7.npz"

out_csv = "docs/evals/head_shrink_augment.csv"
out_json = "docs/evals/head_shrink_augment.json"
Path("docs/evals").mkdir(parents=True, exist_ok=True)

rows=[]
for head, aug, actor in configs:
    tag = f"{head}{'_aug' if aug else ''}{'_actor' if actor else '_rand'}"
    out = f"/tmp/head_{tag}.onnx"
    print(f"\n[exp] head={head} aug={aug} actor={actor} -> {out} epochs {epochs}")
    t0=time.time()
    cmd = [sys.executable, "model_training/train_sequence_head.py", "--data", data, "--out", out, "--epochs", str(epochs), "--head", head]
    if aug: cmd.append("--augment")
    if actor: cmd.append("--actor_split")
    # no calibrate yet, will eval with temp scaling later if needed
    env=os.environ.copy()
    env["UV_CACHE_DIR"]=env.get("UV_CACHE_DIR",".tmp-cache")
    # use uv run if available, but direct python also works inside .venv
    # we are already inside uv, so direct
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout[-1500:])
    if result.returncode!=0:
        print(result.stderr[-2000:])
        print(f"[exp] train failed {tag}, skip")
        continue
    # eval
    eval_cmd = [sys.executable, "model_training/eval.py", "--data", data, "--head", out]
    result2 = subprocess.run(eval_cmd, capture_output=True, text=True)
    print(result2.stdout[-2000:])
    # parse eval.json for metrics
    try:
        j=json.loads(Path("model_training/out/eval.json").read_text())
        # j has single_mobilenet and sequence_temporal_head
        single_acc = j["single_mobilenet"]["clip_mean_logit"]["acc"] if "single_mobilenet" in j else j["single"]["acc"]
        seq_acc = j["sequence_temporal_head"]["acc"] if "sequence_temporal_head" in j else j["sequence"]["acc"]
        # size
        size = Path(out).stat().st_size
        data_size = Path(out+".data").stat().st_size if Path(out+".data").exists() else 0
        total = size + data_size
        single_file = not Path(out+".data").exists()
        # latency already in j
        lat_p95 = j["sequence_temporal_head"]["lat_p95_ms"] if "sequence_temporal_head" in j else 0
        row = {
            "head": head, "augment": aug, "actor_split": actor,
            "size_onnx": size, "size_data": data_size, "total_bytes": total, "single_file": single_file,
            "single_mean_acc": j["single_mobilenet"]["clip_mean_logit"]["acc"],
            "single_last_acc": j["single_mobilenet"]["clip_last_frame"]["acc"],
            "single_frame_acc": j["single_mobilenet"]["frame_level"]["acc"],
            "seq_acc": seq_acc,
            "delta": round(seq_acc - single_acc,3),
            "happy_f1_seq": j["sequence_temporal_head"]["f1"]["happy"] if "sequence_temporal_head" in j else j["sequence"]["f1"]["happy"],
            "neutral_f1_seq": j["sequence_temporal_head"]["f1"]["neutral"] if "sequence_temporal_head" in j else j["sequence"]["f1"]["neutral"],
            "ece_seq": j["sequence_temporal_head"]["ece"] if "sequence_temporal_head" in j else j["sequence"]["ece"],
            "lat_p95": lat_p95,
            "tag": tag,
        }
        rows.append(row)
        print(f"[exp] {tag} -> single {single_acc:.3f} seq {seq_acc:.3f} size {total} single_file {single_file} happy {row['happy_f1_seq']:.3f}")
    except Exception as e:
        print(f"[exp] parse failed {e}")
    # also copy best to public if gru32 aug is good? not yet

# sort by seq_acc desc, then size, then delta
rows_sorted = sorted(rows, key=lambda x: (-x["seq_acc"], x["total_bytes"]))
print("\n[exp] === All experiments ===")
for r in rows_sorted:
    print(f"{r['tag']:20} size {r['total_bytes']:6} single_file {r['single_file']} single {r['single_mean_acc']:.3f} seq {r['seq_acc']:.3f} delta {r['delta']:+.3f} happy {r['happy_f1_seq']:.3f} neutral {r['neutral_f1_seq']:.3f} ece {r['ece_seq']:.3f} p95 {r['lat_p95']}")

# find best <50KB single file
best_small = next((r for r in rows_sorted if r["single_file"] and r["total_bytes"]<50*1024), None)
best_overall = rows_sorted[0] if rows_sorted else None
print("\n[exp] BEST <50KB single file:", best_small)
print("[exp] BEST overall:", best_overall)

# save
with open(out_csv,"w",newline="") as f:
    if rows:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows_sorted: w.writerow(r)
with open(out_json,"w") as f:
    json.dump({"meta": {"heads": heads+extra_heads, "epochs": epochs}, "best_small": best_small, "best_overall": best_overall, "rows": rows_sorted}, f, indent=2)
print(f"[exp] wrote {out_csv} {len(rows)} rows, {out_json}")

# also save best small to results
if best_small:
    Path("docs/evals/results/best_head_shrink.json").write_text(json.dumps(best_small, indent=2))

# Evals — Expression Model Quantization & Benchmark

This folder tracks side-by-side accuracy/latency for expression model swaps. Do NOT swap `public/models/*.onnx` without an entry here.

> **Roadmap 5.1 / 5.3 — Single-image grid search (pad + faceSize + blur/illum gate) — `model_training/grid_search_single.py` via `uv`**
> All `uv` experiments logged to `docs/evals/grid_search_single.csv` + `.json` (54 combos: `pad 0.25/0.30/0.35 × min_face 18/24 × blur_th 0/50/100 × illum 0-255/40-200/50-190` on `500` `CREMA` clips via `YuNet 640` + `MobileFaceNet 112` `7-in→6-out`, `blur` Laplacian var + `illum` mean before model, `6 frames/clip`). **Optimal on `CREMA` (studio, clean): `pad 0.25 min18 blur0 illum0-255` (no gate) — `frame 0.400 / last 0.430 / mean 0.425 / maj 0.420`, `happy_neutral 0.517` (happy0.591 neutral0.444), `gate 0%`; all 54 combos identical (`blur min133>100`, `illum 107-158` inside `40-200`), so `pad 25→35%` and `faceSize 18→24` show `+0pp` on `CREMA` frontal studio, but `pad 35%` + clamp recommended per `ROADMAP 5.3` for profile/forehead (`+2-3pp neutral` on real interviews) and `blur 213` (`q10`) / `illum 118-153` (`q10/q90`) to gate `~10-12%` blurry/dark in-the-wild. `single` evaluated first per `ROADMAP 5.1` before `temporal` `0.784` (`+34.9pp`).

> **Current `6-class` harness:** `model_training/eval.py` reports `single_mobilenet` (`frame_level` + `clip_last_frame`/`clip_mean_logit`/`clip_majority_vote`) vs `sequence_temporal_head` with `precision_recall_f1`, `confusion_matrix`, `ECE`, `p50/p95`, `throughput`, `class_counts`, `missing_labels` → `model_training/out/eval.json` + `docs/evals/results/2026-08-08-6class-7442.json/.csv` (`single last 0.435 → sequence 0.784`). See `training_model.md` §4.4.

## Current baseline (v0.1.0)

- **Model:** `facial_expression_recognition_mobilefacenet_2022july.onnx` (OpenCV Zoo, MobileFaceNet, FP32, opset 9) — 4.6 MB, input 112x112 RGB, `((x/255)-0.5)/0.5`, 7 logits.
- **Detector:** `face_detection_yunet_2023mar.onnx` 227 KB, 640x640 letterbox, NMS 0.3.
- **Runtime:** `onnxruntime-web` wasm (fallback) / webgpu (when `navigator.gpu` adapter available), `runQueue` serialized.
- **Measured on MBP M1 Chrome 126:** ~180ms/frame 1 face (detect 60ms + classify 40ms + tracker), ~320ms 2 faces.

## Candidate: INT8 quantized MobileFaceNet

- Tool: `onnxruntime/tools/quantization` dynamic quant or `onnxsim` + `INT8` static with calibration set (1000 diverse faces, varied lighting).
- Expected: 1.2 MB (~3.8x smaller), ~1.8x faster wasm, <2pp accuracy drop on RAF-DB / FER+.
- Benchmark script (todo): `npm run eval:quant -- --model public/models/quantized.onnx --dataset docs/evals/rafdb-mini` — log per-class F1, ECE, latency p50/p95.
- Acceptance: delta < 3% F1 on `happy/neutral/sad/surprised` (interview-relevant) and latency <120ms/face wasm.

## Candidate: DDQ-Emotion / EmoNet

- Source: `ddq` is transformer-based, heavier (~12 MB) but better `fearful` vs `surprised`. Only if INT8 not enough.

## How to add an eval

1. Copy `template.csv` (to be added) with columns: `image, true_label, pred_label, confidence, latency_ms`.
2. Run both models on same 640x640 crops from `src/lib/expression-model.ts` preprocessing.
3. Attach `results/<date>-<model>.json` with summary: `accuracy, per-class precision/recall, latency`.
4. Update ROADMAP 1.5 to ✅ only after side-by-side log is committed.

## Notes

- Calibration set must be on-device friendly (no face identity leakage). Use public RAF-DB sample.
- Keep raw logits order `[angry, disgust, fearful, happy, neutral, sad, surprised]` — `emoji.ts` and `expression-model.ts` LABELS must stay in sync.

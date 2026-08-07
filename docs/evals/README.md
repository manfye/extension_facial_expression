# Evals — Expression Model Quantization & Benchmark

This folder tracks side-by-side accuracy/latency for expression model swaps. Do NOT swap `public/models/*.onnx` without an entry here.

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

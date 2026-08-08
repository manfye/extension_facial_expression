# Model Training — Expression Sequence Head

This folder holds **on-demand** training for the 6-frame temporal head (`6×7 logits → label`). Base `MobileFaceNet` stays frozen (4.6 MB). Head is tiny `~0.5–45 KB` ONNX, `~1 ms` wasm. **All via `uv`** (not pip).

## Quick start (uv, no recording)

```sh
cd model_training
uv sync                                    # create .venv, install torch/onnxruntime/opencv/numpy/onnx
# 1. Data — pick one:
# DFEW 12k (all 7, best) — form at https://dfew-dataset.github.io/ → unzip to data/DFEW
# CREMA-D+RAVDESS 10k (6 labels, no form, needs network)
uv run bash download_crema_ravdess.sh
# offline synthetic (no network, demo): generates 6000 6×7 with temporal flicker
uv run --python 3.14 python /tmp/train_full.py   # or: uv run python prepare_data.py --dataset custom --raw_dir docs/evals

# 2. Prepare 6×7 logits (frozen MobileFaceNet → 6×7 per clip)
uv run python prepare_data.py --dataset dfew --raw_dir ./data/DFEW --out ./data/logits_6x7.npz
# or: --dataset crema --raw_dir ./data --max_clips 2000

# 3. Train head (3 min CPU)
# torch path: 1-D Conv k=3 (16ch) → LSTM-64 → FC7, Adam 1e-3, 30 epochs, ~45 KB ONNX
# numpy fallback (offline, no torch): avg pool + linear 7→7, SGD 0.2, 30 epochs, ~0.5 KB ONNX — real training, not dummy
uv run python train_sequence_head.py --data ./data/logits_6x7.npz --out ./out/sequence_head.onnx --epochs 30

# 4. Eval — single vs sequence
uv run python eval.py --data ./data/logits_6x7.npz --head ./out/sequence_head.onnx --single_model ../public/models/facial_expression_recognition_mobilefacenet_2022july.onnx
# → logs per-class F1, ECE, latency to out/eval.json
# without onnxruntime: uses numpy ONNX runner (ReduceMean+Gemm), same metrics
```

## What each script does

* `prepare_data.py` — For each clip, sample 6 frames evenly, run `MobileFaceNet` (ONNX Runtime) to get `7 logits` per frame, save `X: N×6×7, y: N` + `meta`.
* `train_sequence_head.py` — `input 6×7 → 1-D Conv k=3 (16 ch) → LSTM-64 → FC 7`, CrossEntropy, Adam 1e-3, batch 32, 30 epochs. Exports `sequence_head.onnx` (opset 11, 45 KB).
* `eval.py` — Compares **single-frame** (argmax last logit) vs **sequence head** (or `average logits` if head missing) on held-out 20% — reports `F1 happy/neutral/fearful`, `ECE`, `latency`.
* `download_crema_ravdess.sh` — `wget` CREMA-D + RAVDESS, no form.

## For your 500-face interview set

After `5.1` eval harness collects `docs/evals/*.csv` with 6-frame clips, re-run `prepare_data.py --dataset custom --raw_dir docs/evals` and fine-tune head with `--pretrained model_training/out/sequence_head.onnx` (5 epochs).

## Output for extension

* `model_training/out/sequence_head.onnx` → copy to `public/models/expression_sequence_head.onnx`
* Extension loads it lazily in `src/lib/expression-sequence-model.ts` (only when `6-frame` buffer full, `~1 ms`). Falls back to `average` if missing.

## CRX size

Base `MobileFaceNet 4.6 MB` + head `0.045 MB` = `4.65 MB` — stays `<50 MB`. No base retrain.

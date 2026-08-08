# Countenance — 察言观色

Chrome extension (MV3) — meeting companion that detects faces in the current tab and overlays live expression cues. All on-device, no server.

- **Face**: YuNet `face_detection_yunet_2023mar.onnx` via `onnxruntime-web` WASM (640×640 letterboxed, 5-point landmarks)
- **Expression**: MobileFaceNet `facial_expression_recognition_mobilefacenet_2022july.onnx` via `onnxruntime-web` (7 classes: angry, disgust, fearful, happy, neutral, sad, surprised — 112×112, `((x/255)-0.5)/0.5`)
- **Capture**: `chrome.tabCapture` (active tab), **Overlay**: label+confidence or emoji badge (`chrome.storage.sync`), **Dev mode**: raw keypoints, **Sessions**: `chrome.storage.local` history + export

## Install

```sh
npm install
# models (not in git) — see public/models/README.md
curl -L -o public/models/facial_expression_recognition_mobilefacenet_2022july.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx
curl -L -o public/models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
npm run build   # tsc --noEmit + vite → dist/
# Chrome → chrome://extensions → Developer Mode → Load unpacked → dist/
npm run dev     # HMR (CRXJS)
```

## Commands

```sh
npm run typecheck  # tsc --noEmit
npm run lint       # eslint . --max-warnings 0
npm run format     # prettier --write .
npm test           # vitest
```

## Training (uv)

Temporal head `6×7 logits → label` (frozen MobileFaceNet, ~45 KB ONNX, ~1 ms wasm). All in `model_training/` with **uv**:

```sh
cd model_training
uv sync
# 1. Data — pick one:
# DFEW 12k (all 7, best) — form at https://dfew-dataset.github.io/ → unzip to data/DFEW
# CREMA-D+RAVDESS 10k (6 labels, no form) — auto:
uv run bash download_crema_ravdess.sh        # or: bash download_crema_ravdess.sh
# custom 500 captures:
# uv run python prepare_data.py --dataset custom --raw_dir ../docs/evals --out ./data/logits_6x7.npz

# 2. Prepare logits (frozen MobileFaceNet → 6×7 per clip)
uv run python prepare_data.py --dataset dfew --raw_dir ./data/DFEW --out ./data/logits_6x7.npz
# or: --dataset crema --raw_dir ./data --max_clips 2000

# 3. Train head (Conv1d k=3 16ch → LSTM64 → FC7, 30 epochs, 3 min CPU)
uv run python train_sequence_head.py --data ./data/logits_6x7.npz --out ./out/sequence_head.onnx --epochs 30

# 4. Eval (single-frame last logit vs sequence head — F1, ECE, latency)
uv run python eval.py --data ./data/logits_6x7.npz --head ./out/sequence_head.onnx --out ./out/eval.json

# copy to extension (lazy-loaded, fallback to average if missing):
cp ./out/sequence_head.onnx ../public/models/expression_sequence_head.onnx
```

See `model_training/README.md` and `AGENTS.md` for shapes, datasets, and CRX size (<50 MB).

## Docs

- `CLAUDE.md` / `AGENTS.md` — architecture + gotchas
- `ROADMAP.md` — phases 0-8
- `PRIVACY.md` — on-device only, no transmission
- `public/models/README.md` — model sources

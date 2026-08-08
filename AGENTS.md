# AGENTS.md — Countenance

> Instructions for AI agents working in this repo (Muse, Muse Spark, etc.). Mirrors `CLAUDE.md` but kept agent-agnostic.

## Project

**Countenance** — MV3 Chrome extension, on-device meeting companion. Tab capture → YuNet 640 (face) → MobileFaceNet 112 (7 raw logits) → optional six-class temporal head → overlay. All `onnxruntime-web` WASM.

## Stack

- Vite + `@crxjs/vite-plugin` (`manifest.ts` / `vite.config.ts`)
- `src/background` (orchestrator, session storage), `src/offscreen` (capture+inference, `USER_MEDIA`), `src/content` (canvas overlay), `src/popup` (controls), `src/history` (sessions)
- Models in `public/models/` (not in git): `face_detection_yunet_2023mar.onnx`, `facial_expression_recognition_mobilefacenet_2022july.onnx`, optional `face_recognition_sface_2021dec.onnx`
- CSP needs `wasm-unsafe-eval` for onnxruntime WASM.

## Commands

```sh
npm install
npm run dev        # Vite HMR → load dist/ unpacked
npm run build      # tsc --noEmit + vite build → dist/
npm run typecheck  # tsc --noEmit
npm run lint       # eslint . --max-warnings 0
npm run format     # prettier --write .
npm test           # vitest
```

Models (first run):
```sh
curl -L -o public/models/facial_expression_recognition_mobilefacenet_2022july.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx
curl -L -o public/models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

## Model Training — use uv

All training in `model_training/` uses **uv** (not pip).

### Product emotion policy

- Keep the frozen MobileFaceNet output unchanged: seven raw logits in the order `angry, disgust, fearful, happy, neutral, sad, surprised`.
- The product-facing temporal head is six-class: `angry, disgust, fearful, happy, neutral, sad`.
- Temporal-head input remains `X: N×6×7` (six frames × seven base-model logits); its final layer/output is `FC 6`, with targets `y: N` in the range `0–5`.
- Do not synthesize or expose `surprised` for the six-class product head. Seven-class datasets such as DFEW must filter out or explicitly handle `surprised` examples before six-class training; never silently relabel them as `neutral`.
- The current runtime still uses the seven-class single-frame classifier and tracker. Wiring the six-class temporal head into `src/offscreen` is a separate implementation step.

```sh
cd model_training
uv sync                          # create .venv + install torch/onnxruntime/opencv/numpy/onnx
# single-image grid search (pad/min_face/blur/illum) — 54 combos, logs to docs/evals/grid_search_single.csv
uv run python grid_search_single.py --raw_dir ./data/crema-mp4 --max_clips 500
uv run python prepare_data.py --dataset crema --raw_dir ./data/crema-mp4 --out ./data/logits_6x7.npz --use_detector --pad 0.35 --min_face 18  # grid-search optimal pad 0.35 for deployment, 0.25 optimal on CREMA studio
uv run python train_sequence_head.py --data ./data/logits_6x7.npz --out ./out/sequence_head.onnx --epochs 30 --head gru32 --actor_split  # actor-independent 91 actors 80/20 (knowledge update: we use actor split, not random)
uv run python eval.py --data ./data/logits_6x7.npz --head ./out/sequence_head.onnx  # Roadmap 5.1: single MobileFaceNet (frame/last/mean/majority) first, then temporal 6-class
```

Datasets:
- **DFEW** (12k clips, all 7 labels, best) — form at https://dfew-dataset.github.io/ → unzip to `data/DFEW`
- **CREMA-D + RAVDESS** (10k clips, 6 labels, no form) — `uv run bash download_crema_ravdess.sh` or `bash model_training/download_crema_ravdess.sh`
- **Custom** (your 500 captures) — `uv run python prepare_data.py --dataset custom --raw_dir docs/evals --out ./data/logits_6x7.npz --max_clips 500`

Data shapes: `X: N×6×7` (6 frames × 7 logits from frozen MobileFaceNet, `blur`/`illum` `N×6` stored for grid search), `y: N` (0-5 for the six product emotions, `meta` `91` actors for actor split). Head: `gru32` `Conv1d 7→8 k3 + GRU32 → FC6` `12K+17K=30K` `<50KB` `actor 0.655` (also `lstm64` `19K+85K=104K` `0.651` / `attn` `14.6K` `0.573`), `~0.03ms p95` wasm. Base model stays frozen. **Knowledge update: we use actor-independent 80/20 split (train `--actor_split` + eval auto) as primary — `random 0.784` is optimistic ablation only (see `docs/evals/head_shrink_augment.csv`).**

Output: `model_training/out/sequence_head.onnx` → copy to `public/models/expression_sequence_head.onnx` (lazy-loaded in `src/lib/expression-sequence-model.ts`, fallback to average if missing).

## Key files

- `src/lib/face-detector-model.ts` — YuNet letterbox 640, decode/NMS port from OpenCV `face_detect.cpp`
- `src/lib/expression-model.ts` — MobileFaceNet preprocess `((x/255)-0.5)/0.5`, serialized `run()` queue (not reentrant)
- `src/lib/face-tracker.ts` — IoU Hungarian, EMA `BOX_SMOOTHING 0.3`, `LABEL_HISTORY 9`, `LABEL_HOLD_MS 1200/900`
- `src/lib/session.ts` — `chrome.storage.local` batch write, called from background (offscreen has no `chrome.storage`)
- `src/lib/messaging.ts` — `ExtensionMessage` union is source of truth
- `vite.config.ts` — must list new pages in `rollupOptions.input`; copy both `ort-wasm-simd-threaded*.wasm` + `*.mjs`

## Gotchas

- Service worker storage: use `chrome.storage.session` not module vars (eviction).
- Offscreen `chrome.storage` is `undefined` — relay via background `session-events`.
- YuNet ONNX graph only accepts `[1,3,640,640]` — letterbox every frame.
- `FaceTracker` id is spatial, not re-ID (swaps if faces cross); SFace re-ID is on-demand for `N≤3`.

## Roadmap order

`0.1→0.2→0.3→0.4→1.1→1.4→1.3→2.2→2.1→1.2→1.5→3.2→3.1→4.1→4.2→5.1→5.2…` See `ROADMAP.md` Phase 5 (video) before Phase 6 (audio). One task per PR.

## Privacy

On-device only, no audio pipeline yet (`getUserMedia {audio:false}`). See `PRIVACY.md`.

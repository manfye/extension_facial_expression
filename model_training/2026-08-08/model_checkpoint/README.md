# Model Checkpoint — Countenance (keep original)

> Best overall is **original `7-in` `gru32` 30K 65.5% actor (78.4% random)** — FT `7→6` improves single `44.2%→50.2%` but sequence stays `0.650` vs `0.655`, so keep original as product.

## Backbone (frozen, on-device)
- `facial_expression_recognition_mobilefacenet_2022july.onnx` — 4.6M, 112×112 RGB `((x/255)-0.5)/0.5`, 7 logits `[angry, disgust, fearful, happy, neutral, sad, surprised]` (`src/lib/expression-model.ts`)
- `face_detection_yunet_2023mar.onnx` — 227K, 640×640 letterbox `SCORE_TH 0.6 NMS 0.3` (`src/lib/face-detector-model.ts`)

## Sequence head (trainable, `6×7 → 6`)
- **Product (keep):** `sequence_head.onnx` + `sequence_head.onnx.data` — `gru32: Conv1d 7→8 k3 + GRU32 → FC6` `12K+17K=30K <50KB` `inputs [batch,6,7]→[batch,6]` `p95 0.03ms` **actor 0.655 / random 0.784** on `CREMA 7442 6×7` `91 actors 80/20` (`model_training/data/logits_6x7.npz` 1.1M). Copy to `public/models/expression_sequence_head.onnx` (both files). Legacy `lstm64` `104K` `0.784` in `head_shrink_augment.csv`.
- **FT alternative (reference, not product):** `temporal_ft_6x6.onnx` — `6×6→6` `gru32` `19K` single file, trained on FT `6×6` (`X_ft 7442×6×6` via `single_ft_head` 7→32→6), `single 0.491→0.650 actor` (`0.513→0.651 random`) — same 65% but needs FT head, so keep original `7-in`.

## Single FT head (FT/LoRA-lite, not product, for single-frame only)
- `single_ft_head.onnx` — `7→32→6` MLP `454 params 7.1K` single file `logits7 [batch,7]→[batch,6]` (`7` is `[angry, disgust, fearful, happy, neutral, sad, surprised]` kept as input, `32` hidden ReLU, `6` product). Trained `FER 25k + CREMA 7442` `26891/6494` `30 epochs 0.2s/epoch` (vs scratch `80s/epoch`), `frozen 0.442→0.502 (+6pp)` joint (`FER 0.506 CREMA 0.404`), `single 0.432→0.491 actor` on `7442`. Improves single but sequence with it is `0.650` vs original `0.655`, so keep original for sequence. `model_training/out/single_ft_best.onnx` 7K.

## Data
- `logits_6x7.npz` — `7442×6×7` `1.1M` `meta 91 actors` (Counter `angry1271 ... neutral1087`) from `prepare_data.py --use_detector --pad 0.35 --min_face 18` YuNet 640 + MobileFaceNet 112.
- `logits_6x6_ft.npz` — `7442×6×6` via FT head (for FT temporal retrain).

## Evals
- `single_ft_crema_fer.csv/json` — `frozen 0.442 → FT 0.502`
- `temporal_ft_6x6.csv/json` — `single 0.491→0.650 actor` `0.513→0.651 random` vs original `0.432→0.707` (random head on actor)
- `head_shrink_augment.csv` — `gru32_actor 0.655` best `<50KB`
- `grid_search_single.csv` — `54` combos `pad/min/blur/illum` all `0.425` on studio `CREMA`

## Commands (uv)
```sh
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/prepare_data.py --dataset crema --raw_dir ./data/crema-mp4 --out ./model_training/data/logits_6x7.npz --use_detector --pad 0.35 --min_face 18
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/train_sequence_head.py --data ./model_training/data/logits_6x7.npz --out ./model_training/model_checkpoint/sequence_head.onnx --epochs 30 --head gru32 --actor_split
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out ./model_training/model_checkpoint/single_ft_head.onnx --epochs 30 --head mlp --hidden 32 --crema_max 7442
```

## Shipping
- `public/models/expression_sequence_head.onnx` + `.data` (30K) is product `7-in` `0.655 actor`. `single_ft_head` + `temporal_ft_6x6` are `6-in` alternative `26K` total, not shipped as default.

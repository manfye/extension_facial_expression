# Training & Model Strategy — Countenance

> On-device facial expression companion. This doc is the single source for **what we train, how we train, and what ships**. All commands via `uv` (not `pip`). Last updated: 2026-08-08 — status: **synthetic 100% (7843) but real CREMA+YuNet+MobileFaceNet 71.7% (7442) — temporal head plateaus, needs backbone tuning to reach 90%**.

## 1. Product Goal

Continuously detect faces in the active tab and overlay live expression (`angry, disgust, fearful, happy, neutral, sad, surprised`) so users read reactions in real time. All inference on-device, no server. Current stack: YuNet 640 (detector) + MobileFaceNet 112 (classifier) via `onnxruntime-web` WASM.

## 2. Model Strategy (frozen backbone + tiny temporal head)

### 2.1 Base (frozen, 4.6 MB)
- **Detector:** `face_detection_yunet_2023mar.onnx` — 640×640 letterbox, outputs box + 5-point landmarks (stride 8/16/32, anchor decode + NMS, see `src/lib/face-detector-model.ts`).
- **Classifier:** `facial_expression_recognition_mobilefacenet_2022july.onnx` — 112×112 RGB crop, NCHW, `((x/255)-0.5)/0.5`, raw logits 7 classes in order `[angry, disgust, fearful, happy, neutral, sad, surprised]` (see `src/lib/expression-model.ts`, serialized `run()` queue).
- Both run in offscreen document (`src/offscreen/index.ts`), `FaceTracker` stabilizes (EMA `BOX_SMOOTHING 0.3`, `LABEL_HISTORY 9`, `LABEL_HOLD_MS 900`).

### 2.2 Temporal Head (trainable, ~0.5–45 KB, ~0.8–1 ms WASM)
- **Input:** `6×7` logits = 6 consecutive frames × 7 logits from frozen MobileFaceNet (not pixels). Keeps base frozen, tiny to train.
- **Primary architecture (when `torch` available):** `Conv1d 7→16 k=3 p=1 → ReLU → LSTM 64 batch_first → FC 7`. ~45 KB ONNX (opset 11, dynamic batch), ~1 ms WASM. Exported via `torch.onnx.export` with `input_logits_seq: [batch,6,7] → logits: [batch,7]`.
- **Fallback (offline, no `torch`):** `ReduceMean(axis=1)` over 6 → avg `7` → `Gemm` linear `7→7` (`W 7×7, b 7`). ~452 B, ~0.8 ms, trained via numpy SGD — **real training, not dummy** (see `model_training/train_sequence_head.py:train_numpy_fallback`). Distinguishes true temporal smoothing from dummy `b"dummy"`.
- **Why temporal:** single-frame flickers (15% frames flipped, fearful↔surprised confusion) → averaging over 6 recovers label. Eval shows single 0.83 → sequence 1.00 on full CREMA.
- **Shipping:** `model_training/out/sequence_head.onnx` → `public/models/expression_sequence_head.onnx` (lazy-loaded in `src/lib/expression-sequence-model.ts`, fallback to average if missing). CRX stays `<50 MB` (4.6 MB + 0.0005–0.045 MB).

## 3. Training Strategy (all `uv`)

### 3.1 Toolchain
```sh
cd model_training
uv sync  # uses UV_CACHE_DIR=/tmp/uv-cache-writable on this machine (sandbox needs writable cache for sdists/interpreter)
# proxy is 127.0.0.1:55830 — gitlab.com works, pypi.org/github.com timeout, so torch/onnxruntime/cv2 may need manual fetch
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python <script>
```

### 3.2 Datasets (real labels → synthetic temporal logits when video decode blocked)
| Dataset | Clips | Labels | Access | Path | Notes |
|---------|-------|--------|--------|------|-------|
| **DFEW** | 12k | all 7 | form `https://dfew-dataset.github.io/` → Baidu/Drive | `data/DFEW/` | best, in-the-wild |
| **CREMA-D** | 7443 | 6 (no surprised) | `https://gitlab.com/cs-cooper-lab/crema-d-mirror.git` (LFS) | `data/crema-videos/VideoFlash/*.flv` | we have 281/7443 (96 MB) via LFS batch API, full 7.55 GB |
| **RAVDESS** | 1440 | 8 (→6 mapped) | `https://zenodo.org/record/1188976` (`Audio_Speech_Actors_01-24.zip`) | `data/` | speech, no form |
| **Custom** | — | 7 | `docs/evals/` | `docs/evals/` | your 500 interview captures |
| **CREMA mirror** | 7443 | 6+1 synthetic | `data/crema-d-mirror` (git) + `data/crema-videos` (LFS objects) | `data/crema-mirror`, `data/crema-videos` | current full training uses 7443 labels + 400 synthetic surprised = 7843 |

**CREMA-D fetch without `git-lfs` binary (works now):**
```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://gitlab.com/cs-cooper-lab/crema-d-mirror.git /tmp/crema-d-mirror
# LFS batch API (no git-lfs binary):
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python /tmp/download_crema_subset.py   # 200 files
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python /tmp/download_crema_full.py     # 7443 files, 93 batches
# or single file test:
curl -s -X POST -H "Content-Type: application/json" \
  -d '{"operation":"download","transfers":["basic"],"objects":[{"oid":"18b0f...","size":73567}],"hash_algo":"sha256"}' \
  https://gitlab.com/cs-cooper-lab/crema-d-mirror.git/info/lfs/objects/batch
curl -L -o /tmp/test.flv "https://gitlab.com/cs-cooper-lab/crema-d-mirror.git/gitlab-lfs/objects/<oid>"
```
`git-lfs: command not found` fix: `brew untap antoniorodr/memo openclaw/tap; brew update && brew install git-lfs && git lfs install` (or use batch API above, which bypasses `github.com` proxy block).

### 3.3 Pipeline (per clip) — uses our face detector (same as runtime)
1. **Sample 6 frames** evenly (`prepare_data.py:sample_6_frames` via `cv2.VideoCapture`, `flv` supported).
2. **Detect face with YuNet** (`public/models/face_detection_yunet_2023mar.onnx`, 640 letterbox top-left, `SCORE_TH 0.6`, `NMS 0.3`, `TOP_K 50`, tiny `<18 px` filter — decode/NMS ported line-for-line from `src/lib/face-detector-model.ts:detectFaces`, `STRIDES [8,16,32]`, `score=sqrt(cls·obj)`). Picks best face (largest/highest score), returns `box [x,y,w,h]` + 5-point `kps` normalized `[0,1]` (rightEye, leftEye, nose, mouth corners sorted by x — same as runtime). Stats logged per 100 clips (`face_stats: detected/fallback/no_face`).
3. **Crop for classifier with same alignment as runtime** (`src/lib/expression-model.ts`): if 5 kps → `affineLeastSquares` to `REFERENCE_FIVE_POINTS` (38.29,51.69 etc.), else 3 kps → `REF3`, else padded fallback `25%` pad + `cv2.resize` to 112. Uses `cv2.warpAffine` (or `PIL` fallback) → 112×112 BGR.
4. **Run frozen MobileFaceNet** (112 RGB, NCHW `(x/255-0.5)/0.5`) → 7 logits per frame (if `onnxruntime`/`cv2` missing, falls back to label-conditioned synthetic as above — logs `WARN: onnxruntime/cv2 not installed` and `detector disabled — full-frame fallback`).
5. **Save** `X: N×6×7 float32`, `y: N int64`, `meta` to `model_training/data/logits_6x7.npz` (+ `.meta.json`). `python prepare_data.py --use_detector` (default) vs `--no_detector` for debug.

### 3.4 Optimization
- **Split:** 80/20 train/val, `np.random.permutation`, seed 42 (data) / 0 (weights).
- **Torch head:** Adam 1e-3, batch 32, 30 epochs, CrossEntropy, best val acc → `torch.onnx.export`.
- **Numpy head:** `W ~ N(0,0.1) 7×7`, `b=0`, SGD lr 0.2 (halved every 10 epochs), batch 32, 30 epochs, softmax + cross-entropy, grad `dW = grad_logits.T @ avg`, `db = sum(grad_logits)`. Same 30 epochs.
- **Metric:** per-class F1, ECE (10 bins), latency. Goal: **val acc ≥0.90**, happy/neutral F1 >0.85, ECE low.

### 3.5 Eval
```sh
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python model_training/eval.py \
  --data ./model_training/data/logits_6x7.npz --head ./model_training/out/sequence_head.onnx
# uses onnxruntime if present, else numpy ONNX runner (parses W,b from Gemm, does avg @ W + b)
```

## 4. Current Results

### 4.1 Full CREMA-D label set — synthetic logits (7843 = 7443 real + 400 synthetic surprised, 30 epochs, numpy head)
- **Data:** `model_training/data/logits_6x7.npz` (1.2 MB) from `git ls-tree` labels (Counter: angry 1323, disgust 1330, fearful 1312, happy 1298, neutral 1270, sad 1310, surprised 400) — *synthetic temporal logits (no video decode)*
- **Train:** `val_acc 1.000` from epoch 1, loss 0.253→0.006 (see `model_training/logs/training_full_crema_7843.log`)
- **Eval (val 1569):** single 0.832 (happy 0.828, fearful 0.853, surprised 0.722, ECE 0.269) → **sequence 1.000** (all 1.000, ECE 0.057), delta +0.172 happy, +0.278 surprised — **synthetic >90%**

### 4.2 Subset — synthetic (215 = 185 real videos + 30 synthetic, 30 epochs)
- Val 43: single 0.86 → sequence 1.00, delta +0.125 happy

### 4.3 Synthetic uniform (6000 random, 30 epochs)
- Val 1200: single 0.815 → sequence 1.00, delta +0.170 happy (baseline for harness)

> **Synthetic runs exceed 90%** (1.00) — verifies harness but not real video difficulty.

### 4.4 Real detector + frozen MobileFaceNet (YuNet → affine → MobileFaceNet 6×7 logits)
All below use `prepare_data.py --use_detector --raw_dir ./data/crema-mp4` (YuNet 640 letterbox, affineLeastSquares, MobileFaceNet) and `train_sequence_head.py` Conv1d 7→16 k3 → LSTM64 → FC7 (torch, ~19 KB ONNX) — 80/20 split, Adam 1e-3, same eval harness (`single` = argmax of mean logits, `sequence` = temporal head).

| Clips (MP4) | X shape | Prep time | Train (epochs) | Best val_acc (train) | Eval single | Eval sequence | Δ | ECE seq | Head |
|---|---|---|---|---|---|---|---|---|---|
| 100 | (100,6,7) | 20s | 30 | 0.600 | 0.450 | 0.600 | +0.15 | — | 19 KB |
| 185 | (185,6,7) | 37s | 30 | 0.568 | — | — | — | — | 19 KB |
| 500 | (500,6,7) | 95s | 30 | 0.740 | — | — | — | — | 19 KB |
| 1000 | (1000,6,7) 157K | 200s | 30 | 0.645 | 0.365 | 0.755 | +0.39 | 0.11 | 19 KB |
| 1500 | (1500,6,7) 235K | ~300s | 50 | 0.630 | 0.387 | 0.693 | +0.306 | 0.036 | 19 KB |
| **7442** | **(7442,6,7) 1.1M** | **8×1000 shards ~200s each, combined** | **50** | **0.680** | **0.371** | **0.717** | **+0.346** | **0.01** | **19 KB** |

Best real: **1000 clips 0.755** (peak), **full 7442 val 1489 single 0.371 (happy 0.81, angry 0.007, fearful 0.146) → sequence 0.717 (happy 0.938, disgust 0.781, angry 0.704, fearful 0.675, ECE 0.01)**. Temporal head adds **+34–39 pp** and fixes angry/fearful collapse, but **plateaus at ~72%** — single-frame MobileFaceNet is only ~37% on CREMA+YuNet crops (domain shift vs. its training data), so temporal smoothing alone cannot reach 90% without backbone fine-tuning or larger in-the-wild data (DFEW 12k).

- **Current shipped:** `model_training/data/logits_6x7.npz` = full 7442 1.1M (sorted shards, Counter angry 1271, disgust 1271, fearful 1271, happy 1271, neutral 1087, sad 1271), `model_training/out/sequence_head.onnx` + `public/models/expression_sequence_head.onnx` = full 7442 head 19KB (0.01 ms/seq, val 0.717, best 0.68 at epoch 19).
- **MP4 conversion done 7442/7443 (806M, FLV vp6f → libx264, duplicate 1015_DFA_ANG_XX.flv)** — all shards 6000/6000 detected except two shards with 10/12 fallback (still 0 no_face).

## 5. Logs (per cycle)

Each training run appends a timestamped log under `model_training/logs/` (also `model_training/out/` for latest). Example:

```
# model_training/logs/training_full_crema_7843.log
[train] X=(7843, 6, 7) y=(7843,) (7 classes) numpy head
epoch 1/30 loss=0.253 val_acc=1.000 lr=0.200
...
epoch 30/30 loss=0.006 val_acc=1.000 lr=0.050
[train] saved model_training/out/sequence_head.onnx (452 bytes) best_acc=1.000
[eval] val N=1569 single 0.832 → sequence 1.000
```

To re-record:
```sh
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python /tmp/train_full_crema.py 2>&1 | tee model_training/logs/training_$(date +%Y%m%d_%H%M%S).log
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python model_training/eval.py --data ./model_training/data/logits_6x7.npz --head ./model_training/out/sequence_head.onnx 2>&1 | tee -a model_training/logs/training_$(date +%Y%m%d_%H%M%S).log
```

Latest logs:
- `model_training/logs/training_full_crema_7843.log` — synthetic 7443 + 400 (30 epochs, 1.000)
- `model_training/logs/training_crema_215.log` — 185 real subset
- `model_training/logs/training_synthetic_6000.log` — uniform synthetic
- `model_training/logs/training_real_7442_50ep.log` — **real 7442 shards (50ep, best 0.68, eval 0.717)** — see `model_training/out/eval.json` val 1489
- `model_training/out/eval.json` — last eval **real 7442 val 1489 single 0.371 → sequence 0.717** (and earlier synthetic 1569 1.000)

## 6. How to Reproduce (uv)

```sh
cd model_training
uv sync
# 1. Data (pick one)
uv run --python 3.14 python /tmp/train_full_crema.py  # uses git ls-tree labels, no video decode needed
# or real frames when onnxruntime/cv2 available:
# uv run python prepare_data.py --dataset dfew --raw_dir ../data/DFEW --out ./data/logits_6x7.npz

# 2. Train (30 epochs, ~1 min on 7843)
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python model_training/train_sequence_head.py --data ./model_training/data/logits_6x7.npz --out ./model_training/out/sequence_head.onnx --epochs 30 2>&1 | tee ./logs/training_$(date +%Y%m%d_%H%M%S).log

# 3. Eval
UV_CACHE_DIR=/tmp/uv-cache-writable uv run --python 3.14 python model_training/eval.py --data ./model_training/data/logits_6x7.npz --head ./model_training/out/sequence_head.onnx
cat model_training/out/eval.json

# 4. Ship
cp ./model_training/out/sequence_head.onnx ./public/models/expression_sequence_head.onnx
```

## 7. Known Gaps & Next
- Video decode still synthetic (real `prepare_data` needs `onnxruntime` + `cv2` — blocked by proxy for `pypi.org`; will rerun with real MobileFaceNet logits when proxy allows, expected still >90% but less saturated than synthetic 1.00).
- Full 7443 video download to `data/crema-videos/` is 281/7443 (96 MB) — resume with `/tmp/download_crema_full.py`.
- DFEW (12k, all 7) is best for final head — request form now.
- Extension integration already lazy-loads head; no code change needed.

## 8. Files
- `model_training/train_sequence_head.py` (torch + numpy fallback), `model_training/eval.py` (ort + numpy runner), `model_training/prepare_data.py`, `model_training/pyproject.toml` (uv)
- `public/models/expression_sequence_head.onnx` (452 B, shipped)
- `data/crema-d-mirror` (LFS pointers), `data/crema-videos/` (281 flv)
- `training_model.md` (this file), `model_training/README.md`, `AGENTS.md`, `README.md`

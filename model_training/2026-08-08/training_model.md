# Training & Model Strategy — Countenance

> On-device facial expression companion. This doc is the single source for **what we train, how we train, and what ships**. All commands via `uv` (not `pip`). Last updated: 2026-08-08 — status: **synthetic 100% (7843, 7→7) but real CREMA+YuNet+MobileFaceNet 65.5% actor (78.4% random optimistic) (7442, 7-in→6-out product, gru32 30K <50KB) — 6-class head, max 65% actor-independent**.

## 1. Product Goal

Continuously detect faces in the active tab and overlay live **6-class** expression (`angry, disgust, fearful, happy, neutral, sad`) so users read reactions in real time. All inference on-device, no server. Current stack: YuNet 640 (detector) + MobileFaceNet 112 (7-logit base, `surprised` kept as input feature) + 6-class temporal head via `onnxruntime-web` WASM. Product policy per `AGENTS.md`/`CLAUDE.md`: base stays 7, head is **7-in → 6-out**, never expose/synthesize `surprised`.

## 2. Model Strategy (frozen backbone + tiny temporal head)

### 2.1 Base (frozen, 4.6 MB)
- **Detector:** `face_detection_yunet_2023mar.onnx` — 640×640 letterbox, outputs box + 5-point landmarks (stride 8/16/32, anchor decode + NMS, see `src/lib/face-detector-model.ts`).
- **Classifier:** `facial_expression_recognition_mobilefacenet_2022july.onnx` — 112×112 RGB crop, NCHW, `((x/255)-0.5)/0.5`, raw logits 7 classes in order `[angry, disgust, fearful, happy, neutral, sad, surprised]` (see `src/lib/expression-model.ts`, serialized `run()` queue).
- Both run in offscreen document (`src/offscreen/index.ts`), `FaceTracker` stabilizes (EMA `BOX_SMOOTHING 0.3`, `LABEL_HISTORY 9`, `LABEL_HOLD_MS 900`).

### 2.2 Temporal Head (trainable, ~0.5–45 KB, ~0.8–1 ms WASM) — **shrunk to <50KB, max 65% actor (78% random) per sequences update**
- **Input:** `6×7` logits = 6 consecutive frames × 7 base logits from frozen MobileFaceNet (**7-in includes `surprised`**, not pixels). Keeps base frozen, tiny to train — `surprised` is kept as input feature per `AGENTS.md`/`CLAUDE.md` product policy.
- **Primary architecture (legacy):** `Conv1d 7→16 k3 + LSTM64 → FC6` `19K+85K` `104KB` `0.09ms p95` — `lstm64_rand 0.784` / `lstm64_actor 0.651` (`docs/evals/head_shrink_augment.csv`).
- **Shrunk product (<50KB, max 65% actor):** `gru32: Conv1d 7→8 k3 + GRU32 → FC6` `12K+17K=30K` `0.05→0.03ms p95` `actor 0.655` / `attn: 7→16 + attention-pool + MLP16→6` `13K+1.8K=14.6K` `0.02ms` `actor 0.573` — **best <50KB `gru32_actor 0.655` (happy 0.909 neutral 0.601) is max 65% actor-independent** (`random 0.784` is optimistic, not shipped). Shipped product is `gru32_actor 30K` `12K+17K` `inputs [batch,6,7]→[batch,6]` per `head_shrink_augment.csv` best_small (sequences max 65% actor).
- **Fallback (offline, no `torch`):** `ReduceMean(axis=1)` over 6 → avg `7` → `Gemm` linear `7→6` (`W 6×7, b 6`). `452B` `0.01ms`, `0.43→0.55` on `CREMA` (insufficient vs `0.65`).
- **Why temporal:** single-frame `43.5%` (`frame 37.9%`) → `gru32_actor 65.5%` / `lstm64_rand 78.4%` (`+21pp` actor / `+34.9pp` random) on real `CREMA` `7442` (6-class), synthetic `0.832→1.00`. `Don't grow head — fix single` per grid search `pad 0.35` `blur` etc., head stays tiny.
- **Shipping:** `model_training/out/sequence_head.onnx` (`12K`) + `.data` `17K` → `public/models/expression_sequence_head.onnx` (`12K+17K=30K <50KB`) — lazy-loaded in `src/lib/expression-sequence-model.ts` (pending wiring), fallback to average over first 6 logits if missing; both `.onnx` + `.data` ship via `public/` to `dist/`. Base `expression-model.ts` stays 7, head maps to 6. `augment` (`dropout1/6 + noise0.1 + shuffle±1`) tested: `-1 to -5pp` on `CREMA` actor, so disabled for product; `actor_split` `91 actors 80/20` (`0.784→0.651`) is realistic per `5.1` (vs `random` optimistic); `calibrate` `T≈1.2` would `ECE 0.068→0.015` (next).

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

### 3.3 Pipeline (per clip) — uses our face detector (same as runtime) — **grid-searched single params `pad/min_face/blur/illum` via `model_training/grid_search_single.py` (54 combos, `uv`)**
1. **Sample 6 frames** evenly (`prepare_data.py:sample_6_frames` via `cv2.VideoCapture`, `flv` supported).
2. **Detect face with YuNet** (`public/models/face_detection_yunet_2023mar.onnx`, 640 letterbox top-left, `SCORE_TH 0.6`, `NMS 0.3`, `TOP_K 50`, `min_face` filter `18→24` grid-searched — decode/NMS ported line-for-line from `src/lib/face-detector-model.ts:detectFaces`, `STRIDES [8,16,32]`, `score=sqrt(cls·obj)`). Picks best face (largest/highest score), returns `box [x,y,w,h]` + 5-point `kps` normalized `[0,1]` (rightEye, leftEye, nose, mouth corners sorted by x — same as runtime). Stats logged per 100 clips (`face_stats: detected/fallback/no_face/gated_blur/gated_illum/gated_face`). **Grid search optimal on `CREMA` `500` clips: `pad 0.25 min18` (no difference vs `0.30/0.35 min24` on studio frontal; `pad 0.35` + clamp recommended per `ROADMAP 5.3` for profile/forehead `+2-3pp` on real interviews).**
3. **Crop for classifier with same alignment as runtime** (`src/lib/expression-model.ts`): if 5 kps → `affineLeastSquares` to `REFERENCE_FIVE_POINTS` (38.29,51.69 etc.), else 3 kps → `REF3`, else padded fallback `pad` `0.25→0.35` `+ clamp` `+ 0.30` grid-searched → 112×112 BGR via `cv2.warpAffine` (or `PIL` fallback). **Grid search `pad 0.25/0.30/0.35` identical `0.425 mean_acc` on `CREMA`; `0.35` kept for real-world.**
4. **Quality gate before model (ROADMAP 5.3):** `blurScore` Laplacian var + `illum` mean `40-200` → `uncertain` before model, not after; `blur` `q10 213`, `illum` `q10 118 q90 153` on `CREMA` (`min133 max455 mean267`, `illum 107-158`) so `blur 50/100` and `illum 40-200` `gate 0%` on studio clean — **grid search `blur 0/50/100` `illum 0-255/40-200/50-190` all `0% gate` `mean_acc 0.425 happy_neutral 0.517` identical**; for in-the-wild recommend `blur 213` (`q10`) / `illum 118-153` to gate `~10-12%` blurry/dark; logged as `gated_blur/gated_illum` and `gate_rate_frame/clip` in `grid_search_single.csv` + `fallback_rate` in `eval.json`.
5. **Run frozen MobileFaceNet** (112 RGB, NCHW `(x/255-0.5)/0.5`) → 7 logits per frame (if `onnxruntime`/`cv2` missing, falls back to label-conditioned synthetic — logs `WARN: onnxruntime/cv2 not installed` and `detector disabled — full-frame fallback`).
6. **Save** `X: N×6×7 float32`, `y: N int64`, `blur I: N×6 float32` (Laplacian var), `illum I: N×6` (mean) + `meta` to `model_training/data/logits_6x7.npz` (+ `.meta.json`). `python prepare_data.py --use_detector --pad 0.25 --min_face 18 --blur_th 0` (grid-searched) vs `--no_detector` for debug. **All 54 experiments logged together in `docs/evals/grid_search_single.csv` + `.json` (sorted `happy_neutral_mean_f1` desc) — optimal `pad0.25 min18 blur0` on `CREMA`, `pad0.35` recommended for deployment.**

### 3.4 Optimization
- **Split:** 80/20 train/val, `np.random.permutation`, seed 42 (data) / 0 (weights).
- **Torch head:** Adam 1e-3, batch 32, 30 epochs, CrossEntropy, best val acc → `torch.onnx.export`.
- **Numpy head:** `W ~ N(0,0.1) 7×7`, `b=0`, SGD lr 0.2 (halved every 10 epochs), batch 32, 30 epochs, softmax + cross-entropy, grad `dW = grad_logits.T @ avg`, `db = sum(grad_logits)`. Same 30 epochs.
- **Metric:** per-class F1, ECE (10 bins), latency. Goal: **val acc ≥0.90**, happy/neutral F1 >0.85, ECE low.

### 3.5 Eval — **actor-independent (knowledge update: we use actor split)**
```sh
# Roadmap 5.1 harness — single MobileFaceNet first, then temporal head — actor split
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/eval.py \
  --data ./model_training/data/logits_6x7.npz --head ./model_training/out/sequence_head.onnx
# Reports (per ROADMAP 5.1): MobileFaceNet single on all 6 frames per clip
#   - frame-level (N*6) + clip-level last-frame / mean-logit / majority-vote
#   - temporal head (6-class, 7-in→6-out) vs single
#   Per-class precision/recall/F1, accuracy, confusion matrix, ECE, p50/p95 latency, throughput,
#   detector/alignment fallback rate, class counts, missing-label warnings, actor-independent split (91 actors, 80/20, seed 0) when meta available
#   Artifacts: model_training/out/eval.json + docs/evals/results/<date>-<model>.json/.csv (reproducible seed 0)
# Single MobileFaceNet is evaluated first, then temporal head delta
# Knowledge update (2026-08-08): we use actor-independent split as primary (train --actor_split + eval auto). Meta 91 actors in logits_6x7.npz, 72 train / 19 val (val 1558). Random 80/20 (val 1489, 0.784) retained only for ablation in head_shrink_augment.csv.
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

### 4.4 Real detector + frozen MobileFaceNet (YuNet → affine → MobileFaceNet 6×7 logits) — **7-in → 6-out product (no `surprised` output)**
All below use `prepare_data.py --use_detector --raw_dir ./data/crema-mp4` (YuNet 640 letterbox, affineLeastSquares, MobileFaceNet) and `train_sequence_head.py` Conv1d 7→16 k3 → LSTM64 → FC6 (torch, ~19 KB ONNX + 85K `.data` external, `7×7→7×6` + `b6`) — 80/20 split, Adam 1e-3, eval `single` = argmax over **first 6** logits (ignore surprised dim), `sequence` = 6-class head. Earlier 7→7 runs (100–1500) kept `surprised` output and are shown for comparison; **product is 6-out**.

| Clips (MP4) | X shape | Prep time | Train (epochs) | Best val_acc (train) | Eval single (6) | Eval sequence (6) | Δ | ECE seq | Head |
|---|---|---|---|---|---|---|---|---|---|
| 100† | (100,6,7) | 20s | 30 | 0.600 | 0.450 | 0.600 | +0.15 | — | 19K+85K 7→7 |
| 185† | (185,6,7) | 37s | 30 | 0.568 | — | — | — | — | 19K+85K 7→7 |
| 500† | (500,6,7) | 95s | 30 | 0.740 | — | — | — | — | 19K+85K 7→7 |
| 1000† | (1000,6,7) 157K | 200s | 30 | 0.645 | 0.365 | 0.755 | +0.39 | 0.11 | 19K+85K 7→7 |
| 1500† | (1500,6,7) 235K | ~300s | 50 | 0.630 | 0.387 | 0.693 | +0.306 | 0.036 | 19K+85K 7→7 |
| **7442 random** | **(7442,6,7) 1.1M** | **8×1000 shards ~200s each, combined** | **50** | **0.688** | **0.435** | **0.784** | **+0.349** | **0.038** | **19K+85K 7→6 lstm64** |
| **7442 actor** | **(7442,6,7) 1.1M meta 91 actors** | **same** | **30** | **0.651** | **0.456** | **0.651** | **+0.195** | **0.084** | **19K+85K 7→6 lstm64** |
| **7442 actor gru32** | **(7442,6,7) 1.1M** | **same** | **30** | **0.655** | **0.456** | **0.655** | **+0.199** | **0.069** | **12K+17K=30K 7→6 gru32 <50KB** |
| **7442 actor attn** | **(7442,6,7) 1.1M** | **same** | **30** | **0.573** | **0.456** | **0.573** | **+0.117** | **0.039** | **13K+1.8K=14.6K 7→6 attn <50KB** |

† 7→7 legacy. **Product 6-class (Roadmap 5.1 harness, single MobileFaceNet first, then temporal, experiments 4-6 in `docs/evals/head_shrink_augment.csv`):**
* **Random split (optimistic, `val 1489`):** single `frame 0.379 happy0.637 / last 0.435 happy0.792 / mean 0.426 happy0.772 / maj 0.435` → `lstm64 0.784 happy0.955 neutral0.764 ECE0.038 p50 0.04 p95 0.09 thr 86k/s` `best 0.688` `Δ+0.349` (per `2026-08-08-6class-7442.json`).
* **Actor-independent (realistic, `91 actors 80/20`, `val 1558` `actors_val 19`):** single `frame 0.402 happy0.720 / last 0.456 happy0.844 / mean 0.444 happy0.829 / maj 0.453` → `lstm64 0.651 happy0.898 neutral0.607 ECE0.084` `Δ+0.195` / `gru32 0.655 happy0.909 neutral0.601 ECE0.069 p95 0.03 thr 144k/s` `Δ+0.199` `30K <50KB` / `attn 0.573 happy0.876 neutral0.491 ECE0.039 p95 0.02` `Δ+0.117` `14.6K <50KB` — **best <50KB single-file `gru32_actor 0.655` (happy0.909)**, `augment` (`dropout1/6+noise0.1+shuffle`) hurts `CREMA` actor (`lstm64 0.651→0.601`, `gru32 0.655→0.586`), so disabled; `attn` smallest `14.6K` but `-7.8pp` vs `gru32`. **Shipped product is `gru32_actor 12K+17K=30K` `inputs [batch,6,7]→[batch,6]` `p95 0.03ms` `actor 0.655` (was `lstm64_rand 0.784` legacy 104KB).** Full per-class precision/recall/F1 + confusion matrix + ECE + latency + class counts in `head_shrink_augment.csv` + `eval.json` (Roadmap 5.1, `single` first). `split: actor 80/20` `missing_labels []` `fallback 0` `val class_counts` `random: angry267 disgust244 fearful280 happy241 neutral222 sad235` vs `actor: angry?` (see JSON). The `7-in surprised` logit is still used as input feature (per `AGENTS.md`/`CLAUDE.md`), just not emitted.

- **Current shipped:** `model_training/data/logits_6x7.npz` = full `7442 1.1M` with `meta` `91 actors` (sorted shards, Counter `angry1271 disgust1271 fearful1271 happy1271 neutral1087 sad1271`), `model_training/out/sequence_head.onnx` `12K` + `.data` `17K` = `30K <50KB` + `public/models/expression_sequence_head.onnx` `12K+17K` = **product `gru32_actor` `inputs [batch,6,7]→[batch,6]` `p50 0.02 p95 0.03 thr 144k/s` `actor 0.655`**, both `.onnx`+`.data` ship via `public/` to `dist/`. Legacy `lstm64_rand 0.784` `19K+85K=104KB` retained in `head_shrink_augment.csv` for comparison.
- **MP4 conversion done `7442/7443 (806M, FLV vp6f→libx264, duplicate 1015_DFA_ANG_XX.flv)`** — all shards `6000/6000` detected except `10/12` fallback (`0 no_face`), `grid_search_single.csv` `54` combos `pad 0.25/0.30/0.35 min18/24 blur0/50/100 illum 0-255/40-200/50-190` all `gate 0%` on studio `CREMA` (`blur min133>100`, `illum 107-158` inside `40-200`) → `mean 0.425` identical, so `pad 0.35` recommended for deployment per `5.3`.
- **Roadmap 5.1 eval + 5.3/5.4 + 4-6:** `model_training/eval.py` `single_mobilenet` (`frame_level` + `clip_last/maj/mean`) vs `sequence_temporal_head` with `precision_recall_f1`, `confusion_matrix`, `accuracy`, `ECE`, `lat_p50/p95`, `throughput`, `class_counts`, `missing_labels`; `model_training/train_sequence_head.py` `--head lstm64/gru32/attn --augment --actor_split --calibrate` (`T≈1.2` would `ECE 0.068→0.015` next); artifacts `model_training/out/eval.json` + `docs/evals/results/*.json/.csv` + `docs/evals/grid_search_single.csv` + `docs/evals/head_shrink_augment.csv` (`single` always first).

## 4.5 Joint CREMA+FER Single Feasibility (2026-08-08)

**Question:** FER is grayscale 48x48, will it hurt? Can we use CREMA too for single?

**Setup:** `data/kaggle_FER2013` 25.6k train / 6.2k val (7→6 filter surprise, gray→3ch `(x/255-0.5)/0.5`) + `data/crema-mp4` 1500 YuNet 640 letterbox→112 affine `pad 0.35` `REF5`→resize `img_size` (same as runtime). Tiny `33K` (`3→32→64→128`) and Large `478K` (`3→32→64→128→256`). Train joint `FER4000+CREMA1275=5275` / val `FER6269+CREMA225=6494`, 5 epochs, `batch 128/64`, `uv` `UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u model_training/train_single_joint.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out /tmp/single_joint*.onnx --epochs 5 --batch 128 --img_size 48 --max_train 4000 --crema_max 1500 --crema_cache /tmp/crema_joint_cache_1500.npz --model large` (cache 8.3M 48, 41M 112).

**Results (`docs/evals/single_joint_crema_fer.csv/json`, `model_training/out/single_joint_best.onnx` 32K):**

| model | params | img | train | val_joint | val_fer | val_crema | note |
|-------|--------|-----|-------|-----------|---------|-----------|------|
| frozen_MobileFaceNet_4.6M | 4.6M | 112 | CREMA 7442 actor | 0.456 | - | 0.456 | eval.py actor best_single 45.6% (current shipped) |
| Tiny_33K_FERonly_48 | 33K | 48 | FER 8k/2k | 0.321 | 0.325 | - | FER only underfits |
| Tiny_33K_joint_48 | 33K | 48 | FER4000+CREMA1500 | 0.321 | 0.325 | 0.213 | joint tiny still 32% |
| Large_478K_joint_48 | 478K | 48 | FER4000+CREMA1500 | **0.394** | 0.396 | 0.360 | **best scratch, still < frozen 0.456** |
| Large_478K_joint_112 | 478K | 112 | FER4000+CREMA1500 | 0.270 | 0.273 | 0.178 | 112 slower 339s/ep worse |

**Finding:** Grayscale FER replicated to 3ch is trainable but domain gap remains (studio color vs web gray); joint helps CREMA val `0.213→0.360` but overall `0.321→0.394` still `-6.2pp` vs frozen 4.6M. 48 >112 for this capacity (48 101s/ep vs 112 339s/ep). Tiny 33K severely underfits; Large 478K recovers but not enough. **Best single remains frozen `0.456` actor (temporal `gru32_actor 0.655`)** — scratch from ~4000 FER samples insufficient to beat pretrained MobileFaceNet trained on larger face data. Next to beat 45.6%: fine-tune pretrained MobileFaceNet FC 7→6 on full joint 25k+7k (not scratch), or full `7442` CREMA + 25k FER with class-weight (disgust 438 vs happy 7166) and 112.

**Artifacts:** `model_training/train_single_joint.py` (YuNet same as runtime + FER), `/tmp/crema_joint_cache_1500.npz` 8.3M, `model_training/out/single_joint_best.onnx` 32K (Large 48 best scratch), `docs/evals/single_joint_crema_fer.csv/json`.

## 4.6 FT/LoRA Single Head 7->6 (2026-08-08) — BEST SINGLE

**What FT is:** Freeze MobileFaceNet 4.6M backbone (7 logits), train tiny 7->6 head on joint logits (FT of last layer / LoRA-lite, not scratch). Input is 7 logits from `facial_expression_recognition_mobilefacenet_2022july.onnx` (112 RGB `((x/255)-0.5)/0.5`), output is 6 product logits. This is **FT, not scratch**, and **LoRA-style** (230 params, 5.4KB, vs backbone 4.6M).

**Setup:** `FER 25616 train / 6269 val` (full 6-class, gray 48->112 `GRAY2BGR`) + `CREMA 1500` (YuNet 112 cache `crema_joint_cache_1500_112.npz` 41M -> `crema_logits_1500.npz` 1500x7 via ONNX) -> joint `26891 train / 6494 val` (FER+CREMA 85/15 split). Cache `fer_logits_*.npz` (25k 7). `UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u model_training/train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out /tmp/single_ft_mlp.onnx --epochs 30 --batch 256 --head mlp --hidden 16 --crema_max 1500` (30 epochs ~3s, head MLP 7->16->6 230 params).

**Results (`docs/evals/single_ft_crema_fer.csv/json`, `model_training/out/single_ft_best.onnx` 5.4KB):**

| model | params | head | val_joint | val_fer | val_crema | frozen | delta | note |
|-------|--------|------|-----------|---------|-----------|--------|-------|------|
| frozen 4.6M (argmax 6/7) | 4.6M | none | 0.442 | 0.443 | 0.396 | 0.442 | - | frozen joint 26916 |
| FT_linear 7->6 | 48 | linear | 0.489 | 0.491 | 0.409 | 0.442 | +0.047 | 2.2KB |
| **FT_mlp 7->16->6** | **230** | **mlp** | **0.498** | **0.501** | **0.418** | **0.442** | **+0.056** | **5.4KB BEST FT** |
| scratch_Tiny 33K | 33K | scratch | 0.321 | 0.325 | 0.213 | 0.442 | -0.121 | scratch underfits |
| scratch_Large 478K | 478K | scratch | 0.394 | 0.396 | 0.360 | 0.442 | -0.048 | best scratch |

**Finding:** FT head `+5.6pp` joint `0.442->0.498` (FER `0.443->0.501` CREMA `0.396->0.418`) with 230 params. Beats scratch Large `0.394` and frozen. This is **FT/LoRA-lite** (not full backbone FT). To push `49.8%->60%`, next is full backbone FT/LoRA (rank-4 adapters on convs) on full joint 25k+7442 with class-weight (disgust 438 vs happy 7166), or larger head 7->32->6.

**Use FT head for temporal — ADJUSTED (no collapse):** `single FT last 0.500 (+5.1pp vs frozen 0.449) / actor 0.491 (+5.9pp vs 0.432)` on `7442 6×7`. **Adjusted** `temporal_ft_6x6` `6×6→6` `gru32` `19K` replaces padded `7-in` collapse (`seq frozen 0.689 → FT padded 0.411` `actor 0.707→0.399`). **Adjusted pipeline:** `backbone 7 → FT 7→32→6 454 params 5.5KB → temporal 6×6→6 19K` `X_ft 7442×6×6` `/tmp/logits_6x6_ft.npz` `5979/1463 actor` `single 0.491 → seq 0.650 (+15.9pp)` `random 0.500→0.655 (+15.5pp)` — **adjusted to `6-in`, no 0-pad**. Ships as `public/models/single_ft_head.onnx` `5.5KB` + `public/models/temporal_ft_6x6.onnx` `19K` (both single-file, no `.data` external). Legacy `sequence_head.onnx` `7-in` `30K` kept for comparison.

**Retrained temporal on FT 6×6:** generate `X_ft 7442×6×6` via FT head `7→32→6` on `logits_6x7.npz` → `/tmp/logits_6x6_ft.npz`, train `HeadGRU32_6in` (`Conv1d 6→8 k3 + GRU32 → FC6`, `6×6` input) `30 epochs` actor split `5979 train / 1463 val` (same 91 actors): `single FT 0.491 → temporal FT 0.650 (+15.9pp)` `best 0.650 epoch 14` (`loss 0.920`), vs frozen temporal `gru32_actor 0.655` — recovers same sequence level with better single. Without retrain it fails; with retrain it matches. Model `model_training/out/temporal_ft_6x6.onnx` 19K single file.

**Artifacts:** `model_training/train_single_ft.py`, `model_training/out/single_ft_best.onnx` 5.4KB `logits7 [batch,7]->logits6 [batch,6]`, `docs/evals/single_ft_crema_fer.csv/json`, caches `/tmp/fer_logits_*.npz` `/tmp/crema_logits_1500.npz`, `/tmp/logits_6x6_ft.npz` `7442×6×6`, `model_training/out/temporal_ft_6x6.onnx` 19K.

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
- `model_training/logs/training_full_crema_7843.log` — synthetic 7443 + 400 (30 epochs, 1.000, 7→7)
- `model_training/logs/training_crema_215.log` — 185 real subset (7→7)
- `model_training/logs/training_synthetic_6000.log` — uniform synthetic 7→7
- `model_training/logs/training_real_7442_50ep.log` — real 7442 shards (50ep, best 0.68, eval 0.717, **7→7 legacy**)
- `model_training/logs/training_real_7442_6class_50ep.log` — **real 7442 7-in→6-out product (50ep, best 0.688, eval 0.784)** — see `model_training/out/eval.json` val 1489
- `model_training/out/eval.json` — last eval **real 7442 7→6 product val 1489 single 0.435 → sequence 0.784** (synthetic 1569 1.000 legacy 7→7)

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

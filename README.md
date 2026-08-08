# Countenance — 察言观色

> **Read reactions, not just words.** Chrome extension (Manifest V3) that overlays live facial expressions on your video calls and interviews — 100% on-device ML, nothing leaves your browser.

![Countenance demo](store-assets/demo.gif)

> **8 faces, one tab, zero server** — `YuNet 640` finds every face, `MobileFaceNet + GRU32 6×7→6` labels them `neutral 52%` → `sad 93%` → `angry 48%` in one capture stream, each box its own `FaceTracker` id.

**Live on any tab:** `chrome.tabCapture` → YuNet 640 face + 5-point → MobileFaceNet 112 (7 logits) → **temporal GRU32 sliding window `6×7→6` + EMA + 1200ms hold** → animated overlay (tears/steam/sparkles only in `animated` mode). `618 400`? No — `65.5% actor-independent` on CREMA-D 7,442 (78.4% on optimistic random).

- **Face:** `face_detection_yunet_2023mar.onnx` via `onnxruntime-web` WASM (`640×640` letterboxed, `score=√(cls·obj)` + NMS, 5-point)
- **Expression:** `facial_expression_recognition_mobilefacenet_2022july.onnx` via `onnxruntime-web` (raw 7 logits `[angry,disgust,fearful,happy,neutral,sad,surprised]` — `surprised` kept as 7th *input* feature, never emitted; product is 6-class)
- **Temporal:** `expression_sequence_head.onnx` `GRU32 30K <50KB` `p95 0.03ms`, also `single_ft_head 5.5K 7→32→6` + `temporal_ft_6x6 19K`
- **Overlay:** `label` (box + confidence) / `emoji` (badge) / **`animated` (default)** — tears (improvised) · steam · confetti · sweat-tremble · puff · `fearful !` — `uncertain` has no animation
- **Tracker:** `FaceTracker` IoU `0.3` + EMA box `0.3` + vote `9` + hold `1200ms` + 2-frame stable + sliding cache
- **Sessions:** `chrome.storage.local` history with per-speaker timeline + chips + retention `7/30/90`

---

## Install — Friends (no Store yet)

**Quickest** — grab the latest release zip:

1. **Releases** → [`v0.1.19`](https://github.com/manfye/extension_facial_expression/releases/tag/v0.1.19) → download `countenance-v0.1.19.zip` (33M, models included)
2. Unzip → you get a **`dist`** folder
3. Chrome → `chrome://extensions` → toggle **`Developer mode`** (top-right) **ON**
4. **`Load unpacked`** → select the **`dist` folder** (where `manifest.json` lives)
5. Open any YouTube / `meet.google.com` / `*.zoom.us` / `teams.*` / `whereby` / `webex` tab → click the extension icon → **`Start detection`** → allow `tabCapture` → overlay appears

> **Tab switch / after update:** If you see `Overlay not reachable — reload the tab`, just reload that tab once and click Start again (content scripts orphan after an extension reload — now auto-re-injected, but a manual reload is the sure fix).

**For developers:**

```sh
npm install
npm run build   # tsc --noEmit (popup has pre-existing null warnings) + vite → dist/ (self-contained: models + ort-wasm .wasm+.mjs)
# Chrome → chrome://extensions → Developer Mode → Load unpacked → dist/
npm run dev     # HMR via @crxjs/vite-plugin (auto-reloads on save)
```

Models are already in `public/models/` + `dist/models/` (`4.6M` + `227K` + `29K` + `7K` + `19K`). To fetch upstream Zoo originals: see `public/models/README.md`.

---

## How It Works (one page)

```
YouTube / Meet tab (video)
   │ chrome.tabCapture.getMediaStreamId → offscreen getUserMedia({mandatory: chromeMediaSource:"tab"})
   ▼
Offscreen (src/offscreen/index.ts) — USER_MEDIA
   detectFaces (YuNet ONNX 640, letterboxed)
   classifyExpression (MobileFaceNet 112, affineLeastSquares 5-pt → REF5, NCHW ((x/255-0.5)/0.5))
   FaceTracker (EMA + vote + hold) → sliding window 6×7 hash-cache → runSequenceHead → EMA 0.15 → gate → debounce
   ──► chrome.runtime.sendMessage({type:"expression-results", tabId, faces})
   │
Background (src/background/index.ts) — ensures content script, relays to activeTabId, records sessions
   │
Content (src/content/index.ts) — fixed 100vw canvas (2147483647, pointer-events:none), colorForId(id), animated particles
```

**Edge-friendly:** `vite.config.ts` ships both `ort-wasm-simd-threaded.{wasm,mjs}` (JSEP dynamically imports `.mjs`); `manifest.ts` CSP `script-src 'self' 'wasm-unsafe-eval'` for WASM; `expression-model.ts` serializes `session.run()` behind `runQueue` (not reentrant).

---

## Why This Temporal Head?

| Data | Single | Temporal | Δ | Note |
|------|--------|----------|---|------|
| Synthetic 7,843 | 0.832 | **1.00** | +17pp | harness verified, not real |
| CREMA 7,442 **random** | 0.435 | **0.784** | +35pp | optimistic (same actor leaks) |
| CREMA 7,442 **actor** | **0.456** | **0.655** | **+20pp** | **ship — 91 actors 80/20** |
| FT single `7→32→6` + FT temporal `6×6` | 0.502 | **0.650** | +15pp | `+6pp` over frozen, no 7-pad collapse |

`gru32 30K 0.655` is the Pareto pick (`<50KB`, `p95 0.03ms`, `144k seq/s`) over `lstm64 104K 0.651` and `attn 14.6K 0.573` (`augment` hurts `−5pp`). Full ledger with failures (Tiny/Large scratch `0.321/0.394 < 0.442`, `112 339s/ep` worse, `blur 0/50/100` identical on studio): [`technical_writeup/README.md`](technical_writeup/README.md) + 8 graphs.

---

## Commands

```sh
npm run build        # vite → dist/ (models + ort-wasm included)
npm run dev          # HMR, load dist/ unpacked
npm run typecheck    # tsc --noEmit
npm run lint         # eslint . --max-warnings 0
npm run format       # prettier --write .
```

## Training (uv)

All in `model_training/` via **`uv`** (not `pip`):

```sh
cd model_training && uv sync

# 1. Data — DFEW (form) or CREMA-D+RAVDESS auto:
uv run bash download_crema_ravdess.sh
# or synthetic offline: uv run python prepare_data.py --dataset custom

# 2. Prepare 6×7 logits (YuNet→affine→MobileFaceNet, grid: pad/min_face/blur/illum)
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python prepare_data.py --use_detector --raw_dir ./data/crema-mp4 --out ./data/logits_6x7.npz

# 3. Train head (Conv1d 7→8 k3 + GRU32 → FC6, 30 epochs, ~3 min CPU)
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u train_sequence_head.py --data ./data/logits_6x7.npz --out ./out/sequence_head.onnx --head gru32 --actor_split

# 4. Fine-tune tiny 7→6 (FT head, 230–454p, 30 epochs ~3s)
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --head mlp --hidden 32 --crema_max 7442

# 5. Eval (single last/mean/maj vs sequence — F1, ECE, p95, actor split)
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python eval.py --data ./data/logits_6x7.npz --head ./out/sequence_head.onnx
```

See `training_model.md` (single source, `§4.1-4.6`) + `model_training/2026-08-08/model_checkpoint` (date-grouped).

---

## Docs

- [`technical_writeup/README.md`](technical_writeup/README.md) — full blog: from `32%` scratch to `65%` actor, ONNX→WASM edge, 8 graphs
- [`technical_writeup/RELEASE_NOTES_v0.1.19.md`](technical_writeup/RELEASE_NOTES_v0.1.19.md) — this release
- `CLAUDE.md` / `AGENTS.md` — architecture + gotchas (service worker vs offscreen, `chrome.storage` in offscreen, WASM copy)
- `ROADMAP.md` / `PRIVACY.md` / `public/models/README.md`

---

## Release

Latest: [**v0.1.19**](https://github.com/manfye/extension_facial_expression/releases) — `countenance-v0.1.19.zip` (33M) + `technical_writeup` with graphs.

Reproduce a build: `npm run build && ls dist/models/` → `expression_sequence_head.onnx` single-file `29K`.

---

*100% on-device. No server, no upload. 察言观色 — the model watches countenance so you can watch the words.*

# 😶‍🌫️🎭 Countenance — 察言观色: I Built a Chrome Extension That Reads Faces Live — On-Device, No Server

### The 78% that looked great was a lie. The honest number was 45%. Here's how a 30KB GRU, a hash cache, and a `1200ms hold` got us back to 65% — and why your `surprised` should stay a feature, never a label.

> **Countenance — 察言观色 (chá yán guān sè)** — *"observe words, watch countenance."* A 2,000-year-old idiom for reading someone's mood from their face. We made it literal: a meeting companion that watches countenance so you can watch the words. No audio yet — just vision, because that's where the signal is.

> **TL;DR:** Countenance overlays 6 expressions on any tab video call — 100% on-device. Frozen YuNet 640 + MobileFaceNet 4.6M + a tiny `6×7→6` GRU32 (30K, `p95 0.03ms`) lifts a noisy 45% single-frame classifier to a stable **65.5% actor-independent** (78.4% on the optimistic random split). `surprised` is the 7th input logit, never an output. All training via `uv`, all inference via `onnxruntime-web` WASM. Code: `github.com/manfye/extension_facial_expression` · Release `v0.1.19`.

---

![Architecture](assets/countenance_imagen_architecture.png)

*You join a call. The other person smiles — but is it polite or real? Countenance puts a `happy 91%` badge above their head, in real time, without a single frame leaving your laptop.*

That sentence got me into this for 3 months. **Countenance (countenance = face, but also composure)** is named after 察言观色 — in Chinese it means you don't just listen to *what* someone says, you watch *how* their face says it. In a video interview, that's half the signal, and it's gone if you're screen-sharing. So we built the companion that sits on the tab, not on a server, and tells you: *that `neutral` just flickered to `fearful` for 400ms — they hesitated*.

Tone-of-voice is next on the roadmap (no audio pipeline yet — `getUserMedia({audio:false})` today), but first we had to make **vision** work on the worst computer in the room: a browser extension that can see 4 faces at once and still hit `144k seq/s`.

This is not a 90% victory lap. We hit `0.32`, `0.27`, a `0.411` collapse, and a flicker that painted 57 labels in 57 seconds. The tables below are the honest ledger.

---

## 1. The Browser Fights You First

If you've never shipped ML in a Chrome extension, Manifest V3 will surprise you: **a service worker has no DOM, no canvas, no WebGL.** So you can't run `onnxruntime-web` there. You split into four contexts — MV3 forces it:

```
Tab video (chrome.tabCapture)
  │ getMediaStreamId → offscreen getUserMedia({mandatory: chromeMediaSource:"tab"})
  ▼
Offscreen (USER_MEDIA) — detectFaces (YuNet 640) → classifyExpression (MobileFaceNet 112, affine 112)
                       → FaceTracker (EMA 0.3 + vote 9 + hold 1200ms) → runSequenceHead (6×7)
  ──► expression-results → Background (relay) → Content (canvas) → Popup + History
```

*Why every frame is `640×640` letterboxed:* the exported YuNet ONNX only accepts `[1,3,640,640]`. `onnxruntime-web` rejects anything else, even though OpenCV's `cv.FaceDetectorYN` happily takes arbitrary sizes (its importer treats `Reshape(-1)` as dynamic). We learned this by staring at misplaced boxes that looked *plausible* — the silent failure mode. `src/lib/face-detector-model.ts` is a line-for-line port of `FaceDetectorYNImpl::postProcess`.

**Checklist that would have saved me a week (steal this):**
- `manifest.ts` **must** declare `content_security_policy.extension_pages: "script-src 'self' 'wasm-unsafe-eval'"` or `WebAssembly.instantiate()` throws `CompileError` in the offscreen document.
- `vite.config.ts` must copy **both** `ort-wasm-simd-threaded.{wasm,mjs}` — the threaded/JSEP build dynamically `import()`s the `.mjs` glue next to `.wasm`. Copy only `.wasm` → `Failed to fetch dynamically imported module`.
- `InferenceSession.run()` is not reentrant — serialize behind a `runQueue` promise chain, or `Promise.all` over faces throws `Session already started` and wedges.

---

## 2. The Data You Actually Have

| Dataset | Clips | Labels | Where | In repo? |
|---------|-------|--------|-------|----------|
| **CREMA-D** | 7,443 | 6 (no `surprised`) | `data/crema-mp4` — 7.55G via LFS batch API | **No** (`8.2G` ignored) |
| **DFEW** | 12k | 7 | form `dfew-dataset.github.io` | No (ideal, not used) |
| **FER2013** | 25.6k / 6.2k | 7→6 filtered | `data/kaggle_FER2013` 48×48 gray | No |
| Synthetic | 6-7.8k | 7 | label-conditioned logits | harness only |

Per-clip pipeline (same as runtime, grid-searched over `54` combos):

1. Sample 6 frames → 2. YuNet 640 `SCORE 0.6` `NMS 0.3` → 3. Affine 112 `REF5` `pad 0.35` *or fallback* → 4. Gate `blur` Laplacian + `illum 40-200` → 5. MobileFaceNet `NCHW ((x/255-0.5)/0.5)` → 7 logits → 6. Save `X: N×6×7` + `meta {actor}`.

Grid search on 200 CREMA clips: `pad 0.25/0.30/0.35`, `min_face 18/24`, `blur 0/50/100`, `illum 0-255/40-200/50-190` — **all `0%` gate on studio clean** (`blur min133>100`, `illum 107-158`) → identical `mean 0.425`. We ship `pad 0.35` for profile/forehead (`+2-3pp` on interviews) and keep `blur 213 (q10)` for in-the-wild gating.

---

## 3. Scratch Failed. Fine-Tuning Didn't.

I wanted FER's 25k grays to help. I built a scratch CNN from scratch. It lost.

| Model | Params | Img | Train | Val (joint) | Val FER | Val CREMA | Verdict |
|-------|--------|-----|-------|-------------|---------|-----------|---------|
| frozen MobileFaceNet 4.6M | 4.6M | 112 | CREMA actor | **0.456** | — | **0.456** | baseline |
| Tiny 33K FER-only | 33K | 48 | FER 8k | 0.321 | 0.325 | — | underfits |
| Tiny 33K joint | 33K | 48 | FER4k+CREMA1.5k | 0.321 | 0.325 | 0.213 | still 32% |
| **Large 478K joint** | 478K | 48 | FER4k+CREMA1.5k | **0.394** | 0.396 | 0.360 | **-6.2pp vs frozen** |
| Large 478K joint | 478K | 112 | same | 0.270 | 0.273 | 0.178 | `339s/ep`, worse |

![Single FT vs scratch](assets/single_ft_vs_scratch.png)

**Why gray hurt:** replicating `48 gray → 112 RGB` is trainable, but `disgust 438` vs `happy 7166` imbalance + studio color vs web gray = domain gap. `101s/ep` (48) vs `339s/ep` (112) — larger input made it slower *and* worse at this capacity. 4k FER samples can't beat a 4.6M backbone trained on millions of faces.

> **Takeaway — Don't scratch.** Freeze the backbone, train the last layer.

```sh
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training \
  python -u model_training/train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --head mlp --hidden 16 --crema_max 1500
```

| Head | Params | Val (joint) | Δ vs frozen `0.442` |
|------|--------|-------------|---------------------|
| frozen | 4.6M | 0.442 | — |
| FT linear `7→6` | 48 | 0.489 | **+4.7pp** |
| **FT mlp `7→16→6`** | **230** | **0.498** | **+5.6pp** |
| FT mlp `7→32→6` full 7,442 | 454 | **0.502** | **+6.0pp** |
| scratch Large 478K | 478K | 0.394 | `−4.8pp` |

`230` params beat `478K`. The 7th logit (`surprised`) stays as an input feature — we never synthesize `???`, we just don't emit it. This is LoRA-lite before we touched the backbone.

---

## 4. The Temporal Head That Promised 100%

Synthetic logits were perfect:

| Data | single | sequence | Head |
|------|--------|----------|------|
| Synthetic 7,843 | 0.832 | **1.00** | 7×7 |
| Real 1k | 0.365 | **0.755** | 7→7 legacy |

So we scaled to real 7,442.

![Accuracy vs clips](assets/accuracy_vs_clips.png)

| Clips | single | sequence | Head | Split |
|-------|--------|----------|------|-------|
| 1.5k | 0.387 | 0.693 | lstm64 | — |
| **7,442 random** | **0.435** | **0.784** | **lstm64 104KB** | optimistic |
| **7,442 actor** | **0.456** | **0.651** | **lstm64 104KB** | **honest** |
| **7,442 actor gru32** | **0.456** | **0.655** | **gru32 30K** | **ship** |
| 7,442 actor attn | 0.456 | 0.573 | attn 14.6K | smallest, `-8pp` |

**Two gut punches in one table:**

1. **Random is a lie.** Same `lstm64` drops `0.784 → 0.651` (`−13.3pp`) when you split by *actor* (`91 actors 80/20`, `72` train / `19` val). Random leaks the same person's smile into both splits. We shipped the `0.655`.

![Actor vs random](assets/actor_vs_random.png)

2. **Augment hurts.** `dropout 1/6 + noise 0.1 + shuffle ±1` — sensible on paper — cost `−5pp`: `lstm64 0.651→0.601`, `gru32 0.655→0.586`. Disabled.

![Head shrink](assets/head_shrink.png)

**And the collapse we didn't expect:**

FT gave a better single `0.442→0.502` (`+6pp`). Naively feeding `6` FT logits + `0`-pad to the `7-in` temporal did this:

![FT pipeline](assets/ft_temporal_pipeline.png)

`sequence 0.689 → 0.411` (`−27.8pp`) on random, `0.707→0.399` on actor. The old temporal *expected* the `surprised` dimension — zero is not a subtle hint.

Fix: regenerate `X_ft 7442×6×6` via `FT 7→32→6` on `logits_6x7.npz` → `logits_6x6_ft.npz`, retrain `HeadGRU32_6in` (`Conv1d 6→8 k3 + GRU32 → FC6`, `6×6` input) 30 epochs actor `5979/1463`: `single FT 0.491 → 0.650` (`+15.9pp`). Without retrain it fails; with retrain it matches. Ships as `single_ft_head.onnx` `5.5K` + `temporal_ft_6x6.onnx` `19K`.

> **Takeaway — Don't grow the head, fix the single.** `gru32 30K` already hits the CREMA ceiling. The `+15pp` is in the `230p` head, not a bigger GRU.

![Synthetic vs real](assets/synthetic_vs_real.png)

Per-class on the ship `gru32 actor`: `happy 0.919` is easy, `fearful/sad 0.45-0.52` is hard — studio fear looks like neutral until it moves. FT helps `disgust +11pp`.

![Per-class F1](assets/per_class_f1.png)

---

## 5. Making 30K Edge-Friendly (the boring part that breaks)

**Export.** `torch.onnx.export(..., opset 14, input [1,6,7] → [1,6])` with external data emits `sequence_head.onnx` `12K` + `sequence_head.onnx.data` `17K`. `ort-wasm` in a Chrome extension does **not** have `Module.MountedFiles` — `Failed to load external data file "sequence_head.onnx.data"` at `session.create`. Fix: `onnx.load(..., load_external_data=True)` → `onnx.save` to single-file `29K`. `dist/models/` now ships only `.onnx`.

**Runtime.** `ort.env.wasm.wasmPaths = chrome.runtime.getURL("ort-wasm/")` + manifest `script-src 'self' 'wasm-unsafe-eval'` + `vite-plugin-static-copy` **both** `ort-wasm-simd-threaded.{wasm,mjs}`. Forget `.mjs` → `no available backend`. And `session.run()` behind a `runQueue` — `Promise.all` over faces without it throws `Session already started`.

**Sliding window that doesn't flicker.** First attempt:

```ts
return { ...face, label: seqLabel } // EMA 0.3 only
```

...painted 6 classes per second (the purple spaghetti). Now:

```ts
// per FaceTracker.id: history 6×7, hash 42 floats, EMA 0.15, gate, debounce
if (seqConf < effectiveThreshold) gatedLabel = "uncertain" // don't override a certain tracker
// temporalState: hold 1200ms + stable 2 frames before displayed flips
```

Before `6` frames or when `seqConf` is flat (`0.25-0.40` in the wild vs `0.7` on CREMA), we keep the `FaceTracker` label (`vote 9` + `hold 1200ms` + `2-frame`). Result: `57 switches / 57s → ~4`.

![Latency vs size](assets/latency_vs_size.png)

`gru32 30K` `p95 0.03ms` `144k seq/s` is the dot on the Pareto frontier — `attn 14.6K` is cheaper but `-8pp`.

---

## 6. The Overlay Is the Product — And It Has to Do 4 Faces at Once

`animated` is the default (`DEFAULT_OVERLAY_STYLE="animated"` + first-frame fix). `label` (box + `colorForId(id)` golden-angle HSL) and `emoji` (badge) are there, but `animated` is why people keep it on:

- `sad` 😢 — halo `ellipse 0.42w`, cloud `3 arcs`, eye welling `2×3.2px` `sin 0.008`, tear `trail #a8d0ff` + `stretch 1→1.55` with `vy` + splash ripple at chin
- `angry` 😠 steam, `happy` 😊 confetti + sparkle, `fearful` 😨 sweat-tremble, `disgust` 🤢 puff, `fearful !` purple tremble `450ms`
- `uncertain` — **no particles** in `animated` (clean), `surprised` never emitted (`label==="surprised"?"uncertain":label` at `src/offscreen/index.ts:241`)

It has to run at `2147483647` `pointer-events:none` without jank, `prefers-reduced-motion` aware, and survive a tab switch without going blank (now `ensureContentScript` ping + `scripting.executeScript` lazy re-inject on `extension reload` — the bug that left `happy 83%` in the popup but no box on the YouTube page).

### Multiple people? On-device, still 60fps.

Countenance isn't "one face at a time." A panel interview is 3-4 faces tiled on one tab capture. We do it without `* faces` latency blow-up:

- **Concurrent classify:** `detections.map(async d => classifyExpression(...))` via `Promise.all` — crop + `warpAffine` + `YuNet` alignment all happen in parallel; only the `session.run()` itself is serialized behind `runQueue` (otherwise `Session already started`).
- **Per-face temporal:** `sequenceCache: Map<faceId, {history: 6×7, ema, temporalState}>` — each `FaceTracker` id (IoU `0.3`, Hungarian-optimal assignment, `EMA 0.3`, `vote 9`, `hold 1200ms`) owns its own sliding window `6×7` `stride 1` + hash cache (skip ONNX when `hash 42` unchanged) + `EMA 0.15`. The interviewer `happy`, the candidate `fearful` — they don't share a window.
- **Per-face color + particles:** `colorForId(id)` golden-angle HSL so each face's box/badge stays its color frame-to-frame, even when two tracks cross. Particles (`tearParticles`, `steamParticles`…) are `Map<faceId, Particle[]>` — `sad` tears follow *their* rect, `happy` confetti bursts above *their* head. No global particle soup.
- **Why on-device matters for 4:** sending 4 crops × 30fps to a server would be `~8 Mbps` + `80ms` RTT + privacy nightmare (every interview face leaves the laptop). On-device `wasm` is `0.03ms` per `6×7` head, `150-700ms` adaptive tick for `0-4` faces — the demo in the header is `2` faces at `happy 91%` + `disgust 71%` on a MacBook Air, no fans.

Try it: open a YouTube panel (`youtube.com/watch?v=...` tiled it your own call), click `Start` — you'll see 2-4 boxes, each with its own emoji trail, all from one `tabCapture` stream.

---

## 7. Try It

```sh
git clone https://github.com/manfye/extension_facial_expression
npm install
# models fetched via curl per public/models/README.md
npm run build # → dist/ (self-contained)
# Chrome → chrome://extensions → Developer mode → Load unpacked → dist/
# or: Releases → v0.1.19 → countenance-v0.1.19.zip
```

`technical_writeup/README.md` has every table + 8 graphs to reproduce. Training is one line:

```sh
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training \
  python -u model_training/train_single_ft.py --head mlp --hidden 32 --crema_max 7442
```

**What's next to hit 90%:** not a bigger head. DFEW 12k in-the-wild (not CREMA studio clean) + full-backbone LoRA rank-4 on convs with class-weight (`disgust 438` vs `happy 7166`). The head already knows how to smooth — the single still needs to see real light.

---

*100% on-device. No server, no upload. The model watches countenance so you can watch the words. 察言观色 — countenance is composure, and composure tells the truth.*

— Code MIT, Zoo models Apache-2.0 via `curl`. `8.2G data/` is gitignored — nothing you try while reading this leaves your machine.

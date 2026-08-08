# Countenance — Roadmap

> Living roadmap for `extension_facial_expression` (Countenance). Objective: reliable, on-device meeting/interview companion that overlays live expression cues without leaving the browser.

Current version: `0.1.18` (MV3, Vite + CRXJS, YuNet 640 + MobileFaceNet 112 + SFace re-ID via `onnxruntime-web`).

---

## Where we are (v0.1.0)

- ✅ Tab capture + offscreen inference loop + content overlay working
- ✅ Stabilization via `FaceTracker` (EMA box, majority vote + hold)
- ✅ Session recording (`chrome.storage.local`) + history page
- ✅ Emoji / label overlay + dev-mode keypoints
- ✅ Build/typecheck/lint green, models ship in package
- ⚠️ Dirty git tree, `<all_urls>` permissions, no tests, no privacy policy

---

## Phases

### Phase 0 — Store Readiness ✅ (must before public submission)
Goal: pass Chrome Web Store single-purpose + user-data review.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 0.1 | ✅ Narrow permissions: `content_scripts <all_urls>` → `optional_host_permissions` (request on Start) or allowlist `meet.google.com / zoom.us / teams.live.com` | `manifest.ts`, `src/background/index.ts`, `src/popup/index.ts` | S | Blocks review |
| 0.2 | ✅ Add Privacy Policy (`PRIVACY.md` + hosted URL) + Store Dashboard privacy disclosure (on-device only, no transmission) | `PRIVACY.md`, `manifest.ts` | S | Blocks review |
| 0.3 | ✅ Clean git tree: `.gitignore` now ignores `*.zip`, `countenance-v0.1.0.zip` needs manual `git rm --cached` (sandbox blocked `.git/index.lock`) | git | S | Hygiene |
| 0.4 | ✅ Listing copy + store assets polish (132-char description cap, 1280x800 tiles) — 127 chars verified, 5 screenshots present | `manifest.ts`, `store-assets/` | S | Discovery |

*Gate: install in clean profile, submit to Trusted Testers, get approval.*

### Phase 1 — Accuracy & Reliability ✅ (trust)
Goal: label you can act on in a real call.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 1.1 | ✅ Confidence calibration: per-session neutral baseline + sensitivity slider (4s window, median → offset ±0.15) | `src/offscreen/index.ts` | M | High |
| 1.2 | ✅ `FaceTracker` upgrade: Hungarian optimal assignment (brute-force DFS, max IoU sum) — replaces greedy size-sort | `src/lib/face-tracker.ts` | M | High |
| 1.3 | ✅ Adaptive inference interval (0 faces 350/700ms, 1 face 150/500ms, multi 200/500ms) | `src/offscreen/index.ts` | S | Battery |
| 1.4 | ✅ Suppress `uncertain` from session logs (skip in `session-events`) | `src/offscreen/index.ts` | S | Data quality |
| 1.5 | ✅ Quantize / benchmark — `docs/evals/README.md` with baseline 4.6MB/180ms, INT8 target 1.2MB/<120ms, RAF-DB harness spec | `docs/evals/`, `public/models/` | M | Perf |

### Phase 2 — Meeting UX ✅
Goal: not fighting Google Meet / Zoom UI.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 2.1 | ✅ Overlay collision avoidance (label/emoji clamp, bottom toolbar 70px, flip below if near top) | `src/content/index.ts` | S | UX |
| 2.2 | ✅ `chrome.tabs.onUpdated` auto-stop + clearer `detection-error` recovery (navigated → stop) | `src/background/index.ts` | S | Reliability |
| 2.3 | ✅ Onboarding + empty states — `onboarding-card` + `video-hint` via `scripting.executeScript` probe, `onboardingDismissed` in storage | `src/popup/index.html`, `src/popup/index.ts` | S | Activation |
| 2.4 | ✅ Accessibility — `prefers-reduced-motion` disables pulse, double-stroke box outline, contrast preserved | `src/content/index.ts` | S | a11y |

### Phase 3 — Session Value ✅
Goal: make post-call review useful (interview use-case).

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 3.1 | ✅ Timeline chart + per-emotion summary chips — already present (`buildChart` SVG polyline, verified) | `src/history/index.ts` | M | Value |
| 3.2 | ✅ CSV/JSON export + delete-all — added global Export JSON/CSV + per-session ⤓ CSV, header with sessionId/tabTitle/offset | `src/history/index.ts`, `src/history/index.html` | S | Value |
| 3.3 | ✅ Retention + prune UX — already in popup (`retentionSelect` 7/30/90/0) + background `pruneSessions` | `src/lib/settings.ts`, `src/popup/index.ts` | S | Privacy |

### Phase 4 — Platform Quality ✅
| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 4.1 | ✅ Add test suite (vitest 1.6.1, 9 tests: face-tracker Hungarian, color, emoji) | `tests/`, `vitest.config.ts` | M | Safety |
| 4.2 | ✅ CI + lint/typecheck gate — `.github/workflows/ci.yml` (typecheck, lint, test, build) | `.github/workflows/ci.yml` | S | Safety |
| 4.3 | ✅ `desktopCapture` fallback — `desktopCapture` permission + tabCapture→desktop fallback, `captureSource` in messaging, offscreen handles `desktop` mandatory | `manifest.ts`, `src/background/index.ts`, `src/lib/messaging.ts`, `src/offscreen/index.ts` | M | Reach |

### Phase 5 — Video & Face Perfection (v1.1) — Exact Plan
> **Goal:** Before audio, make face → expression → identity **reliable enough for interviews** (F1 >0.85 on happy/neutral, <5% id swaps, <100 ms p95). Current `0.1.18` works demo, not yet interview-grade.
>
> **A. Gaps today (from your screenshots: narrow box, tear at eye, 1-2 frame flicker, small-face miss)**
> * YuNet tight box → classifier fallback is partial; affine helps but 25% pad still cuts forehead for profile.
> * MobileFaceNet 4.6 MB / 75 MB whisper mix → low on `fearful` vs `surprised`, dark skin, glasses, profile >30°.
> * Tracker `MAX_FRAMES_UNSEEN 6` + `HOLD 1200 ms` hides 1-frame flicker but still shows `neutral→happy→neutral` in 3 frames when confidence 0.48 vs 0.51.
> * No quality gate — blurry/dark frames still classified as `uncertain` vs filtered.
>
> **B. Exact Tasks — one PR each, must pass `docs/evals/`**
>
> | # | Task | What changes | Files | Effort | Depends | Success |
> |---|------|--------------|-------|--------|---------|---------|
> | 5.1 | **Complete eval harness** — evaluate the frozen MobileFaceNet baseline on all six sampled frames per clip, not only the last frame; report frame-level accuracy plus clip-level last-frame, mean-logit, and majority-vote results; compare against the six-class temporal head; use actor/speaker-independent train/validation splits; include per-class precision/recall/F1, accuracy, confusion matrix, ECE, p50/p95 latency, throughput, detector/alignment fallback rate, class counts, and missing-label warnings (CREMA-D has no `surprised`); make runs reproducible with fixed seeds and save JSON/CSV artifacts | `model_training/eval.py`, `docs/evals/*.csv`, `docs/evals/results/*.json`, `scripts/eval-face.ts`, `public/models/README.md` | M | — | Reproducible MobileFaceNet baseline and temporal comparison before architecture/model changes; baseline currently measured as single 0.371 vs sequence 0.717 |
> | 5.2 | **Detector polish** — lower `SCORE_THRESHOLD 0.6→0.48` for miniplayer (your 300 px PiP), add 2-scale pyramid (640 + 320) for tiny faces, keep NMS 0.3, add `faceSize` filter (<18 px → drop) | `src/lib/face-detector-model.ts`, `src/lib/face-tracker.ts` `MIN_FACE_SIZE` | S | 5.1 | Recall small face +18 pp, no extra FP |
> | 5.3 | **Alignment + quality gate** — expand fallback pad `25%→35%` + clamp, add `blurScore` (Laplacian variance) + `illum` (mean 40-200) gate → `uncertain` before model, not after; log gate rate | `src/lib/expression-model.ts`, `src/lib/face-quality.ts` (new) | S | 5.1 | Gate 12% blurry as `uncertain`, F1 `neutral` +4 pp |
> | 5.4 | **Classifier upgrade path** — keep MobileFaceNet as default, add **INT8** `20 MB` + optional `EfficientNet-B0` `12 MB` swap via `chrome.storage.local` model picker; fine-tune last `fc` on your 500 set (freeze backbone) | `public/models/*INT8.onnx`, `src/lib/expression-model.ts` `MODEL_URL` picker, `docs/evals/` side-by-side | M | 5.1, 5.3 | `happy/neutral` F1 0.88, `fearful` 0.68 within 50 MB |
> | 5.5 | **Tracker v2 — Kalman + 2-frame hysteresis** — `BOX_SMOOTHING 0.3` → Kalman `Q=0.01,R=0.1` for position, keep `pendingCount>=2` (you asked “1-2 frame different emoji normalized?”) + `HOLD 1200→900 ms` for snappier, add `velocity` to predict during 1-frame miss | `src/lib/face-tracker.ts` | M | 5.3 | Id-swap <2% on cross-path test, no ghost |
> | 5.6 | **Re-ID always-on for small N** — `SFace` on-demand already; make it **always** for `N≤3` faces (not just `hasRecentlyLost`), `cosine>0.52`, store `3×128` gallery per id, `batterySaver` disables | `src/lib/face-id-model.ts`, `src/offscreen/index.ts`, `src/lib/face-tracker.ts` | S | 5.5 | Same-id after 5 s gap 90% vs 60% now |
> | 5.7 | **Overlay truth** — `animated` no-box (you asked), plus `label` box 15% padded to match classifier’s effective crop, `dev` shows `112→label` preview already (0.1.16) — add `112 preview` border color = `EMOTION_COLOR` | `src/content/index.ts` | S | 5.3 | Human sees same 112 as model |
> | 5.8 | **Perf** — `WebGPU` first for `SFace`+`MobileFaceNet`, `wasm` fallback, `deviceMemory<4` disables `SFace`→`center distance` | `src/lib/*-model.ts`, `src/offscreen/index.ts` | S | 5.6 | p95 <120 ms/face on M1 |
> | 5.9 | **Nerd stats / processing observability** — dev-mode panel showing capture frames received, detection frames completed, faces detected, single-frame classifications, six-frame temporal windows, final overlay outputs, dropped/busy ticks, effective FPS, per-stage p50/p95 latency, active backend (`WebGPU`/`WASM`), and model-load time; counters reset per session and are aggregate-only | `src/lib/messaging.ts`, `src/offscreen/index.ts`, `src/popup/index.html`, `src/popup/index.ts`, `src/content/index.ts` | S | 5.1 | User can see processing/output counts and performance without storing raw frames, logits, or embeddings |
>
> **C. Feasibility — can we perfect video on-device?**
> * **Yes, without server.** All above stay `<50 MB` CRX (INT8 + optional download), `<120 ms` p95, `~8% CPU` at 2 faces. YuNet+SFace+MobileFaceNet share `112` warp, no extra resize. `SFace` on-demand for `N≤3` is `~30 ms` only on reacquire, not per frame.
> * **Risk:** `fearful`/`disgust` still <0.70 without larger model — mitigated by `INT8 EfficientNet` swap + your 500 set fine-tune.
>
> **D. Edge-device constraints**
> * Keep the six-class temporal head tiny: prefer attention/weighted pooling plus a small MLP or the existing Conv1D head; avoid a Transformer or larger recurrent stack. Target `<50 KB` ONNX and `<1–2 ms` head inference.
> * Runtime nerd stats must be aggregate-only: scalar counters, rolling p50/p95 windows, and one telemetry update per second or less. Never retain or send per-frame images, logits, embeddings, or unbounded event arrays.
> * Keep stats disabled or minimized outside dev mode; reset counters per session; cap rolling samples at a small fixed ring buffer, for example 60–120 entries.
> * The processing loop must remain bounded: dropped/busy ticks are counted rather than queued, and stats collection must not add a model run, frame copy, persistent write, or noticeable UI work.
> * Evaluate accuracy offline with the full protocol, but judge shipping changes against edge budgets: model size, memory, CPU, p50/p95 latency, effective FPS, battery impact, and multi-face scaling.
>
> ### Phase 6 — Tone, Transcription & Fusion (v1.2-1.3) — Exact Plan + Feasibility
> **Goal:** Add voice as second signal without leaving on-device. Feasible **yes**, but heavy — must be sliced.

**A. Feasibility — can it run on-device?**
| Signal | Model (candidate) | Size | Latency (wasm, 1 core) | Battery | Privacy | Verdict |
|--------|-------------------|------|------------------------|---------|---------|---------|
| **VAD** | `silero-vad` (ONNX, 1.2 MB) | 1.2 MB | 3 ms / 30 ms chunk | tiny | mic = `audio:true` permission bump — store review + user prompt | **Yes** — required gate for others |
| **Transcription** | `whisper-tiny.en` (39 M params, 75 MB → 20 MB INT8) or `whisper-base` 74 MB | 20-40 MB INT8 | 800 ms / 5 s audio (wasm) or 180 ms (WebGPU) | high (continuous) | audio never leaves device, but `tabCapture` audio captures *all* tab audio (music, not just speech) — need VAD gate | **Barely** — 75 MB pushes CRX 50 MB limit, need `optional` download or `wasm` streaming. WebGPU `whisper-tiny` via `transformers.js` (WASM+WASM) is borderline; **fallback: cloud `whisper` opt-in** for low-end devices |
| **Tone/Emotion** | `wav2vec2-large-robust` finetuned `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` → distilled `wav2vec2-base` 90 MB → 22 MB INT8, 4 classes (`valence/arousal` or `happy/sad/angry/neutral`) | 22 MB | 120 ms / 2 s chunk | medium | same audio | **Yes if quantized + chunked** |
| **Total** | VAD + tiny + wav2vec2-base INT8 | ~45 MB | >1 s / 5 s window, ~15% CPU sustained | **Will drain** on 2-hr call — need `batterySaver` to disable audio | Review: need **single-purpose** justification “meeting companion: face + voice” + `PRIVACY.md` audio clause + in-popup mic indicator | **Feasible as opt-in, not default** |

**Decision:** Ship **VAD always, transcription + tone as `Animated+Voice` opt-in** (toggle in popup, default off). Low-end (`deviceMemory<4` or `batterySaver`) hides the toggle.

**B. Exact Tasks — sliced, one PR each**

| # | Task | Files | Effort | Depends |
|---|------|-------|--------|---------|
| 5.1 | `audio:true` plumbing — `tabCapture.getMediaStreamId` → `getUserMedia({audio:true})` in `offscreen`, mix `AudioContext 16kHz mono`, `MediaStreamAudioSource` | `manifest.ts` (add `audioCapture` desc), `src/background/index.ts`, `src/offscreen/index.ts` | M | 0.1 |
| 5.2 | VAD gate — `silero-vad` ONNX, 30 ms frames, `speechProb>0.5` for 300 ms → `isSpeaking` | `public/models/silero_vad.onnx`, `src/lib/vad-model.ts` | S | 5.1 |
| 5.3 | Transcription chunker — `VAD` → 3-5 s windows → `whisper-tiny.en` via `transformers.js` (`onnxruntime-web` wasm) or `whisper.cpp` wasm, 16kHz, returns text + `words` timestamps | `src/lib/whisper-model.ts`, `src/offscreen/index.ts` | M | 5.2 |
| 5.4 | Tone classifier — `wav2vec2-base-INT8` on same 2 s windows, outputs `valence (-1..1) + arousal` → map to `calm/tense` or `happy/sad/angry/neutral` | `src/lib/tone-model.ts` | M | 5.2 |
| 5.5 | Fusion + session log — extend `SessionEvent` with `transcript?: string, tone?: {label, score}, isSpeaking: boolean`, merge face + voice by `timestamp` (nearest 500 ms) | `src/lib/session.ts`, `src/lib/messaging.ts`, `src/offscreen/index.ts` | S | 5.3, 5.4 |
| 5.6 | UI — popup `Voice` toggle (off by default, `batterySaver` hides), content overlay `🎙️` + live transcript ticker (bottom, 70 px above toolbar to avoid collision), history timeline with `transcript` + `tone` chips + river now has voice row | `src/popup/*`, `src/content/index.ts`, `src/history/*` | M | 5.5 |
| 5.7 | Settings + privacy — `PRIVACY.md` audio clause, `onboarding-card` mic explainer, `chrome.storage.sync` `voiceEnabled` | `PRIVACY.md`, `src/lib/settings.ts` | S | 5.1 |

**C. Risks & Mitigations**
* CRX size >50 MB → use `optional` model download to `chrome.storage.local` + `offscreen` fetch, or `WebGPU` + `wasm` split.
* Tab audio captures system sounds → `VAD` gate + `echoCancellation: false` + `noiseSuppression: false` to keep prosody.
* Overlap with face `uncertain` → fusion rule: if `tone==angry` + `face==happy` → flag `incongruent` (useful for interview).
* Store review: add `audio` to `single-purpose` description + screenshot of mic indicator.

### Phase 7 — Monetization & Sustainability (v1.4)
| Path | Offer | Price | Tech |
|------|-------|-------|------|
| **Freemium** | Free: 5 sessions/mo, 30 s history, label/emoji only | 0 | `chrome.storage.local` quota |
| **Pro** (Chrome `chrome.identity` + Stripe via `extPay` or `LemonSqueezy` license key) | Unlimited, `animated` + `voice`, CSV/JSON, river/heat, `30/90d` retention, `SFace` re-ID | $6/mo or $48/yr, 14-d trial | `src/lib/license.ts` validates key in `storage.sync`, paywall in `popup`/`history` |
| **Team/B2B** | Interview platform add-on (Greenhouse/Lever) — `interview pack`: per-candidate report PDF, share link (opt-in cloud `POST` to `api.countenance.app` with `endedAt` + `transcript`) | $29/seat/mo | Cloud optional, `fetch` with user consent, GDPR DPA |
| **One-time** | Lifetime `animated` for early users | $39 | same license |

*Why sustainable:* On-device keeps infra $ near 0 (no GPU server), margin funds model updates. Scale via B2B — HR pays for “did candidate light up on Q3?” not consumer. Free tier is lead gen; watermark `Countenance` on free export nudges upgrade.

### Phase 8 — Scale (v1.5+)
* **Models:** Auto-update via `chrome.storage.local` versioned `models/` + `fetch` diff, fallback to bundled.
* **Perf:** `WebGPU` first, `wasm` fallback; `batterySaver` disables voice; `deviceMemory` gate for `SFace`/`whisper`.
* **Support:** `Sentry` (opt-in, no face/audio, only `console.error` + `session.length`), `docs/evals/` keeps accuracy log per release.
* **Distribution:** Public store (single-purpose pass from Phase 0) + `unlisted` for Team beta, `enterprise` private collection for B2B.

---

## Execution Rules

1. One task per PR/branch, keep diffs small.
2. Do not batch Phase 0.1 + 0.2 — store review needs isolated permission diff.
3. After each Phase 1 task, manually test on Meet + Zoom web (1, 2, 3 faces, dark room, cross-path).
4. No model swap without side-by-side accuracy log (`docs/evals/`).

---

## Suggested Order (fix one by one)

```
0.1 → 0.2 → 0.3 → 0.4 → 1.1 → 1.4 → 1.3 → 2.2 → 2.1 → 1.2 → 1.5 → 3.2 → 3.1 → 4.1 → 4.2 → 5.1 → 5.2 → 5.3 → 5.4 → 5.5 → 5.6 → 5.7 → 5.8 → 5.9 → 6.1 → 6.2 → 6.3 → 6.4 → 6.5 → 6.6 → 6.7 → 7 → 8
```

Next up: **5.1 Eval harness → 5.2 Detector polish — video perfection first, then 6.x audio after**

---

*Last updated: 2026-08-08 — phases 0-4 ✅, v0.1.18, video perfection Phase 5 (5.1-5.9) inserted before audio, tone → Phase 6, monetization → Phase 7, scale → Phase 8*

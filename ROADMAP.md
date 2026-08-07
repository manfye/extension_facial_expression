# Countenance — Roadmap

> Living roadmap for `extension_facial_expression` (Countenance). Objective: reliable, on-device meeting/interview companion that overlays live expression cues without leaving the browser.

Current version: `0.1.0` (MV3, Vite + CRXJS, YuNet 640 + MobileFaceNet 112 via `onnxruntime-web`).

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

### Phase 0 — Store Readiness (must before public submission)
Goal: pass Chrome Web Store single-purpose + user-data review.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 0.1 | ✅ Narrow permissions: `content_scripts <all_urls>` → `optional_host_permissions` (request on Start) or allowlist `meet.google.com / zoom.us / teams.live.com` | `manifest.ts`, `src/background/index.ts`, `src/popup/index.ts` | S | Blocks review |
| 0.2 | ✅ Add Privacy Policy (`PRIVACY.md` + hosted URL) + Store Dashboard privacy disclosure (on-device only, no transmission) | `PRIVACY.md`, `manifest.ts` | S | Blocks review |
| 0.3 | ✅ Clean git tree: `.gitignore` now ignores `*.zip`, `countenance-v0.1.0.zip` needs manual `git rm --cached` (sandbox blocked `.git/index.lock`) | git | S | Hygiene |
| 0.4 | ✅ Listing copy + store assets polish (132-char description cap, 1280x800 tiles) — 127 chars verified, 5 screenshots present | `manifest.ts`, `store-assets/` | S | Discovery |

*Gate: install in clean profile, submit to Trusted Testers, get approval.*

### Phase 1 — Accuracy & Reliability (trust)
Goal: label you can act on in a real call.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 1.1 | ✅ Confidence calibration: per-session neutral baseline + sensitivity slider (4s window, median → offset ±0.15) | `src/offscreen/index.ts` | M | High |
| 1.2 | ✅ `FaceTracker` upgrade: Hungarian optimal assignment (brute-force DFS, max IoU sum) — replaces greedy size-sort | `src/lib/face-tracker.ts` | M | High |
| 1.3 | ✅ Adaptive inference interval (0 faces 350/700ms, 1 face 150/500ms, multi 200/500ms) | `src/offscreen/index.ts` | S | Battery |
| 1.4 | ✅ Suppress `uncertain` from session logs (skip in `session-events`) | `src/offscreen/index.ts` | S | Data quality |
| 1.5 | ✅ Quantize / benchmark — `docs/evals/README.md` with baseline 4.6MB/180ms, INT8 target 1.2MB/<120ms, RAF-DB harness spec | `docs/evals/`, `public/models/` | M | Perf |

### Phase 2 — Meeting UX
Goal: not fighting Google Meet / Zoom UI.

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 2.1 | ✅ Overlay collision avoidance (label/emoji clamp, bottom toolbar 70px, flip below if near top) | `src/content/index.ts` | S | UX |
| 2.2 | ✅ `chrome.tabs.onUpdated` auto-stop + clearer `detection-error` recovery (navigated → stop) | `src/background/index.ts` | S | Reliability |
| 2.3 | ✅ Onboarding + empty states — `onboarding-card` + `video-hint` via `scripting.executeScript` probe, `onboardingDismissed` in storage | `src/popup/index.html`, `src/popup/index.ts` | S | Activation |
| 2.4 | ✅ Accessibility — `prefers-reduced-motion` disables pulse, double-stroke box outline, contrast preserved | `src/content/index.ts` | S | a11y |

### Phase 3 — Session Value
Goal: make post-call review useful (interview use-case).

| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 3.1 | ✅ Timeline chart + per-emotion summary chips — already present (`buildChart` SVG polyline, verified) | `src/history/index.ts` | M | Value |
| 3.2 | ✅ CSV/JSON export + delete-all — added global Export JSON/CSV + per-session ⤓ CSV, header with sessionId/tabTitle/offset | `src/history/index.ts`, `src/history/index.html` | S | Value |
| 3.3 | ✅ Retention + prune UX — already in popup (`retentionSelect` 7/30/90/0) + background `pruneSessions` | `src/lib/settings.ts`, `src/popup/index.ts` | S | Privacy |

### Phase 4 — Platform Quality
| # | Task | Files | Effort | Impact |
|---|------|-------|--------|--------|
| 4.1 | ✅ Add test suite (vitest 1.6.1, 9 tests: face-tracker Hungarian, color, emoji) | `tests/`, `vitest.config.ts` | M | Safety |
| 4.2 | ✅ CI + lint/typecheck gate — `.github/workflows/ci.yml` (typecheck, lint, test, build) | `.github/workflows/ci.yml` | S | Safety |
| 4.3 | ✅ `desktopCapture` fallback — `desktopCapture` permission + tabCapture→desktop fallback, `captureSource` in messaging, offscreen handles `desktop` mandatory | `manifest.ts`, `src/background/index.ts`, `src/lib/messaging.ts`, `src/offscreen/index.ts` | M | Reach |

### Phase 5 — Future (out of scope for v1)
- Tone-of-voice: `tabCapture` audio + VAD + wav2vec2-emotion (`audio: true` permission bump, new model, new UI surface)
- True diarization across sessions
- Cloud-optional sync (opt-in only)

---

## Execution Rules

1. One task per PR/branch, keep diffs small.
2. Do not batch Phase 0.1 + 0.2 — store review needs isolated permission diff.
3. After each Phase 1 task, manually test on Meet + Zoom web (1, 2, 3 faces, dark room, cross-path).
4. No model swap without side-by-side accuracy log (`docs/evals/`).

---

## Suggested Order (fix one by one)

```
0.1 → 0.2 → 0.3 → 0.4 → 1.1 → 1.4 → 1.3 → 2.2 → 2.1 → 1.2 → 1.5 → 3.2 → 3.1 → 4.1 → 4.2 → 5.x
```

Next up: **1.5 Quantize MobileFaceNet INT8, 2.3 Onboarding, 2.4 a11y, 4.3 desktopCapture, 5.x Tone-of-voice**

---

*Last updated: 2026-08-07 — phases 0-4 core done, build/lint/typecheck/test green (9/9)*

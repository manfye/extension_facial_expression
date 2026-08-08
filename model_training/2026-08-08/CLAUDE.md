# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

**Countenance** — a Chrome extension (Manifest V3) positioned as a meeting/interview companion: it continuously
detects faces in the current browser tab (video calls, interviews) and overlays each one with its detected
expression in real time, so the user can read the other person's reactions as they happen. The name and framing
come from the Chinese idiom 察言观色 (chá yán guān sè, "observe words, watch countenance") — reading someone's
mood/attitude from their expression. Expression detection is what's built today; tone-of-voice analysis is a
stated future direction (not yet implemented — there's no audio pipeline in this codebase, see below). All
inference runs on-device — no server round-trip:

- **Face detection**: [OpenCV Zoo's YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  (`face_detection_yunet_2023mar.onnx`), run via `onnxruntime-web` (WASM backend) — same runtime as the
  expression classifier. Outputs a box plus 5-point landmarks (eyes, nose, mouth corners) per face. Replaced an
  earlier MediaPipe BlazeFace/FaceLandmarker pipeline that struggled to detect faces reliably even after tuning;
  see `src/lib/face-detector-model.ts` for the decode/NMS port and why every frame must be letterboxed to
  exactly 640×640 before inference.
- **Expression classification**: [OpenCV Zoo's `facial_expression_recognition_mobilefacenet_2022july.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
  run via `onnxruntime-web` (WASM backend). The frozen base model emits 7 raw logits in this exact order:
  angry, disgust, fearful, happy, neutral, sad, surprised.
- **Product emotion policy**: the user-facing temporal head is six-class — angry, disgust, fearful, happy, neutral, sad.
  It consumes six frames of all seven base logits (`[6, 7]`) but emits six output logits. Keep the seventh
  base-model logit as an input feature; do not expose or silently relabel `surprised` as `neutral`. The current
  runtime is still single-frame seven-class inference plus `FaceTracker` smoothing; temporal-head wiring is pending.
- **Capture source**: `chrome.tabCapture` (the active tab), not the webcam and not full-screen `desktopCapture`.
- **Overlay style**: user-selectable in the popup — text label + confidence (with a bounding box), or a small
  borderless emoji badge floating just above the head (`src/lib/settings.ts`, synced via `chrome.storage.sync`).
- **Dev mode**: popup checkbox that overlays YuNet's raw 5-point keypoints (eyes, nose, mouth corners)
  regardless of overlay style, for visually verifying detector output independent of the stabilized
  box/classifier result.
- **Session recording**: every Start/Stop cycle is a "session" (`src/lib/session.ts`) recorded to
  `chrome.storage.local` — tab title, start/end time, and a change-log of expression transitions per
  `FaceTracker` id (used as an approximate "speaker id" — see the known-gaps note below). Browsable and
  deletable from a standalone history page (`src/history/index.html`, opened via the popup's "View session
  history" link) with per-session expression-count summary chips and an expandable timeline.

## Commands

```sh
npm install
npm run dev         # Vite dev server with HMR — load dist/ as an unpacked extension, CRXJS reloads it on change
npm run build        # tsc --noEmit typecheck, then vite build → dist/
npm run typecheck    # tsc --noEmit only
npm run lint          # eslint . --max-warnings 0
npm run format         # prettier --write .
```

No test suite exists yet. Before you can run the extension, download the model files — see
`public/models/README.md` for the exact `curl` commands (neither is checked into git):
`facial_expression_recognition_mobilefacenet_2022july.onnx` (expression classifier) and
`face_detection_yunet_2023mar.onnx` (face detector).

To load the built extension: `npm run build`, then in Chrome go to `chrome://extensions`, enable Developer
Mode, "Load unpacked", select `dist/`.

## Architecture

Manifest V3 extension built with Vite + `@crxjs/vite-plugin` (config in `manifest.ts` / `vite.config.ts`, not
a static `manifest.json`). Four contexts, each with a distinct MV3-imposed responsibility — this split exists
because a service worker has no DOM/canvas/WebGL access, so capture + ML inference cannot live there:

- **`src/background/index.ts`** (service worker) — orchestrator only, no ML. Tracks which tab/session (if any)
  is active in `chrome.storage.session` (keys `activeTabId`/`activeSessionId`/`activeSessionStartedAt`), not a
  module variable — an MV3 service worker can be evicted and restarted between events, which would silently
  wipe a plain variable but not session storage. On start, calls `createSession` (`src/lib/session.ts`) with
  the captured tab's title and passes the resulting `sessionId` to the offscreen document in the `start-capture`
  message; on stop, calls `endSession`. Creates/tears down the offscreen document, resolves a `tabCapture`
  stream ID via `chrome.tabCapture.getMediaStreamId` (callback-based in `@types/chrome`, wrapped in a promise),
  relays `expression-results` messages from the offscreen document to the content script in the captured tab,
  and stops detection via `chrome.tabs.onRemoved` if the captured tab is closed mid-session. Responds to
  `toggle-detection`/`get-status` messages from the popup (there is no `default_popup`-free `action.onClicked`
  handler — the popup owns the toggle UI, so `onClicked` never fires); `detection-status` responses carry
  `sessionStartedAt` so the popup can render a live elapsed timer. Also handles `session-events` messages from
  the offscreen document by calling `appendSessionEvents`, serialized through its own `eventWriteQueue` — see
  the note on `src/lib/session.ts` below for why the write happens here and not in the offscreen document.

- **`src/offscreen/index.ts`** (offscreen document, `reasons: ["USER_MEDIA"]`) — the actual capture + inference
  loop. Receives a `start-capture` message with the stream ID, opens it via
  `getUserMedia({ video: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId } } })` (Chrome-specific
  constraint, not in standard types — see the `@ts-expect-error`), then on a `setTimeout` loop
  (`DETECT_INTERVAL_MS`): runs `detectFaces` (`src/lib/face-detector-model.ts`, YuNet via `onnxruntime-web`,
  `SCORE_THRESHOLD = 0.6`), then classifies every detected face *concurrently* via `Promise.all` over
  `classifyExpression` for the crop/preprocess work (not a serial loop —
  with multiple faces, awaiting one ONNX call at a time would multiply latency by face count; the actual model
  `run()` calls are separately serialized inside `expression-model.ts`, see below), runs the raw per-frame
  detections through `FaceTracker` for stabilization, and posts `expression-results` (normalized `[0,1]` box
  coordinates) back through `chrome.runtime.sendMessage`. Also compares each face's label against
  `lastLoggedLabelBySpeaker` (reset per session) and batches any changes into one `session-events` message per
  tick — logging first sighting and every subsequent change, not a raw per-tick sample. This does **not** call
  `appendSessionEvents` directly, despite `expression-model.ts`/other offscreen code otherwise having full
  extension API access — `chrome.storage` was empirically found to be `undefined` when touched from inside the
  offscreen document specifically (confirmed at runtime: `TypeError: Cannot read properties of undefined
  (reading 'local')`, even with the "storage" permission granted and `chrome.storage` working fine from every
  other context). The write is relayed to the background service worker instead, which does have working
  `chrome.storage` access. If you ever need `chrome.storage` from the offscreen document again, verify it
  actually exists there first — don't assume MV3 offscreen documents get full extension API parity.

- **`src/content/index.ts`** (content script, injected into `<all_urls>`) — owns the on-page overlay only, no
  ML. Lazily creates a fixed, full-viewport, `pointer-events: none` canvas and redraws boxes/labels whenever
  an `expression-results` message arrives (coordinates are normalized, so it just multiplies by canvas size —
  no knowledge of the source tab's actual video resolution needed). Reads the overlay style and dev-mode
  setting (`src/lib/settings.ts`) once on load and re-subscribes via `chrome.storage.onChanged` so changes in
  the popup apply immediately without reloading the page. Each face is colored by `colorForFaceId(face.id)` —
  a golden-angle HSL hash of the `FaceTracker` id — so with multiple faces on screen each one keeps a visually
  distinct, frame-to-frame-stable color instead of colors reassigning arbitrarily every tick. When dev mode is
  on, `drawKeypoints` overlays `face.keypoints` as small dots regardless of overlay style — these come straight
  from YuNet's raw per-frame detection (see `face-tracker.ts` below), not the smoothed box.

- **`src/popup/index.ts`** — start/stop button (with a live `setInterval`-driven elapsed-time display sourced
  from `detection-status.sessionStartedAt`), overlay-style `<select>`, a dev-mode checkbox, and a "View session
  history" link that opens `src/history/index.html` in a new tab via `chrome.tabs.create`. Sends
  `toggle-detection`/`get-status` to the background; writes overlay/dev-mode settings directly to
  `chrome.storage.sync` via `src/lib/settings.ts` (no background round-trip needed).

- **`src/history/index.ts`** — standalone page (not a popup — session lists can get long) listing
  `listSessions()` results, each expandable on click to lazily `getSessionEvents(session.id)` and render a
  table. Builds every DOM node via `createElement`/`textContent`, never `innerHTML` with interpolated
  strings — `session.tabTitle` comes from an arbitrary web page's `document.title`, which is untrusted input a
  hostile page could set to include markup.

- **`src/lib/messaging.ts`** — the `ExtensionMessage` discriminated union is the single source of truth for
  every message shape crossing a context boundary. Extend this first when adding new cross-context behavior.

- **Single FT head (FT/LoRA-lite) — best single 50.2% joint (FT 7→32→6 454 params 5.5KB) vs frozen 44.2% / scratch 39.4%:** `model_training/train_single_ft.py` freezes `facial_expression_recognition_mobilefacenet_2022july.onnx` 4.6M (7 logits 112 RGB `((x/255)-0.5)/0.5`), trains tiny `7→16→6` (230 params 5.4KB) / `7→32→6` (454 params 5.5KB) MLP on joint logits `FER 25k (gray 48→112 GRAY2BGR) + CREMA 7442 YuNet 112 (crema_joint_cache_1500_112.npz 41M → crema_logits_1500.npz 1500×7)` → `26891 train / 6494 val` (FER+CREMA 85/15). Caches `fer_logits_*.npz` (25k×7). `UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u train_single_ft.py --head mlp --hidden 32 --crema_max 7442` (30 epochs ~0.2s/epoch train, ~1 min/4k generation). Results `docs/evals/single_ft_crema_fer.csv/json` `model_training/out/single_ft_best.onnx` `logits7 [batch,7]→[batch,6]`: `frozen 0.442 → FT linear 0.489 (+4.7pp) → FT mlp 16 0.498 (+5.6pp) → FT mlp 32 full 7442 0.502 (+6.0pp)` (FER 0.506 CREMA 0.404). `7` is `[angry, disgust, fearful, happy, neutral, sad, surprised]` kept as input, `32` hidden ReLU, `6` is product `[angry, disgust, fearful, happy, neutral, sad]`. Scratch `Tiny 33K` 0.321 / `Large 478K` 0.394 fail vs FT, so FT beats scratch. Next to push `50%→60%` is full backbone LoRA rank-4 on convs with class-weight (disgust 438 vs happy 7166). See `training_model.md` §4.6. FT head can be tested without retraining (`single 0.449→0.500`) but temporal needs retraining on `6×6` (`0.411→0.650`); **adjusted** `temporal_ft_6x6` `6×6→6` `gru32` `19K` replaces collapse, now `single FT 0.491→0.650 actor` (`0.500→0.655 random`) — **adjusted to 6-in** `public/models/single_ft_head.onnx` + `public/models/temporal_ft_6x6.onnx` vs legacy `sequence_head.onnx` `7-in` `0.655` — see `training_model.md` §4.6.

- **`src/lib/expression-model.ts`** — the ONNX Runtime Web wrapper. Preprocessing here is load-bearing and
  must exactly match the reference OpenCV implementation: 112×112 RGB crop, NCHW, normalized to
  `((x/255) - 0.5) / 0.5`, output is *raw logits* (not softmax) over the 7 classes in the exact order
  `[angry, disgust, fearful, happy, neutral, sad, surprised]`. Uses YuNet's 5-point landmarks for a proper
  affine alignment (falls back to a plain crop+resize of the detected box if landmarks are unavailable) —
  matches the alignment the reference model was trained with, rather than an unaligned crop. `runSession`
  serializes every `session.run()` call behind a promise chain (`runQueue`) — `InferenceSession.run()` is not
  reentrant, and since the offscreen loop classifies multiple faces concurrently, overlapping `run()` calls
  throw `Error: Session already started` and wedge the pipeline. Only the actual `run()` call is serialized;
  crop/preprocessing per face still happens concurrently.

- **Temporal head contract — best sequence 65.5% actor (gru32 30K <50KB) vs FT single 50.2% joint:** train the head with `X: N×6×7` from the frozen
  MobileFaceNet and six-class targets `y: 0–5`; the head architecture ends in `FC 6`, and runtime
  softmax/label mapping must use only `[angry, disgust, fearful, happy, neutral, sad]`. Seven-class
  datasets must filter or explicitly handle `surprised` examples before this product head is trained.

- **`src/lib/face-detector-model.ts`** — YuNet face detector wrapper, `onnxruntime-web`. The exported ONNX
  graph (`face_detection_yunet_2023mar.onnx`) only accepts an exact `[1,3,640,640]` input — verified empirically
  against both `onnxruntime-web` and `onnxruntime-node`, which reject any other shape outright, even though
  OpenCV's own `cv.FaceDetectorYN` C++ wrapper can feed it arbitrary native-resolution frames (its DNN importer
  treats the graph's `Reshape(-1, ...)` nodes as genuinely dynamic; ONNX Runtime does not for this export). So
  every frame is letterboxed — scaled to fit inside 640×640 preserving aspect ratio, placed at the top-left
  corner — before inference, and detections are mapped back out of that space by the same scale factor
  afterward. The graph itself only emits raw per-anchor `cls`/`obj`/`bbox`/`kps` feature maps at three strides
  (8/16/32); anchor generation, box decoding (`score = sqrt(cls · obj)`, box center/size from stride-relative
  offsets), and NMS all happen in this file as a line-for-line port of OpenCV's
  `FaceDetectorYNImpl::postProcess` (`modules/objdetect/src/face_detect.cpp`) — getting this wrong silently
  produces plausible-looking but misplaced/duplicated boxes rather than an obvious error, so don't hand-wave
  changes here without cross-checking the reference implementation. YuNet emits landmarks in the order
  `[rightEye, leftEye, nose, rightMouthCorner, leftMouthCorner]`; the two mouth points are sorted by x before
  being returned so callers get a consistent smaller-x-first pair (eyes are left unsorted since
  `expression-model.ts` already sorts them itself).

- **`src/lib/session.ts`** — `chrome.storage.local` CRUD for session recording: `createSession`/`endSession`
  manage the `sessions` summary list, `deleteSession` removes both a summary and its event log,
  `appendSessionEvents`/`getSessionEvents` manage a per-session event log under key `sessionEvents:<id>`.
  `appendSessionEvents` takes an array and must be called with every same-tick event batched into one call —
  it's a plain read-modify-write, so two concurrent calls on the same session would lose an update. This
  module's functions only ever actually run from the background service worker in practice — the offscreen
  document sends a `session-events` message instead of calling `appendSessionEvents` directly, because
  `chrome.storage` was found to be `undefined` there at runtime (see the note on `src/offscreen/index.ts`
  above) — background serializes those calls through its own `eventWriteQueue`.

- **`src/lib/face-tracker.ts`** — `FaceTracker` stabilizes the raw per-frame output before it's sent to the
  content script: matches this frame's detections to last frame's tracks by IoU (`IOU_MATCH_THRESHOLD`,
  largest-track-first so the biggest/closest face claims its best match first when two tracks contend for the
  same detection — a greedy heuristic, not a globally-optimal assignment), EMA-smooths the box position/size
  (`BOX_SMOOTHING = 0.3` — lower means *more* damping/smoothing here: it's the lerp weight given to the new
  detection each frame, so 0 would freeze the box entirely and 1 would be raw passthrough with full per-frame
  jitter) so it doesn't jitter, and debounces the label two ways: a majority vote over the last
  `LABEL_HISTORY = 9` raw classifications (raised from 5 — the classifier's per-frame confidence is often
  low/noisy, see the known crop-alignment gap below, so a short window still let the majority flicker), and
  separately a `LABEL_HOLD_MS = 1200` minimum on-screen hold — `track.displayedLabel` only follows the fresh
  majority if it disagrees *and* at least `LABEL_HOLD_MS` has passed since the last actual change. The hold is
  the harder guarantee: the majority vote alone couldn't bound how often the label *visually* changes when the
  classifier is persistently noisy (majority can flip every tick even over a 9-frame window), so this puts a
  hard floor under it independent of how noisy the underlying signal is. Unmatched tracks are kept
  (not emitted) for `MAX_FRAMES_UNSEEN` frames so a brief missed detection doesn't reset the label history.
  Each track keeps a stable numeric `id` for as long as it stays matched — this is what the content script's
  per-face coloring keys off. It has no notion of face *identity* beyond spatial continuity — if two faces
  cross paths, their tracks (and ids) can swap. `startCapture` in `src/offscreen/index.ts` allocates a fresh
  `FaceTracker` per capture session. `keypoints` (YuNet's raw detector output) ride along on each track
  unsmoothed — `lastKeypoints` is just overwritten on match, not interpolated like the box, since dev-mode
  visualization should show literally what the detector saw, not a stabilized approximation. These are YuNet's
  5 alignment landmarks (right eye, left eye, nose tip, mouth corners — see `face-detector-model.ts`), not a
  dense mesh; they double as the alignment points `expression-model.ts` uses for its affine crop.

- **`src/lib/settings.ts`** / **`src/lib/emoji.ts`** — `OverlayStyle` (`"label" | "emoji"`) and `devMode`
  (boolean) are the cross-context user settings so far, same `chrome.storage.sync` read/write/subscribe
  pattern for each. `emojiForExpression` in `emoji.ts` must stay in sync with the label set in
  `expression-model.ts`'s raw base `LABELS`; once the six-class temporal head is wired, the user-facing
  overlay/history label set must instead be the six product emotions.

- **`src/lib/color.ts`** — `colorForId(id)` is the single golden-angle HSL color hash, shared by the content
  script overlay (`colorForId(face.id)`) and the history page (`colorForId(event.speakerId)`) so the same
  `FaceTracker`/speaker id renders as the same color in both places.

### Known scaffolding gaps / follow-ups

- Both on-device models (YuNet detector, MobileFaceNet classifier) run through the same `onnxruntime-web`
  instance now — there's no MediaPipe dependency left. Its threaded/JSEP WASM binary is large (~27MB) and is
  copied into `dist/ort-wasm/` via a `vite-plugin-static-copy` target scoped to
  `ort-wasm-simd-threaded*.{wasm,mjs}` in `vite.config.ts` — **both** extensions are required. The threaded/JSEP
  build dynamically `import()`s a companion `.mjs` glue module next to its `.wasm` binary at runtime; copying
  only the `.wasm` (an earlier version of this target did) fails at runtime with `TypeError: Failed to fetch
  dynamically imported module: .../ort-wasm-simd-threaded.jsep.mjs` → `no available backend found`.
- `manifest.ts` declares `content_security_policy.extension_pages` explicitly:
  `"script-src 'self' 'wasm-unsafe-eval'; object-src 'self';"`. This is required, not decorative — MV3's actual
  default extension-pages CSP is `script-src 'self'; object-src 'self';` **without** `'wasm-unsafe-eval'`, so
  without this override `WebAssembly.instantiate()` itself is blocked in the offscreen document (hit this at
  runtime as `CompileError: ... neither 'wasm-eval' nor 'unsafe-eval' is an allowed source`), breaking
  onnxruntime-web's wasm backend regardless of where its files are hosted.
- `FaceTracker`'s matching is greedy IoU, not a proper assignment algorithm (e.g. Hungarian) — fine at typical
  face counts, but could mismatch tracks in dense/fast-moving-face scenes.
- "Speaker id" in recorded sessions is `FaceTracker`'s track id, not real face recognition — deliberate
  scope decision, not an oversight. It's stable while a face stays continuously visible but gets a new id if
  the person leaves frame and returns, and has no persistence across sessions or extension reloads. True
  re-identification would need a face-embedding model (e.g. OpenCV Zoo's SFace) and per-face cosine-similarity
  matching against previously-seen embeddings — meaningfully more latency and a new model download, not yet
  built.
- New pages that aren't referenced anywhere in `manifest.ts` (offscreen document, history page) don't get
  auto-discovered by `@crxjs/vite-plugin` and must be added to `vite.config.ts`'s `build.rollupOptions.input`
  by hand, or they silently won't exist in `dist/` at all.
- **Best accuracies now:** single FT `7→32→6` 50.2% joint (FER 50.6% CREMA 40.4% on 1500 subset) vs frozen joint 44.2% (+6.0pp) / frozen CREMA actor 45.6% (7442) ; sequence `gru32` 65.5% actor (78.4% random) on 7442 6×7 is BEST OVERALL (`single 45.6%→65.5% +19.9pp`). FT head is 0.2s/epoch (7 logits) vs scratch 80-93s/epoch (48×48 images) vs 339s (112) — see `training_model.md` §4.6 and `docs/evals/single_ft_crema_fer.csv`.
- **Tone-of-voice analysis is a stated product direction, not yet built.** There is no audio capture, no audio
  model, and no tone-related UI anywhere in this codebase today — `getUserMedia({ audio: false, ... })` in
  `src/offscreen/index.ts` explicitly opts out of audio. If this gets picked up, it's a genuinely new
  subsystem (audio-capable `tabCapture`, a tone/sentiment model, its own preprocessing and UI surface), not a
  small extension of the existing expression pipeline.

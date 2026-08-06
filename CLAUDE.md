# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

A Chrome extension (Manifest V3) that continuously detects faces in the current browser tab and overlays each
one with its detected expression, in real time. All inference runs on-device — no server round-trip:

- **Face detection**: MediaPipe Tasks Vision `FaceDetector` (BlazeFace short-range), WASM.
- **Expression classification**: [OpenCV Zoo's `facial_expression_recognition_mobilefacenet_2022july.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
  run via `onnxruntime-web` (WASM backend). 7 classes: angry, disgust, fearful, happy, neutral, sad, surprised.
- **Capture source**: `chrome.tabCapture` (the active tab), not the webcam and not full-screen `desktopCapture`.
- **Overlay style**: user-selectable in the popup — text label + confidence (with a bounding box), or a small
  borderless emoji badge floating just above the head (`src/lib/settings.ts`, synced via `chrome.storage.sync`).
- **Dev mode**: popup checkbox that overlays MediaPipe `FaceDetector`'s raw keypoints (eyes, nose, mouth, ear
  tragions) regardless of overlay style, for visually verifying detector output independent of the stabilized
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
`blaze_face_short_range.tflite` (MediaPipe face detector).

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
  (`DETECT_INTERVAL_MS`): runs `FaceDetector.detectForVideo` (created with `minDetectionConfidence:
  MIN_DETECTION_CONFIDENCE = 0.6`, raised from BlazeFace's 0.5 default — the default is loose enough to
  occasionally fire on stylized graphics/diagrams, and a marginal detection sitting right at the threshold
  flickers in and out frame-to-frame even on a static image. Tried `0.7` first — too strict, started missing
  clear well-lit front-facing real faces, so backed off to `0.6`. Retune this constant, don't just re-raise it
  blindly, if either false-positives or missed-real-faces recur), then classifies every detected face
  *concurrently* via `Promise.all` over `classifyExpression` for the crop/preprocess work (not a serial loop —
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
  from MediaPipe's raw per-frame detection (see `face-tracker.ts` below), not the smoothed box.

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

- **`src/lib/expression-model.ts`** — the ONNX Runtime Web wrapper. Preprocessing here is load-bearing and
  must exactly match the reference OpenCV implementation: 112×112 RGB crop, NCHW, normalized to
  `((x/255) - 0.5) / 0.5`, output is *raw logits* (not softmax) over the 7 classes in the exact order
  `[angry, disgust, fearful, happy, neutral, sad, surprised]`. Currently does a plain crop+resize of the
  `FaceDetector` bounding box rather than the landmark-based affine alignment the reference model was trained
  with — a known accuracy gap on rotated/off-angle faces, not yet closed. `runSession` serializes every
  `session.run()` call behind a promise chain (`runQueue`) — `InferenceSession.run()` is not reentrant, and
  since the offscreen loop classifies multiple faces concurrently, overlapping `run()` calls throw
  `Error: Session already started` and wedge the pipeline. Only the actual `run()` call is serialized; crop/
  preprocessing per face still happens concurrently.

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
  `FaceTracker` per capture session. `keypoints` (MediaPipe's raw detector output) ride along on each track
  unsmoothed — `lastKeypoints` is just overwritten on match, not interpolated like the box, since dev-mode
  visualization should show literally what the detector saw, not a stabilized approximation. Note these are
  `FaceDetector`'s 6 coarse alignment keypoints (eyes, nose, mouth center, ear tragions), not precise facial
  landmarks — they're intentionally rough, meant only for face alignment, not a dense mesh. A real 468-point
  face mesh would require swapping to MediaPipe's `FaceLandmarker` model instead, a bigger change (different
  model download, more per-frame compute) not yet done.

- **`src/lib/settings.ts`** / **`src/lib/emoji.ts`** — `OverlayStyle` (`"label" | "emoji"`) and `devMode`
  (boolean) are the cross-context user settings so far, same `chrome.storage.sync` read/write/subscribe
  pattern for each. `emojiForExpression` in `emoji.ts` must stay in sync with the label set in
  `expression-model.ts`'s `LABELS`.

- **`src/lib/color.ts`** — `colorForId(id)` is the single golden-angle HSL color hash, shared by the content
  script overlay (`colorForId(face.id)`) and the history page (`colorForId(event.speakerId)`) so the same
  `FaceTracker`/speaker id renders as the same color in both places.

### Known scaffolding gaps / follow-ups

- MediaPipe's WASM fileset **must** be self-hosted, not a preference — MV3's default `script-src 'self'` CSP
  blocks the classic `<script>` tag `FilesetResolver` injects to load its JS glue code from a CDN. (This was
  tried CDN-hosted first; it failed at runtime with a CSP violation, confirmed via the offscreen document's
  console — `Loading the script '...vision_wasm_nosimd_internal.js' violates ... "script-src 'self'"`.) The
  wasm files are copied from `@mediapipe/tasks-vision`'s own npm package via a `vite-plugin-static-copy`
  target in `vite.config.ts` (`dist/mediapipe-wasm/`); `WASM_FILESET_URL` in `src/offscreen/index.ts` points at
  it via `chrome.runtime.getURL`. The face detector `.tflite` model has no npm distribution, so it's downloaded
  separately into `public/models/` (see `public/models/README.md`) rather than bundled from `node_modules`.
- `onnxruntime-web`'s threaded/JSEP WASM binary is large (~27MB) and is copied into `dist/ort-wasm/` the same
  way, via a `vite-plugin-static-copy` target scoped to `ort-wasm-simd-threaded*.{wasm,mjs}` — **both**
  extensions are required. The threaded/JSEP build dynamically `import()`s a companion `.mjs` glue module next
  to its `.wasm` binary at runtime; copying only the `.wasm` (an earlier version of this target did) fails at
  runtime with `TypeError: Failed to fetch dynamically imported module: .../ort-wasm-simd-threaded.jsep.mjs`
  →  `no available backend found`. `onnxruntime-web` didn't hit the CDN-`<script>`-tag CSP issue MediaPipe did,
  since it only fetches this pair of files by URL — but see the next point, which affects both libraries.
- `manifest.ts` declares `content_security_policy.extension_pages` explicitly:
  `"script-src 'self' 'wasm-unsafe-eval'; object-src 'self';"`. This is required, not decorative — MV3's actual
  default extension-pages CSP is `script-src 'self'; object-src 'self';` **without** `'wasm-unsafe-eval'`, so
  without this override `WebAssembly.instantiate()` itself is blocked in the offscreen document (hit this at
  runtime as `CompileError: ... neither 'wasm-eval' nor 'unsafe-eval' is an allowed source`), breaking both
  onnxruntime-web and MediaPipe regardless of where their wasm files are hosted.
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

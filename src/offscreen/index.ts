import { classifyExpression, getInferenceBackend, warmupExpressionModel } from "../lib/expression-model";
import { runSequenceHead, sequenceLogitsToLabel, warmupSequenceModel } from "../lib/expression-sequence-model";
import { detectFaces, warmupFaceDetector } from "../lib/face-detector-model";
import { FaceTracker, type RawDetection } from "../lib/face-tracker";
import { getFaceEmbedding } from "../lib/face-id-model";
import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import type { SessionEvent } from "../lib/session";
import { getDevMode, onDevModeChange } from "../lib/settings";

const DETECT_INTERVAL_MS = 200;
const BATTERY_SAVER_INTERVAL_MS = 500;
const CLASSIFICATION_REFRESH_MS = 500;
const CLASSIFICATION_MATCH_IOU = 0.78;
const CLASSIFICATION_KEYPOINT_DRIFT = 0.045;
const CLASSIFICATION_CACHE_TTL_MS = 2500;
// Calibration: first seconds after start, collect confidence samples to adapt
// threshold to lighting/person. Target median 0.60 for neutral in good conditions.
const CALIBRATION_WINDOW_MS = 4000;
const CALIBRATION_TARGET_MEDIAN = 0.6;
const CALIBRATION_MAX_OFFSET = 0.15;
const CALIBRATION_MIN_SAMPLES = 8;

const video = document.getElementById("source") as HTMLVideoElement;
let stream: MediaStream | null = null;
let loopHandle: ReturnType<typeof setTimeout> | null = null;
let currentTabId: number | null = null;
let currentSessionId: string | null = null;
let confidenceThreshold = 0.45;
let detectionIntervalMs = DETECT_INTERVAL_MS;
let batterySaverEnabled = false;
let tracker = new FaceTracker();
// Calibration state — reset per capture session
let calibrationStart = 0;
let calibrationSamples: number[] = [];
let calibrationOffset = 0;
let calibrationDone = false;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2 : (sorted[mid] ?? 0);
}

function getAdaptiveInterval(faceCount: number): number {
  if (faceCount === 0) return batterySaverEnabled ? 700 : 350;
  if (faceCount === 1) return batterySaverEnabled ? 500 : 150;
  return batterySaverEnabled ? 500 : 200;
}
interface ClassificationCacheEntry {
  box: { x: number; y: number; width: number; height: number };
  keypoints: { x: number; y: number }[];
  label: string;
  confidence: number;
  logits: Float32Array;
  classifiedAt: number;
}

// Sliding window + sliding cache for temporal head (original 7-in gru32 6×7→6 30K)
// Per FaceTracker id: keep last 6×7 raw logits, run sequence every tick after warm-up (stride 1),
// cache by hash of 42 floats to avoid duplicate ONNX run when face static.
const WINDOW = 6;
const SEQ_CACHE_TTL_MS = 4000;
const TEMP_EMA_ALPHA = 0.15; // lower than FaceTracker 0.3 — GRU output already temporal, needs slower EMA to avoid per-tick flicker
const TEMP_HOLD_MS = 1200; // same hold as FaceTracker displayedLabel
const TEMP_STABLE_FRAMES = 2;
interface SequenceCacheEntry {
  history: Float32Array[]; // 6 × Float32Array(7) raw logits
  lastHash: string;
  lastSeq: Float32Array | null;
  lastSeqAt: number;
  emaLogits: Float32Array | null; // EMA over sequence outputs for stability
}
const sequenceCache = new Map<number, SequenceCacheEntry>();
interface TemporalState {
  displayed: string;
  changedAt: number;
  pending: string;
  pendingCount: number;
  pendingConf: number;
}
const temporalState = new Map<number, TemporalState>();
function hashLogitsSequence(history: Float32Array[]): string {
  // Fast hash: sum + first/last values, enough for cache key (collisions fall back to rerun)
  let h = 0;
  for (const arr of history) for (let i = 0; i < arr.length; i++) h = (h * 31 + Math.floor((arr[i] ?? 0) * 100)) | 0;
  return String(h);
}
function lerpFloat32(a: Float32Array | null, b: Float32Array, alpha: number): Float32Array {
  if (!a || a.length !== b.length) return new Float32Array(b);
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = (a[i] ?? 0) * (1 - alpha) + (b[i] ?? 0) * alpha;
  return out;
}

let classificationCache: ClassificationCacheEntry[] = [];
let lastLoggedLabelBySpeaker = new Map<number, string>();
let devModeEnabled = false;
// chrome.storage is undefined in offscreen (see CLAUDE.md) — guard so warmup doesn't throw
try {
  void getDevMode()
    .then((v) => (devModeEnabled = v))
    .catch(() => {});
  onDevModeChange((v) => (devModeEnabled = v));
} catch (_e) {
  void _e;
}

async function startCapture(tabId: number, streamId: string, sessionId: string, threshold: number, batterySaver: boolean, captureSource: "tab" | "desktop" = "tab", devMode = false): Promise<void> {
  stopCapture();

  const mandatory = captureSource === "desktop"
    ? { chromeMediaSource: "desktop", chromeMediaSourceId: streamId }
    : { chromeMediaSource: "tab", chromeMediaSourceId: streamId };
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      // @ts-expect-error chrome-specific constraint for tabCapture/desktopCapture streams
      mandatory,
    },
  });
  video.srcObject = stream;
  await video.play();

  currentTabId = tabId;
  currentSessionId = sessionId;
  confidenceThreshold = threshold;
  batterySaverEnabled = batterySaver;
  devModeEnabled = devMode;
  detectionIntervalMs = batterySaver ? BATTERY_SAVER_INTERVAL_MS : DETECT_INTERVAL_MS;
  tracker = new FaceTracker();
  classificationCache = [];
  sequenceCache.clear();
  temporalState.clear();
  lastLoggedLabelBySpeaker = new Map();
  calibrationStart = Date.now();
  calibrationSamples = [];
  calibrationOffset = 0;
  calibrationDone = false;
  await warmupFaceDetector();
  await warmupExpressionModel();
  await warmupSequenceModel();
  runDetectionLoop();
}

function stopCapture(): void {
  if (loopHandle !== null) {
    clearTimeout(loopHandle);
    loopHandle = null;
  }
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  currentTabId = null;
  currentSessionId = null;
  classificationCache = [];
  sequenceCache.clear();
  temporalState.clear();
  calibrationSamples = [];
  calibrationOffset = 0;
  calibrationDone = false;
}

function boxIoU(a: ClassificationCacheEntry["box"], b: ClassificationCacheEntry["box"]): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

function keypointDrift(a: { x: number; y: number }[], b: { x: number; y: number }[]): number {
  const count = Math.min(a.length, b.length);
  if (count === 0) return 1;
  let total = 0;
  for (let i = 0; i < count; i++) total += Math.hypot((a[i]?.x ?? 0) - (b[i]?.x ?? 0), (a[i]?.y ?? 0) - (b[i]?.y ?? 0));
  return total / count;
}

function runDetectionLoop(): void {
  const tick = async () => {
    if (!stream) return;
    if (!stream || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      loopHandle = setTimeout(tick, detectionIntervalMs);
      return;
    }

    try {
      const detections = await detectFaces(video);

      // Classify every detected face concurrently rather than one-at-a-time — with
      // multiple faces on screen, serial await-per-face would multiply inference
      // latency linearly with face count and the detection loop would fall behind.
      classificationCache = classificationCache.filter((entry) => Date.now() - entry.classifiedAt <= CLASSIFICATION_CACHE_TTL_MS);
      const claimedCacheEntries = new Set<number>();
      const raw = (
        await Promise.all(
          detections.map(async (detection): Promise<RawDetection | null> => {
            const currentBox = detection.box;
            let cachedIndex = -1;
            let bestIoU = CLASSIFICATION_MATCH_IOU;
            classificationCache.forEach((entry, index) => {
              if (claimedCacheEntries.has(index)) return;
              const score = boxIoU(entry.box, currentBox);
              if (score > bestIoU) {
                bestIoU = score;
                cachedIndex = index;
              }
            });
            const cached = cachedIndex >= 0 ? classificationCache[cachedIndex] : undefined;
            if (cached) claimedCacheEntries.add(cachedIndex);
            const shouldRefresh =
              !cached ||
              Date.now() - cached.classifiedAt >= CLASSIFICATION_REFRESH_MS ||
              keypointDrift(cached.keypoints, detection.keypoints) >= CLASSIFICATION_KEYPOINT_DRIFT;

            if (!shouldRefresh && cached) {
              return { box: currentBox, label: cached.label, confidence: cached.confidence, keypoints: detection.keypoints, logits: cached.logits };
            }

            const shouldSendDebug = devModeEnabled && claimedCacheEntries.size === 0 && currentTabId !== null;
            const { label, confidence, logits, debugDataUrl } = await classifyExpression(
              video,
              { x: currentBox.x * video.videoWidth, y: currentBox.y * video.videoHeight, width: currentBox.width * video.videoWidth, height: currentBox.height * video.videoHeight },
              detection.keypoints,
              shouldSendDebug,
            );
            if (debugDataUrl && shouldSendDebug && currentTabId !== null) {
              void chrome.runtime.sendMessage({ type: "debug-classifier-image", tabId: currentTabId, dataUrl: debugDataUrl, label } as ExtensionMessage);
            }

            // Softmax confidence is noisy frame-to-frame. Smooth it over refreshes
            // so one dark/blurred frame does not immediately turn a stable result
            // into `uncertain` (or vice versa).
            const smoothedConfidence = cached ? cached.confidence * 0.6 + confidence * 0.4 : confidence;
            // Calibration-aware threshold: adapt to per-person/lighting baseline collected
            // in the first CALIBRATION_WINDOW_MS. Undefined until calibrationDone.
            const effectiveThreshold = Math.min(0.9, Math.max(0.2, confidenceThreshold + calibrationOffset));
            // Normalize: product is 6-class — keep surprised as 7th logit feature for temporal 6×7→6, never emit it
            const normalizedLabel = label === "surprised" ? "uncertain" : label;
            const displayLabel = smoothedConfidence < effectiveThreshold ? "uncertain" : normalizedLabel;
            // Collect calibration samples for the first window — use smoothed confidence
            // regardless of uncertain vs certain to learn the true baseline.
            if (!calibrationDone && Date.now() - calibrationStart < CALIBRATION_WINDOW_MS && smoothedConfidence >= 0.25) {
              calibrationSamples.push(smoothedConfidence);
            }
            const nextEntry = {
              box: currentBox,
              keypoints: detection.keypoints,
              label: displayLabel,
              confidence: smoothedConfidence,
              logits,
              classifiedAt: Date.now(),
            } satisfies ClassificationCacheEntry;
            if (cachedIndex >= 0) classificationCache[cachedIndex] = nextEntry;
            else classificationCache.push(nextEntry);

            return {
              box: currentBox,
              label: displayLabel,
              confidence: smoothedConfidence,
              keypoints: detection.keypoints,
              logits,
            };
          }),
        )
      ).filter((detection): detection is RawDetection => detection !== null);

      // Finalize per-session calibration once window elapses or enough samples collected
      if (!calibrationDone && (Date.now() - calibrationStart >= CALIBRATION_WINDOW_MS || calibrationSamples.length >= 20)) {
        if (calibrationSamples.length >= CALIBRATION_MIN_SAMPLES) {
          const med = median(calibrationSamples);
          const rawOffset = CALIBRATION_TARGET_MEDIAN - med;
          calibrationOffset = Math.max(-CALIBRATION_MAX_OFFSET, Math.min(CALIBRATION_MAX_OFFSET, rawOffset));
        }
        calibrationDone = true;
      }

      // On-demand SFace re-ID: only when IoU is ambiguous (reappearance after gap), not every frame
      if (tracker.hasRecentlyLost && !batterySaverEnabled && raw.length > 0) {
        const memOk = (navigator as unknown as { deviceMemory?: number }).deviceMemory === undefined || (navigator as unknown as { deviceMemory: number }).deviceMemory >= 4;
        if (memOk) {
          // Access private tracks for IoU check — avoid extra embedding when clearly same face
          const existingTracks = (tracker as unknown as { tracks: { box: { x: number; y: number; width: number; height: number } }[] }).tracks;
          await Promise.all(
            raw.map(async (r) => {
              let bestIoU = 0;
              for (const t of existingTracks) {
                const x1 = Math.max(t.box.x, r.box.x);
                const y1 = Math.max(t.box.y, r.box.y);
                const x2 = Math.min(t.box.x + t.box.width, r.box.x + r.box.width);
                const y2 = Math.min(t.box.y + t.box.height, r.box.y + r.box.height);
                const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
                const union = t.box.width * t.box.height + r.box.width * r.box.height - inter;
                const iu = union > 0 ? inter / union : 0;
                if (iu > bestIoU) bestIoU = iu;
              }
              const isReappearCandidate = bestIoU < 0.5;
              if (isReappearCandidate) {
                const emb = await getFaceEmbedding(
                  video,
                  { x: r.box.x * video.videoWidth, y: r.box.y * video.videoHeight, width: r.box.width * video.videoWidth, height: r.box.height * video.videoHeight },
                  r.keypoints,
                );
                if (emb) r.embedding = emb;
              }
            }),
          );
        }
      }

      // Smooths box jitter and debounces label flicker across frames — see face-tracker.ts.
      let faces: FaceExpression[] = tracker.update(raw);
      // — Sliding window temporal head (original 7-in gru32 6×7→6) with sliding cache —
      // For each tracked face, maintain last 6×7 raw logits (stride 1), run sequence head every tick after warm-up,
      // cache by hash so static face skips duplicate ONNX run, EMA over sequence logits for stability.
      // Map raw logits to faces via IoU (tracker already matched, so reuse raw positions)
      const nowMs = Date.now();
      // Clean old sequenceCache entries
      for (const [id, entry] of sequenceCache.entries()) {
        if (nowMs - entry.lastSeqAt > SEQ_CACHE_TTL_MS && entry.history.length === 0) sequenceCache.delete(id);
      }
      // Build map from face id to raw logits via nearest raw detection
      const faceLogitsMap = new Map<number, Float32Array>();
      for (const face of faces) {
        let bestIoU = 0;
        let bestLogits: Float32Array | undefined;
        for (const r of raw) {
          if (!r.logits) continue;
          const x1 = Math.max(face.box.x, r.box.x);
          const y1 = Math.max(face.box.y, r.box.y);
          const x2 = Math.min(face.box.x + face.box.width, r.box.x + r.box.width);
          const y2 = Math.min(face.box.y + face.box.height, r.box.y + r.box.height);
          const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
          const union = face.box.width * face.box.height + r.box.width * r.box.height - inter;
          const iu = union > 0 ? inter / union : 0;
          if (iu > bestIoU) {
            bestIoU = iu;
            bestLogits = r.logits;
          }
        }
        if (bestLogits) faceLogitsMap.set(face.id, bestLogits);
      }
      // For each face, update sliding window and try temporal
      faces = await Promise.all(
        faces.map(async (face) => {
          const logits = faceLogitsMap.get(face.id);
          if (!logits) return face;
          let entry = sequenceCache.get(face.id);
          if (!entry) {
            entry = { history: [], lastHash: "", lastSeq: null, lastSeqAt: 0, emaLogits: null };
            sequenceCache.set(face.id, entry);
          }
          entry.history.push(new Float32Array(logits));
          if (entry.history.length > WINDOW) entry.history.shift();
          // Need 6 frames to run temporal
          if (entry.history.length < WINDOW) return face;
          // Sliding cache: hash 42 floats
          const hash = hashLogitsSequence(entry.history);
          let seqLogits: Float32Array | null = entry.lastSeq;
          if (hash !== entry.lastHash || !seqLogits || nowMs - entry.lastSeqAt > SEQ_CACHE_TTL_MS) {
            // Flatten 6×7 -> 42
            const flat = new Float32Array(WINDOW * 7);
            for (let i = 0; i < WINDOW; i++) {
              const arr = entry.history[i];
              if (arr) flat.set(arr, i * 7);
            }
            try {
              seqLogits = await runSequenceHead(flat);
              entry.lastSeq = seqLogits;
              entry.lastHash = hash;
              entry.lastSeqAt = nowMs;
            } catch (e) {
              console.warn("[capture] sequence head failed", e);
              return face;
            }
          }
          if (!seqLogits) return face;
          // EMA over sequence logits — 0.15 slower than FaceTracker 0.3 to damp GRU jitter
          entry.emaLogits = lerpFloat32(entry.emaLogits, seqLogits, TEMP_EMA_ALPHA);
          const seqOut = entry.emaLogits ?? seqLogits;
          const { label: rawSeqLabel, confidence: rawSeqConf } = sequenceLogitsToLabel(seqOut);
          // Gate: don't let low-confidence temporal override a stable single-frame result.
          // This fixes "very low confident for lots of emotion" — GRU softmax is often flat
          // (0.25-0.40) in the wild vs CREMA clean. Require effectiveThreshold, otherwise keep tracker label.
          const effectiveThreshold = Math.min(0.9, Math.max(0.2, confidenceThreshold + calibrationOffset));
          let gatedLabel = rawSeqLabel;
          let gatedConf = rawSeqConf;
          if (rawSeqConf < effectiveThreshold) {
            gatedLabel = "uncertain";
            // keep low conf for display if we do switch to uncertain, but don't force override if tracker is certain
          }
          // Debounce temporal same as FaceTracker: hold + 2-frame pending to avoid per-tick flicker
          let tState = temporalState.get(face.id);
          if (!tState) {
            tState = { displayed: face.label, changedAt: nowMs, pending: gatedLabel, pendingCount: 1, pendingConf: gatedConf };
            temporalState.set(face.id, tState);
            // First temporal tick: keep tracker label until stable
            if (gatedLabel !== face.label) return face;
            // If agrees, still need to record but no change
            return face;
          }
          if (gatedLabel === tState.pending) {
            tState.pendingCount += 1;
            tState.pendingConf = gatedConf;
          } else {
            tState.pending = gatedLabel;
            tState.pendingCount = 1;
            tState.pendingConf = gatedConf;
          }
          if (gatedLabel === tState.displayed) {
            tState.pendingCount = 0;
          }
          const canChange = nowMs - tState.changedAt >= TEMP_HOLD_MS;
          const stable = tState.pendingCount >= TEMP_STABLE_FRAMES;
          const shouldChange = tState.pending !== tState.displayed && canChange && stable;
          if (shouldChange) {
            tState.displayed = tState.pending;
            tState.changedAt = nowMs;
            tState.pendingCount = 0;
          }
          // If gating kept low-conf uncertain but tracker was certain and displayed hasn't switched, keep tracker confidence
          if (tState.displayed === face.label) {
            return face;
          }
          // Low-conf gate: if pending is uncertain with < threshold, don't override a certain tracker label until hold expires
          if (tState.displayed === "uncertain" && face.label !== "uncertain") {
            // already handled via shouldChange gate above; if we are here, hold allowed the switch
          }
          const finalConf = tState.displayed === tState.pending ? tState.pendingConf : face.confidence;
          return { ...face, label: tState.displayed, confidence: finalConf };
        }),
      );
      // Evict sequenceCache + temporalState for faces no longer tracked
      const aliveIds = new Set(faces.map((f) => f.id));
      for (const id of [...sequenceCache.keys()]) if (!aliveIds.has(id)) sequenceCache.delete(id);
      for (const id of [...temporalState.keys()]) if (!aliveIds.has(id)) temporalState.delete(id);
      // Adaptive interval: idle -> slow, 1 face -> fast, multi -> medium
      detectionIntervalMs = getAdaptiveInterval(faces.length);

      if (currentSessionId !== null) {
        const sessionId = currentSessionId;
        const changedEvents: SessionEvent[] = [];
        const timestamp = Date.now();
        for (const face of faces) {
          if (face.label === "uncertain") continue;
          if (lastLoggedLabelBySpeaker.get(face.id) === face.label) continue;
          lastLoggedLabelBySpeaker.set(face.id, face.label);
          changedEvents.push({ timestamp, speakerId: face.id, label: face.label, confidence: face.confidence });
        }
        if (changedEvents.length > 0) {
          const message: ExtensionMessage = { type: "session-events", sessionId, events: changedEvents };
          void chrome.runtime.sendMessage(message);
        }
      }

      if (currentTabId !== null) {
        const message: ExtensionMessage = { type: "expression-results", tabId: currentTabId, faces };
        void chrome.runtime.sendMessage(message);
      }

      loopHandle = setTimeout(tick, detectionIntervalMs);
    } catch (error) {
      console.error("[capture] detection tick failed", error);
      stopCapture();
      void chrome.runtime.sendMessage({
        type: "detection-error",
        message: "Detection stopped unexpectedly. Try starting it again.",
        recoverable: true,
      } satisfies ExtensionMessage);
    }
  };

  void tick();
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  if (message.type === "dev-mode-update") {
    devModeEnabled = message.enabled;
    return false;
  }
  if (message.type === "start-capture") {
    void startCapture(message.tabId, message.streamId, message.sessionId, message.confidenceThreshold, message.batterySaver, message.captureSource ?? "tab", message.devMode ?? false)
      .then(() => sendResponse({ type: "capture-ready", backend: getInferenceBackend() } satisfies ExtensionMessage))
      .catch((error) => {
        console.error("[capture] failed to initialize", error);
        stopCapture();
        void chrome.runtime.sendMessage({
          type: "detection-error",
          message: error instanceof Error ? error.message : "Capture could not be initialized.",
          recoverable: true,
        } satisfies ExtensionMessage);
        sendResponse({ type: "detection-error", message: error instanceof Error ? error.message : "Capture could not be initialized.", recoverable: true } satisfies ExtensionMessage);
      });
    return true;
  } else if (message.type === "stop-detection") {
    stopCapture();
  }
  return false;
});

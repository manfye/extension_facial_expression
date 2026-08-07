import { classifyExpression, getInferenceBackend, warmupExpressionModel } from "../lib/expression-model";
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
  classifiedAt: number;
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
  lastLoggedLabelBySpeaker = new Map();
  calibrationStart = Date.now();
  calibrationSamples = [];
  calibrationOffset = 0;
  calibrationDone = false;
  await warmupFaceDetector();
  await warmupExpressionModel();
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
              return { box: currentBox, label: cached.label, confidence: cached.confidence, keypoints: detection.keypoints };
            }

            const shouldSendDebug = devModeEnabled && claimedCacheEntries.size === 0 && currentTabId !== null;
            const { label, confidence, debugDataUrl } = await classifyExpression(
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
            const displayLabel = smoothedConfidence < effectiveThreshold ? "uncertain" : label;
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
              classifiedAt: Date.now(),
            } satisfies ClassificationCacheEntry;
            if (cachedIndex >= 0) classificationCache[cachedIndex] = nextEntry;
            else classificationCache.push(nextEntry);

            return {
              box: currentBox,
              label: displayLabel,
              confidence: smoothedConfidence,
              keypoints: detection.keypoints,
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
      const faces: FaceExpression[] = tracker.update(raw);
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

import { classifyExpression, getInferenceBackend, warmupExpressionModel } from "../lib/expression-model";
import { detectFaces, warmupFaceDetector } from "../lib/face-detector-model";
import { FaceTracker, type RawDetection } from "../lib/face-tracker";
import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import type { SessionEvent } from "../lib/session";

const DETECT_INTERVAL_MS = 200;
const BATTERY_SAVER_INTERVAL_MS = 500;
const CLASSIFICATION_REFRESH_MS = 500;
const CLASSIFICATION_MATCH_IOU = 0.78;
const CLASSIFICATION_KEYPOINT_DRIFT = 0.045;
const CLASSIFICATION_CACHE_TTL_MS = 2500;

const video = document.getElementById("source") as HTMLVideoElement;
let stream: MediaStream | null = null;
let loopHandle: ReturnType<typeof setTimeout> | null = null;
let currentTabId: number | null = null;
let currentSessionId: string | null = null;
let confidenceThreshold = 0.45;
let detectionIntervalMs = DETECT_INTERVAL_MS;
let tracker = new FaceTracker();
interface ClassificationCacheEntry {
  box: { x: number; y: number; width: number; height: number };
  keypoints: { x: number; y: number }[];
  label: string;
  confidence: number;
  classifiedAt: number;
}

let classificationCache: ClassificationCacheEntry[] = [];
// Tracks the last label logged per speakerId (FaceTracker track id) for the current
// session, so we log expression *changes* (including first sighting) rather than
// writing to storage every tick — reset whenever a new session starts.
let lastLoggedLabelBySpeaker = new Map<number, string>();

async function startCapture(tabId: number, streamId: string, sessionId: string, threshold: number, batterySaver: boolean): Promise<void> {
  stopCapture();

  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      // @ts-expect-error chrome-specific constraint for tabCapture streams
      mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId },
    },
  });
  video.srcObject = stream;
  await video.play();

  currentTabId = tabId;
  currentSessionId = sessionId;
  confidenceThreshold = threshold;
  detectionIntervalMs = batterySaver ? BATTERY_SAVER_INTERVAL_MS : DETECT_INTERVAL_MS;
  tracker = new FaceTracker();
  classificationCache = [];
  lastLoggedLabelBySpeaker = new Map();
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

            const { label, confidence } = await classifyExpression(
              video,
              { x: currentBox.x * video.videoWidth, y: currentBox.y * video.videoHeight, width: currentBox.width * video.videoWidth, height: currentBox.height * video.videoHeight },
              detection.keypoints,
            );

            // Softmax confidence is noisy frame-to-frame. Smooth it over refreshes
            // so one dark/blurred frame does not immediately turn a stable result
            // into `uncertain` (or vice versa).
            const smoothedConfidence = cached ? cached.confidence * 0.6 + confidence * 0.4 : confidence;
            const displayLabel = smoothedConfidence < confidenceThreshold ? "uncertain" : label;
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

      // Smooths box jitter and debounces label flicker across frames — see face-tracker.ts.
      const faces: FaceExpression[] = tracker.update(raw);

      if (currentSessionId !== null) {
        const sessionId = currentSessionId;
        const changedEvents: SessionEvent[] = [];
        const timestamp = Date.now();
        for (const face of faces) {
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
  if (message.type === "start-capture") {
    void startCapture(message.tabId, message.streamId, message.sessionId, message.confidenceThreshold, message.batterySaver)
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

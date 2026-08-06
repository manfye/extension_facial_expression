import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import { classifyExpression, getInferenceBackend, warmupExpressionModel } from "../lib/expression-model";
import { FaceTracker, type RawDetection } from "../lib/face-tracker";
import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import type { SessionEvent } from "../lib/session";

// Self-hosted, not just for offline reliability: FilesetResolver injects a classic
// <script> tag to load its JS glue code, which MV3's default script-src 'self' CSP
// blocks outright when pointed at a CDN. The wasm files are copied from
// @mediapipe/tasks-vision's own npm package via vite.config.ts; the .tflite model
// has no npm distribution, so it's checked into public/models/ directly (downloaded
// once from Google's model storage — see public/models/README.md).
const WASM_FILESET_URL = chrome.runtime.getURL("mediapipe-wasm/");
const FACE_DETECTOR_MODEL_URL = chrome.runtime.getURL("models/blaze_face_short_range.tflite");

const DETECT_INTERVAL_MS = 200;
const BATTERY_SAVER_INTERVAL_MS = 500;
// BlazeFace's default (0.5) is loose enough to occasionally fire on stylized
// graphics/diagrams that vaguely resemble facial patterns, not just real faces.
// 0.7 turned out to be too strict — it started missing clear, well-lit, front-facing
// real faces too. 0.6 is a middle ground; tune this constant if either problem recurs.
const MIN_DETECTION_CONFIDENCE = 0.6;
const MIN_EYE_DISTANCE_RATIO = 0.12;
const MAX_EYE_LINE_SLOPE = 0.2;

const video = document.getElementById("source") as HTMLVideoElement;
let stream: MediaStream | null = null;
let detector: FaceDetector | null = null;
let loopHandle: ReturnType<typeof setTimeout> | null = null;
let currentTabId: number | null = null;
let currentSessionId: string | null = null;
let confidenceThreshold = 0.45;
let detectionIntervalMs = DETECT_INTERVAL_MS;
let tracker = new FaceTracker();
// Tracks the last label logged per speakerId (FaceTracker track id) for the current
// session, so we log expression *changes* (including first sighting) rather than
// writing to storage every tick — reset whenever a new session starts.
let lastLoggedLabelBySpeaker = new Map<number, string>();

async function getDetector(): Promise<FaceDetector> {
  if (!detector) {
    const fileset = await FilesetResolver.forVisionTasks(WASM_FILESET_URL);
    detector = await FaceDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: FACE_DETECTOR_MODEL_URL },
      runningMode: "VIDEO",
      minDetectionConfidence: MIN_DETECTION_CONFIDENCE,
    });
  }
  return detector;
}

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
  lastLoggedLabelBySpeaker = new Map();
  await getDetector();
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
}

/**
 * BlazeFace can fire on diagrams, posters, and UI artwork with two blob-like
 * regions. Require the coarse landmarks to have a face-like arrangement before
 * paying for ONNX inference or showing an overlay. This is intentionally a
 * conservative geometric gate, not a skin-colour heuristic.
 */
function isPlausibleFace(
  keypoints: { x: number; y: number }[],
  box: { originX: number; originY: number; width: number; height: number },
  videoWidth: number,
  videoHeight: number,
): boolean {
  if (keypoints.length < 4 || box.width <= 0 || box.height <= 0) return false;

  const points = keypoints.map((point) => ({ x: point.x * videoWidth, y: point.y * videoHeight }));
  const [firstEye, secondEye, nose, mouth] = points;
  if (!firstEye || !secondEye || !nose || !mouth) return false;

  const eyes = [firstEye, secondEye].sort((a, b) => a.x - b.x);
  const expanded = {
    left: box.originX - box.width * 0.12,
    right: box.originX + box.width * 1.12,
    top: box.originY - box.height * 0.12,
    bottom: box.originY + box.height * 1.12,
  };
  if ([...eyes, nose, mouth].some((point) => point.x < expanded.left || point.x > expanded.right || point.y < expanded.top || point.y > expanded.bottom)) {
    return false;
  }

  const eyeDistance = Math.hypot(eyes[1]!.x - eyes[0]!.x, eyes[1]!.y - eyes[0]!.y);
  const boxScale = Math.min(box.width, box.height);
  if (eyeDistance < boxScale * MIN_EYE_DISTANCE_RATIO || eyeDistance > boxScale * 0.8) return false;
  if (Math.abs(eyes[1]!.y - eyes[0]!.y) > eyeDistance * MAX_EYE_LINE_SLOPE) return false;

  const eyeCenter = { x: (eyes[0]!.x + eyes[1]!.x) / 2, y: (eyes[0]!.y + eyes[1]!.y) / 2 };
  if (nose.y <= eyeCenter.y + box.height * 0.04 || nose.y > box.originY + box.height * 0.9) return false;
  if (Math.abs(nose.x - eyeCenter.x) > box.width * 0.3) return false;
  if (mouth.y <= nose.y || mouth.y > box.originY + box.height * 1.05) return false;
  if (Math.abs(mouth.x - eyeCenter.x) > box.width * 0.4) return false;
  return true;
}

function runDetectionLoop(): void {
  const tick = async () => {
    if (!stream) return;
    if (!stream || !detector || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      loopHandle = setTimeout(tick, detectionIntervalMs);
      return;
    }

    try {
      const { detections } = detector.detectForVideo(video, performance.now());

    // Classify every detected face concurrently rather than one-at-a-time — with
    // multiple faces on screen, serial await-per-face would multiply inference
    // latency linearly with face count and the detection loop would fall behind.
      const raw = (
      await Promise.all(
        detections.map(async (detection): Promise<RawDetection | null> => {
          const box = detection.boundingBox;
          if (!box) return null;
          const keypoints = (detection.keypoints ?? []).map((k) => ({ x: k.x, y: k.y }));
          if (!isPlausibleFace(keypoints, box, video.videoWidth, video.videoHeight)) return null;

          const { label, confidence } = await classifyExpression(video, {
            x: box.originX,
            y: box.originY,
            width: box.width,
            height: box.height,
          }, keypoints);

          return {
            box: {
              x: box.originX / video.videoWidth,
              y: box.originY / video.videoHeight,
              width: box.width / video.videoWidth,
              height: box.height / video.videoHeight,
            },
            label: confidence < confidenceThreshold ? "uncertain" : label,
            confidence,
            // Already normalized [0,1] by MediaPipe — eyes, nose, mouth, ear tragions.
            keypoints,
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

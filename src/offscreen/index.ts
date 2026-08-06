import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import { classifyExpression } from "../lib/expression-model";
import { FaceTracker, type RawDetection } from "../lib/face-tracker";
import type { ExtensionMessage, FaceExpression } from "../lib/messaging";
import { appendSessionEvents, type SessionEvent } from "../lib/session";

// Self-hosted, not just for offline reliability: FilesetResolver injects a classic
// <script> tag to load its JS glue code, which MV3's default script-src 'self' CSP
// blocks outright when pointed at a CDN. The wasm files are copied from
// @mediapipe/tasks-vision's own npm package via vite.config.ts; the .tflite model
// has no npm distribution, so it's checked into public/models/ directly (downloaded
// once from Google's model storage — see public/models/README.md).
const WASM_FILESET_URL = chrome.runtime.getURL("mediapipe-wasm/");
const FACE_DETECTOR_MODEL_URL = chrome.runtime.getURL("models/blaze_face_short_range.tflite");

const DETECT_INTERVAL_MS = 200;
// BlazeFace's default (0.5) is loose enough to occasionally fire on stylized
// graphics/diagrams that vaguely resemble facial patterns, not just real faces.
// 0.7 turned out to be too strict — it started missing clear, well-lit, front-facing
// real faces too. 0.6 is a middle ground; tune this constant if either problem recurs.
const MIN_DETECTION_CONFIDENCE = 0.6;

const video = document.getElementById("source") as HTMLVideoElement;
let stream: MediaStream | null = null;
let detector: FaceDetector | null = null;
let loopHandle: ReturnType<typeof setTimeout> | null = null;
let currentTabId: number | null = null;
let currentSessionId: string | null = null;
let tracker = new FaceTracker();
// Tracks the last label logged per speakerId (FaceTracker track id) for the current
// session, so we log expression *changes* (including first sighting) rather than
// writing to storage every tick — reset whenever a new session starts.
let lastLoggedLabelBySpeaker = new Map<number, string>();
// Serializes appendSessionEvents calls across ticks — each does its own storage
// read-modify-write, and two overlapping writes to the same key would lose one.
let eventWriteQueue: Promise<unknown> = Promise.resolve();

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

async function startCapture(tabId: number, streamId: string, sessionId: string): Promise<void> {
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
  tracker = new FaceTracker();
  lastLoggedLabelBySpeaker = new Map();
  eventWriteQueue = Promise.resolve();
  await getDetector();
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

function runDetectionLoop(): void {
  const tick = async () => {
    if (!stream || !detector || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      loopHandle = setTimeout(tick, DETECT_INTERVAL_MS);
      return;
    }

    const { detections } = detector.detectForVideo(video, performance.now());

    // Classify every detected face concurrently rather than one-at-a-time — with
    // multiple faces on screen, serial await-per-face would multiply inference
    // latency linearly with face count and the detection loop would fall behind.
    const raw = (
      await Promise.all(
        detections.map(async (detection): Promise<RawDetection | null> => {
          const box = detection.boundingBox;
          if (!box) return null;

          const { label, confidence } = await classifyExpression(video, {
            x: box.originX,
            y: box.originY,
            width: box.width,
            height: box.height,
          });

          return {
            box: {
              x: box.originX / video.videoWidth,
              y: box.originY / video.videoHeight,
              width: box.width / video.videoWidth,
              height: box.height / video.videoHeight,
            },
            label,
            confidence,
            // Already normalized [0,1] by MediaPipe — eyes, nose, mouth, ear tragions.
            keypoints: (detection.keypoints ?? []).map((k) => ({ x: k.x, y: k.y })),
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
        eventWriteQueue = eventWriteQueue
          .then(() => appendSessionEvents(sessionId, changedEvents))
          .catch(() => {});
      }
    }

    if (currentTabId !== null) {
      const message: ExtensionMessage = { type: "expression-results", tabId: currentTabId, faces };
      void chrome.runtime.sendMessage(message);
    }

    loopHandle = setTimeout(tick, DETECT_INTERVAL_MS);
  };

  void tick();
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage) => {
  if (message.type === "start-capture") {
    void startCapture(message.tabId, message.streamId, message.sessionId);
  } else if (message.type === "stop-detection") {
    stopCapture();
  }
  return false;
});

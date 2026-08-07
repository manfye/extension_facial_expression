import * as ort from "onnxruntime-web/wasm";

// Model: face_detection_yunet_2023mar.onnx (OpenCV Zoo). The exported graph has a fixed
// [1,3,640,640] input — verified empirically (onnxruntime-web/-node both reject any other
// shape with "Got invalid dimensions for input"), even though OpenCV's own cv.FaceDetectorYN
// wrapper can feed it arbitrary native-resolution frames; that flexibility comes from
// OpenCV's DNN importer treating the graph's Reshape(-1) nodes as truly dynamic, which
// ONNX Runtime does not for this export. So every frame must be letterboxed into exactly
// 640x640 before inference, and detections mapped back out of that space afterward.
//
// Decode/NMS logic below is a line-for-line port of OpenCV's FaceDetectorYNImpl::postProcess
// (modules/objdetect/src/face_detect.cpp) — the ONNX graph only emits raw per-anchor
// cls/obj/bbox/kps feature maps at three strides (8/16/32); anchor generation, box decode,
// and NMS all happen outside the graph, so getting this wrong silently produces plausible-
// looking but misplaced/duplicated boxes rather than an obvious error.
const MODEL_URL = chrome.runtime.getURL("models/face_detection_yunet_2023mar.onnx");
const WASM_PATH = chrome.runtime.getURL("ort-wasm/");
const INPUT_SIZE = 640;
const STRIDES = [8, 16, 32] as const;
const SCORE_THRESHOLD = 0.6;
const NMS_IOU_THRESHOLD = 0.3;
const TOP_K = 50; // this extension only ever expects a handful of faces per tab

export interface YuNetDetection {
  box: { x: number; y: number; width: number; height: number }; // normalized [0,1]
  // Order: right eye, left eye, nose tip, right mouth corner, left mouth corner
  // (OpenCV's landmark_color comment in demo.py), normalized [0,1].
  keypoints: { x: number; y: number }[];
  score: number;
}

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    ort.env.wasm.wasmPaths = WASM_PATH;
    sessionPromise = ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  }
  return sessionPromise;
}

export async function warmupFaceDetector(): Promise<void> {
  await getSession();
}

let letterboxCanvas: OffscreenCanvas | null = null;

function iou(a: YuNetDetection["box"], b: YuNetDetection["box"]): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

function nms(detections: YuNetDetection[]): YuNetDetection[] {
  const sorted = [...detections].sort((a, b) => b.score - a.score).slice(0, TOP_K);
  const kept: YuNetDetection[] = [];
  for (const candidate of sorted) {
    if (kept.some((existing) => iou(existing.box, candidate.box) >= NMS_IOU_THRESHOLD)) continue;
    kept.push(candidate);
  }
  return kept;
}

/**
 * Runs YuNet on a video frame and returns detected faces with normalized [0,1] boxes and
 * 5-point landmarks.
 */
export async function detectFaces(frame: HTMLVideoElement): Promise<YuNetDetection[]> {
  const videoWidth = frame.videoWidth;
  const videoHeight = frame.videoHeight;
  if (videoWidth === 0 || videoHeight === 0) return [];

  // Letterbox: scale to fit the whole frame inside 640x640, placed at the top-left corner
  // (matching FaceDetectorYNImpl's own bottom/right zero-padding), so decoded pixel
  // coordinates map straight back via a single scale factor with no offset correction.
  const scale = Math.min(INPUT_SIZE / videoWidth, INPUT_SIZE / videoHeight);
  const scaledWidth = Math.round(videoWidth * scale);
  const scaledHeight = Math.round(videoHeight * scale);

  letterboxCanvas ??= new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const ctx = letterboxCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable");
  ctx.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.drawImage(frame, 0, 0, scaledWidth, scaledHeight);
  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

  // dnn::blobFromImage default: NCHW, channel order kept as-is (no swapRB), no scaling/mean
  // subtraction — raw 0-255 floats. OpenCV Mats are BGR, so channel 0 = blue.
  const plane = INPUT_SIZE * INPUT_SIZE;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4 + 2] ?? 0; // B
    chw[plane + i] = data[i * 4 + 1] ?? 0; // G
    chw[plane * 2 + i] = data[i * 4] ?? 0; // R
  }

  const session = await getSession();
  const tensor = new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await session.run({ [session.inputNames[0]!]: tensor });

  const detections: YuNetDetection[] = [];
  for (const stride of STRIDES) {
    const cols = INPUT_SIZE / stride;
    const rows = INPUT_SIZE / stride;
    const cls = (await outputs[`cls_${stride}`]!.getData()) as Float32Array;
    const obj = (await outputs[`obj_${stride}`]!.getData()) as Float32Array;
    const bbox = (await outputs[`bbox_${stride}`]!.getData()) as Float32Array;
    const kps = (await outputs[`kps_${stride}`]!.getData()) as Float32Array;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const clsScore = Math.min(1, Math.max(0, cls[idx] ?? 0));
        const objScore = Math.min(1, Math.max(0, obj[idx] ?? 0));
        const score = Math.sqrt(clsScore * objScore);
        if (score < SCORE_THRESHOLD) continue;

        const cx = (c + (bbox[idx * 4 + 0] ?? 0)) * stride;
        const cy = (r + (bbox[idx * 4 + 1] ?? 0)) * stride;
        const w = Math.exp(bbox[idx * 4 + 2] ?? 0) * stride;
        const h = Math.exp(bbox[idx * 4 + 3] ?? 0) * stride;
        const x1 = cx - w / 2;
        const y1 = cy - h / 2;

        const rawPoints: { x: number; y: number }[] = [];
        for (let n = 0; n < 5; n++) {
          const kx = (kps[idx * 10 + 2 * n] ?? 0) + c;
          const ky = (kps[idx * 10 + 2 * n + 1] ?? 0) + r;
          rawPoints.push({ x: (kx * stride) / scale / videoWidth, y: (ky * stride) / scale / videoHeight });
        }
        // YuNet emits [rightEye, leftEye, nose, rightMouthCorner, leftMouthCorner]. Eyes are
        // consumed order-agnostically downstream (expression-model.ts sorts them by x), but
        // the mouth corners aren't — sort them here so keypoints[3] is consistently the
        // smaller-x point, matching the convention expression-model.ts's alignment reference
        // points assume.
        const [eyeA, eyeB, nose, mouthA, mouthB] = rawPoints;
        const mouth = [mouthA!, mouthB!].sort((a, b) => a.x - b.x);
        const keypoints = [eyeA!, eyeB!, nose!, mouth[0]!, mouth[1]!];

        detections.push({
          box: { x: x1 / scale / videoWidth, y: y1 / scale / videoHeight, width: w / scale / videoWidth, height: h / scale / videoHeight },
          keypoints,
          score,
        });
      }
    }
  }

  return nms(detections);
}

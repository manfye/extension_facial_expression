import * as ort from "onnxruntime-web/webgpu";

// Model: facial_expression_recognition_mobilefacenet_2022july.onnx (OpenCV Zoo, ONNX).
// Expects a 112x112 RGB face crop, NCHW, normalized to ((x/255) - 0.5) / 0.5.
// Outputs raw logits (not softmax) over 7 classes, in this exact order.
const LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"] as const;

const INPUT_SIZE = 112;
const REFERENCE_POINTS = [
  { x: 38.2946, y: 51.6963 }, // left eye
  { x: 73.5318, y: 51.5014 }, // right eye
  { x: 56.0252, y: 71.7366 }, // nose
] as const;
const MODEL_URL = chrome.runtime.getURL("models/facial_expression_recognition_mobilefacenet_2022july.onnx");
const WASM_PATH = chrome.runtime.getURL("ort-wasm/");

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let inferenceBackend: "webgpu" | "wasm" = "wasm";

function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) sessionPromise = createSession();
  return sessionPromise;
}

async function createSession(): Promise<ort.InferenceSession> {
  ort.env.wasm.wasmPaths = WASM_PATH;
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter: (options?: { powerPreference?: string }) => Promise<unknown> } }).gpu;
  if (gpu) {
    try {
      const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        const session = await ort.InferenceSession.create(MODEL_URL, {
          executionProviders: ["webgpu", "wasm"],
        });
        inferenceBackend = "webgpu";
        return session;
      }
    } catch (error) {
      console.warn("[inference] WebGPU unavailable; falling back to WASM", error);
    }
  }
  inferenceBackend = "wasm";
  return ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
}

export async function warmupExpressionModel(): Promise<"webgpu" | "wasm"> {
  await getSession();
  return inferenceBackend;
}

export function getInferenceBackend(): "webgpu" | "wasm" {
  return inferenceBackend;
}

// onnxruntime-web's InferenceSession.run() is not reentrant — calling it again before
// a prior call resolves throws "Session already started" and wedges the pipeline. The
// offscreen loop classifies every face in a frame concurrently via Promise.all (see
// src/offscreen/index.ts) for crop/preprocessing throughput, so the actual run() calls
// must be serialized here behind a queue while everything else stays concurrent.
let runQueue: Promise<unknown> = Promise.resolve();
const preprocessCanvases: OffscreenCanvas[] = [];

function acquireCanvas(): OffscreenCanvas {
  return preprocessCanvases.pop() ?? new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
}

function releaseCanvas(canvas: OffscreenCanvas): void {
  preprocessCanvases.push(canvas);
}

function runSession(
  session: ort.InferenceSession,
  feeds: Record<string, ort.Tensor>,
): Promise<ort.InferenceSession.ReturnType> {
  const result = runQueue.then(() => session.run(feeds));
  runQueue = result.catch(() => {});
  return result;
}

/**
 * Crops `faceRect` out of `frame`, resizes it to the model's 112x112 input, and
 * returns the predicted expression label + softmax-normalized confidence.
 *
 * Uses the detector's eye and nose keypoints for a landmark-based affine alignment,
 * with a crop+resize fallback when keypoints are unavailable.
 */
export async function classifyExpression(
  frame: ImageBitmap | HTMLVideoElement,
  faceRect: { x: number; y: number; width: number; height: number },
  keypoints: { x: number; y: number }[] = [],
): Promise<{ label: string; confidence: number }> {
  const canvas = acquireCanvas();
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  const eyePoints = keypoints.slice(0, 2).sort((a, b) => a.x - b.x);
  const alignmentPoints = [...eyePoints, keypoints[2]].filter(
    (point): point is { x: number; y: number } => point !== undefined,
  );
  const sourcePoints = alignmentPoints.map((point) => ({
    x: point.x * ("videoWidth" in frame ? frame.videoWidth : frame.width),
    y: point.y * ("videoHeight" in frame ? frame.videoHeight : frame.height),
  }));
  const transform = sourcePoints.length === 3 ? affineTransform(sourcePoints, REFERENCE_POINTS) : null;
  if (transform) {
    ctx.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
    ctx.drawImage(frame, 0, 0);
  } else {
    ctx.drawImage(frame, faceRect.x, faceRect.y, faceRect.width, faceRect.height, 0, 0, INPUT_SIZE, INPUT_SIZE);
  }
  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

  const chw = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const plane = INPUT_SIZE * INPUT_SIZE;
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] ?? 0;
    const g = data[i * 4 + 1] ?? 0;
    const b = data[i * 4 + 2] ?? 0;
    chw[i] = (r / 255 - 0.5) / 0.5;
    chw[plane + i] = (g / 255 - 0.5) / 0.5;
    chw[plane * 2 + i] = (b / 255 - 0.5) / 0.5;
  }
  releaseCanvas(canvas);

  const session = await getSession();
  const inputName = session.inputNames[0];
  if (!inputName) throw new Error("Model has no declared input");
  const tensor = new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await runSession(session, { [inputName]: tensor });
  const outputName = session.outputNames[0];
  if (!outputName) throw new Error("Model has no declared output");
  const logits = outputs[outputName]?.data as Float32Array;

  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if ((probs[i] ?? 0) > (probs[bestIdx] ?? 0)) bestIdx = i;
  }

  return { label: LABELS[bestIdx] ?? "neutral", confidence: probs[bestIdx] ?? 0 };
}

function affineTransform(
  source: readonly { x: number; y: number }[],
  target: readonly { x: number; y: number }[],
): { a: number; b: number; c: number; d: number; e: number; f: number } | null {
  const [s0, s1, s2] = source;
  const [t0, t1, t2] = target;
  if (!s0 || !s1 || !s2 || !t0 || !t1 || !t2) return null;
  const det = s0.x * (s1.y - s2.y) + s1.x * (s2.y - s0.y) + s2.x * (s0.y - s1.y);
  if (Math.abs(det) < 0.001) return null;
  const solve = (v0: number, v1: number, v2: number): [number, number, number] => [
    (v0 * (s1.y - s2.y) + v1 * (s2.y - s0.y) + v2 * (s0.y - s1.y)) / det,
    (s0.x * (v1 - v2) + s1.x * (v2 - v0) + s2.x * (v0 - v1)) / det,
    (s0.x * (s1.y * v2 - s2.y * v1) + s1.x * (s2.y * v0 - s0.y * v2) + s2.x * (s0.y * v1 - s1.y * v0)) / det,
  ];
  const [a, c, e] = solve(t0.x, t1.x, t2.x);
  const [b, d, f] = solve(t0.y, t1.y, t2.y);
  return { a, b, c, d, e, f };
}

function softmax(logits: Float32Array): Float32Array {
  const max = Math.max(...logits);
  const exps = Float32Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return Float32Array.from(exps, (v) => v / sum);
}

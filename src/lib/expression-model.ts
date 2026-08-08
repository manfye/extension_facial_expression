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
const REFERENCE_FIVE_POINTS = [
  { x: 38.2946, y: 51.6963 }, // left eye
  { x: 73.5318, y: 51.5014 }, // right eye
  { x: 56.0252, y: 71.7366 }, // nose
  { x: 41.5493, y: 92.3655 }, // left mouth corner
  { x: 70.7299, y: 92.2041 }, // right mouth corner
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
        // Note: NOT enableGraphCapture — it requires every input/output to be a
        // pre-registered GPU buffer via IO binding. classifyExpression below feeds
        // plain JS-backed ort.Tensor inputs instead, which graph capture doesn't
        // accept; the failure doesn't surface at session-create time (this call
        // succeeds either way) but on every session.run() after, as "External
        // buffer must be provided for input/output index 0 when enableGraphCapture
        // is true" — which looked like (and was handled as) a fatal per-tick error,
        // silently killing detection on the very first inference of every session.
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
  withDebug = false,
): Promise<{ label: string; confidence: number; logits: Float32Array; debugDataUrl?: string }> {
  const canvas = acquireCanvas();
  const ctx = canvas.getContext("2d", { willReadFrequently: true } as unknown as CanvasRenderingContext2DSettings);
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  const eyePoints = keypoints.slice(0, 2).sort((a, b) => a.x - b.x);
  const alignmentPoints = [...eyePoints, keypoints[2], keypoints[3], keypoints[4]].filter(
    (point): point is { x: number; y: number } => point !== undefined,
  );
  const sourcePoints = alignmentPoints.map((point) => ({
    x: point.x * ("videoWidth" in frame ? frame.videoWidth : frame.width),
    y: point.y * ("videoHeight" in frame ? frame.videoHeight : frame.height),
  }));
  const transform = sourcePoints.length >= 5
    ? affineLeastSquares(sourcePoints.slice(0, 5), REFERENCE_FIVE_POINTS)
    : sourcePoints.length === 3
      ? affineTransform(sourcePoints, REFERENCE_POINTS)
      : null;
  if (transform) {
    ctx.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
    ctx.drawImage(frame, 0, 0);
  } else {
    const padW = faceRect.width * 0.25;
    const padH = faceRect.height * 0.25;
    const frameW = "videoWidth" in frame ? frame.videoWidth : frame.width;
    const frameH = "videoHeight" in frame ? frame.videoHeight : frame.height;
    const ex = Math.max(0, faceRect.x - padW / 2);
    const ey = Math.max(0, faceRect.y - padH / 2);
    const ew = Math.min(frameW - ex, faceRect.width + padW);
    const eh = Math.min(frameH - ey, faceRect.height + padH);
    ctx.drawImage(frame, ex, ey, ew, eh, 0, 0, INPUT_SIZE, INPUT_SIZE);
  }
  let debugDataUrl: string | undefined;
  if (withDebug) {
    try {
      const blob = await (canvas as unknown as { convertToBlob: (opts: { type: string }) => Promise<Blob> }).convertToBlob({ type: "image/png" });
      debugDataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as string);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
      });
    } catch (_e) {
      void _e;
    }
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
  const output = outputs[outputName];
  if (!output) throw new Error("Model returned no output tensor");
  const logits = (await output.getData()) as Float32Array;

  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if ((probs[i] ?? 0) > (probs[bestIdx] ?? 0)) bestIdx = i;
  }

  return { label: LABELS[bestIdx] ?? "neutral", confidence: probs[bestIdx] ?? 0, logits: new Float32Array(logits), debugDataUrl };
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

// Fit an affine map to all five landmarks using least squares. Unlike a
// three-point solve, this averages small landmark errors and keeps the mouth
// in the expected location when the head is rotated or the eyes are noisy.
function affineLeastSquares(
  source: readonly { x: number; y: number }[],
  target: readonly { x: number; y: number }[],
): { a: number; b: number; c: number; d: number; e: number; f: number } | null {
  if (source.length !== target.length || source.length < 3) return null;
  const sums = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const bx = [0, 0, 0];
  const by = [0, 0, 0];
  for (let i = 0; i < source.length; i++) {
    const s = source[i];
    const t = target[i];
    if (!s || !t) return null;
    const row = [s.x, s.y, 1];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) sums[r * 3 + c] = (sums[r * 3 + c] ?? 0) + row[r]! * row[c]!;
      bx[r] = (bx[r] ?? 0) + row[r]! * t.x;
      by[r] = (by[r] ?? 0) + row[r]! * t.y;
    }
  }
  const solve = (rhs: number[]): [number, number, number] | null => {
    const m = [
      [sums[0]!, sums[1]!, sums[2]!, rhs[0]!],
      [sums[3]!, sums[4]!, sums[5]!, rhs[1]!],
      [sums[6]!, sums[7]!, sums[8]!, rhs[2]!],
    ];
    for (let col = 0; col < 3; col++) {
      let pivot = col;
      for (let row = col + 1; row < 3; row++) if (Math.abs(m[row]![col]!) > Math.abs(m[pivot]![col]!)) pivot = row;
      if (Math.abs(m[pivot]![col]!) < 1e-6) return null;
      [m[col], m[pivot]] = [m[pivot]!, m[col]!];
      const scale = m[col]![col]!;
      const pivotRow = m[col]!;
      for (let j = col; j < 4; j++) pivotRow[j] = pivotRow[j]! / scale;
      for (let row = 0; row < 3; row++) {
        if (row === col) continue;
        const factor = m[row]![col]!;
        const currentRow = m[row]!;
        for (let j = col; j < 4; j++) currentRow[j] = currentRow[j]! - factor * pivotRow[j]!;
      }
    }
    return [m[0]![3]!, m[1]![3]!, m[2]![3]!];
  };
  const x = solve(bx);
  const y = solve(by);
  if (!x || !y) return null;
  return { a: x[0], c: x[1], e: x[2], b: y[0], d: y[1], f: y[2] };
}

function softmax(logits: Float32Array): Float32Array {
  const max = Math.max(...logits);
  const exps = Float32Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return Float32Array.from(exps, (v) => v / sum);
}

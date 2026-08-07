import * as ort from "onnxruntime-web/wasm";

// Lazy, on-demand face embedding for re-identification (SFace).
// Only loaded when IoU is ambiguous or a track reappears after a gap — not every frame.
// Model: face_recognition_sface_2021dec.onnx (OpenCV Zoo, 128-D, SFace) — 112x112 BGR, (x-127.5)/128
// Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
const MODEL_URL = chrome.runtime.getURL("models/face_recognition_sface_2021dec.onnx");
const WASM_PATH = chrome.runtime.getURL("ort-wasm/");
const INPUT_SIZE = 112;

const REFERENCE_FIVE_POINTS = [
  { x: 38.2946, y: 51.6963 },
  { x: 73.5318, y: 51.5014 },
  { x: 56.0252, y: 71.7366 },
  { x: 41.5493, y: 92.3655 },
  { x: 70.7299, y: 92.2041 },
] as const;

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let warnedMissing = false;

function getSession(): Promise<ort.InferenceSession> | null {
  // Respect battery/memory: caller decides whether to call at all. Here we just lazy-load.
  if (!sessionPromise) {
    ort.env.wasm.wasmPaths = WASM_PATH;
    sessionPromise = ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }).catch((e) => {
      if (!warnedMissing) {
        console.warn("[face-id] SFace model missing — run: curl -L -o public/models/face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", e);
        warnedMissing = true;
      }
      // keep rejected so next call will retry and again warn, but don't throw synchronously
      const p = Promise.reject(e);
      // allow retry after failure
      sessionPromise = null;
      return p;
    });
  }
  return sessionPromise;
}

export async function hasFaceIdModel(): Promise<boolean> {
  try {
    const s = getSession();
    if (!s) return false;
    await s;
    return true;
  } catch {
    return false;
  }
}

// Reuse affine helpers from expression-model (duplicated to keep this module self-contained for lazy import)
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

let idCanvas: OffscreenCanvas | null = null;

export async function getFaceEmbedding(
  frame: HTMLVideoElement | ImageBitmap,
  faceRect: { x: number; y: number; width: number; height: number },
  keypoints: { x: number; y: number }[] = [],
): Promise<Float32Array | null> {
  const session = getSession();
  if (!session) return null;
  let ortSession: ort.InferenceSession;
  try {
    ortSession = await session;
  } catch {
    return null;
  }

  idCanvas ??= new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const canvas = idCanvas;
  const ctx = canvas.getContext("2d") as OffscreenCanvasRenderingContext2D | null;
  if (!ctx) return null;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);

  const eyePoints = keypoints.slice(0, 2).sort((a, b) => a.x - b.x);
  const alignmentPoints = [...eyePoints, keypoints[2], keypoints[3], keypoints[4]].filter(
    (p): p is { x: number; y: number } => p !== undefined,
  );
  const sourcePoints = alignmentPoints.map((p) => ({
    x: p.x * ("videoWidth" in frame ? frame.videoWidth : frame.width),
    y: p.y * ("videoHeight" in frame ? frame.videoHeight : frame.height),
  }));
  const transform = sourcePoints.length >= 5 ? affineLeastSquares(sourcePoints.slice(0, 5), REFERENCE_FIVE_POINTS) : null;
  if (transform) {
    ctx.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
    ctx.drawImage(frame as unknown as CanvasImageSource, 0, 0);
  } else {
    // Fallback: expanded box like expression-model
    const padW = faceRect.width * 0.25;
    const padH = faceRect.height * 0.25;
    const frameW = "videoWidth" in frame ? frame.videoWidth : frame.width;
    const frameH = "videoHeight" in frame ? frame.videoHeight : frame.height;
    const ex = Math.max(0, faceRect.x - padW / 2);
    const ey = Math.max(0, faceRect.y - padH / 2);
    const ew = Math.min(frameW - ex, faceRect.width + padW);
    const eh = Math.min(frameH - ey, faceRect.height + padH);
    ctx.drawImage(frame as unknown as CanvasImageSource, ex, ey, ew, eh, 0, 0, INPUT_SIZE, INPUT_SIZE);
  }

  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const chw = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const plane = INPUT_SIZE * INPUT_SIZE;
  // SFace: BGR, (x - 127.5) / 128
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] ?? 0;
    const g = data[i * 4 + 1] ?? 0;
    const b = data[i * 4 + 2] ?? 0;
    chw[i] = (b - 127.5) / 128;
    chw[plane + i] = (g - 127.5) / 128;
    chw[plane * 2 + i] = (r - 127.5) / 128;
  }

  const inputName = ortSession.inputNames[0];
  if (!inputName) return null;
  const tensor = new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await ortSession.run({ [inputName]: tensor });
  const outputName = ortSession.outputNames[0];
  if (!outputName) return null;
  const out = outputs[outputName];
  if (!out) return null;
  const emb = (await out.getData()) as Float32Array;
  // L2 normalize (SFace is already normalized but ensure)
  let norm = 0;
  for (let i = 0; i < emb.length; i++) norm += (emb[i] ?? 0) * (emb[i] ?? 0);
  norm = Math.sqrt(norm);
  if (norm > 1e-6) {
    for (let i = 0; i < emb.length; i++) emb[i] = (emb[i] ?? 0) / norm;
  }
  return emb;
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) dot += (a[i] ?? 0) * (b[i] ?? 0);
  return dot; // already L2 normalized
}

import * as ort from "onnxruntime-web";

// Model: facial_expression_recognition_mobilefacenet_2022july.onnx (OpenCV Zoo, ONNX).
// Expects a 112x112 RGB face crop, NCHW, normalized to ((x/255) - 0.5) / 0.5.
// Outputs raw logits (not softmax) over 7 classes, in this exact order.
const LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"] as const;

const INPUT_SIZE = 112;
const MODEL_URL = chrome.runtime.getURL("models/facial_expression_recognition_mobilefacenet_2022july.onnx");
const WASM_PATH = chrome.runtime.getURL("ort-wasm/");

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    ort.env.wasm.wasmPaths = WASM_PATH;
    sessionPromise = ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
  }
  return sessionPromise;
}

// onnxruntime-web's InferenceSession.run() is not reentrant — calling it again before
// a prior call resolves throws "Session already started" and wedges the pipeline. The
// offscreen loop classifies every face in a frame concurrently via Promise.all (see
// src/offscreen/index.ts) for crop/preprocessing throughput, so the actual run() calls
// must be serialized here behind a queue while everything else stays concurrent.
let runQueue: Promise<unknown> = Promise.resolve();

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
 * NOTE: this does a plain crop+resize, not the landmark-based affine alignment the
 * reference implementation uses — acceptable for a first pass, but expect lower
 * accuracy on rotated/off-angle faces than the reference model achieves.
 */
export async function classifyExpression(
  frame: ImageBitmap | HTMLVideoElement,
  faceRect: { x: number; y: number; width: number; height: number },
): Promise<{ label: string; confidence: number }> {
  const canvas = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.drawImage(
    frame,
    faceRect.x,
    faceRect.y,
    faceRect.width,
    faceRect.height,
    0,
    0,
    INPUT_SIZE,
    INPUT_SIZE,
  );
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

function softmax(logits: Float32Array): Float32Array {
  const max = Math.max(...logits);
  const exps = Float32Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return Float32Array.from(exps, (v) => v / sum);
}

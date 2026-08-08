import * as ort from "onnxruntime-web/webgpu";

// Temporal head: 6×7 raw logits (6 frames, 7 classes inc. surprised) → 6 logits product
// Model: public/models/expression_sequence_head.onnx  gru32 Conv1d 7→8 k3 + GRU32 → FC6 30K
// Input [1,6,7] float32, output [1,6] float32. Keep 7-in including surprised as feature.
const SEQUENCE_MODEL_URL = chrome.runtime.getURL("models/expression_sequence_head.onnx");
const WASM_PATH = chrome.runtime.getURL("ort-wasm/");

let sequenceSessionPromise: Promise<ort.InferenceSession> | null = null;
let sequenceRunQueue: Promise<unknown> = Promise.resolve();

function getSequenceSession(): Promise<ort.InferenceSession> {
  if (!sequenceSessionPromise) sequenceSessionPromise = createSequenceSession();
  return sequenceSessionPromise;
}

async function createSequenceSession(): Promise<ort.InferenceSession> {
  ort.env.wasm.wasmPaths = WASM_PATH;
  // Reuse same backend selection as expression-model.ts — try WebGPU then WASM
  const gpu = (navigator as unknown as { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
  if (gpu) {
    try {
      const adapter = await (gpu as { requestAdapter: (o?: unknown) => Promise<unknown> }).requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        return ort.InferenceSession.create(SEQUENCE_MODEL_URL, { executionProviders: ["webgpu", "wasm"] });
      }
    } catch {}
  }
  return ort.InferenceSession.create(SEQUENCE_MODEL_URL, { executionProviders: ["wasm"] });
}

export async function warmupSequenceModel(): Promise<void> {
  await getSequenceSession();
}

function runSequenceSession(session: ort.InferenceSession, feeds: Record<string, ort.Tensor>): Promise<ort.InferenceSession.ReturnType> {
  const result = sequenceRunQueue.then(() => session.run(feeds));
  sequenceRunQueue = result.catch(() => {});
  return result;
}

// Product labels 6-class (no surprised output)
export const SEQUENCE_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"] as const;

// Run temporal head on 6×7 logits (flat 42). Returns 6 logits.
export async function runSequenceHead(logits6x7: Float32Array): Promise<Float32Array> {
  if (logits6x7.length !== 42) throw new Error(`sequence head expects 42 floats (6×7), got ${logits6x7.length}`);
  const session = await getSequenceSession();
  const inputName = session.inputNames[0];
  if (!inputName) throw new Error("sequence model has no input");
  // Model expects [1,6,7]
  const tensor = new ort.Tensor("float32", logits6x7, [1, 6, 7]);
  const outputs = await runSequenceSession(session, { [inputName]: tensor });
  const outputName = session.outputNames[0];
  if (!outputName) throw new Error("sequence model has no output");
  const out = outputs[outputName];
  if (!out) throw new Error("sequence model no output");
  const data = (await out.getData()) as Float32Array;
  return data; // 6
}

export function sequenceLogitsToLabel(logits6: Float32Array): { label: string; confidence: number } {
  // softmax to get confidence
  const max = Math.max(...logits6);
  const exps = Float32Array.from(logits6, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  let bestIdx = 0;
  for (let i = 1; i < exps.length; i++) if ((exps[i] ?? 0) > (exps[bestIdx] ?? 0)) bestIdx = i;
  const confidence = (exps[bestIdx] ?? 0) / sum;
  return { label: SEQUENCE_LABELS[bestIdx] ?? "neutral", confidence };
}

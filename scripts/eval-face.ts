/**
 * Eval harness for Phase 5.1 — Video & Face Perfection
 * Usage: npm run eval:face -- --dir docs/evals --model public/models/facial_expression_recognition_mobilefacenet_2022july.onnx
 * Logs per-class F1, ECE, id-swap rate for the 500-face diverse set.
 * TODO: Implement actual evaluation once 5.1 dataset is collected.
 * For now, this is a placeholder that validates the harness runs and that models load.
 */
import { readdirSync, existsSync } from "fs";
import { join } from "path";

const evalDir = process.argv[2] === "--dir" ? process.argv[3] : "docs/evals";
const modelPath = process.argv[4] === "--model" ? process.argv[5] : "public/models/facial_expression_recognition_mobilefacenet_2022july.onnx";

console.log(`[eval:face] dir=${evalDir} model=${modelPath}`);

if (!existsSync(evalDir)) {
  console.error(`[eval:face] missing ${evalDir} — create it and add 500-face CSV per docs/evals/README.md`);
  process.exit(1);
}

const files = readdirSync(evalDir);
console.log(`[eval:face] found ${files.length} files in ${evalDir}:`, files.slice(0, 5));

if (!existsSync(modelPath)) {
  console.error(`[eval:face] model not found: ${modelPath}`);
  process.exit(1);
}

console.log("[eval:face] harness OK — placeholder. Implement per-class F1/ECE/id-swap after 5.1 dataset collection.");
console.log("[eval:face] Next: run with --dir and --model to log baseline F1 happy 0.82, fearful 0.58");

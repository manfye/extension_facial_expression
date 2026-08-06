import { defineManifest } from "@crxjs/vite-plugin";
import pkg from "./package.json";

export default defineManifest({
  manifest_version: 3,
  name: "Facial Expression Overlay",
  description:
    "Continuously detects faces in the current tab and overlays each one with its detected expression, using on-device ML (MediaPipe + ONNX Runtime Web).",
  version: pkg.version,
  action: {
    default_popup: "src/popup/index.html",
  },
  background: {
    service_worker: "src/background/index.ts",
    type: "module",
  },
  content_scripts: [
    {
      matches: ["<all_urls>"],
      js: ["src/content/index.ts"],
      run_at: "document_idle",
    },
  ],
  permissions: ["tabCapture", "offscreen", "storage", "scripting", "activeTab"],
  host_permissions: ["<all_urls>"],
  // MV3's default extension_pages CSP is "script-src 'self'; object-src 'self';" — it does
  // NOT include 'wasm-unsafe-eval' unless declared explicitly. Without it, WebAssembly.instantiate
  // itself is blocked in the offscreen document, breaking both onnxruntime-web and MediaPipe's wasm.
  content_security_policy: {
    extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self';",
  },
  web_accessible_resources: [
    {
      resources: ["models/*", "ort-wasm/*", "mediapipe-wasm/*"],
      matches: ["<all_urls>"],
    },
  ],
});

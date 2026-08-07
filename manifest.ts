import { defineManifest } from "@crxjs/vite-plugin";
import pkg from "./package.json";

export default defineManifest({
  manifest_version: 3,
  name: "Countenance",
  // Chrome Web Store hard-caps manifest description at 132 chars — this rejects the upload
  // outright if exceeded, not just truncates, so keep any future edit under that.
  description:
    "Countenance overlays live facial-expression cues on your calls and interviews — 100% on-device ML, nothing leaves your browser.",
  version: pkg.version,
  icons: {
    "16": "icons/icon16.png",
    "48": "icons/icon48.png",
    "128": "icons/icon128.png",
  },
  action: {
    default_popup: "src/popup/index.html",
    default_icon: {
      "16": "icons/icon16.png",
      "48": "icons/icon48.png",
      "128": "icons/icon128.png",
    },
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
  // itself is blocked in the offscreen document, breaking onnxruntime-web's wasm backend.
  content_security_policy: {
    extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self';",
  },
  web_accessible_resources: [
    {
      resources: ["models/*", "ort-wasm/*"],
      matches: ["<all_urls>"],
    },
  ],
});

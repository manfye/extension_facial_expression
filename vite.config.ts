import { crx } from "@crxjs/vite-plugin";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";
import manifest from "./manifest";

export default defineConfig({
  plugins: [
    crx({ manifest }),
    // onnxruntime-web loads its .wasm runtime at request time via a plain URL
    // (ort.env.wasm.wasmPaths), so it must ship as a static asset, not a bundled import.
    //
    // MediaPipe's FilesetResolver must be self-hosted too, and not just as a matter of
    // preference: FilesetResolver injects a classic <script> tag to load its JS glue code,
    // which MV3's default script-src 'self' CSP blocks outright if pointed at a CDN.
    viteStaticCopy({
      targets: [
        // The threaded/JSEP wasm variant dynamically imports a companion .mjs glue
        // module at runtime alongside its .wasm binary — both must ship together,
        // not just the .wasm, or ort.env.wasm.wasmPaths resolution fails at runtime.
        { src: "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.{wasm,mjs}", dest: "ort-wasm" },
        { src: "node_modules/@mediapipe/tasks-vision/wasm/*", dest: "mediapipe-wasm" },
      ],
    }),
  ],
  // onnxruntime-web and MediaPipe ship their own WASM/worker assets;
  // let Vite copy them as-is instead of trying to bundle them.
  optimizeDeps: {
    exclude: ["onnxruntime-web", "@mediapipe/tasks-vision"],
  },
  build: {
    target: "esnext",
    rollupOptions: {
      input: {
        offscreen: "src/offscreen/index.html",
        history: "src/history/index.html",
      },
    },
  },
});

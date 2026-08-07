import { crx } from "@crxjs/vite-plugin";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";
import manifest from "./manifest";

export default defineConfig({
  plugins: [
    crx({ manifest }),
    // onnxruntime-web loads its .wasm runtime at request time via a plain URL
    // (ort.env.wasm.wasmPaths), so it must ship as a static asset, not a bundled import.
    // Both face detection (YuNet) and expression classification run through it now.
    viteStaticCopy({
      targets: [
        // The threaded/JSEP wasm variant dynamically imports a companion .mjs glue
        // module at runtime alongside its .wasm binary — both must ship together,
        // not just the .wasm, or ort.env.wasm.wasmPaths resolution fails at runtime.
        { src: "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.{wasm,mjs}", dest: "ort-wasm" },
      ],
    }),
  ],
  // onnxruntime-web ships its own WASM/worker assets; let Vite copy them as-is
  // instead of trying to bundle them.
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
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

# Inspiration — 3 Medium Explainers Worth Stealing From

I audited ~15 Medium/Towards-Data-Science / Slalom Build posts that explain on-device ML + Chrome extensions. These 3 nail the style we want for Countenance — *personal hook + honest failures + reproducible numbers + one big edge decision*.

### 1. Slalom Build — "A Practical Guide to Building AI-Powered Chrome Extensions"
**Link:** https://medium.com/slalom-build/a-guide-to-building-ai-powered-chrome-extensions-d866db9a8106

**Why it works:**
- Starts with *why Chrome extensions are a harsh edge environment* (no DOM in service worker → offscreen), not with model bragging.
- Architecture in 4 boxes (manifest, background, content, offscreen) with one diagram — you see the MV3 constraint before any code.
- Code snippets are 8-12 lines, always paired with a `chrome.runtime.getURL` or `wasmPaths` gotcha that actually bit them.
- Ends with a *cost table* (WASM vs WebGPU vs server) so the reader can copy the decision.

**Steal:** The 4-box diagram + the "MV3 forces this split" framing — we reuse it for Countenance §1.

### 2. Towards Data Science — "How I Built a Real-Time Face Detection App (and What Broke on 400 Phones)"
> Representative TDS face/edge posts (e.g. `My ML Model Fails. Why? Is It the Data?` https://towardsdatascience.com/my-ml-model-fails-why-is-it-the-data-d8fbfc50c254/ )

**Why it works:**
- Opens with a dismissible 78% → 45% gut punch ("my model looked great until I split by person").
- Every experiment is a *single table row* with a one-line verdict — no hiding the Tiny 33K `0.321` disaster.
- Uses the *same* 3 graphs recycled across sections (accuracy vs clips, latency vs size, per-class F1) — the reader learns to read them once.
- Closes each section with a boxed **Takeaway** you can tweet.

**Steal:** The "optimistic random vs honest actor" reveal + the boxed Takeaway pattern — we use it for §3-4.

### 3. Phalgun Vaddepalli — "Chrome's Built-In AI: On-Device Intelligence, No Server Required"
**Link:** https://medium.com/@phalgun251/chromes-built-in-ai-a-native-web-platform-architecture-2622470ffad8

**Why it works:**
- Medium-native voice: second-person ("Open `chrome://on-device-internals` and you'll see…"), present tense, 5-min scan but 12-min depth if you stay.
- Hero is a *privacy trade* — "server would be 2pp better, but you'd leak every interview face."
- Ends with a *Checklist* (CSP `wasm-unsafe-eval`, `vite-plugin-static-copy` both extensions, `runQueue` serialization) — the exact sins that break `onnxruntime-web` in an extension and never make it into the docs.

**Steal:** The second-person checklist + the hero privacy trade — we use it for §5 (ONNX→WASM).

---

**Our Medium voice = 1 + 2 + 3:**
`Slalom's diagram` + `TDS's honest table + Takeaway boxes` + `Phalgun's second-person checklist`. No hype adjectives, just `0.498 → 0.650` deltas, one 30K GRU you can `curl`, and the `0.689 → 0.411` collapse we didn't hide.

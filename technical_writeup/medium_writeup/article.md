# I Built a Chrome Extension That Reads Faces Live—On-Device, No Server

### A local model can detect up to eight visible faces in one captured tab, keep their tracks separate, and place an expression cue over each one.

**Countenance — 察言观色 (chá yán guān sè)** — “observe words, watch countenance.” It is a 2,000-year-old idiom about paying attention not only to what someone says, but also to their expression.

By using a modern ML model, I made the idea literal: a meeting companion that watches countenance so you can watch the words.

> **TL;DR:** Countenance overlays six product expressions on a video call—100% on-device. Frozen YuNet 640 + MobileFaceNet 4.6M + a tiny `6×7→6` GRU32 head lifts the actor-independent sequence result to **65.5%**, compared with **45.6%** for the frozen single-frame baseline. The head is about **30 KB** and measured **0.03 ms p95** in the head-only evaluation harness. All training uses `uv`; all browser inference uses `onnxruntime-web` WASM.

```text
Training: real video → six frames → frozen MobileFaceNet → GRU32 → ONNX

Chrome: tab capture → offscreen inference → face tracker → overlay + local history
```

Code and release: [github.com/manfye/extension_facial_expression](https://github.com/manfye/extension_facial_expression/releases/tag/v0.1.19)

![Countenance edge inference architecture](../assets/countenance-edge-on-device.png)

*The architecture image is an illustration. The exact model contracts live in the repository.*

![Eight-person animated expression overlay](../video_for_gif/countenance-8-person-animated-labels.gif)

*A cropped runtime recording showing several independent face tracks and labels.*

You join a call. The other person smiles—but is it polite or real? Countenance puts a `happy 91%` badge above their head, in real time, without a single frame leaving your laptop.

That sentence got me into this project for three months.

Countenance means face, but also composure. The name comes from 察言观色: in a conversation, you do not only listen to *what* someone says; you also notice *how* their face changes. I wanted to see whether that signal could live inside the browser without sending every meeting frame to a server.

This is a technical demo, not a claim that a model can read someone’s mind. The output is a probabilistic visual cue. It does not know intent, sincerity, consent, or what a person is actually feeling.

## The training pipeline

The first decision was not to train a huge model from scratch. I started with an existing face detector and expression backbone, then trained the smallest temporal component that could make use of multiple frames.

The training path is:

```text
CREMA-D video clip
        │ sample six frames
        ▼
YuNet 640 face detection + five landmarks
        │ affine alignment
        ▼
112×112 face crop
        │ frozen MobileFaceNet
        ▼
six frames × seven raw logits
        │
        ▼
Conv1d 7→8 → GRU32 → FC6
        │
        ▼
six product expression logits
```

Each clip becomes a tensor with this shape:

```text
X: N × 6 × 7
y: N
```

The seven MobileFaceNet logits are kept in this fixed order:

```text
[angry, disgust, fearful, happy, neutral, sad, surprised]
```

The temporal head receives all seven values as features, but its output is six-class:

```text
[angry, disgust, fearful, happy, neutral, sad]
```

That distinction is important. `surprised` remains useful information for the temporal model, but the product head must not silently turn it into `neutral` or expose it as an unsupported product label. Low-confidence output becomes `uncertain` in the extension.

## The result changed when I changed the split

The main experiment uses **7,442 CREMA-D clips** from **91 actors**. The headline number depends heavily on how the validation set is built.

![Evaluation results: random, actor-independent, and synthetic splits](assets/table-evaluation-results.png)

*Evaluation comparison. The actor-independent result is the primary product result; the random split is an ablation.*

The 78.4% result looked great at first. Then I split by actor.

The same person’s face should not appear in both training and validation if I want to know whether the model generalizes to a new person. Once the split became actor-independent, the result dropped to 65.5%.

That drop was useful. It replaced a flattering number with a more honest experiment.

![Accuracy versus clip count](assets/accuracy_vs_clips.png)

![Actor-independent versus random split](assets/actor_vs_random.png)

> **The lesson:** a random split can measure whether the model remembers people. An actor split is closer to measuring whether it learned a reusable temporal signal.

## Why not train the whole model?

I tried.

FER2013 gave me a large grayscale dataset, so I trained small CNNs from scratch and combined it with CREMA-D. The result was worse than freezing the pretrained MobileFaceNet backbone.

![Training comparison: frozen, scratch, and fine-tuned heads](assets/table-training-comparison.png)

*The training comparison. Fine-tuning changes the final mapping while keeping the 4.6M-parameter backbone frozen.*

![Fine-tuning versus scratch training](assets/single_ft_vs_scratch.png)

The useful move was much smaller than I expected: keep the 4.6M-parameter representation frozen and adjust only the final mapping. A 230- or 454-parameter head could improve the single-frame result without retraining the face representation.

## The temporal head is tiny on purpose

The selected temporal head is:

```text
Conv1d 7→8, kernel 3 → GRU32 → FC6
```

It is approximately **30 KB**, compared with roughly **104 KB** for the LSTM64 alternative. In the evaluation harness, the GRU32 head measured **0.02 ms p50**, **0.03 ms p95**, and about **144k sequences per second**.

Those are temporal-head measurements, not complete browser-loop measurements. The full extension still spends time on tab capture, frame conversion, YuNet detection, face alignment, rendering, and storage. I am calling this out because “0.03 ms inference” can sound like the whole application is free.

![Head size versus latency](assets/latency_vs_size.png)

The larger LSTM did not justify its size on the actor-independent split. The attention head was smaller but less accurate. GRU32 became the practical edge choice: enough capacity to use six frames, small enough to ship alongside a browser extension.

![Head size and augmentation comparison](assets/head_shrink.png)

Temporal augmentation also failed in an instructive way. Dropout, noise, and frame shuffling sounded sensible, but the recorded actor-split comparisons became worse. The final GRU32 path does not use those augmentations.

## A shape-compatible mistake that broke the model

After fine-tuning the single head to emit six product logits, I tried to feed those six values into the old seven-input temporal head by appending a zero.

The tensor shape was technically correct. The meaning was not.

```text
Fine-tuned single head: 7 → 32 → 6
Old temporal head:      6×7 → 6
Naive input:            six logits + one zero
```

The actor-split sequence result collapsed from **0.707 to 0.399**. The old temporal head had learned a distribution with seven meaningful features; a padded zero was not a neutral replacement for `surprised`.

The proper fix was to regenerate six-feature sequences and retrain a six-input temporal head:

```text
7 logits → fine-tuned 7→32→6 head
        → six frames × six logits
        → retrained GRU32 6×6→6 head
```

That recovered **65.0% actor-independent accuracy**. The fine-tuned six-input models are kept as alternative artifacts; the primary runtime path remains the frozen-backbone `7-in` temporal head.

![Fine-tuned temporal pipeline](assets/ft_temporal_pipeline.png)

![Synthetic versus real logits](assets/synthetic_vs_real.png)

> **A model contract includes feature meaning, not only tensor shape.**

## The Chrome extension pipeline

The model is only half of the project. The other half is getting it to run inside a Manifest V3 extension.

```text
Current tab
  chrome.tabCapture.getMediaStreamId()
          │
          ▼
Offscreen document
  getUserMedia({ audio: false })
  YuNet 640 → aligned face crops → MobileFaceNet
  FaceTracker → six-frame cache → temporal head
          │ expression-results
          ▼
Background service worker
  relay messages + store local session events
          │
          ├──► Content script: transparent canvas overlay
          ├──► Popup: start/stop/settings
          └──► History: local session timeline
```

The service worker coordinates the extension, but it is not the place to run the inference loop. It has no normal DOM or canvas environment, so the capture and ONNX work live in the offscreen document.

Three browser details caused the most trouble:

1. **YuNet only accepts `640×640`.** Every frame is letterboxed before the detector sees it.
2. **WASM needs the right packaging.** The build ships both `ort-wasm-simd-threaded.wasm` and its `.mjs` loader. The manifest CSP includes `wasm-unsafe-eval`.
3. **ONNX sessions are not re-entrant.** Face crops can be prepared concurrently with `Promise.all`, but `session.run()` calls are serialized through a queue.

## Eight faces, separate tracks

The demo recording shows a tiled tab with eight visible people. The runtime treats them as separate tracks rather than producing one expression for the whole frame.

For each `FaceTracker.id`, the extension maintains:

- smoothed box coordinates with EMA `0.3`;
- up to nine recent labels;
- a six-frame sequence of raw logits;
- a hash cache to skip duplicate temporal runs when the face is static;
- EMA `0.15` over temporal outputs;
- a confidence gate and a `1,200 ms` hold before a displayed label changes.

Face crops can be prepared concurrently. The ONNX session itself stays serialized. This keeps the work safe while allowing several faces from the same captured tab to move through the pipeline together.

The overlay has three modes:

- `label`: box, confidence, and stable per-track color;
- `emoji`: a compact badge;
- `animated`: expression-specific visual effects such as tears, steam, confetti, sweat tremble, and a small disgust puff.

The overlay canvas is non-interactive and respects reduced-motion preferences. `uncertain` does not create particles. The animation is a presentation layer on top of the model output, not another classifier.

![Per-class F1](assets/per_class_f1.png)

The model is better at some categories than others. `happy` is easier than `sad` and `fearful` in the current CREMA-D experiment. That is why I prefer showing confidence and `uncertain` rather than presenting every label as a fact.

## On-device means the frames stay local

During detection, frames live in the offscreen document and are discarded after inference. The extension stores only local session events for its history view: label, confidence, local track id, timestamp, and tab title.

There is no audio pipeline, analytics endpoint, or server upload. The local track id is spatial bookkeeping, not a biometric identity, and it resets when a face leaves the view or a session ends.

The full privacy boundary is documented in [`PRIVACY.md`](../../PRIVACY.md).

## Run it yourself

```sh
git clone https://github.com/manfye/extension_facial_expression
cd extension_facial_expression
npm install

# Fetch the runtime models described in public/models/README.md.
npm run typecheck
npm run lint
npm test
npm run build
```

Then load `dist/` as an unpacked extension from `chrome://extensions`.

For the temporal experiment:

```sh
cd model_training
uv sync

uv run python prepare_data.py \
  --dataset crema \
  --raw_dir ./data/crema-mp4 \
  --out ./data/logits_6x7.npz \
  --use_detector --pad 0.35 --min_face 18

uv run python train_sequence_head.py \
  --data ./data/logits_6x7.npz \
  --out ./out/sequence_head.onnx \
  --epochs 30 --head gru32 --actor_split

uv run python eval.py \
  --data ./data/logits_6x7.npz \
  --head ./out/sequence_head.onnx
```

The raw video dataset is intentionally not committed. The repository keeps the training scripts, evaluation CSV/JSON, graphs, runtime source, and model instructions. The evidence map is in [`technical_writeup/EVIDENCE.md`](../EVIDENCE.md), and the full technical index is in [`technical_writeup/README.md`](../README.md).

## What I am sharing

This project is not a finished claim about emotion recognition. It is a working browser experiment showing the complete path:

```text
real video
  → face detection
  → aligned crops
  → frozen image model
  → temporal training
  → ONNX export
  → WASM inference in Chrome
  → local multi-face overlay
```

The interesting part was not getting a label to appear once. It was making the training contract, browser runtime, temporal smoothing, multi-face tracking, privacy boundary, and limitations agree with one another.

That is Countenance: a small local model, a Chrome extension, and a visible experiment that stays on the machine where it runs.

— Code: MIT. Zoo model sources and licenses are documented in [`public/models/README.md`](../../public/models/README.md).

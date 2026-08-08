# Countenance — technical writeup

> Evidence-first architecture and experiment notes for the Countenance MV3 Chrome extension, inspected from the repository as of 2026-08-08.

These two Imagen-generated pages are the primary visual overview. They are intentionally illustrative; the exact contracts, measurements, and caveats below come from the checked-in source, evaluation artifacts, and model files. For a precise block diagram, see [`assets/architecture.svg`](assets/architecture.svg).

| Training the temporal head | Edge / on-device inference |
| --- | --- |
| ![Countenance training infographic](assets/countenance-training-temporal-head.png) | ![Countenance edge inference infographic](assets/countenance-edge-on-device.png) |
| Real video → six frames → frozen MobileFaceNet → GRU32 → ONNX | Chrome tab capture → offscreen inference → tracker → overlay + local history |

## Executive summary

Countenance is an on-device meeting companion. It captures the active browser tab, detects faces, aligns each face, classifies expression, stabilizes the result over time, and paints a non-interactive canvas overlay back into the tab. No video, audio, frames, landmarks, embeddings, or expression labels are sent to a server.

The current runtime path is:

```text
tabCapture / desktop fallback
  → offscreen USER_MEDIA document
  → YuNet 640 face + five landmarks
  → affine-aligned 112×112 crop
  → frozen MobileFaceNet → seven raw logits
  → FaceTracker + six-frame temporal head (7-in, 6-out)
  → content-script canvas overlay
```

The primary experiment is a real-video CREMA-D run with an actor-independent 80/20 split. The frozen single-frame baseline reaches `0.456` clip accuracy on the validation actors; the selected `gru32` temporal head reaches `0.655`, a `+0.199` absolute gain. The `0.784` random-split result is retained as an optimistic ablation, not the product claim.

The product emotion policy is deliberate:

- MobileFaceNet remains a seven-logit base model in the order `angry, disgust, fearful, happy, neutral, sad, surprised`.
- The temporal head consumes `6×7` logits but emits six product classes: `angry, disgust, fearful, happy, neutral, sad`.
- `surprised` is an input feature only. The current offscreen path normalizes a single-frame `surprised` prediction to `uncertain`; the temporal head never emits it.

## 1. Runtime architecture

### MV3 context split

| Context | Responsibility | Evidence |
| --- | --- | --- |
| Background service worker | Starts/stops capture, owns active session state, relays results, serializes session-event writes | `src/background/index.ts` |
| Offscreen document | Opens the captured stream, runs detection/classification/tracking, owns the bounded inference loop | `src/offscreen/index.ts` |
| Content script | Draws the full-viewport, `pointer-events:none` canvas overlay and optional debug keypoints | `src/content/index.ts` |
| Popup | Start/stop, permission flow, overlay style, threshold, battery saver, retention, live status | `src/popup/index.ts` and `src/popup/index.html` |
| History page | Lists sessions, renders expression timelines/chips, exports JSON/CSV, deletes data | `src/history/index.ts` and `src/history/index.html` |

The service worker uses `chrome.storage.session` for active tab/session/backend state because MV3 workers may be evicted. Session summaries and change events use `chrome.storage.local`. The offscreen document relays session events through the worker because `chrome.storage` is unavailable there at runtime.

### Per-frame inference

1. The user starts detection from the popup. The background worker requests a `tabCapture` stream ID; if that fails, the current code can fall back to `desktopCapture`.
2. The worker creates an offscreen document with the `USER_MEDIA` reason. The offscreen document calls `getUserMedia({ audio: false, video: ... })` and plays the stream in a hidden video element.
3. `detectFaces()` letterboxes the source into the fixed YuNet input shape `[1,3,640,640]`, runs the ONNX model, decodes the three stride maps, and applies score filtering plus NMS. The output is a normalized box and five landmarks per face.
4. `classifyExpression()` uses five-point affine least-squares alignment where possible. Otherwise it falls back to a padded crop; the current runtime fallback is `25%` padding. The crop becomes RGB NCHW `112×112` with `((x/255)-0.5)/0.5` normalization.
5. MobileFaceNet returns raw seven-class logits. Its `run()` calls are serialized because `onnxruntime-web` sessions are not re-entrant; face crop/preprocessing work can still be prepared concurrently.
6. A classification cache refreshes labels on a slower cadence than detection when a face is visually unchanged. `FaceTracker` performs globally optimal IoU assignment, box EMA smoothing (`0.3`), a nine-label history, two-stable-tick confirmation, and a `1200 ms` label hold. SFace is used only for ambiguous re-acquisition when available and allowed by device memory/battery settings.
7. Once a track has six logits, the runtime flattens the sliding `6×7` window and runs `expression_sequence_head.onnx`. The sequence output is EMA-smoothed (`0.15`), confidence-gated, and debounced again with a two-tick/`1200 ms` hold before it can replace the tracker label.
8. The background worker forwards `expression-results` to the content script. Only expression changes are appended to the session log; uncertain labels are not recorded.

### Runtime model contracts

| Model | Input | Output | Current use |
| --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | `[1,3,640,640]` letterboxed frame | raw YuNet maps → box + five landmarks | wired in `src/lib/face-detector-model.ts` |
| `facial_expression_recognition_mobilefacenet_2022july.onnx` | `[1,3,112,112]` RGB crop | seven raw logits | wired in `src/lib/expression-model.ts` |
| `expression_sequence_head.onnx` | `[batch,6,7]` | `[batch,6]` product logits | wired in `src/lib/expression-sequence-model.ts` and `src/offscreen/index.ts` |
| `single_ft_head.onnx` | `[batch,7]` | `[batch,6]` | experiment artifact, not referenced by the current runtime |
| `temporal_ft_6x6.onnx` | `[batch,6,6]` | `[batch,6]` | experiment artifact, not referenced by the current runtime |

The public legacy sequence model is currently a single-file `29,832`-byte ONNX model. The source checkpoint is also kept under `model_training/2026-08-08/model_checkpoint/` with external-data variants for comparison.

## 2. Offline experiment design

### Data

| Source | Use | Evidence-backed status |
| --- | --- | --- |
| CREMA-D | Main temporal experiment; `7,442` clips, six labels, `91` actor ids | Prepared logits exist at `model_training/data/logits_6x7.npz` |
| FER2013 | Joint fine-tuning of a tiny post-logit head; grayscale images are replicated to three channels | `docs/evals/single_ft_crema_fer.json` |
| Synthetic logits | Harness sanity checks only | Reaches `1.000` sequence accuracy and is explicitly not a product estimate |
| DFEW | Intended in-the-wild follow-up | Requires dataset access; not part of this run |

The main tensor is `X: N×6×7`: six sampled frames per clip and seven frozen MobileFaceNet logits per frame. Labels `y` are in the six-class product range `0–5`. CREMA-D has no `surprised` target, so no surprise output is synthesized.

The preparation path mirrors runtime preprocessing: six evenly sampled frames, YuNet detection, affine alignment to the 112×112 reference points, MobileFaceNet inference, then NPZ storage of logits, labels, quality values, and actor metadata.

### Evaluation protocol

The main comparison is deliberately ordered as single-frame baseline first, temporal head second:

- frame-level argmax over the first six logits;
- clip-level last-frame logits;
- clip-level mean-logit aggregation;
- clip-level majority vote;
- temporal head over the full six-frame sequence.

The primary split is actor-independent: `72` actors for training and `19` unseen actors for validation (`1,558` validation clips, seed `0`). The random 80/20 split is retained only to show leakage/optimism. The harness records accuracy, per-class precision/recall/F1, confusion matrices, ECE, head latency, throughput, class counts, missing-label warnings, and the reported fallback-rate field.

## 3. Results

### Primary result — actor-independent CREMA-D

Numbers below are from `model_training/2026-08-08/out/eval.json` and `docs/evals/results/eval.csv`.

| Method | Accuracy | Happy F1 | Neutral F1 | ECE | Head p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All sampled frames | `0.402` | `0.720` | `0.401` | `0.4633` | — |
| Last-frame baseline | `0.456` | `0.844` | `0.456` | `0.4169` | — |
| Mean-logit baseline | `0.444` | `0.829` | `0.436` | `0.4094` | — |
| Majority vote | `0.453` | `0.823` | `0.457` | `0.4094` | — |
| **`gru32` temporal head** | **`0.655`** | **`0.909`** | **`0.601`** | **`0.0687`** | **`0.03 ms`** |

The head-only benchmark also reports approximately `0.02 ms` p50 and `144,503` sequences/s. This is not an end-to-end browser latency measurement; YuNet, crop/alignment, serialized MobileFaceNet calls, messaging, and drawing are outside that number.

### Random split — useful, but optimistic

The same 7,442-clip data reaches `0.784` sequence accuracy versus `0.435` last-frame accuracy on a random split. Its `0.09 ms` p95 and `0.0376` ECE are valid for that split, but actor overlap makes it unsuitable as the primary generalization claim. The generated visual and this writeup keep this result visually secondary for that reason.

### Model-size experiment

The head-shrink ledger compares recurrent and attention variants under the actor split:

| Head | Total | Accuracy | Happy F1 | Neutral F1 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LSTM64 | `106 KB` | `0.651` | `0.898` | `0.607` | `0.22 ms` |
| **GRU32** | **`30 KB`** | **`0.647–0.655`** | **`0.909–0.919`** | `0.565–0.601` | **`0.03–0.05 ms`** |
| Attention | `14.6 KB` | `0.573` | `0.876` | `0.491` | `0.02 ms` |

The small run-to-run discrepancy in the GRU row comes from the checked-in evaluation artifacts (`head_shrink_augment.json` versus the primary `eval.json`). The decision is unchanged: GRU32 is the best compact trade-off and preserves the 7-in feature contract.

### Fine-tuning and scratch branches

The single-frame experiments answer a different question: can a tiny head improve the frozen base model, and does training a small image model from scratch help?

| Branch | Best reported accuracy | Conclusion |
| --- | ---: | --- |
| Frozen MobileFaceNet, joint eval | `0.442` | baseline |
| Scratch Tiny, 33K params | `0.321` | underfits |
| Scratch Large, 478K params | `0.394` | better scratch model, still below frozen |
| FT linear 7→6 | `0.489` | useful post-logit remap |
| FT MLP 7→16→6 | `0.498` | strong small-head improvement |
| FT MLP 7→32→6 | `0.502` | best reported single-head result |

The FT temporal branch must be retrained with a compatible `6×6` temporal input. Naively padding a six-class FT output into the original seven-input temporal head caused a collapse; the retrained `temporal_ft_6x6.onnx` recovers `0.650` actor-split accuracy. It remains an alternative artifact, not the current runtime default, because the original 7-in GRU32 head is slightly better on the primary run and uses the frozen-logit contract directly.

### What not to claim

- Synthetic `1.000` sequence accuracy validates wiring, not real-world performance.
- Random-split `0.784` is an ablation, not the primary product number.
- Head latency is not full pipeline latency.
- `fallback_rate: 0.0` in the current eval output is a reported harness field; `eval.py` defaults it to zero when per-clip face statistics are not available. It is not independent proof that every frame used a detector-aligned crop.

## 4. Product decision

The current default is the original frozen-base temporal route:

```text
MobileFaceNet 7 logits
  → six-frame window [6,7]
  → Conv1d 7→8, kernel 3
  → GRU32
  → FC6
  → confidence gate + EMA + hold/debounce
```

Why this route wins:

1. It is the best actor-independent sequence result currently recorded (`0.655`).
2. It is approximately `30 KB`, comfortably below the `<50 KB` temporal-head target.
3. It retains the seventh base-model logit as a feature without exposing `surprised` to users.
4. It is already wired into `src/offscreen/index.ts`, including six-frame warm-up, sliding cache, output smoothing, and fallback behavior on sequence-head failure.

## 5. Reproduction

All model-training commands use `uv`; do not substitute `pip` for the project workflow.

```sh
cd model_training
uv sync

# Prepare real six-frame logits from the detector + frozen classifier.
uv run python prepare_data.py \
  --dataset crema \
  --raw_dir ./data/crema-mp4 \
  --out ./data/logits_6x7.npz \
  --use_detector --pad 0.35 --min_face 18

# Train the compact actor-independent temporal head.
uv run python train_sequence_head.py \
  --data ./data/logits_6x7.npz \
  --out ./out/sequence_head.onnx \
  --epochs 30 --head gru32 --actor_split

# Evaluate single-frame baselines first, then the temporal head.
uv run python eval.py \
  --data ./data/logits_6x7.npz \
  --head ./out/sequence_head.onnx \
  --out ./out/eval.json \
  --csv ../docs/evals/results/eval.csv

# Build the extension from the repository root after copying the selected model.
cp ./out/sequence_head.onnx ../public/models/expression_sequence_head.onnx
cd ..
npm run typecheck
npm run lint
npm test
npm run build
```

The checked-in artifacts already provide a reproducible evidence trail without requiring the raw video dataset: `docs/evals/results/eval.csv`, `docs/evals/results/2026-08-08-6class-7442.json`, `docs/evals/head_shrink_augment.csv`, `docs/evals/single_ft_crema_fer.csv`, and `docs/evals/temporal_ft_6x6.csv`.

## 6. Known gaps and next experiments

These are repository-grounded follow-ups, not assumed fixes:

- The training writeup recommends `pad 0.35` for deployment, but the current TypeScript crop fallback still uses `0.25`; align and re-evaluate before claiming the deployment setting.
- The current eval harness reports head metrics and does not measure complete browser p50/p95, effective FPS, CPU, memory, or battery impact.
- The available fine-tuned single/temporal models are not selected by the runtime model loader. Integrating them requires a deliberate contract change, not just copying files.
- DFEW or other actor-independent in-the-wild data is needed before making interview-grade claims beyond CREMA-D.
- True identity persistence is not guaranteed. Track ids are spatially continuous; SFace is only an on-demand re-acquisition aid.
- Audio/tone analysis is not implemented. The capture path explicitly uses `audio:false`.
- Compatibility entries for `surprised` remain in some UI maps/history constants, even though the current offscreen product path normalizes it away. Clean-up should preserve the base seven-logit model contract while removing user-facing ambiguity.

## 7. Source map

- Runtime orchestration: `src/background/index.ts`, `src/offscreen/index.ts`
- Model wrappers: `src/lib/face-detector-model.ts`, `src/lib/expression-model.ts`, `src/lib/expression-sequence-model.ts`
- Stabilization/re-identification: `src/lib/face-tracker.ts`, `src/lib/face-id-model.ts`
- Product surface: `src/content/index.ts`, `src/popup/index.ts`, `src/history/index.ts`
- Training/evaluation: `model_training/prepare_data.py`, `model_training/train_sequence_head.py`, `model_training/eval.py`, `model_training/train_single_ft.py`
- Evaluation artifacts: `docs/evals/`
- Privacy boundary: `PRIVACY.md`
- Project contract and gotchas: `AGENTS.md`, `CLAUDE.md`

# Countenance v0.1.19 — Release Notes

**Date:** 2026-08-08 · **Tag:** `v0.1.19` · **Built from:** `a213720` + temporal/FT/FE fixes

## Highlights in this release

- **Temporal head shipped** — sliding window `6×7` `stride 1` + hash cache + `EMA 0.15` + gate + `1200ms hold` / `2-frame stable` debouncing. No more per-tick flicker (fixed `57 switches / 57s` purple trajectories).
- **6-class product** — `surprised` normalized to `uncertain` at source (kept only as 7th input feature for `6×7→6` GRU32). History never shows `surprised` chips.
- **On-device FT** — tiny `7→32→6` head `454p 5.5K` (`0.442→0.502` on joint FER 25k + CREMA 7442) + retrained `temporal_ft_6x6` `19K` `6×6→6` `0.650 actor` (fixes `0.689→0.411` collapse when padded).
- **Overlay polish** — `animated` is default (`settings.ts` `DEFAULT="animated"` + first-frame fix), `sad` improvised (halo + cloud + eye welling + trail + splash), `fearful` keeps `!` tremble (`450ms` purple), `uncertain` has no animation in `animated`.
- **Tab-switch fix** — `ensureContentScript` ping + `chrome.scripting.executeScript` lazy re-inject on `extension reload` / `optional_host_permissions`; `expression-results` forwarding retries once before surfacing `Overlay not reachable — reload`.
- **Dist is self-contained** — `expression_sequence_head.onnx` fixed to single-file `29K` (no external `.data`), `dist/models/` ships `4.6M + 227K + 29K + 7K + 19K`.

## Metrics (real video, actor-independent)

| Split | Single frame | Single last | Temporal gru32 (<50KB) | Δ |
|-------|-------------|-------------|------------------------|---|
| Random 1,489 | 0.379 | 0.435 | **0.784** lstm64 104KB | +34.9pp (optimistic) |
| **Actor 1,558** | **0.402** | **0.456** | **0.655** gru32 30K | **+19.9pp** (ship) |

FT single: `frozen 0.442 → FT mlp32 0.502 (+6pp)` on `26,891/6,494` joint. See `technical_writeup/README.md` for full ledger + 8 graphs.

## Install (friends, no Store yet)

1. Download `countenance-v0.1.19.zip` below, unzip.
2. Chrome → `chrome://extensions` → `Developer mode` ON → `Load unpacked` → select the **unzipped `dist` folder** (`manifest.json` inside).
3. Open YouTube / Meet / Zoom tab → popup → `Start detection`.

## Contents of the zip

`manifest.json` `0.1.19`, `assets/`, `models/` (self-contained), `ort-wasm/` (both `.wasm+.mjs`), `icons/`, `src/`. No extra `curl` needed — `public/models/README.md` is only for rebuilding.

## Full changelog from v0.1.0

- `src/offscreen` sliding window + cache + EMA + gate + debounce (`temporalState`)
- `src/lib/expression-sequence-model.ts` new, `classifyExpression` returns `logits 7`
- `src/lib/face-tracker.ts` `RawDetection.logits`
- `src/content` `animated` particles + `surprised` suppression + `uncertain` no-anim + `sad` improvised + initial `animated`
- `src/background` `ensureContentScript` + retrying forward
- `public/models` `single_ft_head.onnx` + `temporal_ft_6x6.onnx` + single-file `expression_sequence_head.onnx`
- `technical_writeup/` with 8 graphs + `model_training/2026-08-08/model_checkpoint`

## Known & next

- Best `actor 0.655` on CREMA studio clean — to reach `90%` needs DFEW 12k in-the-wild or full backbone LoRA rank-4 with class-weight.
- `npm run typecheck` still has pre-existing `popup.ts` `possibly null` (non-blocking for `vite build`).

## Reproduce

```sh
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python -u model_training/train_single_ft.py --head mlp --hidden 32 --crema_max 7442
npx vite build
```

_100% on-device, no server. 察言观色._

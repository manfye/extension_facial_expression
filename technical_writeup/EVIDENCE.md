# Evidence ledger

This file keeps the writeup honest when the repository contains multiple experiment generations.

## Artifact routing

| Claim | Source of truth | Interpretation |
| --- | --- | --- |
| Runtime uses the temporal head | `src/offscreen/index.ts`, `src/lib/expression-sequence-model.ts` | Confirmed by imports, warm-up, sliding window, and `runSequenceHead()` call |
| Runtime sequence contract | `public/models/expression_sequence_head.onnx` | ONNX inspection: input `[batch,6,7]`, output `[batch,6]` |
| Actor-independent primary result | `model_training/2026-08-08/out/eval.json`, `docs/evals/results/eval.csv` | `1,558` validation clips, `19` actors, sequence accuracy `0.655` |
| Random-split ablation | `docs/evals/results/2026-08-08-6class-7442.json` | `1,489` validation clips, sequence accuracy `0.784`; actor overlap makes it optimistic |
| Compact-head comparison | `docs/evals/head_shrink_augment.json` and `.csv` | GRU32 is the compact Pareto choice; one checked-in result is `0.647`, while primary `eval.json` is `0.655` |
| Fine-tuned single head | `docs/evals/single_ft_crema_fer.json`, `public/models/single_ft_head.onnx` | `7→32→6`, 454 parameters, not wired into the current runtime |
| Fine-tuned temporal alternative | `docs/evals/temporal_ft_6x6.json`, `public/models/temporal_ft_6x6.onnx` | `6×6→6`, `0.650` actor split, not wired into the current runtime |
| Synthetic sanity run | `model_training/2026-08-08/training_model.md`, synthetic logs | Useful for wiring checks only; not a real-video performance estimate |

## Current model-file inspection

The ONNX files in `public/models/` were inspected directly:

```text
expression_sequence_head.onnx : [batch, 6, 7] → [batch, 6]
single_ft_head.onnx            : [batch, 7]    → [batch, 6]
temporal_ft_6x6.onnx           : [batch, 6, 6] → [batch, 6]
```

The public sequence model is a single `29,832`-byte ONNX file. The training checkpoint also contains an external-data form of the legacy model; that form is useful for provenance but is not the runtime file described in the main writeup.

## Caveats that affect interpretation

- The eval harness reports `fallback_rate: 0.0` when clip-level detector statistics are not supplied. Treat this as an artifact field, not a measured universal zero.
- The reported p50/p95 values are temporal-head inference timings, not full browser loop timings.
- The current TypeScript crop fallback uses `25%` padding; the training notes recommend `35%` for deployment. These are not yet the same configuration.
- `surprised` remains in base-model and compatibility maps, but current offscreen output normalizes it to `uncertain` and the temporal head emits six classes only.
- The generated PNG is an artistic overview. Exact labels and tensors are represented by the SVG and tables in `README.md`.
- The two reference-style infographic PNGs are the primary visuals; the earlier simple/cinematic PNGs remain as optional alternates and should not be read as literal UI captures or metric plots.

# 2026-08-08 — Countenance training snapshot

> Keep original **7-in gru32 65.5% actor** — FT single improves single but sequence with FT 6-in 0.650 ≈ original 0.655.

## Best
- **Single FT** 7→32→6 454p 7K: joint 0.502 / single FT 0.491 actor (frozen 0.432) — model_training/2026-08-08/out/single_ft_best.*
- **Temporal original** 7-in gru32 30K: 0.655 actor / 0.784 random — model_training/2026-08-08/model_checkpoint/sequence/sequence_head.onnx
- **Temporal FT** 6×6 19K: 0.650 actor / 0.651 random — model_training/2026-08-08/model_checkpoint/sequence/temporal_ft_6x6.onnx

## Structure
- `model_checkpoint/` — final checkpoint (backbone, sequence, single, evals, logits_6x7.npz)
- `out/` — all out artifacts today
- `docs_evals/` — all eval csv/json today
- `scripts/` — all training scripts today
- `caches/` — logits caches (fer, crema)
- `training_model.md` / `CLAUDE.md` — docs today

## Reproduce (uv)
```sh
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/train_single_ft.py --fer_dir ./data/kaggle_FER2013 --crema_dir ./data/crema-mp4 --out ./model_training/2026-08-08/out/single_ft_best.onnx --epochs 30 --head mlp --hidden 32 --crema_max 7442
UV_CACHE_DIR=.tmp-cache uv run --python 3.12 --project model_training python model_training/train_sequence_head.py --data ./model_training/data/logits_6x7.npz --out ./model_training/2026-08-08/model_checkpoint/sequence/sequence_head.onnx --epochs 30 --head gru32 --actor_split
```

#!/usr/bin/env bash
set -e
mkdir -p data
echo "Downloading CREMA-D (4k clips, 6 labels, no form)..."
# CREMA-D via direct zip (hosted by authors)
curl -L -o data/CREMA-D.zip https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/Crema.zip 2>&1 | tail -5 || echo "CREMA-D direct failed — use https://github.com/CheyneyComputerScience/CREMA-D"
echo "Downloading RAVDESS (speech, 8 labels)..."
curl -L -o data/RAVDESS.zip https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip?download=1 2>&1 | tail -5 || echo "RAVDESS direct failed — use https://zenodo.org/record/1188976"
echo "Done. For DFEW (12k, all 7, best) — fill form at https://dfew-dataset.github.io/ and unzip to data/DFEW"
echo "Next: python model_training/prepare_data.py --dataset crema --raw_dir ./data --out ./model_training/data/logits_6x7.npz"

# Degradation-matched augmentation restores fine-grained plant disease classification

Code, data split and results for the paper:

> **Degradation-matched augmentation restores fine-grained plant disease classification:
> a source-grouped, multi-seed study**
>
> Fengrui Dong, Shandong Agricultural University

## What the study shows

Plant disease classifiers reach ~99.7% on curated benchmarks but lose most of that accuracy when
image detail degrades. We test two remedies under a protocol without the two confounds of earlier
work:

1. **Source leakage.** The public validation split of the augmented PlantVillage benchmark is
   derived from the same photographs as training: 11,083 of 17,572 validation images (63.07%)
   share a source with the training set, and in 8 of 38 classes every validation source is present
   in training. We rebuild the split at the level of source photographs
   (47,032 sources; 61,559 / 8,698 / 17,610 images) with no source crossing a split.
2. **Seed count.** Every model is trained with 8 seeds and evaluated on 18 degradation conditions
   with paired tests (Wilcoxon signed-rank across seeds, exact McNemar on predictions).

Test accuracy (%) on the independent split, mean over 8 seeds:

| Condition | Baseline | Center loss (λ=0.003) | SE attention | AugMix | Resolution aug. |
|---|---|---|---|---|---|
| Clean | 99.69 | 99.63 | 99.71 | 99.66 | 99.66 |
| 112×112 | 92.62 | 92.35 | 91.54 | 96.68 | 99.65 |
| 56×56 | 63.63 | 63.20 | 56.84 | 86.46 | 99.38 |
| Blur r=4 | 23.03 | 19.33 | 23.34 | 64.90 | 88.57 |
| Occlusion 0.5 | 93.14 | 86.71 | 93.26 | 92.89 | 91.41 |

Center Loss gives no gain under resolution loss or blur and loses 6.43 points under 50% occlusion
(p = 0.008, worse in 8/8 seeds; Holm-adjusted p = 0.047). SE attention gives no improvement.
Augmentation that matches the degradation is what works: resolution augmentation reaches
clean-level accuracy at 112 and 56 pixels and transfers to Gaussian blur; AugMix gives smaller but
consistent gains. Neither addresses occlusion, and brightness is already handled well by the
baseline.

## Repository layout

```
revision_v3/            code and results for the current paper
  01_build_split.py     source-grouped train/val/test split (writes split_v3.json)
  02_train.py           5 model families, any seed, resumable
  03_evaluate.py        18 degradation conditions, per-image predictions
  04_stats.py           mean±SD, Wilcoxon, exact McNemar, error composition
  05_figures.py         figures and tables used in the paper
  run_core.bat          Windows convenience scripts (baseline/centerloss/augmix × 8 seeds)
  run_extra.bat         SE and resolution augmentation
  run_lambda.bat        Center Loss λ = 0.01 and 0.001 (3 seeds)
  run_eval.bat          evaluation driver
  split_v3.json         the split (paths relative to PLANT_DATA_ROOT)
  split_v3_summary.txt  per-class counts
  results/              accuracy summary, statistics, figures, tables
  manuscript/           manuscript text source and docx/PDF builder
legacy_v1/              code and results of the earlier (v1) study
```

## Environment

- Python 3.10+
- PyTorch with CUDA (tested on 2.6 / cu124)
- timm, torchvision, numpy, scipy, matplotlib, Pillow
- The manuscript builder additionally needs `python-docx` and Microsoft Word (Windows)

```bash
pip install -r requirements.txt
```

## Data

The images are **not** included. Download the augmented Kaggle **New Plant Diseases Dataset**
(derived from PlantVillage):

<https://www.kaggle.com/datasets/emmarex/plantdisease>

Set `PLANT_DATA_ROOT` to the folder containing `train/` and `valid/`:

```bash
export PLANT_DATA_ROOT="/path/to/New Plant Diseases Dataset(Augmented)"
```

Windows:

```powershell
$env:PLANT_DATA_ROOT="E:\path\to\New Plant Diseases Dataset(Augmented)"
```

If unset, the scripts fall back to the path used in the study.

## Reproducing the study

```bash
# 1. grouped split (CPU, a few seconds)
python revision_v3/01_build_split.py

# 2. train (one call per model and seed; resumable, finished runs are skipped)
python revision_v3/02_train.py --model baseline    --seed 42
python revision_v3/02_train.py --model centerloss  --seed 42
python revision_v3/02_train.py --model se          --seed 42
python revision_v3/02_train.py --model augmix      --seed 42
python revision_v3/02_train.py --model resaug      --seed 42

# 3. evaluate all checkpoints (18 conditions, about 50 min for 24 models on an RTX 4060)
python revision_v3/03_evaluate.py

# 4. statistics and figures
python revision_v3/04_stats.py
python revision_v3/05_figures.py
```

Seeds used in the paper: `42, 123, 2024, 7, 2025, 3407, 99, 1234`. Center Loss λ = 0.003 is
trained for all 8 seeds; λ = 0.01 and 0.001 use seeds `42, 123, 2024`:

```bash
python revision_v3/02_train.py --model centerloss --center-weight 0.01 --seed 42 --run-name cl_w0.01_seed42
```

Training one model for 20 epochs takes about 50 minutes on an RTX 4060 Laptop (8 GB); the full
5-model × 8-seed grid takes roughly 35 GPU-hours.

## Outputs

- `revision_v3/results/eval_summary.json` — accuracy per model, seed and condition
- `revision_v3/results/stats.json`, `stats_report.txt` — paired tests and error composition
- `revision_v3/results/figures/*.png` — figures 1–6 of the paper
- `revision_v3/split_v3.json` — split definition. `splits.train`, `splits.val` and `splits.test`
  list images; each entry is the original `<train|valid>/<class>/<file>` path relative to
  `PLANT_DATA_ROOT` (the new test set draws from both original folders by design), and `classes`
  fixes the label order

## Citation

```bibtex
@article{dong2026degaug,
  title={Degradation-matched augmentation restores fine-grained plant disease classification: a source-grouped, multi-seed study},
  author={Dong, Fengrui},
  year={2026},
  note={Manuscript under review}
}
```

## License

MIT License. See `LICENSE`. The dataset is governed by its own license; see the Kaggle page.

## Contact

Fengrui Dong — 2787840694@qq.com — ORCID 0009-0003-2466-3765

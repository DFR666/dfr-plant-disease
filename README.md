# DFR: Fine-Grained Discrimination Failure in Plant Disease Classification

Code and analysis scripts for the paper:

> **Beyond Benchmark Accuracy: Diagnosing and Mitigating Fine-Grained Discrimination Failure in Plant Disease Classification Under Image Degradation**
>
> Fengrui Dong, Shandong Agricultural University

This repository contains training and evaluation code for:

- ResNet18 baseline with cross-entropy
- ResNet18 + Center Loss
- ResNet18 + Squeeze-and-Excitation (SE) attention
- Resolution, Gaussian-blur, brightness, and occlusion degradation tests
- Confusion-matrix and per-class analysis
- Grad-CAM visualizations
- Multi-seed and ablation summaries

## Environment

- Python 3.10+
- PyTorch (CUDA recommended)
- timm
- See `requirements.txt`.

```bash
pip install -r requirements.txt
```

For CUDA, install PyTorch from <https://pytorch.org/get-started/locally/> first.

## Data

This project uses the augmented Kaggle **New Plant Diseases Dataset**, derived from PlantVillage:

<https://www.kaggle.com/datasets/emmarex/plantdisease>

The images are **not** included in this repository. Download the dataset and set `PLANT_DATA_ROOT` to the folder that contains `train/` and `valid/`:

```bash
export PLANT_DATA_ROOT="/path/to/New Plant Diseases Dataset(Augmented)"
```

Windows PowerShell:

```powershell
$env:PLANT_DATA_ROOT="E:\path\to\New Plant Diseases Dataset(Augmented)"
```

Alternatively, edit the fallback path in `dataset.py`.

Expected layout:

```text
New Plant Diseases Dataset(Augmented)/
├─ train/
└─ valid/
```

## Training

Baseline:

```bash
python train_baseline.py
```

Center Loss (weight, seed):

```bash
python train_centerloss.py 0.003 42
```

SE attention:

```bash
python train_se.py
```

The paper uses seeds 42, 123, and 2024. Model checkpoints are saved as `*.pth` and are excluded from version control.

## Evaluation and analysis

```bash
python evaluate_baseline.py
python degradation_test.py
python degradation_confusion_analysis.py
python degradation_curve_extended.py
python compare_degraded.py
python three_way_comparison.py
python occlusion_experiment.py
python multi_seed_summary.py
python ablation_comparison.py
python gradcam_visualization.py
python gradcam_targeted.py
```

Some scripts expect the corresponding `.pth` checkpoints in the project root. Train the models first or adjust the checkpoint paths in the scripts.

## Results

- `*_results.txt`: summary results
- `classification_report_*.txt`: per-class precision, recall, and F1
- `Fig1.png`–`Fig6.png`: figures used in the paper

## Citation

If you use this code, please cite:

```bibtex
@article{dong2026dfr,
  title={Beyond Benchmark Accuracy: Diagnosing and Mitigating Fine-Grained Discrimination Failure in Plant Disease Classification Under Image Degradation},
  author={Dong, Fengrui},
  year={2026},
  note={Manuscript under review}
}
```

## License

MIT License. See `LICENSE`. The dataset is governed by its own license; see the Kaggle page.

## Contact

Fengrui Dong — 2787840694@qq.com

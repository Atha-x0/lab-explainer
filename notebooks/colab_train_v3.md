# Google Colab GPU Guide — Module 2 (Experiments E1–E5)

Run these cells in **Google Colab** (Runtime → Change runtime type → **T4 GPU**).

## 1. Clone repo & install ML dependencies
```python
!git clone https://github.com/Atha-x0/lab-explainer.git
%cd lab-explainer
!pip install -q -r requirements-ml.txt
```

## 2. Mount Google Drive & point to your datasets
*(Store CheXpert-small & CheXphoto in your Google Drive — never commit them to GitHub.)*
```python
from google.colab import drive
drive.mount('/content/drive')

# Adjust paths to match where you extracted CheXpert-v1.0-small and CheXphoto
IMAGE_ROOT = "/content/drive/MyDrive/datasets"
CHEXPERT_TRAIN_CSV = "/content/drive/MyDrive/datasets/CheXpert-v1.0-small/train.csv"
SAVE_DIR = "/content/drive/MyDrive/lab_explainer_checkpoints"
```

## 3. Inspect CSV & create leakage-free patient-wise split (Task 4)
```python
import json
from ml.constants import CHEXPERT_LABEL_COLUMNS
from ml.split import inspect_csv_summary, build_split_manifests

summary = inspect_csv_summary(CHEXPERT_TRAIN_CSV, CHEXPERT_LABEL_COLUMNS)
print(json.dumps(summary, indent=2))

counts = build_split_manifests(
    source_csv=CHEXPERT_TRAIN_CSV,
    out_dir="/content/splits",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42,
)
print("Split counts (frontal only, zero patient overlap):", counts)
```

## 4. Train Baseline DenseNet-121 — Experiment E1 (compare `ignore` vs `positive`)
```bash
python -m ml.train \
  --train-csv /content/splits/train.csv \
  --val-csv /content/splits/val.csv \
  --image-root /content/drive/MyDrive/datasets \
  --out-dir /content/drive/MyDrive/lab_explainer_checkpoints \
  --architecture densenet121 \
  --mode baseline \
  --uncertain-policy ignore \
  --epochs 8 \
  --batch-size 16 \
  --lr 1e-4
```
Run again with `--uncertain-policy positive` to compare uncertain label handling on validation AUROC.

## 5. Train Photo-Robust DenseNet-121 — Experiment E3
```bash
python -m ml.train \
  --train-csv /content/splits/train.csv \
  --val-csv /content/splits/val.csv \
  --image-root /content/drive/MyDrive/datasets \
  --out-dir /content/drive/MyDrive/lab_explainer_checkpoints \
  --architecture densenet121 \
  --mode robust \
  --uncertain-policy ignore \
  --epochs 8 \
  --batch-size 16 \
  --lr 1e-4
```

## 6. Calibrate, tune abstention on val, and freeze test results (E4)
Use `eval.xray_eval.evaluate_predictions` on your saved `*_val_preds.npz` and test predictions (`CheXphoto` for E2/E3, optional `NIH`, and ethics-approved Indian films for E5).
Save the JSON summary report (`save_eval_report`) and record:
- Per-finding + mean AUROC with 95% bootstrap CI
- ECE before & after temperature scaling
- Coverage vs selective error curve
- Sensitivity & specificity on accepted outputs

## 7. Do NOT forget
- Never upload dataset or patient images to free LLM APIs or GitHub.
- Copy only the **frozen** checkpoint (locally or via Hugging Face/Drive) and the small JSON summary metrics into your report.

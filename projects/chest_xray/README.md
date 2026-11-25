# Chest X-ray model evaluation

**Question:** Does transfer learning improve pneumonia-label detection without simply predicting the majority class on every image?

The historical experiment compared a one-layer CNN, an augmented and regularized CNN, and an ImageNet-pretrained ResNet50. The selected model correctly labeled 535 of 624 test images. Its most useful result is the error count: **7 false negatives and 82 false positives**. A high recall value alone obscures that second number.

[Open the executable walkthrough](walkthrough.ipynb) · [Audit code](audit.py) · [Split logic](splits.py) · [Training code](train.py)

![Row-shaded confusion matrices with absolute counts](figures/confusion.png)

| Model | Validation F1 | Test F1 | Test sensitivity | Test specificity | Test ROC AUC |
|---|---:|---:|---:|---:|---:|
| Simple CNN | 0.842 | 0.769 | 1.000 | 0.000 | 0.500 |
| Regularized CNN | 0.970 | 0.870 | 0.964 | 0.581 | 0.942 |
| ResNet50 | **0.973** | **0.896** | **0.982** | **0.650** | **0.950** |

Positive means the dataset label `PNEUMONIA`. The threshold was fixed at 0.5. The simple CNN predicted positive for all 624 images, giving the same decisions as the fit-majority baseline. ResNet50 recovered some specificity while retaining high recall. Its balanced accuracy was 0.816, below its ordinary accuracy of 0.857.

## How the experiment was evaluated

1. Preserve the supplied test partition. From the initial 5,232 training images, exclude training examples whose filename group or bytes overlap the test set, remove conflicting-byte labels and deduplicate identical training files. There were 457 training rows with a test-overlapping filename group; after all exclusions, 4,753 training rows remained.
2. Split those rows by proxy group into 3,776 fit and 977 validation images. Compute class weights from the fit partition only. Decode each image to three channels and resize to 128 × 128 pixels.
3. Use validation loss to keep a frozen or fine-tuned ResNet checkpoint, and validation positive-class F1 to choose among the three final architectures. The frozen validation loss was 0.1436; fine-tuning the last ten layers with batch normalization frozen reduced it to 0.1120.
4. Evaluate with the fixed threshold on the original 624 test images, retaining the supplied class mix (234 normal, 390 pneumonia). Six duplicate test rows were preserved. The evaluation unit is the image, not a verified independent patient.

## Reproduce

From the repository root:

```bash
python -m projects.chest_xray.audit
```

The command uses [row-level reference labels and model probabilities](evidence/test_scores.csv). Filenames have been removed and rows shuffled; the numbers come from the recorded experiment. The script recomputes the confusion matrices, precision, recall, specificity, F1, balanced accuracy and AUC, then compares with the [saved model comparison](evidence/recorded_comparison.json). No radiographs are required for the audit.

To train, obtain the chest X-ray files from the source below and point `--data` at the extracted directory that directly contains `train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL` and `test/PNEUMONIA`. Use a separate Python 3.12 environment:

```bash
python -m pip install -r requirements-neural.txt
python -m projects.chest_xray.train --data data/raw/chest_xray --out outputs/xray_retrain
```

The optional training entry point preserves the architecture and split design, uses local paths and defaults to the installed framework’s numerical precision. It downloads public ResNet weights on first use. The earlier training ran on a T4 using mixed precision; these weights are not bundled, and the refactored training entry point was syntax-checked, not retrained for this release.

## Interpretation and source

Filename groups are an imperfect substitute for patient identity. A single curated cohort cannot establish performance across hospitals, ages, equipment or acquisition protocols. This is an educational evaluation of dataset labels, not a diagnostic tool.

Data: Daniel Kermany, Kang Zhang and Michael Goldbaum (2018), [Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification, version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2), DOI 10.17632/rscbjbr9sj.2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository contains derived predictions and counts, not the source images. [Keras transfer learning guide](https://keras.io/guides/transfer_learning/).

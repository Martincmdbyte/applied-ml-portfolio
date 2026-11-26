# How often did the X-ray models get it wrong?

The first CNN predicted pneumonia for **every image**. It picked up all 390 pneumonia-labeled examples, but also flagged every one of the 234 normal examples. ResNet50 missed **7** pneumonia-labeled images and flagged **82** normal ones. Seeing those counts side by side makes the difference clearer than recall alone.

![Confusion matrices for the three models on 624 test images](figures/confusion.png)

| Model | Validation F1 | Test F1 | Test sensitivity | Test specificity | Test ROC AUC |
|---|---:|---:|---:|---:|---:|
| Simple CNN | 0.842 | 0.769 | 1.000 | 0.000 | 0.500 |
| Regularized CNN | 0.970 | 0.870 | 0.964 | 0.581 | 0.942 |
| ResNet50 | 0.973 | 0.896 | 0.982 | 0.650 | 0.950 |

The three models used the same 0.5 threshold. ResNet50 was chosen by validation F1, before looking at these test results. The original experiment dropped training files with test-overlapping filename groups or bytes, removed conflicting labels, and split the remaining 4,753 images by filename group into 3,776 fit and 977 validation images.

Filenames were only a proxy for patient identity, and the supplied test set still had six duplicate image rows. These are image-level results from a teaching dataset. They don't tell us how the models would do on new patients at another hospital.

## Run the comparison

Start with [the notebook](walkthrough.ipynb), or use this command from the repository root:

```sh
python -m projects.chest_xray.audit
```

[audit.py](audit.py) reads the 624 [saved score rows](evidence/test_scores.csv), rebuilds the confusion matrices and checks the numbers against the original run. There are no X-rays or filenames in that table.

To train from scratch, install `requirements-neural.txt` in a separate Python 3.12 environment. Point the training script at an extracted folder with `train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL`, and `test/PNEUMONIA`:

```sh
python -m projects.chest_xray.train --data data/raw/chest_xray --out outputs/xray_retrain
```

The original training ran on a Colab T4. This version checks the saved predictions; it doesn't include or retrain the weights by default.

Data: Daniel Kermany, Kang Zhang and Michael Goldbaum, [Labeled OCT and Chest X-Ray Images for Classification, version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2) (2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project began as the Dataquest CNN capstone.

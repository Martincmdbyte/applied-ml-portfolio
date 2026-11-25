# Applied Machine Learning Portfolio

**Martin Hinneh Ahiakwao · Engineering Physics**

How do you know whether a model or a pattern deserves your confidence? These three projects approach that question from different directions: errors in medical images, duplicate text in NLP, and duplicate hours in traffic measurements. Each project has a short report, an executable walkthrough, a figure and an offline way to check its main finding.

| Project | Main decision | Result |
|---|---|---|
| [01 · Chest X-ray model evaluation](projects/chest_xray/README.md) | Choose among three CNNs on validation F1; examine both kinds of test error. | ResNet50 detected 383/390 pneumonia-labeled images but flagged 82/234 normal images. |
| [02 · Disaster-tweet classification](projects/disaster_tweets/README.md) | Keep matching messages together; compare a text-only baseline with neural models. | On 1,497 labeled holdout messages, DistilBERT F1 was **0.805**, versus **0.716** for TF-IDF logistic regression. |
| [03 · When does westbound I-94 get busy?](projects/i94_traffic/README.md) | Define the unit as an observed hour; compare rush-hour patterns and weather. | The weekday 16:00 mean was **6,241 vehicles/hour** at one station. Three weather descriptions with unusually high means had only 1–6 observed hours each. |

![Test confusion matrices for the three chest X-ray models](projects/chest_xray/figures/confusion.png)

Read the [image study](projects/chest_xray/README.md) first. The simple CNN catches every positive because it calls *every* image positive. The side-by-side comparison shows what an accuracy number alone would hide.

## Run the portfolio

From the repository root, using Python 3.12:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_portfolio.py
python -m unittest discover -s tests -v
```

The three reports write PNG charts and JSON metrics under `outputs/`. After dependency installation they run on CPU with no network access, dataset download, account or model weights. GitHub also renders the linked notebooks and their saved outputs without installation. To edit and run the notebooks locally, install JupyterLab in the same environment (`python -m pip install jupyterlab`) and start `python -m jupyterlab` from this folder.

## What is reproduced?

| Project | Included and checked offline | Full-data option |
|---|---|---|
| X-rays | Recompute all three models’ test metrics from 624 rows of saved probabilities and reference labels. | A separate TensorFlow training script accepts the source image folders. |
| Disaster tweets | Verify the winning model’s F1 from its confusion matrix; run the TF-IDF pipeline on fictional messages. | The same baseline and an optional six-model training comparison accept the competition’s labeled CSV. |
| I-94 | Rebuild the published hour-of-day plot from recorded aggregate values; test how repeated timestamps affect means. | Recompute the tables and weather adjustment from the UCI download. |

Developed from data science projects completed while studying with Dataquest. These are portfolio adaptations, with new code and documentation prepared with AI assistance. The full-data training results are historical. The lightweight checks described above were run for this release. Each project links its data source and distinguishes saved results from a new run.

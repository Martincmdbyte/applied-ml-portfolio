# Disaster-tweet classification

**Question:** Once exact duplicates and conflicting labels are removed, does a pretrained language model distinguish disaster-related messages better than a simple word-based classifier?

On the labeled holdout, DistilBERT achieved **F1 0.805**, compared with **0.716** for TF-IDF logistic regression. The model classified 496 of 637 disaster-labeled messages correctly; it missed 141 and flagged 100 non-disaster messages. This is classification of an annotated topic, not verification that a reported event happened.

[Open the executable walkthrough](walkthrough.ipynb) · [CPU baseline](baseline.py) · [Neural comparison](train_networks.py) · [Saved score table](evidence/model_comparison.csv)

![Model comparison showing validation and labeled holdout F1](figures/model_comparison.png)

| Model | Validation F1 | Labeled holdout F1 |
|---|---:|---:|
| Majority class | 0.000 | 0.000 |
| TF-IDF + logistic regression | 0.758 | 0.716 |
| Pooled embeddings | 0.735 | 0.727 |
| Dense network | 0.761 | 0.733 |
| Bidirectional LSTM | 0.727 | 0.721 |
| DistilBERT | **0.791** | **0.805** |

The majority baseline has zero positive-class F1 because the most common fit label is non-disaster. It still classified about 57% of the holdout correctly. The F1 comparison gives a more useful account of disaster-topic detection.

## Design

- Start from 7,613 labeled records. Normalize case, HTML entities and whitespace to form exact-text keys. Remove all 56 rows belonging to the 18 contradictory-label keys; keep one row per remaining key. This leaves 7,483 distinct consistent messages.
- Stratify the split: 4,489 fit, 1,497 validation, 1,497 labeled holdout. Learn the TF-IDF vocabulary only from fit text. ID, keyword and location are not predictors. The pretrained tokenizer gets raw text.
- Select the model using validation disaster-class F1. Reconstruct its labeled holdout from **760 true negatives, 100 false positives, 141 false negatives and 496 true positives**. The separate 3,263-row competition test file has no labels in this work; no leaderboard score is claimed.

## Reproduce

```bash
# From the repository root, with requirements.txt installed
python -m projects.disaster_tweets.report
python -m projects.disaster_tweets.baseline
```

The first command checks the historical winner’s metrics from its [confusion counts](evidence/holdout_counts.json). The other model scores are preserved as the four-decimal aggregate values reported at the time, not independently recomputed predictions. The second command trains a new baseline on 51 original fictional messages, including deliberate duplicates. Its score is a pipeline check, not evidence about real disasters.

To rerun the baseline on the real data, obtain `train.csv` from [Natural Language Processing with Disaster Tweets, Kaggle](https://www.kaggle.com/competitions/nlp-getting-started/data). Place it in a local folder and run:

```bash
python -m projects.disaster_tweets.baseline --csv data/raw/disaster_tweets/train.csv --out outputs/tweet_full
```

For the neural comparison use a separate Python 3.12 environment with `requirements-neural.txt`, then run `python -m projects.disaster_tweets.train_networks --csv data/raw/disaster_tweets/train.csv`. A GPU is recommended. First use downloads [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased). The original run used TensorFlow 2.21.0, tf-keras 2.21.0 and Transformers 4.57.6. The optional refactor was syntax-checked; the full neural comparison was not retrained in this release. No competition texts, IDs, weights or submissions are included.

## What the split does and does not test

“Flood” can describe literal floodwater, an inbox or an emotional reaction. A word-based classifier can miss that distinction. The sample comparison supports better held-out performance for DistilBERT; it does not prove precisely which cues each model used. Normalizing exact messages cannot prevent related events, paraphrases or authors appearing on both sides. A stronger follow-up would hold out entire events or a later time period.

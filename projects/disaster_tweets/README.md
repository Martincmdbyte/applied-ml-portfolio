# Classifying disaster tweets

A simple TF-IDF classifier scored **0.716 F1** on the labeled holdout. DistilBERT reached **0.805**. It caught 496 of the 637 messages labeled as disaster-related, missed 141, and flagged 100 messages labeled as unrelated. The label tells us what a tweet is about; it doesn't verify whether an event happened.

![Validation and holdout F1 for six models](figures/model_comparison.png)

| Model | Validation F1 | Labeled holdout F1 |
|---|---:|---:|
| Majority class | 0.000 | 0.000 |
| TF-IDF + logistic regression | 0.758 | 0.716 |
| Pooled embeddings | 0.735 | 0.727 |
| Dense network | 0.761 | 0.733 |
| Bidirectional LSTM | 0.727 | 0.721 |
| DistilBERT | 0.791 | 0.805 |

The most common training label was “not a disaster.” A model that always picked it got about 57% accuracy while catching zero disaster tweets. That's why the comparison uses F1 for the disaster class.

## What went into the split

The run started with 7,613 labeled rows. It compared messages after normalizing case, whitespace and HTML entities, dropped the 56 rows where matching text had conflicting labels, and kept one copy of each remaining message. That left 4,489 fit, 1,497 validation, and 1,497 holdout rows. The word vocabulary was learned from the fit set only.

This avoids exact-text overlap. It doesn't guarantee that paraphrases or tweets about the same event landed in the same split. The competition's separate test file had no labels here, so the results above are from the labeled holdout.

## Try it

Open [the notebook](walkthrough.ipynb) or run from the repository root:

```sh
python -m projects.disaster_tweets.report
python -m projects.disaster_tweets.baseline
```

The first command checks the winner's score from the [saved confusion matrix](evidence/holdout_counts.json). The second runs the baseline on fictional messages. To use the real data, get `train.csv` from [Kaggle's Natural Language Processing with Disaster Tweets competition](https://www.kaggle.com/competitions/nlp-getting-started/data) and set `MESSAGE_CSV` near the top of [baseline.py](baseline.py).

[train_networks.py](train_networks.py) has its own `MESSAGE_CSV` setting for the optional neural comparison. It needs a separate Python 3.12 environment with `requirements-neural.txt` and downloads pretrained DistilBERT weights on first use. The historical model comparison came from the Dataquest NLP capstone; it was not retrained for this version.

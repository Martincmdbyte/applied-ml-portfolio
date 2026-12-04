# Disaster tweets, version 2: error bars on the holdout scores

Version 2 sits beside the original comparison, which is unchanged. It answers one question: **with 1,497 holdout tweets, how much do the holdout F1 estimates vary under resampling?**

This version was developed with AI assistance.

## How it works

Only the saved summary numbers are used, with no tweets. Each model's four confusion counts are rebuilt from its saved holdout precision and recall (637 disaster tweets out of 1,497). For DistilBERT the rebuilt counts match the saved confusion matrix exactly, and every model's rebuilt counts give its saved accuracy. A bootstrap then redraws 1,497 tweets from those counts 5,000 times and recomputes F1 each time.

## Results

| Model | Holdout F1 | 95% interval | Difference from TF-IDF (95% interval) |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 0.716 | 0.686 to 0.745 | baseline |
| Pooled embeddings | 0.727 | 0.697 to 0.754 | −0.031 to +0.051 |
| Dense network | 0.733 | 0.706 to 0.760 | −0.023 to +0.058 |
| Bidirectional LSTM | 0.721 | 0.691 to 0.750 | −0.037 to +0.047 |
| **DistilBERT** | **0.805** | **0.780 to 0.828** | **+0.051 to +0.127** |

DistilBERT had the highest observed F1. The difference intervals in the table assume independent samples for each model. A paired comparison would require predictions for each tweet.

### Limits

Per-tweet predictions were not saved, so the model differences are computed as if the models made independent mistakes. Models usually get the same hard tweets wrong, so the true intervals for the differences are probably narrower. With per-tweet predictions saved, a paired bootstrap would be the better test. Labels describe the topic of a tweet, not whether an event happened.

## Run it

From the repository root:

```console
python -m projects.disaster_tweets.v2.intervals
```

The output goes to `projects/disaster_tweets/v2/results/f1_intervals.csv`.

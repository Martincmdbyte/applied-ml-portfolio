"""Disaster tweets, version 2: how sure are the holdout F1 scores?

The original comparison reports one F1 per model on 1,497 labelled holdout
tweets. This script adds a 95% interval to each one, using only the saved
summary numbers (no tweets are needed):

1. Rebuild each model's confusion counts from its saved holdout precision
   and recall. The holdout has 637 disaster tweets out of 1,497.
2. Bootstrap: draw 1,497 tweets at random, with replacement, from those
   counts, recompute F1, and repeat 5,000 times. The middle 95% of the
   results is the interval.
3. Compare each model with the TF-IDF baseline the same way.

Run from the repository root:
    python -m projects.disaster_tweets.v2.intervals

Version 2 was written with help from an AI assistant (Claude).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
RESULTS = HERE / "results"
SEED = 417
ROUNDS = 5000


def counts_from_scores(precision, recall, positives, total):
    """Work backwards from precision and recall to the four counts.

    recall = TP / positives        so  TP = recall * positives
    precision = TP / (TP + FP)     so  FP = TP / precision - TP
    """
    tp = int(round(recall * positives))
    fn = positives - tp
    fp = int(round(tp / precision - tp)) if precision > 0 else 0
    tn = (total - positives) - fp
    return tn, fp, fn, tp


def f1(tn, fp, fn, tp):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def bootstrap_f1(counts, generator):
    """Resample tweets from the four confusion cells and recompute F1 each time."""
    total = sum(counts)
    shares = np.array(counts) / total
    values = []
    for _ in range(ROUNDS):
        tn, fp, fn, tp = generator.multinomial(total, shares)
        values.append(f1(tn, fp, fn, tp))
    return np.array(values)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(EVIDENCE / "model_comparison.csv").set_index("model")
    info = json.loads((EVIDENCE / "holdout_counts.json").read_text(encoding="utf-8"))
    total = info["labeled_holdout"]
    positives = int(sum(info["counts"][1]))  # The second row holds the actual disaster tweets.

    # Check the method on the one model whose counts were saved directly.
    rebuilt = counts_from_scores(comparison.loc["distilbert", "test_precision"],
                                 comparison.loc["distilbert", "test_recall"], positives, total)
    saved = (info["counts"][0][0], info["counts"][0][1], info["counts"][1][0], info["counts"][1][1])
    if rebuilt != saved:
        raise ValueError(f"Rebuilt DistilBERT counts {rebuilt} differ from the saved counts {saved}.")

    generator = np.random.default_rng(SEED)
    samples = {}
    rows = []
    for model in comparison.index:
        if model == "majority":
            continue  # Always predicts "not a disaster", so F1 is 0 every time.
        counts = counts_from_scores(comparison.loc[model, "test_precision"],
                                    comparison.loc[model, "test_recall"], positives, total)
        # Second check: the rebuilt counts must also give the saved accuracy.
        if abs((counts[0] + counts[3]) / total - comparison.loc[model, "test_accuracy"]) > 0.0001:
            raise ValueError(f"Rebuilt counts for {model} do not match its saved accuracy.")
        samples[model] = bootstrap_f1(counts, generator)
        low, high = np.percentile(samples[model], [2.5, 97.5])
        rows.append({"model": model, "tn": counts[0], "fp": counts[1], "fn": counts[2], "tp": counts[3],
                     "holdout_f1": round(f1(*counts), 4), "f1_95ci_low": round(low, 4), "f1_95ci_high": round(high, 4)})

    for row in rows:
        # Difference from the TF-IDF baseline. The models' errors are treated
        # as independent because per-tweet predictions were not saved. Errors
        # on the same tweets are usually shared, so the true interval is
        # probably narrower than this one.
        difference = samples[row["model"]] - samples["tfidf_logistic"]
        low, high = np.percentile(difference, [2.5, 97.5])
        row["f1_minus_tfidf_95ci"] = f"{low:+.3f} to {high:+.3f}"

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "f1_intervals.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

"""Train a fit-only TF-IDF baseline on a local labeled CSV; exclude exact-text leakage."""
import html
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from portfolio_style import write_json

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "examples/fictional_messages.csv"

# Leave this on the fictional example, or point it to Kaggle's labeled train.csv.
MESSAGE_CSV = EXAMPLE
OUTPUT_FOLDER = Path("outputs/tweet_baseline")

def key(text):
    return " ".join(html.unescape(text).casefold().split())

def prepare(frame):
    if not {"text", "target"}.issubset(frame.columns):
        raise ValueError("Expected 'text' and 'target'. The competition test.csv is unlabeled.")

    messages = frame.loc[:, ["text", "target"]].copy()
    if not messages["target"].isin([0, 1]).all():
        raise ValueError("Labels must be numeric 0 or 1.")
    if not messages["text"].map(lambda text: isinstance(text, str)).all():
        raise ValueError("A message is missing or empty.")

    messages["key"] = messages["text"].map(key)
    if messages["key"].eq("").any():
        raise ValueError("A message is missing or empty.")

    # Identical text with two labels has no clear answer, so remove both labels.
    label_counts = messages.groupby("key")["target"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    has_conflict = messages["key"].isin(conflicting_keys)
    consistent = messages.loc[~has_conflict]
    clean = consistent.drop_duplicates("key").reset_index(drop=True)
    audit = {
        "input_rows": len(messages),
        "conflicting_keys": len(conflicting_keys),
        "rows_in_conflicts": int(has_conflict.sum()),
        "duplicate_rows_dropped_after_conflicts": len(consistent) - len(clean),
        "unique_consistent_texts": len(clean),
    }
    return clean, audit


def split(clean):
    pool, test = train_test_split(clean, test_size=.20, stratify=clean.target, random_state=100)
    fit, val = train_test_split(pool, test_size=.25, stratify=pool.target, random_state=100)
    for left, right in [(fit, val), (fit, test), (val, test)]:
        if set(left["key"]) & set(right["key"]):
            raise ValueError("Normalized message occurs in more than one partition.")
    return fit, val, test

def pipeline():
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000)
    classifier = LogisticRegression(max_iter=1000, random_state=100)
    return make_pipeline(words, classifier)

def measures(y, pred):
    return {"accuracy":float(accuracy_score(y,pred)), "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)), "f1":float(f1_score(y,pred,zero_division=0)),
            "confusion_tn_fp_fn_tp":confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()}

def run(source, out):
    clean, audit = prepare(pd.read_csv(source))
    fit, val, test = split(clean)
    model = pipeline().fit(fit.text, fit.target)
    majority = int(fit.target.mode().iloc[0])
    results = {}
    for name,part in [("validation",val),("holdout",test)]:
        results[name] = {"tfidf_logistic":measures(part.target,model.predict(part.text)),
                         "majority":measures(part.target,np.full(len(part),majority))}
    input_name = "user-supplied labeled CSV"
    if Path(source).resolve() == EXAMPLE.resolve():
        input_name = "fictional example; execution check only"

    info = {
        "input": input_name,
        "split_counts": {"fit": len(fit), "validation": len(val), "holdout": len(test)},
        "audit": audit,
        "model": "text only; vocabulary and weights fitted on fit partition",
        "results": results,
    }
    write_json(Path(out)/"baseline.json",info)
    print(f"{info['input']}; fit / validation / holdout: {len(fit)} / {len(val)} / {len(test)}")
    print("TF-IDF holdout positive-class F1:", round(results["holdout"]["tfidf_logistic"]["f1"],4))
    return info

if __name__ == "__main__":
    run(MESSAGE_CSV, OUTPUT_FOLDER)

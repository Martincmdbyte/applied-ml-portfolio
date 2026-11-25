"""Train a fit-only TF-IDF baseline on a local labeled CSV; exclude exact-text leakage."""
import argparse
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

def key(text):
    return " ".join(html.unescape(text).casefold().split())

def prepare(frame):
    if not {"text","target"}.issubset(frame.columns):
        raise ValueError("A labeled CSV must contain 'text' and 'target'. The competition test.csv is unlabeled.")
    d = frame.loc[:,["text","target"]].copy()
    if d.text.isna().any() or not d.text.map(lambda v:isinstance(v,str) and bool(key(v))).all():
        raise ValueError("A message is missing or empty.")
    if not d.target.isin([0,1]).all():
        raise ValueError("Labels must be numeric 0 or 1.")
    d["key"] = d.text.map(key)
    conflicts = d.groupby("key").target.nunique().loc[lambda s:s.gt(1)].index
    bad = d.key.isin(conflicts)
    clean = d.loc[~bad].drop_duplicates("key").reset_index(drop=True)
    meta = {"input_rows":len(d),"conflicting_keys":len(conflicts),"rows_in_conflicts":int(bad.sum()),
            "duplicate_rows_dropped_after_conflicts":int((~bad).sum()-len(clean)),
            "unique_consistent_texts":len(clean)}
    return clean, meta

def split(clean):
    pool, test = train_test_split(clean, test_size=.20, stratify=clean.target, random_state=100)
    fit, val = train_test_split(pool, test_size=.25, stratify=pool.target, random_state=100)
    for a,b in [(fit,val),(fit,test),(val,test)]:
        if set(a.key) & set(b.key):
            raise ValueError("Normalized message occurs in more than one partition.")
    return fit, val, test

def pipeline():
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000),
                         LogisticRegression(max_iter=1000,random_state=100))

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
    info = {"input":"fictional example; execution check only" if Path(source).resolve()==EXAMPLE.resolve()
                     else "user-supplied labeled CSV",
            "split_counts":{"fit":len(fit),"validation":len(val),"holdout":len(test)}, "audit":audit,
            "model":"text only; vocabulary and weights fitted on fit partition","results":results}
    write_json(Path(out)/"baseline.json",info)
    print(f"{info['input']}; fit / validation / holdout: {len(fit)} / {len(val)} / {len(test)}")
    print("TF-IDF holdout positive-class F1:", round(results["holdout"]["tfidf_logistic"]["f1"],4))
    return info

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,default=EXAMPLE)
    p.add_argument("--out",type=Path,default=Path("outputs/tweet_baseline"))
    a=p.parse_args();run(a.csv,a.out)

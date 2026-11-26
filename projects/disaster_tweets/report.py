"""Reconstruct the reported model comparison and check the selected model's confusion counts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from portfolio_style import BLUE, TEAL, plt, setup_plot, save_plot, write_json

HERE=Path(__file__).resolve().parent
LABELS={"tfidf_logistic":"TF-IDF logistic","majority":"Majority","shallow":"Pooled embeddings",
        "dense":"Dense network","bilstm":"Bidirectional LSTM","distilbert":"DistilBERT"}

OUTPUT_FOLDER = Path("outputs/disaster_tweets")

def from_counts(matrix):
    cm=np.asarray(matrix)
    if cm.shape!=(2,2) or not np.issubdtype(cm.dtype,np.integer) or (cm<0).any():
        raise ValueError("Expected a 2 x 2 matrix of nonnegative integer counts.")
    tn,fp,fn,tp=(int(x) for x in cm.ravel())
    def divide(numerator, denominator):
        return numerator / denominator if denominator else 0.0
    return {"test_accuracy":divide(tn+tp, int(cm.sum())),"test_precision":divide(tp,tp+fp),
            "test_recall":divide(tp,tp+fn),"test_f1":divide(2*tp,2*tp+fp+fn)}

def run(out):
    out = Path(out)
    data = HERE / "evidence"
    comparison=pd.read_csv(data/"model_comparison.csv").set_index("model")
    info=json.loads((data/"holdout_counts.json").read_text())
    winner=comparison.val_f1.idxmax()  # validation only; holdout never used for selection
    metrics=from_counts(info["counts"])
    if winner!=info["selected"] or np.sum(info["counts"])!=info["labeled_holdout"]:
        raise ValueError("Model selection or holdout size differs from the saved record.")
    for k,v in metrics.items():
        if not np.isclose(comparison.loc[winner,k],v,atol=.00005,rtol=0):
            raise ValueError(f"Archived four-decimal {k} disagrees with the confusion matrix.")
    setup_plot()
    fig,ax=plt.subplots(figsize=(8.0,4.4))
    order=comparison.sort_values("val_f1").index
    for i,name in enumerate(order):
        a,b=comparison.loc[name,["val_f1","test_f1"]]
        ax.plot([a,b],[i,i],color="#AAB6BC",lw=2,zorder=1)
    y=np.arange(len(order))
    ax.scatter(comparison.loc[order,"val_f1"],y,s=62,facecolors="white",edgecolors=BLUE,
               linewidths=1.8,label="Validation",zorder=3)
    ax.scatter(comparison.loc[order,"test_f1"],y,s=28,color=TEAL,label="Labeled holdout",zorder=4)
    ax.set(yticks=y,yticklabels=[LABELS[k] for k in order],xlim=(-.03,.91),xlabel="Disaster-class F1",
           title="Did validation performance carry over to the labeled holdout?")
    ax.grid(axis="x", alpha=0.18)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False,loc="center left",bbox_to_anchor=(.19,.4))
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_plot(fig, out / "model_comparison.png")
    result={"origin":"recorded six-model comparison; selected metrics recomputed from saved counts",
            "winner":winner,"labeled_n":info["labeled_holdout"],"recomputed":metrics,
            "unlabeled_rows_not_scored":info["unlabeled_rows"]}
    write_json(out / "holdout_audit.json", result)
    return result

if __name__ == "__main__":
    report = run(OUTPUT_FOLDER)
    print(f"{report['winner']} holdout F1: {report['recomputed']['test_f1']:.4f}")

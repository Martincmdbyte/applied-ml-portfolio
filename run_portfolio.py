"""Run the three offline evidence checks from the repository root: python run_portfolio.py."""
import argparse
from pathlib import Path
from projects.chest_xray.audit import run as image_report
from projects.disaster_tweets.report import run as text_report
from projects.i94_traffic.report import run as traffic_report

def main(out):
    img=image_report(out/"chest_xray")
    nlp=text_report(out/"disaster_tweets")
    traffic=traffic_report(out/"i94_traffic")
    best=img["models"][img["selected_on_validation"]]
    print(f"Chest X-rays: {img['n_test']} saved scores; ResNet50 F1 {best['f1']:.4f}, {best['fp']} false positives.")
    print(f"Disaster tweets: {nlp['labeled_n']} labeled holdout examples; DistilBERT F1 {nlp['recomputed']['test_f1']:.4f}.")
    print(f"I-94: {traffic['distinct_hours']:,} distinct hours; weekday peak at {traffic['weekday_peak']['local_hour']}:00.")
    print(f"Reports and figures: {out}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=Path("outputs"))
    main(p.parse_args().out)

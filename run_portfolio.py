"""Run the three offline evidence checks from the repository root: python run_portfolio.py."""
from pathlib import Path
from projects.chest_xray.audit import run as image_report
from projects.disaster_tweets.report import run as text_report
from projects.i94_traffic.report import run as traffic_report

OUTPUT_FOLDER = Path("outputs")

def main(out):
    image = image_report(out / "chest_xray")
    tweets = text_report(out / "disaster_tweets")
    traffic = traffic_report(out / "i94_traffic")
    best = image["models"][image["selected_on_validation"]]
    print(f"Chest X-rays: {image['n_test']} saved scores; ResNet50 F1 {best['f1']:.4f}, {best['fp']} false positives.")
    print(f"Disaster tweets: {tweets['labeled_n']} labeled holdout examples; DistilBERT F1 {tweets['recomputed']['test_f1']:.4f}.")
    print(f"I-94: {traffic['distinct_hours']:,} distinct hours; weekday peak at {traffic['weekday_peak']['local_hour']}:00.")
    print(f"Reports and figures: {out}")

if __name__ == "__main__":
    main(OUTPUT_FOLDER)

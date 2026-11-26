"""Render the real-study profile from its archived aggregate counts and means."""
import json
from pathlib import Path
import pandas as pd
from .analyze import plot_profile
from portfolio_style import write_json

HERE=Path(__file__).resolve().parent

OUTPUT_FOLDER = Path("outputs/i94_traffic")

def run(out):
    out = Path(out)
    origin = HERE / "evidence"
    audit=json.loads((origin/"study_counts.json").read_text())
    profile=pd.read_csv(origin/"daytime_hour_profile.csv")
    if profile.hour.tolist()!=list(range(7,19)):
        raise ValueError("Expected all 12 daytime hours once.")
    if audit["raw_rows"]-audit["excess_timestamp_rows"]!=audit["distinct_hours"]:
        raise ValueError("Raw and distinct-hour counts disagree.")
    if audit["day_hours"]+audit["night_hours"]!=audit["distinct_hours"]:
        raise ValueError("Day and night counts do not partition the observed hours.")
    peak=profile.loc[profile.weekday.idxmax()]
    summary={"origin":"rounded aggregate output from the historical full dataset",
             "distinct_hours":audit["distinct_hours"],"excess_rows":audit["excess_timestamp_rows"],
             "weekday_peak":{"local_hour":int(peak.hour),"mean_vehicles":float(peak.weekday)},
             "daytime_weekday_minus_weekend":round(audit["weekday_day_mean"]-audit["weekend_day_mean"],1),
             "high_mean_weather":pd.read_csv(origin/"rare_weather.csv").to_dict(orient="records")}
    write_json(out/"historical_summary.json",summary)
    plot_profile(profile,out/"weekday_weekend.png","Westbound I-94: weekday rush peaks and a flatter weekend")
    return summary

if __name__ == "__main__":
    summary = run(OUTPUT_FOLDER)
    peak = summary["weekday_peak"]
    print(f"Weekday peak: {peak['mean_vehicles']:,.0f} vehicles at {peak['local_hour']:02d}:00")

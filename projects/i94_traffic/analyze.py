"""Audit repeated timestamps and compare daytime traffic on Minnesota's I-94."""
import gzip
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from portfolio_style import BLUE, TEAL, setup_plot, plt, save_plot, write_json

HERE=Path(__file__).resolve().parent
EXAMPLE=HERE/"examples/traffic_fixture.csv"
NEEDED={"date_time","traffic_volume","weather_description"}

# Leave this on the example, or point it to the CSV or ZIP from UCI.
TRAFFIC_CSV = EXAMPLE
OUTPUT_FOLDER = Path("outputs/traffic_analysis")

def load(path):
    """Accept the UCI ZIP, its .csv.gz member or an uncompressed CSV."""
    path=Path(path)
    if path.suffix.lower()==".zip":
        with ZipFile(path) as z:
            names=[n for n in z.namelist() if n.rsplit("/",1)[-1]=="Metro_Interstate_Traffic_Volume.csv.gz"]
            if len(names)!=1:
                raise ValueError("Expected exactly one Metro_Interstate_Traffic_Volume.csv.gz in the ZIP.")
            with z.open(names[0]) as raw, gzip.GzipFile(fileobj=raw) as f:
                return pd.read_csv(f,keep_default_na=False)
    return pd.read_csv(path,keep_default_na=False)

def analyze(raw):
    if not NEEDED.issubset(raw.columns) or raw.empty:
        raise ValueError("Input needs date_time, traffic_volume and weather_description, and at least one row.")
    df=raw.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    volume = pd.to_numeric(df["traffic_volume"], errors="raise")
    if df.date_time.isna().any() or df.date_time.ne(df.date_time.dt.floor("h")).any():
        raise ValueError("Input includes a missing or non-hourly timestamp.")
    if not np.isfinite(volume).all() or volume.lt(0).any() or (volume % 1 != 0).any():
        raise ValueError("Traffic counts should be nonnegative integers.")
    df["traffic_volume"]= volume.astype("int64")
    counts_per_timestamp = df.groupby("date_time")["traffic_volume"].nunique()
    conflicts = counts_per_timestamp[counts_per_timestamp > 1]
    if not conflicts.empty:
        raise ValueError(f"{len(conflicts)} timestamps have conflicting vehicle counts.")

    # Use an hour once for the traffic chart, regardless of its weather labels.
    hours = (
        df[["date_time", "traffic_volume"]]
        .drop_duplicates("date_time")
        .sort_values("date_time")
        .copy()
    )
    hours["hour"]=hours.date_time.dt.hour
    hours["weekday"]=hours.date_time.dt.dayofweek
    hours["period"]=np.where(hours.weekday.lt(5),"weekday","weekend")
    day=hours.loc[hours.hour.between(7,18)].copy()
    night=hours.loc[~hours.hour.between(7,18)].copy()
    if day.empty:
        raise ValueError("No daytime hours (07:00–18:59) are present.")
    span = hours["date_time"].max() - hours["date_time"].min()
    clock_hours = int(span / pd.Timedelta(hours=1)) + 1
    def mean_or_none(values):
        if values.empty:
            return None
        return float(values.mean())
    quality = {
        "raw_rows": len(df),
        "distinct_hours": len(hours),
        "excess_timestamp_rows": len(df) - len(hours),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "conflicting_hourly_volume": int(conflicts.sum()),
        "missing_clock_hours": clock_hours - len(hours),
        "first": str(hours.date_time.min()),
        "last": str(hours.date_time.max()),
        "day_hours": len(day),
        "night_hours": len(night),
        "day_mean": mean_or_none(day.traffic_volume),
        "night_mean": mean_or_none(night.traffic_volume),
        "weekday_day_mean": mean_or_none(day.loc[day.period == "weekday", "traffic_volume"]),
        "weekend_day_mean": mean_or_none(day.loc[day.period == "weekend", "traffic_volume"]),
        "day_share_over_5000": mean_or_none(day.traffic_volume > 5000),
        "night_share_over_5000": mean_or_none(night.traffic_volume > 5000),
    }
    mean_by_hour = day.groupby(["hour", "period"])["traffic_volume"].mean()
    profile = mean_by_hour.unstack().reindex(index=range(7, 19), columns=["weekday", "weekend"])
    profile = profile.reset_index()

    # One observation per timestamp for the expected volume; one observation per
    # (timestamp, label) for weather. Multiple labels may describe the same hour.
    expected = (
        day.groupby(["weekday", "hour"])["traffic_volume"]
        .mean()
        .rename("expected_volume")
        .reset_index()
    )
    weather_labels = df[["date_time", "weather_description"]].drop_duplicates()
    weather = weather_labels.merge(day, on="date_time", validate="many_to_one")
    weather = weather.merge(expected, on=["weekday", "hour"], validate="many_to_one")
    weather["residual"] = weather["traffic_volume"] - weather["expected_volume"]

    by_category = weather.groupby("weather_description", as_index=False).agg(
        mean_volume=("traffic_volume", "mean"),
        n_hours=("traffic_volume", "size"),
        mean_residual=("residual", "mean"),
    )
    return quality, profile, by_category.sort_values("mean_volume", ascending=False)


def plot_profile(prof,path,title):
    setup_plot()
    fig,ax=plt.subplots(figsize=(8.6,4.2))
    for field,label,color,marker in [("weekday","Monday–Friday",BLUE,"o"),("weekend","Saturday–Sunday",TEAL,"s")]:
        ax.plot(prof.hour,prof[field],label=label,color=color,marker=marker,lw=2.4,ms=4.5)
    ax.set(title=title,xlabel="Local reporting hour",ylabel="Mean vehicles per observed hour",
           xticks=range(7,19),xticklabels=[f"{i:02d}:00" for i in range(7,19)])
    ax.tick_params(axis="x", labelrotation=35)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save_plot(fig, path)

def run(csv,out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    quality,profile,weather=analyze(load(csv))
    kind="fictional fixture" if Path(csv).resolve()==EXAMPLE.resolve() else "supplied CSV"
    write_json(out/"quality.json",{"input":kind,**quality})
    profile.to_csv(out/"daytime_hour_profile.csv",index=False)
    weather.to_csv(out/"weather_descriptions.csv",index=False)
    plot_profile(profile,out/"daytime_traffic.png",f"Daytime traffic by hour • {kind}")
    print(f"{kind}: {quality['raw_rows']} input rows → {quality['distinct_hours']} distinct clock hours.")
    return quality,profile,weather

if __name__ == "__main__":
    run(TRAFFIC_CSV, OUTPUT_FOLDER)

# When does westbound I-94 get busy?

**Question:** Is high traffic better characterized by the clock or by weather labels in the historical readings from station 301?

On weekdays the average for 07:00 was **6,061 vehicles/hour**, with the highest daytime mean at **16:00 (6,241)**. Weekend daytime traffic was lower and flatter: **3,739 vehicles/hour** across observed weekend daytime hours versus **5,220** on weekdays. These are observed flows at one westbound station, not road speed, journey time or congestion across the entire interstate.

[Open the executable walkthrough](walkthrough.ipynb) · [Analysis code](analyze.py) · [Historical aggregate tables](evidence/)

![Two lines comparing weekday and weekend westbound traffic profiles](figures/weekday_weekend.png)

## Why the row count matters

The source contains **48,204 rows but only 40,575 distinct local clock hours**. Some hours have several weather descriptions. The vehicle count was consistent within each repeated timestamp, so using one count per hour avoids weighting those hours several times. Of the observed hours, 20,150 fell between 07:00 and 18:59 and 20,425 fell outside that window. Another 11,976 possible local clock hours between the endpoints did not appear; missing observations were not turned into zeros.

For weather, deduplicate each (timestamp, description) pair. An hour with both rain and clouds may count once in each category, so category sample sizes need not add up to total hours. To see how much high means reflect the clock, subtract the average for the same weekday and hour before summarizing each label.

| Weather description | Mean vehicles/hour | Observed hours | Mean difference from matching weekday/hour |
|---|---:|---:|---:|
| Proximity thunderstorm with drizzle | 5,121.8 | 6 | +32.3 |
| Light rain and snow | 5,579.8 | 4 | +64.3 |
| Shower snow | 5,664.0 | 1 | −365.4 |

The largest raw weather mean comes from a single observation. It was actually below the typical flow for that weekday and time. This is an in-sample descriptive adjustment; it does not estimate the causal effect of snow.

## Reproduce

```bash
# From the repository root
python -m projects.i94_traffic.report
python -m projects.i94_traffic.analyze
```

The first command rebuilds the real weekday/weekend plot from [the saved historical hour profile](evidence/daytime_hour_profile.csv). The second runs the full transformation on a 16-row fictional fixture. Three entries describe the same Monday 07:00 count of 300, and a later Monday 07:00 reports 380. The correct two-Monday mean is (300 + 380) / 2 = 340, not a mean weighted three times toward 300. The pipeline deliberately rejects two different volumes for the same timestamp.

For the real dataset, download the original ZIP from [UCI](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) and pass the downloaded archive to the same analysis:

```bash
python -m projects.i94_traffic.analyze --csv data/raw/metro_interstate_traffic_volume.zip --out outputs/traffic_full
```

The argument also accepts the inner `.csv.gz` or the extracted CSV. It writes a distinct-hour audit, the hourly weekday/weekend profile, per-description sample sizes, time-adjusted differences and a chart. The full raw file is not bundled; the historical published results were taken from the saved full-data run. The new code was exercised on the fixture and on a ZIP with the UCI file layout.

## Source and scope

John Hogue (2019), [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included tables are derived, rounded summaries of the October 2012–September 2018 Minnesota measurements. The fixture is separate fictional data. Holidays, seasonal coverage, missing hours and autocorrelation affect interpretation; the analysis does not make a real-time traffic forecast.

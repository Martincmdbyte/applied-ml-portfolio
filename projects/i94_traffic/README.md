# When does westbound I-94 get busy?

At one Minnesota counting station, westbound traffic averaged **6,241 vehicles at 16:00 on weekdays**. The weekday daytime average was 5,220 vehicles per observed hour, compared with 3,739 on weekends. This measures how many vehicles passed the station. It doesn't measure their speed or how long anyone spent in traffic.

![Daytime traffic profiles for weekdays and weekends](figures/weekday_weekend.png)

## Why count hours instead of rows?

The file has 48,204 rows but only 40,575 distinct timestamps. An hour can show up more than once because it has more than one weather label. The vehicle count agrees across those repeats, so the main chart counts each hour once. Missing hours stay missing.

One hour labeled “shower snow” recorded 5,664 vehicles, the highest raw mean among the weather labels. But that was only one hour, and it was about 365 vehicles **below** the typical count for that same weekday and hour. The weather comparison subtracts that weekday-and-hour average before grouping by label. That puts the observation in context without treating it as evidence that snow caused traffic to drop.

## Run it

Open [the notebook](walkthrough.ipynb), or run these from the repository root:

```sh
python -m projects.i94_traffic.report
python -m projects.i94_traffic.analyze
```

The first command redraws the chart from [saved averages](evidence/daytime_hour_profile.csv). The second runs the cleaning on a small fictional CSV. In that example one Monday at 07:00 has three weather entries but only one count of 300. Another Monday has 380. The average is 340, since there are two Mondays in that calculation.

To rerun on the full dataset, download the [UCI ZIP](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) and set `TRAFFIC_CSV` near the top of [analyze.py](analyze.py). The script accepts the inner compressed file or the plain CSV too.

Data: John Hogue, [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository (2019), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The hourly measurements cover October 2012 to September 2018. This project started in Dataquest's Python visualization course.

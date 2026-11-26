# When did Ask HN posts get comments?

In the course sample, 15:00 had the highest average: 38.59 comments across 116 Ask HN posts. The median was just **3**. At 02:00, dropping the single largest thread brought the average from **23.81 down to 9.00**. That second result is why the table keeps the median and the number of posts next to the mean.

There were 20,100 posts in the file, including 1,744 Ask HN and 1,162 Show HN posts. Ask posts averaged 14.04 comments (median 4); Show posts averaged 10.32 (median 3). Dropping the highest 1% in each group narrowed the mean gap to 9.76 versus 8.65.

## Try it

Run from the repository root. This one only uses Python's standard library.

```sh
python projects/hacker_news/analyze.py
python projects/hacker_news/analyze.py path/to/hacker_news.csv
```

The first command prints the [saved hourly totals and medians](recorded_hours.csv) from the original run. The second reads the original CSV if you have it, groups titles by prefix and computes the hourly table again. The hour comes straight from the timestamp in the CSV; the course run didn't verify its timezone.

The source is Dataquest's *Exploring Hacker News Posts* project in Intermediate Python. The teaching sample excluded posts with zero comments, so it can tell us about the threads that did get replies. It isn't a guide to when a new post is most likely to get noticed.

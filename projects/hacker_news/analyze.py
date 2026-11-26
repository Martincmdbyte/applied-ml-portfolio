"""Compare comment counts in Dataquest's Hacker News CSV."""
import argparse
from collections import defaultdict
from csv import DictReader
from datetime import datetime
from pathlib import Path
from statistics import mean, median

RECORDED_HOURS = Path(__file__).with_name("recorded_hours.csv")


def ask_hours_and_post_types(path):
    """Group comments by post type and Ask HN comments by hour."""
    kinds = defaultdict(list)
    ask_hours = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for post in DictReader(source):
            title = post["title"].strip().casefold()
            comments = int(post["num_comments"])
            if title.startswith("ask hn"):
                hour = datetime.strptime(post["created_at"], "%m/%d/%Y %H:%M").hour
                kinds["Ask HN"].append(comments)
                ask_hours[hour].append(comments)
            elif title.startswith("show hn"):
                kinds["Show HN"].append(comments)
            else:
                kinds["Other"].append(comments)
    return ask_hours, kinds


def hourly_rows(ask_hours):
    for hour, counts in sorted(ask_hours.items()):
        yield {
            "hour": f"{hour:02d}",
            "posts": len(counts),
            "comments": sum(counts),
            "median": median(counts),
            # With one post there's no average left after dropping it.
            "mean_without_max": (sum(counts) - max(counts)) / (len(counts) - 1)
            if len(counts) > 1
            else None,
        }


def print_hours(rows):
    print(f"{'Hour':5}  {'Posts':>5}  {'Mean':>6}  {'Median':>6}  {'Drop top post':>13}")
    for row in rows:
        posts = int(row["posts"])
        average = int(row["comments"]) / posts
        trimmed = row["mean_without_max"]
        trimmed_text = f"{float(trimmed):.2f}" if trimmed is not None else "—"
        print(f"{row['hour']}:00  {posts:5d}  {average:6.2f}  "
              f"{float(row['median']):6.1f}  {trimmed_text:>13}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Optional local hacker_news.csv")
    args = parser.parse_args()
    if args.csv is None:
        print("Saved Ask HN results from the course sample")
        with RECORDED_HOURS.open(encoding="utf-8", newline="") as source:
            print_hours(DictReader(source))
        return

    hours, kinds = ask_hours_and_post_types(args.csv)
    for kind, counts in sorted(kinds.items()):
        print(f"{kind}: {len(counts):,} posts; "
              f"mean {mean(counts):.2f}; median {median(counts):g}")
    print_hours(hourly_rows(hours))


if __name__ == "__main__":
    main()

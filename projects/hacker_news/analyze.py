"""Compare comment counts in Dataquest's Hacker News CSV."""
from collections import defaultdict
from csv import DictReader
from datetime import datetime
from pathlib import Path
from statistics import mean, median

# Set to Path("path/to/hacker_news.csv") to analyze your own CSV.
POSTS_CSV = None
RECORDED_HOURS = Path(__file__).with_name("recorded_hours.csv")


def ask_hours_and_post_types(path):
    """Group comments by post type and Ask HN comments by hour."""
    path = Path(path)
    kinds = defaultdict(list)
    ask_hours = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        posts = DictReader(source)
        required = {"title", "num_comments", "created_at"}
        if not required.issubset(posts.fieldnames or []):
            raise ValueError("Expected title, num_comments, and created_at in the CSV.")
        for post in posts:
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
        without_largest = None
        if len(counts) > 1:
            without_largest = (sum(counts) - max(counts)) / (len(counts) - 1)
        yield {
            "hour": f"{hour:02d}",
            "posts": len(counts),
            "comments": sum(counts),
            "median": median(counts),
            "mean_without_max": without_largest,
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


def main(path):
    if path is None:
        print("Saved Ask HN results from the course sample")
        with RECORDED_HOURS.open(encoding="utf-8", newline="") as source:
            print_hours(DictReader(source))
        return

    hours, kinds = ask_hours_and_post_types(path)
    for kind, counts in sorted(kinds.items()):
        print(f"{kind}: {len(counts):,} posts; "
              f"mean {mean(counts):.2f}; median {median(counts):g}")
    print_hours(hourly_rows(hours))


if __name__ == "__main__":
    main(POSTS_CSV)

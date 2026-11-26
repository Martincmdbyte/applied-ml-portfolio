"""Clean the Dataquest used-car CSV and compare asking prices by brand."""
import argparse
from pathlib import Path

import pandas as pd

RECORDED_BRANDS = Path(__file__).with_name("recorded_brands.csv")
COLUMN_NAMES = {
    "yearOfRegistration": "registration_year",
    "notRepairedDamage": "damage",
}
FIRST_REGISTRATION_YEAR = 1900
LAST_REGISTRATION_YEAR = 2016  # The archived listings were collected in 2016.
MAX_PRICE = 350_000


def read_listings(path):
    try:
        listings = pd.read_csv(path)
    except UnicodeDecodeError:
        listings = pd.read_csv(path, encoding="latin1")
    listings = listings.rename(columns=COLUMN_NAMES).copy()

    listings["price"] = pd.to_numeric(
        listings["price"].astype("string").str.replace(r"[$,]", "", regex=True)
    )
    listings["odometer_km"] = pd.to_numeric(
        listings["odometer"].astype("string").str.replace(",", "").str.removesuffix("km")
    )
    listings["registration_year"] = pd.to_numeric(listings["registration_year"])
    listings["damage"] = listings["damage"].map({"ja": "reported", "nein": "none reported"})
    listings["damage"] = listings["damage"].fillna("unknown")
    return listings


def filter_listings(listings):
    priced = listings[listings["price"].between(1, MAX_PRICE)]
    clean = priced[
        priced["registration_year"].between(FIRST_REGISTRATION_YEAR, LAST_REGISTRATION_YEAR)
    ]
    return priced, clean


def by_brand(listings):
    return listings.groupby("brand").agg(
        listings=("price", "size"),
        mean_price=("price", "mean"),
        median_price=("price", "median"),
        mean_odometer_km=("odometer_km", "mean"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Optional local autos.csv")
    args = parser.parse_args()
    if args.csv is None:
        print("Saved brand comparison from the course sample")
        print(pd.read_csv(RECORDED_BRANDS).to_string(index=False))
        return

    raw = read_listings(args.csv)
    priced, clean = filter_listings(raw)
    print(f"Read {len(raw):,} listings; {len(priced):,} after the price filter; "
          f"{len(clean):,} after the year filter.")
    print(f"Unknown damage status among retained listings: {clean['damage'].eq('unknown').sum():,}")

    brands = by_brand(clean)
    # Use the same brands in both tables so the ranking comparison is fair.
    common = brands[brands["listings"] > 0.05 * len(clean)]
    stricter = clean[(clean["price"] >= 500) & (clean["registration_year"] >= 1950)]
    stricter_brands = by_brand(stricter).reindex(common.index)
    comparison = common.join(stricter_brands.add_prefix("stricter_"))
    print(comparison.sort_values("mean_price", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()

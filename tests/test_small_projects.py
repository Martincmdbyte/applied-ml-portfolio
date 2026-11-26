"""Check the parts of the small projects where the data can be misleading."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from projects.hacker_news.analyze import ask_hours_and_post_types, hourly_rows
from projects.used_car_listings.analyze import by_brand, filter_listings, read_listings


class HackerNewsTests(unittest.TestCase):
    def test_a_viral_post_moves_the_mean_much_more_than_the_median(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hacker_news.csv"
            path.write_text(
                "title,num_comments,created_at\n"
                "Ask HN: first,2,09/21/2016 15:04\n"
                "ask hn: second,3,09/22/2016 15:09\n"
                "Ask HN: big thread,100,09/23/2016 15:11\n"
                "Show HN: a demo,20,09/23/2016 15:20\n"
                "Ask HN: night,7,09/23/2016 02:00\n",
                encoding="utf-8",
            )
            hours, kinds = ask_hours_and_post_types(path)
        night, afternoon = hourly_rows(hours)
        self.assertEqual(kinds["Show HN"], [20])
        self.assertIsNone(night["mean_without_max"])
        self.assertEqual(afternoon["comments"] / afternoon["posts"], 35)
        self.assertEqual(afternoon["median"], 3)
        self.assertEqual(afternoon["mean_without_max"], 2.5)


class UsedCarTests(unittest.TestCase):
    def test_latin1_units_filter_order_and_missing_damage(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "autos.csv"
            path.write_text(
                "name,brand,price,odometer,yearOfRegistration,notRepairedDamage\n"
                'TÜV,audi,"$9,000","50,000km",2016,nein\n'
                'Nice car,audi,"$2,000","150,000km",1950,\n'
                'Only for parts,audi,$0,"150,000km",2010,ja\n'
                'Future listing,audi,"$1,000","100,000km",2017,nein\n'
                'Extra digit,audi,"$999,990","100,000km",2012,nein\n',
                encoding="latin1",
            )
            listings = read_listings(path)
        priced, clean = filter_listings(listings)
        self.assertEqual((len(listings), len(priced), len(clean)), (5, 3, 2))
        self.assertEqual(clean["damage"].tolist(), ["none reported", "unknown"])
        stats = by_brand(clean).loc["audi"]
        self.assertEqual((stats["median_price"], stats["mean_odometer_km"]), (5500, 100000))

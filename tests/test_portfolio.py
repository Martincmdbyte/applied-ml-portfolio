"""Boundary checks for data leakage, metric denominators, and the unit of analysis."""
import gzip
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
import pandas as pd
from projects.chest_xray.audit import score
from projects.chest_xray.splits import name_group, partition
from projects.disaster_tweets import baseline
from projects.disaster_tweets.report import from_counts
from projects.i94_traffic import analyze as traffic

class ImageTests(unittest.TestCase):
    def test_high_recall_can_hide_zero_specificity(self):
        m=score([0,0,1,1,1],[.51]*5)
        self.assertEqual((m["fp"],m["fn"],m["tp"],m["tn"]),(2,0,3,0))
        self.assertEqual(m["positive_recall"],1)
        self.assertEqual(m["specificity"],0)
        self.assertEqual(m["balanced_accuracy"],.5)

    def test_fixed_boundary_is_positive(self):
        self.assertEqual(score([0,1],[.5,.7])["fp"],1)
        for values in [[float("nan"),0.5],[-.1,.9]]:
            with self.assertRaises(ValueError):score([0,1],values)

    def test_archive_matches_scored_rows(self):
        from projects.chest_xray import audit
        d=pd.read_csv(audit.HERE/"evidence/test_scores.csv")
        self.assertFalse(any("filename" in x for x in d.columns))
        m=score(d.label,d.resnet50_probability)
        self.assertEqual((m["tn"],m["fp"],m["fn"],m["tp"]),(152,82,7,383))

    def test_proxy_groups_and_byte_overlap(self):
        self.assertEqual(name_group("person345_virus_9876.jpeg"),"person345")
        self.assertEqual(name_group("NORMAL2-IM-1234-0001.jpg"),"NORMAL2-IM-1234")
        rows=[("train",label,f"g{label}-{i}",f"h{label}-{i}") for label in [0,1] for i in range(24)]
        rows.extend([("train",0,"g0-0","h0-0"),("test",0,"g0-1","new0"),("test",1,"fresh","h1-1")])
        df=pd.DataFrame(rows,columns=["split","label","group","sha256"])
        fit,val,test=partition(df)
        self.assertEqual(len(fit)+len(val),46)
        for col in ["group","sha256"]:
            self.assertFalse(set(fit[col])&set(val[col]))
            self.assertFalse((set(fit[col])|set(val[col]))&set(test[col]))

class TextTests(unittest.TestCase):
    def test_normalization_conflicts_and_splits(self):
        self.assertEqual(baseline.key(" Rain &amp; WIND "),"rain & wind")
        d,info=baseline.prepare(pd.read_csv(baseline.EXAMPLE))
        self.assertEqual((info["conflicting_keys"],info["rows_in_conflicts"],len(d)),(1,2,48))
        fit,val,test=baseline.split(d)
        self.assertFalse(set(fit.key)&set(test.key) or set(fit.key)&set(val.key) or set(val.key)&set(test.key))
        self.assertEqual(len(fit)+len(val)+len(test),48)

    def test_vocab_fit_does_not_see_new_words(self):
        model=baseline.pipeline().fit(["small marker flood","small marker rain","quiet day home","quiet day rest"],[1,1,0,0])
        model.predict(["holdoutonly holdoutonly"])
        self.assertNotIn("holdoutonly",model[0].vocabulary_)

    def test_unlabeled_file_cannot_be_scored(self):
        with self.assertRaisesRegex(ValueError,"unlabeled"):
            baseline.prepare(pd.DataFrame({"text":["unscored message"]}))

    def test_f1_uses_disaster_as_positive(self):
        m=from_counts([[760,100],[141,496]])
        self.assertAlmostEqual(m["test_f1"],2*496/(2*496+100+141))
        self.assertAlmostEqual(m["test_recall"],496/637)

class TrafficTests(unittest.TestCase):
    def test_repeated_rows_do_not_overweight_an_hour(self):
        raw=pd.read_csv(traffic.EXAMPLE)
        a,profile,weather=traffic.analyze(raw)
        self.assertEqual((a["raw_rows"],a["distinct_hours"],a["excess_timestamp_rows"]),(16,14,2))
        self.assertEqual(profile.loc[profile.hour.eq(7),"weekday"].iloc[0],340)
        rain=weather.set_index("weather_description").loc["light rain"]
        self.assertEqual(rain.n_hours,3)
        self.assertAlmostEqual(rain.mean_residual,(-40+40-20)/3)
        self.assertGreater(a["missing_clock_hours"],0)

    def test_conflicting_volume_is_not_arbitrarily_retained(self):
        d=pd.read_csv(traffic.EXAMPLE)
        d.loc[2,"traffic_volume"]=301
        with self.assertRaisesRegex(ValueError,"conflicting"):traffic.analyze(d)

    def test_documented_uci_archive_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath=Path(tmp)/"uci.zip"
            with ZipFile(zpath,"w") as z:
                z.writestr("Metro_Interstate_Traffic_Volume.csv.gz",gzip.compress(traffic.EXAMPLE.read_bytes()))
            self.assertEqual(len(traffic.load(zpath)),16)

if __name__=="__main__":unittest.main()

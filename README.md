# Data science projects

Five small studies from the Dataquest Python, Pandas, visualization, and TensorFlow courses. Each folder starts with the result and shows where it came from.

| Project | What stood out |
|---|---|
| [Chest X-rays](projects/chest_xray/) | ResNet50 missed 7 of 390 pneumonia-labeled images and flagged 82 of 234 normal images. The simplest CNN called every image positive. |
| [Disaster tweets](projects/disaster_tweets/) | DistilBERT scored 0.805 on disaster-class F1, compared with 0.716 for a TF-IDF baseline on the same labeled holdout. |
| [I-94 traffic](projects/i94_traffic/) | Counting rows instead of hours would give extra weight to times with more than one weather label. |
| [Hacker News comments](projects/hacker_news/) | At 15:00 the average Ask HN post had 38.59 comments, but the median was 3. |
| [Used-car listings](projects/used_car_listings/) | A price and registration-year audit left 46,681 of 50,000 listings. The six-brand price ranking held up under stricter filters. |

The image, text, and traffic projects have notebooks with saved outputs. The two smaller projects use short Python scripts and include the aggregate tables from their course runs.

## Run it locally

Use Python 3.12 and run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
python run_portfolio.py
python -m unittest discover -s tests -v
```

The first three reports write charts and JSON under `outputs/`. The small projects can print the saved tables or take a local course CSV. Their READMEs show which setting to edit for a local file. The raw course datasets and model weights are not bundled.

The projects are AI-assisted adaptations of work run during Dataquest study sessions. The original course runs supplied the saved results. The scripts, checks and walkthroughs here were prepared with AI assistance; see each project for what can be rerun from the files provided.

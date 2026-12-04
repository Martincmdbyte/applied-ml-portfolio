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

## Capstone projects

Each study includes its own run instructions, prediction script, and saved evaluation results.

| Project | Result |
| --- | --- |
| [Crop disease detection in Ghana](projects/ghana_crop_disease/) | Tiling raised correct-label recall on small disease boxes from 2.8% to 15.5%. Overall mAP at IoU 0.50 stayed below 1%. |
| [Voice commands in noisy recordings](projects/noisy_voice_commands/) | Training on a mix of both audio conditions raised very-noisy accuracy from 96.0% to 97.9%. |
| [Major and minor chord recognition](projects/major_minor_chords/) | Triad-fit features reached 94.0% accuracy on held-out recording families. |
| [Melbourne house price prediction](projects/melbourne_house_prices/) | The model reduced mean absolute error from A$300,731 to A$148,517 on later sales. |

## Version 2 additions

Two projects have a `v2/` folder next to the original work, which is unchanged. Both re-analyse saved results without retraining. They were written with help from an AI assistant.

- [Chest X-rays v2](projects/chest_xray/v2/): bootstrap error bars, plus thresholds chosen on one half of the 624 test scores and checked on the other half. With a threshold that keeps 95% sensitivity, ResNet50 flagged 48 normal images instead of 82 and missed 21 pneumonia images instead of 7.
- [Disaster tweets v2](projects/disaster_tweets/v2/): 95% intervals on holdout F1. Only DistilBERT (0.805, interval 0.780 to 0.828) clearly beats the TF-IDF baseline.

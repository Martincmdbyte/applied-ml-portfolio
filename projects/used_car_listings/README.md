# What survived the used-car listing cleanup?

The starting file had 50,000 German eBay classifieds. After converting price and mileage from strings, keeping asking prices from 1 to 350,000 removed 1,435 rows, including 1,421 with a price of zero. Limiting registration years to 1900–2016 removed another 1,884. That left **46,681 listings**. The upper year limit comes from when the listings were collected.

Audi had the highest average asking price of the six brands with more than 5% of the cleaned sample: **9,336.69**, with a median of **6,350**. Opel was at the other end, with a mean of **2,975.24** and a median of **1,649.50**. Raising the minimum price to 500 and the earliest registration year to 1950 changed the averages but kept the same ordering by mean. The [saved comparison](recorded_brands.csv) includes both sets of figures.

Blank damage status stays unknown. It would be easy to count a blank as “no damage” and quietly change what the sample says. These are asking prices in the dataset's units; the price differences also reflect which models, years and conditions each brand had in the sample.

## Try it

From the repository root, with pandas installed:

```sh
python projects/used_car_listings/analyze.py
python projects/used_car_listings/analyze.py path/to/autos.csv
```

The first command shows the saved results. With the original course CSV, the second reports how many rows survive each cut and rebuilds the two brand comparisons. The reader tries UTF-8 first and falls back to Latin-1, which was needed for the archived run.

Source: Dataquest's *Exploring eBay Car Sales Data* project in Introduction to Pandas and NumPy for Data Analysis. The course CSV isn't included.

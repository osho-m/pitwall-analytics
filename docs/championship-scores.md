# Why all 22 drivers have 420 points

Section 7 creates its training target from driver ratings, points so far, career wins and seeded noise. It multiplies the score by 45, adds another noise term, then clips the result to the range 0–420. Every row in the [saved file](../f1_2026_championship_prediction.csv) reaches that ceiling.

Run this from the repository root to compare the constructed target with the fitted values.

```python
import pandas as pd

scores = pd.read_csv("f1_2026_championship_prediction.csv")
print(scores.value_counts(["projected_2026_pts", "gb_predicted_pts"]))
```

The single pair `(420.0, 420.0)` appears 22 times. The regressor fits and predicts on the same driver rows, so agreement here measures how closely it reproduces that constant target.

When experimenting with the formula, inspect the range before clipping and count distinct targets after clipping. A ranking needs more than one distinct value.

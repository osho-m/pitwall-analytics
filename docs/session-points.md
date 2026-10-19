# Count points once per session

The [2026 results](../f1_2026_results_so_far.csv) contain 22 drivers in each of three sessions. China Sprint and China Qualifying share race ID `R02`, so keep `session_type` in the row key.

```python
import pandas as pd

sessions = pd.read_csv("f1_2026_results_so_far.csv")
assert not sessions.duplicated(["race_id", "session_type", "driver"]).any()
points = sessions.groupby("driver")["points_earned"].sum()
print(points.loc["George Russell"])  # 33
```

Russell earned 25 points in the race, 8 in the sprint and 0 in qualifying. His `cumulative_points` field already says 33 on each of those rows. Summing that column would give 99.

For race finishes alone, filter to `session_type == "Race"` before reading `position`. The sprint and qualifying rows have positions of their own.

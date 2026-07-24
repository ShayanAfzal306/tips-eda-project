"""
generate_data.py
----------------
Generates a synthetic restaurant tips dataset and saves it as a CSV file
under data/tips_data.csv. This keeps the project fully self-contained
(no internet dependency to fetch a dataset when someone clones the repo).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 250

days = np.random.choice(["Thur", "Fri", "Sat", "Sun"], size=N, p=[0.2, 0.15, 0.35, 0.3])
times = np.where(np.isin(days, ["Sat", "Sun"]),
                  np.random.choice(["Lunch", "Dinner"], size=N, p=[0.3, 0.7]),
                  np.random.choice(["Lunch", "Dinner"], size=N, p=[0.6, 0.4]))
sex = np.random.choice(["Male", "Female"], size=N, p=[0.55, 0.45])
smoker = np.random.choice(["Yes", "No"], size=N, p=[0.38, 0.62])
size = np.random.choice([1, 2, 3, 4, 5, 6], size=N, p=[0.05, 0.45, 0.2, 0.2, 0.06, 0.04])

# total_bill roughly scales with party size, with some noise
base_bill = 8 + size * 5.5
total_bill = np.round(base_bill + np.random.normal(0, 4, size=N), 2)
total_bill = np.clip(total_bill, 3, None)

# tip is roughly ~16% of bill, with noise, slightly lower for smokers
tip_pct = np.random.normal(0.16, 0.04, size=N)
tip_pct = np.where(smoker == "Yes", tip_pct - 0.01, tip_pct)
tip = np.round(total_bill * tip_pct, 2)
tip = np.clip(tip, 0.5, None)

# introduce a few missing values to mirror real-world messiness
missing_idx = np.random.choice(N, size=8, replace=False)
size_arr = size.astype(float)
size_arr[missing_idx] = np.nan

df = pd.DataFrame({
    "total_bill": total_bill,
    "tip": tip,
    "sex": sex,
    "smoker": smoker,
    "day": days,
    "time": times,
    "size": size_arr,
})

df.to_csv("data/tips_data.csv", index=False)
print(f"Saved {len(df)} rows to data/tips_data.csv")

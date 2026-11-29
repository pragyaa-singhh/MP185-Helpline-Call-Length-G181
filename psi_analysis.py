import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/train.csv")
later = pd.read_csv("data/raw/later.csv")

numeric_cols = train.select_dtypes(include=np.number).columns.tolist()

def calculate_psi(train_col, later_col, bins=10):
    train_col = train_col.dropna()
    later_col = later_col.dropna()

    breakpoints = np.unique(np.percentile(train_col, np.linspace(0, 100, bins + 1)))

    if len(breakpoints) < 2:
        return 0.0

    train_counts = np.histogram(train_col, bins=breakpoints)[0]
    later_counts = np.histogram(later_col, bins=breakpoints)[0]

    train_pct = train_counts / len(train_col)
    later_pct = later_counts / len(later_col)

    train_pct = np.clip(train_pct, 0.0001, None)
    later_pct = np.clip(later_pct, 0.0001, None)

    psi = np.sum((later_pct - train_pct) * np.log(later_pct / train_pct))
    return psi

print("PSI ANALYSIS: TRAIN vs LATER")
print("=" * 50)

for col in numeric_cols:
    if col in later.columns:
        psi = calculate_psi(train[col], later[col])
        print(f"{col}: {psi:.4f}")
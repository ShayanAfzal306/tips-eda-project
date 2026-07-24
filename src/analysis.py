"""
analysis.py
-----------
Exploratory Data Analysis on a restaurant tips dataset.

Covers:
  - Pandas: loading, cleaning, filtering, groupby
  - NumPy: vectorized computations
  - Matplotlib: figure/axes control, subplots, conditional coloring
  - Seaborn: statistical plots (scatter, bar, box, violin, heatmap, pairplot)

Run from the project root with:
    python src/analysis.py

All charts are saved as PNG files into the outputs/ folder.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

DATA_PATH = "data/tips_data.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load the dataset and handle missing values."""
    df = pd.read_csv(path)

    print("Initial shape:", df.shape)
    print("Missing values per column:\n", df.isna().sum())

    # Fill missing 'size' with the median party size (reassign, not inplace=True,
    # to avoid the SettingWithCopyWarning pitfall)
    df["size"] = df["size"].fillna(df["size"].median())
    df["size"] = df["size"].astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a couple of derived columns using NumPy/Pandas."""
    df["tip_pct"] = np.round(df["tip"] / df["total_bill"] * 100, 2)

    # Conditional column, built the vectorized way (np.where) instead of .apply
    df["bill_level"] = np.where(df["total_bill"] > df["total_bill"].median(),
                                 "Above median", "Below median")
    return df


def summary_stats(df: pd.DataFrame) -> None:
    print("\n--- Summary statistics ---")
    print(df.select_dtypes(include=np.number).describe())

    print("\n--- Average tip % by day and time ---")
    print(df.groupby(["day", "time"])["tip_pct"].mean().round(2))


def plot_scatter_bill_vs_tip(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="total_bill", y="tip", hue="smoker", ax=ax)
    ax.set_title("Tip vs Total Bill by Smoker Status")
    ax.set_xlabel("Total Bill ($)")
    ax.set_ylabel("Tip ($)")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/scatter_bill_vs_tip.png", dpi=150)
    plt.close(fig)


def plot_avg_tip_by_day_time(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=df, x="day", y="tip", hue="time",
                order=["Thur", "Fri", "Sat", "Sun"], ax=ax)
    ax.set_title("Average Tip by Day and Time")
    ax.set_ylabel("Average Tip ($)")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/bar_avg_tip_by_day_time.png", dpi=150)
    plt.close(fig)


def plot_bill_distribution_by_day_sex(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="day", y="total_bill", hue="sex",
                order=["Thur", "Fri", "Sat", "Sun"], ax=ax)
    ax.set_title("Total Bill Distribution by Day and Sex")
    ax.set_ylabel("Total Bill ($)")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/box_bill_by_day_sex.png", dpi=150)
    plt.close(fig)


def plot_conditional_bar_colors(df: pd.DataFrame) -> None:
    """Pure Matplotlib example: manually color bars by a condition."""
    avg_tip_by_day = df.groupby("day")["tip"].mean().reindex(["Thur", "Fri", "Sat", "Sun"])
    colors = ["#d64545" if v < avg_tip_by_day.mean() else "#3f9142" for v in avg_tip_by_day]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(avg_tip_by_day.index, avg_tip_by_day.values, color=colors)
    ax.set_title("Average Tip by Day (red = below overall average)")
    ax.set_ylabel("Average Tip ($)")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/matplotlib_conditional_bar.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[["total_bill", "tip", "size", "tip_pct"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Matrix")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/heatmap_correlation.png", dpi=150)
    plt.close(fig)


def plot_combined_subplots(df: pd.DataFrame) -> None:
    """Matplotlib + Seaborn combined: subplots with the ax= pattern."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.violinplot(data=df, x="day", y="total_bill",
                    order=["Thur", "Fri", "Sat", "Sun"], ax=axes[0])
    axes[0].set_title("Total Bill Distribution by Day")

    sns.scatterplot(data=df, x="total_bill", y="tip", hue="time", ax=axes[1])
    axes[1].set_title("Total Bill vs Tip by Time")

    sns.histplot(data=df, x="size", discrete=True, ax=axes[2])
    axes[2].set_title("Party Size Distribution")

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/combined_subplots.png", dpi=150)
    plt.close(fig)


def plot_pairplot(df: pd.DataFrame) -> None:
    grid = sns.pairplot(df[["total_bill", "tip", "size", "smoker"]], hue="smoker")
    grid.fig.suptitle("Pairwise Relationships", y=1.02)
    grid.savefig(f"{OUTPUT_DIR}/pairplot.png", dpi=150)
    plt.close(grid.fig)


def main():
    df = load_and_clean_data(DATA_PATH)
    df = engineer_features(df)
    summary_stats(df)

    plot_scatter_bill_vs_tip(df)
    plot_avg_tip_by_day_time(df)
    plot_bill_distribution_by_day_sex(df)
    plot_conditional_bar_colors(df)
    plot_correlation_heatmap(df)
    plot_combined_subplots(df)
    plot_pairplot(df)

    print(f"\nAll charts saved to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()

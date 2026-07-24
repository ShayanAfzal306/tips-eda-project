# Restaurant Tips — Exploratory Data Analysis

A small end-to-end EDA project analyzing patterns in restaurant tipping behavior,
built with **NumPy**, **Pandas**, **Matplotlib**, and **Seaborn**.

The project is fully self-contained: the dataset is generated locally
(`src/generate_data.py`), so there's no external download required to run it.

## Project Structure

```
tips-eda-project/
├── data/
│   └── tips_data.csv          # generated dataset
├── src/
│   ├── generate_data.py       # creates the synthetic dataset
│   └── analysis.py            # main EDA + visualization script
├── outputs/                   # generated charts (PNG)
├── requirements.txt
└── README.md
```

## What This Project Covers

- **Pandas** — loading data, handling missing values (`fillna`), feature
  engineering with vectorized conditions (`np.where`), and `groupby`/`agg`
  for summary statistics.
- **NumPy** — vectorized computation for derived columns (e.g. tip percentage).
- **Matplotlib** — the Figure/Axes object-oriented pattern, manual conditional
  bar coloring, multi-panel subplots, and saving figures to disk.
- **Seaborn** — `scatterplot`, `barplot`, `boxplot`, `violinplot`, `heatmap`,
  and `pairplot`, including the `hue` parameter for automatic grouping, and
  combining Seaborn with Matplotlib subplots via the `ax=` parameter.

## Setup

```bash
git clone <your-repo-url>
cd tips-eda-project
pip install -r requirements.txt
```

## Running the Project

```bash
python src/generate_data.py   # generates data/tips_data.csv
python src/analysis.py        # runs analysis, saves charts to outputs/
```

Console output includes summary statistics and average tip percentage by
day/time. All charts are saved as PNGs in `outputs/`.

## Sample Outputs

| Chart | Description |
|---|---|
| `scatter_bill_vs_tip.png` | Relationship between total bill and tip, colored by smoker status |
| `bar_avg_tip_by_day_time.png` | Average tip by day, split by lunch/dinner |
| `box_bill_by_day_sex.png` | Total bill distribution by day and sex |
| `matplotlib_conditional_bar.png` | Pure Matplotlib bar chart with manual conditional coloring |
| `heatmap_correlation.png` | Correlation matrix of numeric columns |
| `combined_subplots.png` | Violin plot, scatter plot, and histogram combined via Matplotlib subplots |
| `pairplot.png` | Pairwise relationships across all numeric variables |

## Key Insights (example findings from the generated dataset)

- Average tip percentage tends to be slightly higher on Thursdays and Sundays.
- Larger party sizes generally correlate with a higher total bill (as expected),
  though tip percentage doesn't scale as consistently.
- Non-smokers tip a marginally higher percentage on average than smokers.

## License

This project is open for personal and educational use.

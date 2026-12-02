from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ingested" / "airline_passenger_satisfaction.csv"
OUT = ROOT / "reports" / "eda"

def run_eda():
    df = pd.read_csv(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text(
        f"Shape: {df.shape}\n\nMissing values:\n{df.isna().sum().to_string()}"
        f"\n\nDuplicates: {df.duplicated().sum()}\n\nTarget distribution:\n"
        f"{df['Satisfaction'].value_counts().to_string()}\n\nNumeric summary:\n"
        f"{df.describe().to_string()}",
        encoding="utf-8"
    )
    sns.countplot(data=df, x="Satisfaction")
    plt.title("Passenger Satisfaction Distribution")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(OUT / "target_distribution.png", dpi=150)
    plt.close()

    numeric = df.select_dtypes(include="number").drop(columns=["ID"], errors="ignore")
    for col in numeric.columns:
        safe_name = col.lower().replace(" ", "_")
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=col, kde=True)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(OUT / f"distribution_{safe_name}.png", dpi=120)
        plt.close()

        plt.figure(figsize=(7, 3))
        sns.boxplot(data=df, x=col)
        plt.title(f"Outlier review: {col}")
        plt.tight_layout()
        plt.savefig(OUT / f"boxplot_{safe_name}.png", dpi=120)
        plt.close()

    plt.figure(figsize=(14, 10))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
    plt.title("Numerical Feature Correlation")
    plt.tight_layout()
    plt.savefig(OUT / "correlation_heatmap.png", dpi=150)
    plt.close()
    print(f"EDA outputs saved to {OUT}")

if __name__ == "__main__":
    run_eda()

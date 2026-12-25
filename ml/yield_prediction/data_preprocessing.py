
from pathlib import Path
import pandas as pd

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_PATH = ROOT_DIR / "datasets" / "raw" / "haryana_wheat_yield_raw.csv"
PROCESSED_PATH = ROOT_DIR / "datasets" / "processed" / "haryana_wheat_yield_processed.csv"


def load_data():
    """Load the original dataset."""
    df = pd.read_csv(RAW_PATH)

    print("Original dataset shape:", df.shape)
    return df


def preprocess_data(df):
    """Clean and prepare the wheat yield dataset."""

    # Select required columns
    df = df[
        [
            "Year",
            "Dist Name",
            "WHEAT AREA (1000 ha)",
            "WHEAT PRODUCTION (1000 tons)",
            "WHEAT YIELD (Kg per ha)",
        ]
    ].copy()

    # Rename columns
    df.rename(
        columns={
            "Year": "year",
            "Dist Name": "district",
            "WHEAT AREA (1000 ha)": "area_1000_ha",
            "WHEAT PRODUCTION (1000 tons)": "production_1000_tons",
            "WHEAT YIELD (Kg per ha)": "yield_kg_per_ha",
        },
        inplace=True,
    )

    # Remove duplicate records
    df.drop_duplicates(subset=["district", "year"], inplace=True)

    # Remove invalid records
    df = df[
        (df["area_1000_ha"] > 0)
        & (df["production_1000_tons"] >= 0)
        & (df["yield_kg_per_ha"] >= 0)
    ]

    # Sort records chronologically
    df.sort_values(["district", "year"], inplace=True)

    # Drop production to avoid target leakage
    df.drop(columns=["production_1000_tons"], inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df


def save_data(df):
    """Save processed dataset."""
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print("\nProcessed dataset saved successfully!")
    print("Location:", PROCESSED_PATH)


if __name__ == "__main__":
    data = load_data()

    print("\nPreprocessing data...")
    processed_data = preprocess_data(data)

    print("\nProcessed dataset:")
    print(processed_data.head())

    print("\nDataset information:")
    print(processed_data.info())

    print("\nMissing values:")
    print(processed_data.isnull().sum())

    save_data(processed_data)

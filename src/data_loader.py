"""
Data loading and preparation layer.

Reads from a data/ directory (mounted at runtime). Converts raw interaction
rows into per-(user, app) confidence scores used by the recommender model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Confidence weights per AppsFlyer event type
# Ordered by user intent/commitment (strongest signal first).
# ---------------------------------------------------------------------------
EVENT_WEIGHTS: dict[str, float] = {
    "af_purchase": 6.0,              # strongest signal: user paid
    "af_complete_registration": 5.0, # high intent: completed onboarding
    "af_level_achieved": 4.5,        # engaged enough to progress in-app
    "af_install": 4.0,               # committed to downloading
    "af_open": 3.0,                  # actively ran the app
    "af_click": 2.0,                 # mild interest shown on an ad
    "af_view": 1.0,                  # passive ad impression
}

# Duration bonus applied only to af_open events:
#   bonus = min(log(1 + seconds) * DURATION_SCALE, DURATION_CAP)
# Rewards meaningful sessions without letting outliers dominate.
DURATION_SCALE = 0.3
DURATION_CAP = 2.0


def load_data(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load interactions, apps, and users CSVs from *data_dir*.

    Returns:
        (interactions_df, apps_df, users_df)
    """
    data_dir = Path(data_dir)
    interactions = pd.read_csv(data_dir / "interactions.csv")
    apps = pd.read_csv(data_dir / "apps.csv")
    users = pd.read_csv(data_dir / "users.csv")
    return interactions, apps, users


def weight_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    """Convert raw interaction rows into (user_id, app_id, confidence) triples.

    Steps:
    1. Map event_name to a base weight (unknown events fall back to 1.0).
    2. Add a log-scaled duration bonus for af_open events.
    3. Aggregate: sum confidence per (user_id, app_id) pair so each pair
       appears once with a cumulative signal strength.

    Returns a DataFrame with columns: user_id, app_id, confidence.
    """
    df = interactions[["user_id", "app_id", "event_name", "duration_seconds"]].copy()

    # Step 1 — base weight
    df["weight"] = df["event_name"].map(EVENT_WEIGHTS).fillna(1.0)

    # Step 2 — duration bonus (only for opens with a valid duration)
    open_mask = df["event_name"] == "af_open"
    # Only apply bonus to positive durations; negative/zero values produce NaN from log1p
    has_duration = df["duration_seconds"].notna() & (df["duration_seconds"] > 0)
    bonus_mask = open_mask & has_duration

    duration_vals = df.loc[bonus_mask, "duration_seconds"].astype(float)
    bonus = np.clip(np.log1p(duration_vals) * DURATION_SCALE, 0.0, DURATION_CAP)
    df.loc[bonus_mask, "weight"] += bonus.values

    # Step 3 — aggregate per (user, app) pair
    weighted = (
        df.groupby(["user_id", "app_id"], sort=False)["weight"]
        .sum()
        .reset_index()
        .rename(columns={"weight": "confidence"})
    )
    return weighted

if __name__ == "__main__":
    interactions, apps, users = load_data("data/")
    result = weight_interactions(interactions)
    print("Shape:", result.shape)
    print("Columns:", result.columns.tolist())
    print("Confidence stats:\n", result["confidence"].describe().round(2))
    print("NaN count:", result.isna().sum().sum())
    print("\nSample rows:")
    print(result.head(10))
"""
Unit tests for HybridRecommender.

Tests run entirely in-memory with synthetic DataFrames — no CSV files needed.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.recommender import HybridRecommender


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def apps_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "app_id":    ["a_001", "a_002", "a_003", "a_004", "a_005"],
            "platform":  ["android", "android", "ios", "android", "ios"],
            "status":    ["active", "active", "active", "blocked", "active"],
            "category":  ["Games", "Finance", "Health", "Games", "Music"],
        }
    )


@pytest.fixture()
def users_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id":  ["u_001", "u_002"],
            "platform": ["android", "ios"],
        }
    )


@pytest.fixture()
def train_df() -> pd.DataFrame:
    """Minimal training set: u_001 (android) and u_002 (ios)."""
    return pd.DataFrame(
        {
            "user_id": [
                "u_001", "u_001", "u_001", "u_001", "u_001",
                "u_002", "u_002",
            ],
            "app_id": [
                "a_001", "a_002", "a_003", "a_001", "a_002",
                "a_003", "a_005",
            ],
            "event_name": [
                "af_install", "af_click", "af_view",
                "af_open", "af_install",
                "af_open", "af_install",
            ],
            "interaction_type": [
                "install", "click", "view",
                "open", "install",
                "open", "install",
            ],
            "duration_seconds": [
                None, None, None, 120.0, None,
                60.0, None,
            ],
            "event_time": pd.to_datetime(
                [
                    "2026-01-01", "2026-01-02", "2026-01-03",
                    "2026-01-04", "2026-01-05",
                    "2026-01-01", "2026-01-02",
                ]
            ),
        }
    )


@pytest.fixture()
def model(train_df, apps_df, users_df) -> HybridRecommender:
    rec = HybridRecommender()
    rec.fit(train_df, apps_df=apps_df, users_df=users_df)
    return rec


# ---------------------------------------------------------------------------
# fit() tests
# ---------------------------------------------------------------------------


def test_fit_returns_self(train_df, apps_df, users_df):
    rec = HybridRecommender()
    result = rec.fit(train_df, apps_df=apps_df, users_df=users_df)
    assert result is rec


def test_fit_without_optional_dfs(train_df):
    """fit() must work even without apps_df / users_df."""
    rec = HybridRecommender()
    rec.fit(train_df)
    recs = rec.recommend("u_001", n=2)
    assert isinstance(recs, list)


# ---------------------------------------------------------------------------
# recommend() — known user
# ---------------------------------------------------------------------------


def test_recommend_returns_list_of_strings(model):
    recs = model.recommend("u_001", n=2)
    assert isinstance(recs, list)
    assert all(isinstance(r, str) for r in recs)


def test_recommend_returns_exactly_n_items(model):
    for n in (1, 2, 3):
        assert len(model.recommend("u_001", n=n)) == n


def test_recommend_no_duplicates(model):
    recs = model.recommend("u_001", n=5)
    assert len(recs) == len(set(recs))


def test_recommend_filters_blocked_apps(model):
    recs = model.recommend("u_001", n=5)
    assert "a_004" not in recs  # a_004 is blocked


# ---------------------------------------------------------------------------
# recommend() — cold-start (unknown user)
# ---------------------------------------------------------------------------


def test_recommend_unknown_user_does_not_crash(model):
    recs = model.recommend("u_UNKNOWN_XYZ", n=3)
    assert isinstance(recs, list)
    assert len(recs) == 3


def test_recommend_unknown_user_no_blocked_apps(model):
    recs = model.recommend("u_UNKNOWN_XYZ", n=5)
    assert "a_004" not in recs


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def test_recommend_before_fit_raises():
    rec = HybridRecommender()
    with pytest.raises(RuntimeError, match="fit()"):
        rec.recommend("u_001", n=5)

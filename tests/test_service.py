"""
Integration tests for the FastAPI service.

The lifespan (data loading + model training) is patched out so tests run
without the CSV dataset and complete in milliseconds.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Client fixture — patches load_data and HybridRecommender so the lifespan
# runs cleanly without touching the filesystem or training a real model.
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    with (
        patch("src.service.load_data") as mock_load,
        patch("src.service.HybridRecommender") as MockRec,
    ):
        mock_load.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

        mock_rec = MagicMock()
        mock_rec.recommend.return_value = ["a_001", "a_002", "a_003"]
        MockRec.return_value = mock_rec

        from src.service import app

        with TestClient(app) as c:
            yield c


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_health_ok_when_ready(client):
    resp = client.get("/health")
    assert resp.json()["status"] == "ok"


def test_health_loading_before_ready():
    """When _state.ready is False the endpoint should return 'loading'."""
    with (
        patch("src.service.load_data") as mock_load,
        patch("src.service.HybridRecommender") as MockRec,
    ):
        mock_load.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        MockRec.return_value = MagicMock()

        from src import service
        from src.service import app

        with TestClient(app) as c:
            # Forcefully set not-ready after lifespan completes
            service._state.ready = False
            resp = c.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "loading"
            # Restore so other tests are not affected
            service._state.ready = True


# ---------------------------------------------------------------------------
# /recommend — valid inputs
# ---------------------------------------------------------------------------


def test_recommend_valid_returns_200(client):
    resp = client.get("/recommend?user_id=u_000123&n=3")
    assert resp.status_code == 200


def test_recommend_valid_response_shape(client):
    resp = client.get("/recommend?user_id=u_000123&n=3")
    body = resp.json()
    assert body["user_id"] == "u_000123"
    assert isinstance(body["recommendations"], list)
    assert len(body["recommendations"]) == 3


def test_recommend_unknown_user_returns_200(client):
    """Unknown users fall back to popularity — must not crash."""
    from src import service

    service._state.recommender.recommend.return_value = ["a_pop1", "a_pop2"]
    resp = client.get("/recommend?user_id=u_DOES_NOT_EXIST&n=2")
    assert resp.status_code == 200
    assert len(resp.json()["recommendations"]) == 2


# ---------------------------------------------------------------------------
# /recommend — invalid inputs → 422
# ---------------------------------------------------------------------------


def test_recommend_missing_user_id(client):
    resp = client.get("/recommend?n=5")
    assert resp.status_code == 422


def test_recommend_missing_n(client):
    resp = client.get("/recommend?user_id=u_001")
    assert resp.status_code == 422


def test_recommend_n_zero(client):
    resp = client.get("/recommend?user_id=u_001&n=0")
    assert resp.status_code == 422


def test_recommend_n_too_large(client):
    resp = client.get("/recommend?user_id=u_001&n=101")
    assert resp.status_code == 422


def test_recommend_n_negative(client):
    resp = client.get("/recommend?user_id=u_001&n=-1")
    assert resp.status_code == 422


def test_recommend_n_not_integer(client):
    resp = client.get("/recommend?user_id=u_001&n=abc")
    assert resp.status_code == 422


def test_recommend_empty_user_id(client):
    resp = client.get("/recommend?user_id=&n=5")
    assert resp.status_code == 422

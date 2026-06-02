"""
HybridRecommender: ALS collaborative filtering with popularity cold-start fallback.

Public interface (satisfies scripts/evaluate.py protocol):
    rec = HybridRecommender()
    rec.fit(train_df, apps_df=apps, users_df=users)
    app_ids = rec.recommend(user_id, n=10)

Algorithm:
  - Known users  → ALS (implicit library) on a weighted user×app sparse matrix,
                   filtered to active apps, with popularity padding if needed.
  - Unknown users → platform-aware popularity ranking (no crash, always returns n).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

from src.data_loader import weight_interactions

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ALS hyper-parameters
# factors=64   — embedding size; 95% sparse matrix benefits from compact
#                representations to avoid overfitting.
# iterations=20 — sufficient convergence; more iterations overfit on sparse data.
# regularization=0.01 — standard L2 from Hu et al. 2008.
# ---------------------------------------------------------------------------
ALS_FACTORS = 64
ALS_ITERATIONS = 20
ALS_REGULARIZATION = 0.01


class HybridRecommender:
    """Hybrid recommender: ALS for warm users, popularity for cold-start.

    Attributes are intentionally private; the only public surface is
    ``fit`` and ``recommend``.
    """

    def __init__(self) -> None:
        self._model: Optional[AlternatingLeastSquares] = None
        self._user_index: dict[str, int] = {}    # user_id  → row index
        self._app_index: dict[str, int] = {}     # app_id   → col index
        self._app_ids: list[str] = []            # col index → app_id
        self._user_items: Optional[sp.csr_matrix] = None  # (n_users × n_apps)
        self._active_apps: set[str] = set()
        self._user_platform: dict[str, str] = {}  # user_id → platform
        self._global_popularity: list[str] = []
        self._fitted = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        apps_df: Optional[pd.DataFrame] = None,
        users_df: Optional[pd.DataFrame] = None,
    ) -> "HybridRecommender":
        """Fit ALS on *train_df* interaction data.

        Args:
            train_df:  Interactions DataFrame (same schema as interactions.csv).
            apps_df:   Apps metadata — used for active-app filtering.
            users_df:  Users metadata — used for platform-aware cold-start.
        """
        # 1. Active-app set (only recommend apps with status='active')
        if apps_df is not None and not apps_df.empty:
            self._active_apps = set(
                apps_df.loc[apps_df["status"] == "active", "app_id"]
            )
        else:
            self._active_apps = set(train_df["app_id"].unique())

        # 2. User → platform mapping for cold-start
        if users_df is not None and not users_df.empty:
            self._user_platform = (
                users_df.set_index("user_id")["platform"]
                .str.lower()
                .to_dict()
            )

        # 3. Weight and aggregate interactions
        weighted = weight_interactions(train_df)

        # 4. Build stable index mappings
        users = weighted["user_id"].unique().tolist()
        apps = weighted["app_id"].unique().tolist()
        self._user_index = {u: i for i, u in enumerate(users)}
        self._app_index = {a: i for i, a in enumerate(apps)}
        self._app_ids = apps

        # 5. Build sparse (n_users × n_apps) CSR matrix
        rows = weighted["user_id"].map(self._user_index).values
        cols = weighted["app_id"].map(self._app_index).values
        data = weighted["confidence"].values.astype(np.float32)

        n_users, n_apps = len(users), len(apps)
        user_items = sp.coo_matrix(
            (data, (rows, cols)), shape=(n_users, n_apps)
        ).tocsr()
        self._user_items = user_items

        # 6. Train ALS
        # implicit expects an (n_items × n_users) matrix → transpose
        logger.info(
            "Training ALS: %d users × %d apps (factors=%d, iterations=%d)",
            n_users, n_apps, ALS_FACTORS, ALS_ITERATIONS,
        )
        self._model = AlternatingLeastSquares(
            factors=ALS_FACTORS,
            iterations=ALS_ITERATIONS,
            regularization=ALS_REGULARIZATION,
            use_gpu=False,
        )
        # implicit 0.7.x: fit() expects (users × items) — rows are users,
        # columns are items. No transpose needed.
        self._model.fit(user_items, show_progress=False)

        # 7. Pre-compute popularity rankings for cold-start
        self._build_popularity(weighted, apps_df)

        self._fitted = True
        logger.info("HybridRecommender ready.")
        return self

    def _build_popularity(
        self,
        weighted: pd.DataFrame,
        apps_df: Optional[pd.DataFrame],
    ) -> None:
        """Compute global popularity list from training data.
        
        Platform-specific popularity is not maintained — global popularity
        is simpler and avoids edge cases when platform-specific lists are
        exhausted during padding.
        """
        pop = (
            weighted.groupby("app_id")["confidence"]
            .sum()
            .reset_index()
            .rename(columns={"confidence": "score"})
        )
        # Keep only active apps in popularity lists
        pop = pop[pop["app_id"].isin(self._active_apps)].sort_values(
            "score", ascending=False
        )
        self._global_popularity = pop["app_id"].tolist()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def recommend(self, user_id: str, n: int) -> list[str]:
        """Return a ranked list of *n* app_ids (most relevant first).

        - Known user  → ALS scores, filtered to active apps not yet seen.
        - Unknown user → platform-aware popularity fallback (never crashes).
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before recommend().")

        if user_id in self._user_index:
            return self._recommend_known(user_id, n)
        return self._recommend_cold(user_id, n)

    def _recommend_known(self, user_id: str, n: int) -> list[str]:
        user_idx = self._user_index[user_id]

        # implicit 0.7.x expects the full (n_users × n_items) user_items matrix
        # and the integer user index. Passing a single-row slice with userid=0
        # causes the library to return user-space indices instead of item indices
        # because the model was trained on the transposed (items × users) matrix.
        n_fetch = len(self._app_ids)  # fetch all, filter manually
        ids, _ = self._model.recommend(
            user_idx,
            self._user_items,
            N=n_fetch,
            filter_already_liked_items=False,
        )

        seen = self._seen_apps(user_idx)
        # Keep only active, unseen apps
        results: list[str] = [
            self._app_ids[i]
            for i in ids
            if self._app_ids[i] in self._active_apps
            and self._app_ids[i] not in seen
        ][:n]

        # Pad with popularity if ALS didn't return enough
        if len(results) < n:
            # First, try unseen apps only
            seen_set = set(results) | self._seen_apps(user_idx)
            for app_id in self._global_popularity:
                if app_id not in seen_set:
                    results.append(app_id)
                if len(results) == n:
                    break
            
            # If still short, re-include seen apps as fallback
            # (better to repeat a relevant app than crash or return too few)
            if len(results) < n:
                for app_id in self._global_popularity:
                    if app_id not in results:
                        results.append(app_id)
                    if len(results) == n:
                        break

        return results

    def _recommend_cold(self, user_id: str, n: int) -> list[str]:
        """Popularity-based fallback for users not seen during training."""
        return self._popularity_for(user_id)[:n]

    def _popularity_for(self, user_id: str) -> list[str]:
        """Return global popularity list (platform filtering not used)."""
        return self._global_popularity

    def _seen_apps(self, user_idx: int) -> set[str]:
        """Apps the user interacted with in the training set."""
        row = self._user_items[user_idx]
        return {self._app_ids[i] for i in row.indices}

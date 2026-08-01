"""Meta-labelling model: predict whether a given signal instance is trustworthy.

The primary models (OU residual, Kalman pairs) decide *direction*. This model
decides *whether to act at all*, and how much conviction to assign. That division
is deliberate: a classifier asked to predict return direction from noisy
financial features will overfit, whereas the narrower question "given that my
statistical model has flagged a dislocation, does this instance look like one
that historically converged?" is learnable from far less signal.

Its output feeds position sizing, so a low-confidence trade is scaled down rather
than being taken at full size or dropped entirely.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.meta_label.labeling import PurgedWalkForwardCV


@dataclass
class MetaModel:
    """A trained meta-labelling classifier and its honest validation score."""

    booster: lgb.LGBMClassifier
    feature_names: list[str]
    cv_auc: float
    cv_scores: list[float]
    feature_importance: pd.Series

    def predict_confidence(self, features: pd.DataFrame) -> pd.Series:
        """P(trade converges) for each signal instance."""
        aligned = features.reindex(columns=self.feature_names).fillna(0.0)
        probabilities = self.booster.predict_proba(aligned)[:, 1]
        return pd.Series(probabilities, index=features.index)


def train_meta_model(
    features: pd.DataFrame,
    labels: pd.Series,
    entry_dates: pd.Series,
    exit_dates: pd.Series,
    params: dict,
    n_splits: int = 5,
    purge_days: int = 10,
    embargo_days: int = 5,
) -> MetaModel:
    """Fit the classifier and score it with purged walk-forward CV.

    The reported AUC comes only from validation folds that were purged and
    embargoed, so it is not inflated by overlapping-label leakage.
    """
    features = features.copy()
    feature_names = list(features.columns)

    cv = PurgedWalkForwardCV(n_splits=n_splits, purge_days=purge_days,
                             embargo_days=embargo_days)

    scores: list[float] = []
    for train_idx, validation_idx in cv.split(entry_dates, exit_dates):
        y_train = labels.iloc[train_idx]
        y_validation = labels.iloc[validation_idx]

        # A fold with one class present cannot produce a meaningful AUC.
        if y_train.nunique() < 2 or y_validation.nunique() < 2:
            continue

        fold_model = lgb.LGBMClassifier(**params, verbose=-1)
        fold_model.fit(features.iloc[train_idx], y_train)

        predictions = fold_model.predict_proba(features.iloc[validation_idx])[:, 1]
        scores.append(float(roc_auc_score(y_validation, predictions)))

    # The deployed model is refit on everything; the CV score above is what is
    # reported, since a score from the final fit would be in-sample.
    final_model = lgb.LGBMClassifier(**params, verbose=-1)
    final_model.fit(features, labels)

    importance = pd.Series(
        final_model.feature_importances_, index=feature_names,
    ).sort_values(ascending=False)

    return MetaModel(
        booster=final_model,
        feature_names=feature_names,
        cv_auc=float(np.mean(scores)) if scores else np.nan,
        cv_scores=scores,
        feature_importance=importance,
    )


def confidence_to_alpha(
    signal_strength: pd.Series,
    confidence: pd.Series,
    min_confidence: float,
) -> pd.Series:
    """Combine signal direction with meta-model conviction into an alpha vector.

    Instances below `min_confidence` are vetoed outright. Above it, the signal is
    scaled by how far conviction exceeds the threshold, so the optimiser sees a
    graded preference rather than a binary gate.
    """
    aligned_confidence = confidence.reindex(signal_strength.index).fillna(0.0)

    scale = ((aligned_confidence - min_confidence) / (1.0 - min_confidence)).clip(lower=0.0)
    return signal_strength * scale

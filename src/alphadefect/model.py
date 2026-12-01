"""AlphaDefect inference: score hot-rolled coils for the alpha (fracture/shape) defect."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .pipeline import PhysicsPreprocessor, TransductiveManifold, engineer_features

HUB_REPO_ID = "kritik2430/alphadefect-steel-defect-detection"
MODEL_FILE = "alphadefect_model.joblib"
RAW_FEATURES = [f"X{i}" for i in range(1, 50)]


def _percentile(reference_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Average-rank percentile of x within a sorted reference sample.

    For values drawn from the reference itself this equals
    scipy.stats.rankdata(reference) / len(reference), the rank normalisation the
    competition ensemble used, so single coils can be scored on the same scale.
    """
    lo = np.searchsorted(reference_sorted, x, side="left")
    hi = np.searchsorted(reference_sorted, x, side="right")
    return (lo + hi + 1) / 2.0 / len(reference_sorted)


@dataclass
class AlphaDefectModel:
    preprocessor: PhysicsPreprocessor
    selected_idx: list[int]
    manifold: TransductiveManifold
    models: dict                      # name -> fitted classifier (refit on all coils)
    weights: dict                     # name -> blend weight (CV PR-AUC share)
    reference_scores: dict            # name -> sorted out-of-fold probabilities on the training coils
    threshold: float                  # defect_score cut-off that maximises out-of-fold F1
    calibrator: object = None         # isotonic map defect_score -> P(defect) at the training base rate
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def save(self, model_dir: str | Path) -> Path:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / MODEL_FILE
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, model_dir: str | Path = "models") -> "AlphaDefectModel":
        return joblib.load(Path(model_dir) / MODEL_FILE)

    @classmethod
    def from_hub(cls, repo_id: str = HUB_REPO_ID, revision: str | None = None) -> "AlphaDefectModel":
        from huggingface_hub import hf_hub_download

        return joblib.load(hf_hub_download(repo_id=repo_id, filename=MODEL_FILE, revision=revision))

    # ------------------------------------------------------------- inference
    def _matrix(self, raw: pd.DataFrame) -> np.ndarray:
        raw = raw.copy()
        missing = [c for c in RAW_FEATURES if c not in raw.columns]
        if missing:
            raise ValueError(f"Missing sensor columns: {missing[:8]}{'...' if len(missing) > 8 else ''}")
        fe = engineer_features(raw)
        X = self.preprocessor.transform(fe)[:, self.selected_idx]
        return self.manifold.transform(X)

    def predict_model_probabilities(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = self._matrix(raw)
        with warnings.catch_warnings():  # LightGBM's harmless feature-name notice
            warnings.simplefilter("ignore", UserWarning)
            return pd.DataFrame({name: m.predict_proba(X)[:, 1] for name, m in self.models.items()},
                                index=raw.index)

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Score coils: defect_score, defect_probability, defect_flag and per-model probabilities.

        `defect_score` is the performance-weighted rank average of the five tree
        models, each model's probability expressed as a percentile of its
        out-of-fold predictions on the training coils (the competition's rank
        averaging, made usable for a single coil).
        `defect_probability` is that score mapped through an isotonic calibrator
        fitted out-of-fold (training defect rate: about 5%).
        `defect_flag` is 1 when defect_score clears the out-of-fold F1-optimal threshold.
        """
        probs = self.predict_model_probabilities(raw)
        score = np.zeros(len(probs))
        for name, w in self.weights.items():
            score += w * _percentile(self.reference_scores[name], probs[name].values)
        out = pd.DataFrame(index=raw.index)
        if "CoilID" in raw.columns:
            out["CoilID"] = raw["CoilID"].values
        out["defect_score"] = np.round(score, 4)
        if self.calibrator is not None:
            out["defect_probability"] = np.round(self.calibrator.predict(score), 4)
        out["defect_flag"] = (score >= self.threshold).astype(int)
        for name in probs.columns:
            out[f"p_{name}"] = np.round(probs[name].values, 4)
        return out

    def explain_inputs(self) -> dict:
        """Per-sensor median and 1st/99th percentiles of the training coils (for UIs)."""
        return self.meta.get("raw_feature_stats", {})


def load_metrics(model_dir: str | Path = "models") -> dict:
    p = Path(model_dir) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}

"""Shared scoring helper so training, business analysis and the app agree."""
from __future__ import annotations

import numpy as np
import pandas as pd


def raw_probability(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(frame[bundle["features"]])[:, 1]


def calibrated_probability(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Probability after isotonic calibration fitted on out-of-fold predictions."""
    raw = raw_probability(bundle, frame)
    calibrator = bundle.get("calibrator")
    if calibrator is None:
        return raw
    return np.asarray(calibrator.predict(raw), dtype=float)

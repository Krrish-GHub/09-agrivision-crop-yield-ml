"""AgriVision Precision Agriculture Yield Forecaster (Gradient Boosted Trees).

Implements Gradient Boosted Regression Stumps (GBM) from scratch to predict
crop yield (tons/hectare) from soil NPK, pH, rainfall, and temperature, plus
computes actionable nutrient/irrigation gap recommendations.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


FEATURES = ["nitrogen", "phosphorus", "potassium", "ph", "rainfall_mm", "temp_c"]


def _true_yield_fn(n: float, p: float, k: float, ph: float, rain: float, temp: float) -> float:
    n_term = 1.6 * math.exp(-((n - 85.0) / 45.0) ** 2)
    p_term = 1.0 * math.exp(-((p - 55.0) / 30.0) ** 2)
    k_term = 1.0 * math.exp(-((k - 50.0) / 30.0) ** 2)
    ph_term = 1.1 * math.exp(-((ph - 6.5) / 1.1) ** 2)
    rain_term = 1.3 * math.exp(-((rain - 650.0) / 320.0) ** 2)
    temp_term = 0.9 * math.exp(-((temp - 24.0) / 8.0) ** 2)
    return 1.2 + n_term + p_term + k_term + ph_term + rain_term + temp_term


@dataclass
class RegressionStump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float

    def predict(self, x: List[float]) -> float:
        return self.left_val if x[self.feature_idx] <= self.threshold else self.right_val


class GradientBoostedYieldModel:
    """Gradient Boosted Decision Stumps (L2 loss) for crop yield prediction."""

    def __init__(self, n_estimators: int = 45, lr: float = 0.2) -> None:
        self.n_estimators = n_estimators
        self.lr = lr
        self.base_pred = 0.0
        self.stumps: List[RegressionStump] = []
        self._fit_synthetic()

    def _fit_synthetic(self) -> None:
        rng = random.Random(2026)
        X: List[List[float]] = []
        y: List[float] = []
        for _ in range(240):
            row = [
                rng.uniform(20, 140),
                rng.uniform(15, 95),
                rng.uniform(15, 95),
                rng.uniform(4.8, 8.2),
                rng.uniform(200, 1100),
                rng.uniform(12, 36),
            ]
            X.append(row)
            y.append(_true_yield_fn(*row) + rng.gauss(0, 0.12))

        self.base_pred = sum(y) / len(y)
        preds = [self.base_pred] * len(y)

        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, preds)]
            best_sse = float("inf")
            best_stump = None

            for f_idx in range(len(FEATURES)):
                vals = sorted(set(row[f_idx] for row in X))
                step = max(1, len(vals) // 12)
                for thr in vals[::step]:
                    left_r = [r for row, r in zip(X, residuals) if row[f_idx] <= thr]
                    right_r = [r for row, r in zip(X, residuals) if row[f_idx] > thr]
                    if not left_r or not right_r:
                        continue
                    lm = sum(left_r) / len(left_r)
                    rm = sum(right_r) / len(right_r)
                    sse = sum((r - lm) ** 2 for r in left_r) + sum((r - rm) ** 2 for r in right_r)
                    if sse < best_sse:
                        best_sse = sse
                        best_stump = RegressionStump(f_idx, thr, lm, rm)

            if best_stump is None:
                break
            self.stumps.append(best_stump)
            for i, row in enumerate(X):
                preds[i] += self.lr * best_stump.predict(row)

    def predict(self, params: Dict[str, float]) -> Dict[str, object]:
        row = [
            float(params.get("nitrogen", 80)),
            float(params.get("phosphorus", 50)),
            float(params.get("potassium", 45)),
            float(params.get("ph", 6.5)),
            float(params.get("rainfall_mm", 620)),
            float(params.get("temp_c", 24)),
        ]
        pred = self.base_pred + sum(self.lr * s.predict(row) for s in self.stumps)
        advice: List[str] = []
        if row[0] < 65:
            advice.append("Increase Nitrogen (+20 kg/ha) to boost vegetative growth.")
        if row[3] < 5.8:
            advice.append("Soil acidic (pH < 5.8): apply agricultural lime.")
        elif row[3] > 7.4:
            advice.append("Soil alkaline (pH > 7.4): apply elemental sulfur.")
        if row[4] < 450:
            advice.append("Low rainfall: schedule supplemental drip irrigation.")
        if not advice:
            advice.append("Soil & climate parameters are near optimal range.")

        return {
            "predicted_yield_t_ha": round(max(0.5, pred), 2),
            "advice": advice,
            "inputs": dict(zip(FEATURES, row)),
        }

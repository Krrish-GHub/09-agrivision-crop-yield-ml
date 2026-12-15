"""Tests for AgriVision Crop Yield Forecaster."""

import unittest

from ml_engine import GradientBoostedYieldModel


class TestAgriVision(unittest.TestCase):
    def test_optimal_soil_outperforms_poor_soil(self) -> None:
        model = GradientBoostedYieldModel()
        optimal = model.predict({"nitrogen": 85, "phosphorus": 55, "potassium": 50, "ph": 6.5, "rainfall_mm": 650, "temp_c": 24})
        poor = model.predict({"nitrogen": 25, "phosphorus": 15, "potassium": 15, "ph": 5.0, "rainfall_mm": 220, "temp_c": 35})
        self.assertGreater(optimal["predicted_yield_t_ha"], poor["predicted_yield_t_ha"] + 1.5)
        self.assertTrue(len(poor["advice"]) >= 2)


if __name__ == "__main__":
    unittest.main()

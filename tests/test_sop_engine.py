
import unittest

from sop_engine import match_sops


class TestSOPEngine(unittest.TestCase):

    def test_extreme_heat(self):
        weather = {"current": {"temperature_2m": 40}}

        result = match_sops(weather, ["running"], [])
        ids = [s["sop_id"] for s in result]

        self.assertIn("SOP-001", ids)

    def test_below_heat_threshold(self):
        weather = {"current": {"temperature_2m": 39.9}}

        result = match_sops(weather, ["running"], [])
        ids = [s["sop_id"] for s in result]

        self.assertNotIn("SOP-001", ids)

    def test_severe_weather_priority(self):
        weather = {
            "current": {
                "wind_speed_10m": 50,
                "wind_gusts_10m": 65
            }
        }

        result = match_sops(weather, ["cycling"], [])

        self.assertEqual(result[0]["sop_id"], "SOP-009")
        self.assertEqual(result[0]["severity"], "critical")

    def test_sustained_rainfall(self):
        weather = {
            "hourly": {
                "precipitation": [5.0, 5.0, 5.0]
            }
        }

        result = match_sops(weather, ["driving"], [])
        ids = [s["sop_id"] for s in result]

        self.assertIn("SOP-012", ids)

    def test_missing_weather_data(self):
        result = match_sops({}, ["driving"], [])

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()

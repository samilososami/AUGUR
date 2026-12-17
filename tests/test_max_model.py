import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # tiny/NumPy-only environments still run the rest of the suite
    torch = None

if torch is not None:
    from augur.contract import Observation
    from augur.max_model import (
        AugurMax,
        AugurMaxConfig,
        AugurMaxModel,
        encode_observation,
    )


@unittest.skipIf(torch is None, "torch no instalado")
class MaxModelTests(unittest.TestCase):
    def test_encode_observation_is_deterministic_and_bounded(self):
        obs = {
            "bssid": "AA:BB:CC:00:00:01",
            "ssid": "Test_1234",
            "wps": {"present": True, "model_name": "DIR-615"},
            "m1": {"serial_number": "1234", "public_key": "ab" * 200},
        }
        first = encode_observation(obs, max_len=128)
        second = encode_observation(Observation.from_dict(obs), max_len=128)
        self.assertEqual(first, second)
        self.assertEqual(first[0], 1)
        self.assertEqual(first[-1], 2)
        self.assertLessEqual(len(first), 128)

    def test_save_load_and_score_interface(self):
        config = AugurMaxConfig(
            max_len=96, d_model=32, n_layers=1, n_heads=2, ffn_dim=64,
            n_brands=3, n_families=3, ranker_hidden=32,
        )
        model = AugurMax(config)
        wrapper = AugurMaxModel(
            model, config, ["UNKNOWN", "OTHER", "TestBrand"],
            ["none", "static_table", "pin24"], 0.5, {"name": "augur-max", "version": 1},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            wrapper.save_checkpoint(path)
            loaded = AugurMaxModel.load(path)
            self.assertEqual(loaded.meta["name"], "augur-max")
            obs = Observation.from_dict({
                "bssid": "AA:BB:CC:00:00:01",
                "ssid": "Test",
                "wps": {"present": True},
            })
            candidates = {
                "12345670": {
                    "weight": 6.0, "algorithms": ["pin24"], "tables": [],
                    "evidence": [], "prefix_len": 9, "model_match": False,
                },
            }
            result = loaded.score(obs, candidates)
            self.assertEqual(list(result), [
                "predictability", "brand", "brand_probability", "family",
                "family_probability", "ranked",
            ])
            self.assertEqual(result["ranked"][0][0], "12345670")
            self.assertTrue(0.0 <= result["predictability"] <= 1.0)
            self.assertIn(result["brand"], loaded.brand_labels)
            empty = loaded.score(obs, {})
            self.assertEqual(empty["ranked"], [])


if __name__ == "__main__":
    unittest.main()

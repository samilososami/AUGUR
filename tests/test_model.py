import tempfile
import unittest
from pathlib import Path

from augur.contract import Observation
from augur.features import (
    CAND_FEATURE_DIM,
    OBS_FEATURE_DIM,
    candidate_features,
    observation_features,
)
from augur.knowledge import KnowledgeBase
from augur.model import TwoHeadNet
from augur.predictor import predict

KB = KnowledgeBase({
    "schema_version": 1,
    "prefix_algos": [{"prefix": "AA:BB:CC:", "algo": "pin24"}],
    "algo_models": {"pin24": ["Test Router 100"]},
    "static_pins": {},
})


class ModelTests(unittest.TestCase):
    def test_feature_dimensions(self):
        obs = Observation.from_dict({
            "bssid": "AA:BB:CC:00:00:01", "ssid": "Test",
            "wps": {"present": True, "model_name": "Test Router 100"},
        })
        self.assertEqual(observation_features(obs).shape, (OBS_FEATURE_DIM,))
        pool = {
            "33598291": {
                "weight": 6.5, "algorithms": ["pin24"], "tables": [],
                "evidence": ["prefijo"], "prefix_len": 9, "model_match": True,
            },
        }
        pins, cand_x = candidate_features(pool)
        self.assertEqual(pins, ["33598291"])
        self.assertEqual(cand_x.shape, (1, CAND_FEATURE_DIM))

    def test_save_load_and_score(self):
        net = TwoHeadNet.create(["D-Link", "UNKNOWN"], ["pin24", "none", "static_table"], seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            net.save(path)
            loaded = TwoHeadNet.load(path)
        self.assertEqual(loaded.meta["brand_labels"], ["D-Link", "UNKNOWN"])
        obs = Observation.from_dict({
            "bssid": "AA:BB:CC:00:00:01", "ssid": "Test",
            "wps": {"present": True},
        })
        pool = {
            "33598291": {
                "weight": 6.0, "algorithms": ["pin24"], "tables": [],
                "evidence": [], "prefix_len": 9, "model_match": False,
            },
        }
        result = loaded.score(obs, pool)
        self.assertEqual(len(result["ranked"]), 1)
        self.assertAlmostEqual(result["ranked"][0][1], result["predictability"], places=5)
        self.assertIn(result["brand"], ["D-Link", "UNKNOWN"])
        self.assertIn(result["family"], ["pin24", "none", "static_table"])

    def test_predictor_model_integration_and_abstention(self):
        obs = Observation.from_dict({
            "bssid": "AA:BB:CC:00:00:01", "ssid": "Test",
            "wps": {"present": True},
        })
        net = TwoHeadNet.create(["D-Link", "UNKNOWN"], ["pin24", "none", "static_table"], seed=2)
        # Force deterministic brand/family heads and a controlled predictability logit.
        net.params["brand_W"][:] = 0.0
        net.params["brand_W"][:, 0] = 1.0
        net.params["family_W"][:] = 0.0
        net.params["family_W"][:, 0] = 1.0
        net.params["pred_w"][:] = 0.0

        net.params["pred_b"][0] = 4.0
        net.predictability_threshold = 0.5
        res = predict(obs, KB, model=net)
        self.assertEqual(res["verdict"], "predicted")
        self.assertEqual(res["reason_code"], "model_prediction")
        self.assertIn("model", res)
        self.assertEqual(res["router"]["profile"]["brand"], "D-Link")
        self.assertEqual(res["router"]["profile"]["wps_stack"], "24-bit PIN")
        self.assertEqual(len(res["candidates"]), 1)

        net.params["pred_b"][0] = -4.0
        res2 = predict(obs, KB, model=net)
        self.assertEqual(res2["verdict"], "insufficient_evidence")
        self.assertEqual(res2["reason_code"], "model_low_predictability")
        self.assertEqual(res2["candidates"], [])
        self.assertIn("model", res2)


if __name__ == "__main__":
    unittest.main()

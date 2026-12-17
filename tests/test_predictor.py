import unittest

from augur.algorithms import generate_pin, normalize_mac
from augur.contract import Observation
from augur.knowledge import KnowledgeBase
from augur.predictor import predict

PIN24_EXPECTED = generate_pin("pin24", normalize_mac("AA:BB:CC:00:00:01"))

KB_DATA = {
    "schema_version": 1,
    "prefix_algos": [
        {"prefix": "AA:BB:CC:", "algo": "pin24"},
        {"prefix": "DD:EE:FF:88", "algo": "pinASUS"},
    ],
    "algo_models": {
        "pin24": ["Test Router 100"],
        "pinASUS": ["ASUS Test"],
    },
    "static_pins": {
        "AABBCC": {
            "12345670": ["airgeddon"],
        },
        "112233": {
            "12345670": ["airgeddon", "default-wps-pins"],
            "20172527": ["airgeddon"],
            "46264848": ["default-wps-pins"],
            "76229909": ["airgeddon"],
            "62327145": ["airgeddon"],
            "10864111": ["airgeddon"],
            "31957199": ["airgeddon"],
            "30432031": ["airgeddon"],
            "71412252": ["airgeddon"],
            "68175542": ["airgeddon"],
            "05294176": ["airgeddon"],
            "20854836": ["airgeddon"],
        },
    },
}


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase(KB_DATA)

    def _observe(self, bssid, **extra):
        return Observation.from_dict({"bssid": bssid, **extra})

    def test_prefix_algorithm_is_top_candidate(self):
        obs = self._observe("AA:BB:CC:00:00:01", ssid="Test", wps={"present": True})
        result = predict(obs, self.kb)
        self.assertEqual(result["verdict"], "predicted")
        self.assertEqual(result["calibrated"], False)
        self.assertEqual(result["candidates"][0]["pin"], PIN24_EXPECTED)
        self.assertIn("pin24", result["candidates"][0]["algorithms"])
        self.assertEqual(result["router"]["profile"]["model_hints"], ["Test Router 100"])

    def test_model_hint_boosts_algorithm_candidate(self):
        plain = predict(self._observe("AA:BB:CC:00:00:01", wps={"present": True}), self.kb)
        boosted = predict(
            self._observe("AA:BB:CC:00:00:01", wps={"present": True, "model_name": "Test Router 100"}),
            self.kb,
        )
        self.assertGreater(boosted["candidates"][0]["probability"], plain["candidates"][0]["probability"])
        self.assertTrue(any("modelo declarado" in ev for ev in boosted["candidates"][0]["evidence"]))

    def test_unknown_router_abstains_and_asks_for_probe(self):
        obs = self._observe("10:20:30:40:50:60", ssid="Mystery", wps={"present": True})
        result = predict(obs, self.kb)
        self.assertEqual(result["verdict"], "insufficient_evidence")
        self.assertEqual(result["reason_code"], "no_known_profile_match")
        self.assertEqual(result["candidates"], [])
        self.assertIn("No hay evidencia suficiente", result["message"])
        self.assertEqual([a["type"] for a in result["actions"]], ["probe_wps_m1"])

    def test_unknown_router_with_m1_suggests_pixie_check(self):
        obs = self._observe(
            "10:20:30:40:50:60",
            wps={"present": True},
            m1={"serial_number": "9999", "model_name": "Unknown"},
        )
        result = predict(obs, self.kb)
        self.assertEqual(result["verdict"], "insufficient_evidence")
        self.assertEqual(result["candidates"], [])
        self.assertEqual([a["type"] for a in result["actions"]], ["pixie_m1_m3"])

    def test_wps_locked_returns_wait_unlock(self):
        obs = self._observe(
            "AA:BB:CC:00:00:01",
            wps={"present": True, "ap_setup_locked": True},
        )
        result = predict(obs, self.kb)
        self.assertEqual(result["verdict"], "wait_unlock")
        self.assertEqual(result["reason_code"], "wps_locked")
        self.assertEqual(result["candidates"], [])
        self.assertEqual([a["type"] for a in result["actions"]], ["wait_unlock"])

    def test_wps_disabled_returns_not_predictable(self):
        result = predict(self._observe("AA:BB:CC:00:00:01", wps={"present": False}), self.kb)
        self.assertEqual(result["verdict"], "not_predictable")
        self.assertEqual(result["reason_code"], "wps_disabled_or_absent")
        self.assertEqual(result["candidates"], [])

    def test_cap_never_pads_and_defaults_to_ten(self):
        obs = self._observe("11:22:33:00:00:01", wps={"present": True})
        result = predict(obs, self.kb)
        self.assertEqual(result["verdict"], "predicted")
        self.assertEqual(result["max_candidates"], 10)
        self.assertEqual(len(result["candidates"]), 10)
        self.assertTrue(all(0 <= c["probability"] <= 1 for c in result["candidates"]))
        self.assertEqual(result["candidates"], sorted(result["candidates"], key=lambda c: -c["probability"]))

        narrow = predict(obs, self.kb, max_candidates=3)
        self.assertEqual(narrow["max_candidates"], 3)
        self.assertEqual(len(narrow["candidates"]), 3)

        clamped = predict(obs, self.kb, max_candidates=99)
        self.assertEqual(clamped["max_candidates"], 10)
        self.assertEqual(len(clamped["candidates"]), 10)

    def test_single_candidate_is_not_padded(self):
        kb = KnowledgeBase({
            "schema_version": 1,
            "prefix_algos": [],
            "algo_models": {},
            "static_pins": {"445566": {"12345670": ["airgeddon"]}},
        })
        result = predict(self._observe("44:55:66:00:00:01", wps={"present": True}), kb, max_candidates=10)
        self.assertEqual(result["verdict"], "predicted")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["pin"], "12345670")

    def test_management_defaults_match_model_and_ignore_unrelated(self):
        kb = KnowledgeBase({
            "schema_version": 1,
            "prefix_algos": [],
            "algo_models": {},
            "static_pins": {"445566": {"12345670": ["airgeddon"]}},
            "default_credentials": [
                {
                    "brand": "D-Link",
                    "model": "DIR-615 (rev A)",
                    "category": "router",
                    "default_gateway_ip": "192.168.0.1",
                    "default_username": "admin",
                    "default_password": "password",
                    "credential_type": "static",
                    "confidence": "high",
                    "last_verified": "2026-12-17",
                    "source_url": "https://example.invalid",
                },
                {
                    "brand": "D-Link",
                    "model": "DIR-X5460 (EXO AX5400)",
                    "category": "router",
                    "default_gateway_ip": "192.168.0.1",
                    "default_username": "",
                    "default_password": "label",
                    "credential_type": "label-unique",
                    "confidence": "high",
                    "last_verified": "2026-12-17",
                    "source_url": "https://example.invalid",
                },
            ],
        })
        matched = predict(
            self._observe("44:55:66:00:00:01", ssid="DIR-615", wps={"present": True, "model_name": "DIR-615"}),
            kb,
        )
        self.assertEqual(len(matched["router"]["management_defaults"]), 1)
        self.assertEqual(matched["router"]["management_defaults"][0]["default_password"], "password")
        unrelated = predict(
            self._observe("44:55:66:00:00:01", ssid="OtherNet", wps={"present": True, "model_name": "XR-1000"}),
            kb,
        )
        self.assertEqual(unrelated["router"]["management_defaults"], [])

    def test_brand_hint_alone_does_not_match_model_from_other_brand(self):
        kb = KnowledgeBase({
            "schema_version": 1,
            "prefix_algos": [],
            "algo_models": {},
            "static_pins": {},
            "default_credentials": [{
                "brand": "Telenor",
                "model": "Zyxel P8702N",
                "default_username": "",
                "default_password": "",
                "credential_type": "label-unique",
            }],
        })
        self.assertEqual(
            kb.lookup_default_credentials(["DIGIFIBRA-X22U", "ZXHN GateWay"], brand_hint="ZyXEL"),
            [],
        )


if __name__ == "__main__":
    unittest.main()

import unittest

from augur.contract import (
    ContractError,
    Observation,
    normalize_bssid,
    oui_from_bssid,
    resolve_max_candidates,
)


class ContractTests(unittest.TestCase):
    def test_max_candidates_default_cap_and_validation(self):
        self.assertEqual(resolve_max_candidates(None), 10)
        self.assertEqual(resolve_max_candidates(10), 10)
        self.assertEqual(resolve_max_candidates(3), 3)
        self.assertEqual(resolve_max_candidates(50), 10)  # hard product ceiling
        for bad in (0, -1, True, "5", 2.5):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                resolve_max_candidates(bad)

    def test_normalize_bssid(self):
        self.assertEqual(normalize_bssid("aa-bb-cc-dd-ee-ff"), "AA:BB:CC:DD:EE:FF")
        self.assertEqual(normalize_bssid("AABBCCDDEEFF"), "AA:BB:CC:DD:EE:FF")
        self.assertEqual(oui_from_bssid("AA:BB:CC:DD:EE:FF"), "AABBCC")
        with self.assertRaises(ContractError):
            normalize_bssid("not-a-mac")

    def test_parse_observation_defaults(self):
        obs = Observation.from_dict({
            "bssid": "AA:BB:CC:DD:EE:FF",
            "ssid": "Test",
            "wps": {"model_name": "DIR-615", "serial": "1234"},
            "m1": {"serial_number": "5678", "enrollee_nonce": "00" * 16},
        })
        self.assertEqual(obs.bssid, "AA:BB:CC:DD:EE:FF")
        self.assertEqual(obs.oui, "AABBCC")
        self.assertIsNotNone(obs.wps)
        self.assertTrue(obs.wps.present)
        self.assertEqual(obs.wps.serial_number, "1234")
        self.assertEqual(obs.m1.serial_number, "5678")
        self.assertEqual(obs.m1.enrollee_nonce, "00" * 16)

    def test_wps_absent_can_be_explicit(self):
        obs = Observation.from_dict({"bssid": "AA:BB:CC:DD:EE:FF", "wps": {"present": False}})
        self.assertIs(obs.wps.present, False)
        obs2 = Observation.from_dict({"bssid": "AA:BB:CC:DD:EE:FF", "wps": {"enabled": False}})
        self.assertIs(obs2.wps.present, False)

    def test_missing_bssid_rejected(self):
        with self.assertRaises(ContractError):
            Observation.from_dict({"ssid": "Test"})


if __name__ == "__main__":
    unittest.main()

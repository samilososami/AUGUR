import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pixie_test import classify, mask_sensitive  # noqa: E402


class PixieTestHelpers(unittest.TestCase):
    def test_mask_sensitive_hides_wpa_psk(self):
        text = "WPA PSK: 'SuperSecret123'\nWPS pin: '12345670'"
        masked = mask_sensitive(text)
        self.assertNotIn("SuperSecret123", masked)
        self.assertIn("WPA PSK: '***'", masked)

    def test_classify_pin_found_and_m2_rejection(self):
        found = classify("[Pixie-Dust] PIN FOUND: 12345670\nWPA PSK: 'x'")
        self.assertTrue(found["success"])
        self.assertEqual(found["pin_found"], "12345670")
        rejected = classify("[!] Received M2D or out of sequence WPS Message\nWPSFail")
        self.assertFalse(rejected["success"])
        self.assertEqual(rejected["status"], "ap_rejects_m2")
        self.assertTrue(rejected["m2_rejected"])


if __name__ == "__main__":
    unittest.main()

import unittest

from augur.algorithms import (
    ALGORITHMS,
    generate_pin,
    is_valid_pin,
    normalize_mac,
    pin_checksum,
)

MAC = normalize_mac("00:11:22:33:44:55")


class AlgorithmTests(unittest.TestCase):
    def test_checksum(self):
        self.assertEqual(pin_checksum(1234567), 0)
        self.assertTrue(is_valid_pin("12345670"))
        self.assertFalse(is_valid_pin("12345678"))
        self.assertFalse(is_valid_pin("1234567"))

    def test_known_algorithm_vectors(self):
        expected = {
            "pin24": "33598291",
            "pin32": "37851736",
            "pin28": "69142611",
            "pinDLink": "67456000",
            "pinDLink1": "56271874",
            "pinASUS": "10403853",
            "pinAirocon": "71593579",
            "pinInvNIC": "34173862",
        }
        for algo_id, pin in expected.items():
            with self.subTest(algo_id=algo_id):
                self.assertEqual(generate_pin(algo_id, MAC), pin)

    def test_known_static_vectors(self):
        expected = {
            "pinCisco": "12345670",
            "pinBrcm1": "20172527",
            "pinUR825AC": "05294176",
            "pinDSL2740R": "68175542",
        }
        for algo_id, pin in expected.items():
            with self.subTest(algo_id=algo_id):
                self.assertEqual(generate_pin(algo_id, MAC), pin)

    def test_easybox_matches_sec_consult_reference(self):
        def reference(mac_str, sn):
            mac_int = [int(x, 16) for x in mac_str]
            sn_int = [0] * 5 + [int(x) for x in sn[5:]]
            k1 = (sn_int[6] + sn_int[7] + mac_int[10] + mac_int[11]) & 0xF
            k2 = (sn_int[8] + sn_int[9] + mac_int[8] + mac_int[9]) & 0xF
            hpin = [0] * 7
            hpin[0] = k1 ^ sn_int[9]
            hpin[1] = k1 ^ sn_int[8]
            hpin[2] = k2 ^ mac_int[9]
            hpin[3] = k2 ^ mac_int[10]
            hpin[4] = mac_int[10] ^ sn_int[9]
            hpin[5] = mac_int[11] ^ sn_int[8]
            hpin[6] = k1 ^ sn_int[7]
            pin = int("".join(f"{x:X}" for x in hpin), 16) % 10_000_000
            return f"{pin:07d}{pin_checksum(pin)}"

        for bssid in ("38:22:9D:11:22:33", "00:26:4D:AA:BB:CC", "7C:4F:B5:01:02:03"):
            with self.subTest(bssid=bssid):
                mac_str = bssid.replace(":", "").upper()
                sn = "R----%05i" % int(mac_str[8:12], 16)
                self.assertEqual(generate_pin("pinEasyBox", normalize_mac(bssid)), reference(mac_str, sn))

    def test_all_pin_generators_return_valid_pins(self):
        for algo_id in ALGORITHMS:
            if algo_id == "pinEmpty":
                continue
            with self.subTest(algo_id=algo_id):
                pin = generate_pin(algo_id, MAC, "1234")
                self.assertIsNotNone(pin)
                self.assertRegex(pin, r"^\d{8}$")
                self.assertTrue(is_valid_pin(pin))

    def test_serial_requirements(self):
        self.assertIsNone(generate_pin("pinBelkin", MAC))
        self.assertIsNone(generate_pin("pinLivebox", MAC))
        self.assertIsNotNone(generate_pin("pinEasyBox", MAC))
        self.assertIsNotNone(generate_pin("pinBelkin", MAC, "1234"))
        self.assertIsNotNone(generate_pin("pinLivebox", MAC, "1234"))

    def test_unknown_algorithm_raises(self):
        with self.assertRaises(KeyError):
            generate_pin("does_not_exist", MAC)


if __name__ == "__main__":
    unittest.main()

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probe_m1 import build_targets, pcap_path_for, prepare_pcap_dir  # noqa: E402


class ProbeSecurityTests(unittest.TestCase):
    def test_build_targets_rejects_non_mac_bssid_from_wash(self):
        with tempfile.TemporaryDirectory() as tmp:
            wash = Path(tmp) / "wash.jsonl"
            rows = [
                {"bssid": "../../../../tmp/evil", "essid": "bad", "channel": 6},
                {"bssid": "aa:bb:cc:dd:ee:ff", "essid": "good", "channel": 6, "wps_state": 2},
            ]
            wash.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            targets = build_targets(Path(tmp) / "missing-iw.txt", [wash])
            self.assertEqual([t["bssid"] for t in targets], ["AA:BB:CC:DD:EE:FF"])

    def test_pcap_directory_and_filename_are_restricted(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare_pcap_dir(Path(tmp) / "captures")
            self.assertEqual(os.stat(directory).st_mode & 0o777, 0o700)
            pcap = pcap_path_for(directory, "AA:BB:CC:DD:EE:FF")
            self.assertEqual(pcap.name, "AABBCCDDEEFF.pcap")
            with self.assertRaises(ValueError):
                pcap_path_for(directory, "../../evil")

            link = Path(tmp) / "link"
            link.symlink_to(directory)
            with self.assertRaises(RuntimeError):
                prepare_pcap_dir(link)


if __name__ == "__main__":
    unittest.main()

import unittest

from scripts.build_knowledge import parse_3wifi_html, parse_airgeddon, parse_default_pins_csv


class BuildKnowledgeTests(unittest.TestCase):
    def test_parse_3wifi_html(self):
        # 3WiFi writes the two leading spaces that its JS relies on, so the
        # HTML fixture must keep those lines flush-left inside the textarea.
        html = (
            '<script>algos.push({id: "pin24", name: "24-bit PIN", mode: ALGO_MAC});</script>\n'
            '<textarea id=pin24>Test Model\n'
            '  00:11:22:xx:xx:xx\n'
            '  00:11:22:9x:xx:xx\n'
            '  %l10n_wpspin_wsc%\n'
            'WPS</textarea>\n'
        )
        prefixes, models, unknown = parse_3wifi_html(html)
        self.assertEqual(prefixes, [
            {"prefix": "00:11:22:", "algo": "pin24"},
            {"prefix": "00:11:22:9", "algo": "pin24"},
        ])
        self.assertEqual(models["pin24"], ["Test Model"])
        self.assertEqual(unknown, set())

    def test_parse_airgeddon(self):
        text = 'PINDB["000138"]="35606543 12345670"\nPINDB["aabbcc"]="20172527"\n'
        entries = parse_airgeddon(text)
        self.assertEqual(entries, [
            ("000138", "35606543"), ("000138", "12345670"), ("AABBCC", "20172527"),
        ])

    def test_parse_default_pins_csv_skips_malformed_rows(self):
        text = "00000000,A0:0B:BA\n6404421,E0:CB:4E\nzhao,F4:C7:14\n80955969,64:66:6б\n"
        self.assertEqual(parse_default_pins_csv(text), [("A00BBA", "00000000")])


if __name__ == "__main__":
    unittest.main()

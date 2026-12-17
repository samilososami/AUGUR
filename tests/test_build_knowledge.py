import unittest

from scripts.build_knowledge import (
    parse_3wifi_html,
    parse_airgeddon,
    parse_broadcom_affected_md,
    parse_default_pins_csv,
    parse_drumworks_csv,
    parse_openwrt_csv,
)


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

    def test_parse_openwrt_csv(self):
        text = (
            'name,brand,model,version,device_type,openwrt_release,openwrt_target,soc,cpu_cores,cpu_mhz,flash_mb,ram_mb,ethernet,wifi,wlan_hardware,usb,available_year,url\n'
            '"Test Router",TestCo,"Model 1",v2,WiFi Router,25.12.6,ramips/mt7621,"MediaTek MT7621",2,880,128,256,"5x 1G","Wi-Fi 5","MediaTek MT7615; MediaTek MT7603",1,2024,https://example.invalid\n'
        )
        devices = parse_openwrt_csv(text)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["brand"], "TestCo")
        self.assertEqual(devices[0]["model"], "Model 1")
        self.assertEqual(devices[0]["version"], "v2")
        self.assertEqual(devices[0]["wlan_hardware"], "MediaTek MT7615; MediaTek MT7603")

    def test_parse_drumworks_csv(self):
        text = (
            'slug,brand,model,category,default_gateway_ip,default_login_host,default_username,default_password,default_password_blank,credential_type,credential_note,reset_steps,source_url,source_name,source_archive_url,confidence,last_verified,ssid_url\n'
            'x,TestBrand,Model X,router,192.168.1.1,192.168.1.1,admin,admin,false,static,note,steps,https://example.invalid,source,https://archive.invalid,high,2026-12-17,https://ssid.invalid\n'
        )
        routers = parse_drumworks_csv(text)
        self.assertEqual(len(routers), 1)
        self.assertEqual(routers[0]["brand"], "TestBrand")
        self.assertEqual(routers[0]["default_username"], "admin")
        self.assertEqual(routers[0]["credential_type"], "static")

    def test_parse_broadcom_affected_md(self):
        text = (
            "intro\n"
            "| Vendor | Product | Versions  | Confirmed | ISPs |\n"
            "|--------|---------|-----------|------------|------|\n"
            "| TestVendor | TestProduct | 1.0 | Y | ISP A<br>ISP B |\n"
            "\n"
            "trailing\n"
        )
        rows = parse_broadcom_affected_md(text)
        self.assertEqual(rows, [{
            "vendor": "TestVendor",
            "product": "TestProduct",
            "versions": "1.0",
            "confirmed": "Y",
            "isps": "ISP A; ISP B",
        }])


if __name__ == "__main__":
    unittest.main()

"""Known deterministic WPS PIN generators.

Formulas are a Python port of the catalog published in 3WiFi's wpspin.html
(binarymaster/3WiFi, Apache-2.0); see THIRD_PARTY_NOTICES.md. Every generator
returns the final 8-digit PIN: seven data digits plus the WPS checksum digit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

MOD = 10_000_000


def normalize_mac(value: str) -> int:
    if not isinstance(value, str):
        raise ValueError("BSSID debe ser texto")
    raw = re.sub(r"[^0-9A-Fa-f]", "", value)
    if len(raw) != 12:
        raise ValueError(f"BSSID inválido: {value!r}")
    return int(raw, 16)


def pin_checksum(pin7: int) -> int:
    accum = 0
    t = pin7
    while t:
        accum += 3 * (t % 10)
        t //= 10
        accum += t % 10
        t //= 10
    return (10 - accum % 10) % 10


def finalize(raw: int) -> str:
    pin = raw % MOD
    return f"{pin:07d}{pin_checksum(pin)}"


def is_valid_pin(pin: str) -> bool:
    return bool(re.fullmatch(r"\d{8}", pin)) and int(pin) % 10 == pin_checksum(int(pin) // 10)


def _rev_bytes(mac: int, bits: int) -> int:
    mask = (1 << bits) - 1
    return int.from_bytes((mac & mask).to_bytes(bits // 8, "big")[::-1], "big")


def _rev_nibbles(mac: int, bits: int) -> int:
    mask = (1 << bits) - 1
    return int(f"{mac & mask:0{bits // 4}X}"[::-1], 16)


def _rev_bits(mac: int, bits: int) -> int:
    mask = (1 << bits) - 1
    return int(f"{mac & mask:0{bits}b}"[::-1], 2)


def _dst(mac: int, serial: str | None = None) -> str:
    return finalize(mac & 0xFFFFFF)


def _dst28(mac: int, serial: str | None = None) -> str:
    return finalize(mac & 0xFFFFFFF)


def _dst32(mac: int, serial: str | None = None) -> str:
    return finalize(mac % 0x100000000)


def _dst36(mac: int, serial: str | None = None) -> str:
    return finalize(mac % 0x1000000000)


def _dst40(mac: int, serial: str | None = None) -> str:
    return finalize(mac % 0x10000000000)


def _dst44(mac: int, serial: str | None = None) -> str:
    return finalize(mac % 0x100000000000)


def _dst48(mac: int, serial: str | None = None) -> str:
    return finalize(mac % 0x1000000000000)


def _dlink_raw(mac: int) -> int:
    m = mac & 0xFFFFFF
    m ^= 0x55AA55
    m ^= ((m & 0xF) << 4) | ((m & 0xF) << 8) | ((m & 0xF) << 12) | ((m & 0xF) << 16) | ((m & 0xF) << 20)
    m %= 10_000_000
    if m < 1_000_000:
        m += (m % 9) * 1_000_000 + 1_000_000
    return m


def _pin_dlink(mac: int, serial: str | None = None) -> str:
    return finalize(_dlink_raw(mac))


def _pin_dlink1(mac: int, serial: str | None = None) -> str:
    return finalize(_dlink_raw(mac + 1))


# Universal DSL MAC+SN algorithm, reverse-engineered by Stas'M and published
# in 3WiFi's wpspin.html. Used by Belkin, EasyBox, Livebox/Arcadyan.
def _algo_dsl_mac_sn(mac: int, serial: str | None, bx: list[int], *, bk1: int = 60,
                      bk2: int = 195, k1: int = 0, k2: int = 0, pin: int = 0,
                      xor: int = 0, sub: int = 0, sk: int = 0, skv: int = 0) -> int:
    ser = "" if serial is None else str(serial)
    if len(ser) < 4:
        ser = ser.rjust(4, "0")
    elif len(ser) > 4:
        ser = ser[-4:]
    sn: list[int] = []
    for ch in ser:
        try:
            sn.append(int(ch, 16))
        except ValueError:
            sn.append(0)
    nic = [(mac & 0xFFFF) >> 12, (mac & 0xFFF) >> 8, (mac & 0xFF) >> 4, mac & 0xF]

    b = bk1
    k1v = k1 & 0xF
    i = 0
    while b:
        if b & 1:
            k1v = (k1v + (nic[i] if i < 4 else sn[i - 4])) & 0xF
        b >>= 1
        i += 1

    b = bk2
    k2v = k2 & 0xF
    i = 0
    while b:
        if b & 1:
            k2v = (k2v + (nic[i] if i < 4 else sn[i - 4])) & 0xF
        b >>= 1
        i += 1

    value = pin
    for mask in bx:
        x = xor & 0xF
        i = 0
        m = mask
        while m:
            if m & 1:
                if i > 4:
                    x ^= sn[i - 4]
                elif i > 1:
                    x ^= nic[i - 1]
                elif i > 0:
                    x ^= k2v
                else:
                    x ^= k1v
            m >>= 1
            i += 1
        value = (value << 4) | x

    if sub == 0:
        return value % MOD
    mult = k2v if sk > 1 else (k1v if sk > 0 else skv)
    if sub == 1:
        return (value % MOD) - (value // MOD) * mult
    return (value % MOD) + (value // MOD) * mult


_DSL_EASYBOX_BX = [129, 65, 6, 10, 136, 80, 33]
_DSL_BELKIN_BX = [66, 129, 209, 10, 24, 3, 39]


def _pin_belkin(mac: int, serial: str | None = None) -> str:
    return finalize(_algo_dsl_mac_sn(mac, serial, _DSL_BELKIN_BX))


def _pin_easybox(mac: int, serial: str | None = None) -> str:
    if serial is None or str(serial) == "":
        serial = str(mac & 0xFFFF)
    return finalize(_algo_dsl_mac_sn(mac, serial, _DSL_EASYBOX_BX))


def _pin_livebox(mac: int, serial: str | None = None) -> str:
    return finalize(_algo_dsl_mac_sn(mac - 2, serial, _DSL_EASYBOX_BX))


def _pin_asus(mac: int, serial: str | None = None) -> str:
    b = [(mac >> (40 - 8 * i)) & 0xFF for i in range(6)]
    s = sum(b[1:])
    value = 0
    for i in range(7):
        digit = (b[i % 6] + b[5]) % (10 - ((i + s) % 7))
        value = value * 10 + digit
    return finalize(value)


def _pin_airocon(mac: int, serial: str | None = None) -> str:
    b = [(mac >> (40 - 8 * i)) & 0xFF for i in range(6)]
    raw = (
        ((b[0] + b[1]) % 10)
        + ((b[5] + b[0]) % 10) * 10
        + ((b[4] + b[5]) % 10) * 100
        + ((b[3] + b[4]) % 10) * 1000
        + ((b[2] + b[3]) % 10) * 10000
        + ((b[1] + b[2]) % 10) * 100000
        + ((b[0] + b[1]) % 10) * 1000000
    )
    return finalize(raw)


def _pin_invnic(mac: int, serial: str | None = None) -> str:
    return finalize((~mac) & 0xFFFFFF)


def _pin_nic2(mac: int, serial: str | None = None) -> str:
    return finalize((mac & 0xFFFFFF) * 2)


def _pin_nic3(mac: int, serial: str | None = None) -> str:
    return finalize((mac & 0xFFFFFF) * 3)


def _pin_oui_add_nic(mac: int, serial: str | None = None) -> str:
    oui = (mac >> 24) & 0xFFFFFF
    nic = mac & 0xFFFFFF
    return finalize((oui + nic) % 0x1000000)


def _pin_oui_sub_nic(mac: int, serial: str | None = None) -> str:
    oui = (mac >> 24) & 0xFFFFFF
    nic = mac & 0xFFFFFF
    if nic < oui:
        return finalize(oui - nic)
    return finalize((oui + 0x1000000 - nic) & 0xFFFFFF)


def _pin_oui_xor_nic(mac: int, serial: str | None = None) -> str:
    return finalize(((mac >> 24) & 0xFFFFFF) ^ (mac & 0xFFFFFF))


def _static(base: int) -> Callable[[int, str | None], str]:
    return lambda mac, serial=None: finalize(base)


@dataclass(frozen=True)
class Algorithm:
    id: str
    name: str
    kind: str  # mac | macsn | static | null
    fn: Callable[[int, str | None], str]
    requires_serial: bool = False


_specs: list[tuple[str, str, str, Callable[[int, str | None], str], bool]] = [
    ("pin24", "24-bit PIN", "mac", _dst, False),
    ("pin28", "28-bit PIN", "mac", _dst28, False),
    ("pin32", "32-bit PIN", "mac", _dst32, False),
    ("pin36", "36-bit PIN", "mac", _dst36, False),
    ("pin40", "40-bit PIN", "mac", _dst40, False),
    ("pin44", "44-bit PIN", "mac", _dst44, False),
    ("pin48", "48-bit PIN", "mac", _dst48, False),
    ("pin24rh", "Reverse byte 24-bit", "mac", lambda m, s=None: finalize(_rev_bytes(m, 24)), False),
    ("pin32rh", "Reverse byte 32-bit", "mac", lambda m, s=None: finalize(_rev_bytes(m, 32)), False),
    ("pin48rh", "Reverse byte 48-bit", "mac", lambda m, s=None: finalize(_rev_bytes(m, 48)), False),
    ("pin24rn", "Reverse nibble 24-bit", "mac", lambda m, s=None: finalize(_rev_nibbles(m, 24)), False),
    ("pin32rn", "Reverse nibble 32-bit", "mac", lambda m, s=None: finalize(_rev_nibbles(m, 32)), False),
    ("pin48rn", "Reverse nibble 48-bit", "mac", lambda m, s=None: finalize(_rev_nibbles(m, 48)), False),
    ("pin24rb", "Reverse bits 24-bit", "mac", lambda m, s=None: finalize(_rev_bits(m, 24)), False),
    ("pin32rb", "Reverse bits 32-bit", "mac", lambda m, s=None: finalize(_rev_bits(m, 32)), False),
    ("pin48rb", "Reverse bits 48-bit", "mac", lambda m, s=None: finalize(_rev_bits(m, 48)), False),
    ("pinDLink", "D-Link PIN", "mac", _pin_dlink, False),
    ("pinDLink1", "D-Link PIN +1", "mac", _pin_dlink1, False),
    ("pinBelkin", "Belkin PIN", "macsn", _pin_belkin, True),
    ("pinEasyBox", "Vodafone EasyBox", "macsn", _pin_easybox, False),
    ("pinLivebox", "Livebox Arcadyan", "macsn", _pin_livebox, True),
    ("pinASUS", "ASUS PIN", "mac", _pin_asus, False),
    ("pinAirocon", "Airocon Realtek", "mac", _pin_airocon, False),
    ("pinInvNIC", "Inv NIC to PIN", "mac", _pin_invnic, False),
    ("pinNIC2", "NIC * 2", "mac", _pin_nic2, False),
    ("pinNIC3", "NIC * 3", "mac", _pin_nic3, False),
    ("pinOUIaddNIC", "OUI + NIC", "mac", _pin_oui_add_nic, False),
    ("pinOUIsubNIC", "OUI - NIC", "mac", _pin_oui_sub_nic, False),
    ("pinOUIxorNIC", "OUI ^ NIC", "mac", _pin_oui_xor_nic, False),
    ("pinEmpty", "Null PIN (empty)", "null", lambda m, s=None: "", False),
    ("pinCisco", "Cisco", "static", _static(1234567), False),
    ("pinBrcm1", "Broadcom 1", "static", _static(2017252), False),
    ("pinBrcm2", "Broadcom 2", "static", _static(4626484), False),
    ("pinBrcm3", "Broadcom 3", "static", _static(7622990), False),
    ("pinBrcm4", "Broadcom 4", "static", _static(6232714), False),
    ("pinBrcm5", "Broadcom 5", "static", _static(1086411), False),
    ("pinBrcm6", "Broadcom 6", "static", _static(3195719), False),
    ("pinAirc1", "Airocon 1", "static", _static(3043203), False),
    ("pinAirc2", "Airocon 2", "static", _static(7141225), False),
    ("pinDSL2740R", "DSL-2740R", "static", _static(6817554), False),
    ("pinRealtek1", "Realtek 1", "static", _static(9566146), False),
    ("pinRealtek2", "Realtek 2", "static", _static(9571911), False),
    ("pinRealtek3", "Realtek 3", "static", _static(4856371), False),
    ("pinUpvel", "Upvel", "static", _static(2085483), False),
    ("pinUR814AC", "UR-814AC", "static", _static(4397768), False),
    ("pinUR825AC", "UR-825AC", "static", _static(529417), False),
    ("pinOnlime", "Onlime", "static", _static(9995604), False),
    ("pinEdimax", "Edimax", "static", _static(3561153), False),
    ("pinThomson", "Thomson", "static", _static(6795814), False),
    ("pinHG532x", "HG532x", "static", _static(3425928), False),
    ("pinH108L", "H108L", "static", _static(9422988), False),
    ("pinONO", "CBN ONO", "static", _static(9575521), False),
]

ALGORITHMS: dict[str, Algorithm] = {
    aid: Algorithm(aid, name, kind, fn, req) for aid, name, kind, fn, req in _specs
}


def generate_pin(algo_id: str, mac: int, serial: str | None = None) -> str | None:
    """Generate an 8-digit PIN, or None when required evidence is missing."""
    algo = ALGORITHMS.get(algo_id)
    if algo is None:
        raise KeyError(f"algoritmo desconocido: {algo_id}")
    if algo.kind == "null":
        return ""
    if algo.requires_serial and not (serial is not None and str(serial).strip()):
        return None
    return algo.fn(mac, serial)

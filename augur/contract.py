"""Input/output contract for AUGUR.

The contract is deliberately independent from the predictor implementation: the
deterministic baseline and the future neural model must return the same shape,
so callers (CLI, Android app, evaluation harness) can switch between them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_MAX_CANDIDATES = 10
MAX_CANDIDATES_LIMIT = 10
VERDICTS = ("predicted", "insufficient_evidence", "not_predictable", "wait_unlock")
ACTION_TYPES = ("probe_wps_m1", "pixie_m1_m3", "try_candidates", "wait_unlock")


class ContractError(ValueError):
    """Raised when an input observation does not satisfy the JSON contract."""


def resolve_max_candidates(value: Any) -> int:
    """Return the effective candidate cap.

    Default is 10. Settings may lower it, but it can never exceed the hard
    product ceiling of 10. Non-integers and values below 1 are rejected.
    """
    if value is None:
        return DEFAULT_MAX_CANDIDATES
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError("max_candidates debe ser un entero entre 1 y 10")
    if value < 1:
        raise ContractError("max_candidates debe ser al menos 1")
    return min(value, MAX_CANDIDATES_LIMIT)


def normalize_bssid(value: str) -> str:
    """Parse AA:BB:CC:DD:EE:FF / AA-BB-... / raw 12-hex into colon form."""
    if not isinstance(value, str):
        raise ContractError("bssid debe ser una cadena de texto")
    raw = re.sub(r"[^0-9A-Fa-f]", "", value)
    if len(raw) != 12:
        raise ContractError(f"bssid inválido (se esperan 12 dígitos hexadecimales): {value!r}")
    raw = raw.upper()
    return ":".join(raw[i:i + 2] for i in range(0, 12, 2))


def oui_from_bssid(bssid: str) -> str:
    return bssid.replace(":", "").upper()[:6]


def _str_or_none(obj: dict, key: str, aliases: tuple[str, ...] = ()) -> str | None:
    for k in (key, *aliases):
        if k in obj and obj[k] is not None:
            value = obj[k]
            if isinstance(value, str):
                return value
            if isinstance(value, (int, float)):
                return str(value)
    return None


def _bool_or_none(obj: dict, key: str) -> bool | None:
    if key not in obj or obj[key] is None:
        return None
    value = obj[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "si", "sí"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ContractError(f"{key} debe ser booleano")


def _int_or_none(obj: dict, key: str) -> int | None:
    if key not in obj or obj[key] is None:
        return None
    value = obj[key]
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    return None


def _str_list(obj: dict, key: str) -> list[str] | None:
    if key not in obj or obj[key] is None:
        return None
    value = obj[key]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    raise ContractError(f"{key} debe ser una lista de cadenas")


@dataclass(frozen=True)
class WpsInfo:
    present: bool = True
    enabled: bool | None = None
    version: str | None = None
    state: int | None = None
    ap_setup_locked: bool | None = None
    selected_registrar: int | None = None
    device_password_id: int | None = None
    response_type: int | None = None
    uuid: str | None = None
    manufacturer: str | None = None
    model_name: str | None = None
    model_number: str | None = None
    device_name: str | None = None
    serial_number: str | None = None
    primary_device_type: str | None = None
    config_methods: list[str] | None = None
    rf_bands: str | None = None
    vendor_extensions: list[str] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "WpsInfo":
        if not isinstance(data, dict):
            raise ContractError("wps debe ser un objeto JSON")
        present = _bool_or_none(data, "present")
        enabled = _bool_or_none(data, "enabled")
        if present is None:
            present = False if enabled is False else True
        known_keys = {
            "present", "enabled", "version", "state", "ap_setup_locked",
            "selected_registrar", "device_password_id", "response_type", "uuid",
            "manufacturer", "model_name", "model_number", "device_name",
            "serial_number", "primary_device_type", "config_methods", "rf_bands",
            "vendor_extensions",
        }
        return cls(
            present=present,
            enabled=enabled,
            version=_str_or_none(data, "version"),
            state=_int_or_none(data, "state", ),
            ap_setup_locked=_bool_or_none(data, "ap_setup_locked"),
            selected_registrar=_int_or_none(data, "selected_registrar"),
            device_password_id=_int_or_none(data, "device_password_id"),
            response_type=_int_or_none(data, "response_type"),
            uuid=_str_or_none(data, "uuid"),
            manufacturer=_str_or_none(data, "manufacturer"),
            model_name=_str_or_none(data, "model_name"),
            model_number=_str_or_none(data, "model_number"),
            device_name=_str_or_none(data, "device_name"),
            serial_number=_str_or_none(data, "serial_number", ("serial",)),
            primary_device_type=_str_or_none(data, "primary_device_type"),
            config_methods=_str_list(data, "config_methods"),
            rf_bands=_str_or_none(data, "rf_bands"),
            vendor_extensions=_str_list(data, "vendor_extensions"),
            extras={k: v for k, v in data.items() if k not in known_keys},
        )


@dataclass(frozen=True)
class M1Info:
    manufacturer: str | None = None
    model_name: str | None = None
    model_number: str | None = None
    device_name: str | None = None
    serial_number: str | None = None
    uuid: str | None = None
    primary_device_type: str | None = None
    config_methods: list[str] | None = None
    rf_bands: str | None = None
    os_version: str | None = None
    wps_state: int | None = None
    device_password_id: int | None = None
    enrollee_nonce: str | None = None
    public_key: str | None = None
    vendor_extensions: list[str] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "M1Info":
        if not isinstance(data, dict):
            raise ContractError("m1 debe ser un objeto JSON")
        known_keys = {
            "manufacturer", "model_name", "model_number", "device_name",
            "serial_number", "serial", "uuid", "primary_device_type",
            "config_methods", "rf_bands", "os_version", "wps_state",
            "device_password_id", "enrollee_nonce", "public_key",
            "vendor_extensions",
        }
        return cls(
            manufacturer=_str_or_none(data, "manufacturer"),
            model_name=_str_or_none(data, "model_name"),
            model_number=_str_or_none(data, "model_number"),
            device_name=_str_or_none(data, "device_name"),
            serial_number=_str_or_none(data, "serial_number", ("serial",)),
            uuid=_str_or_none(data, "uuid"),
            primary_device_type=_str_or_none(data, "primary_device_type"),
            config_methods=_str_list(data, "config_methods"),
            rf_bands=_str_or_none(data, "rf_bands"),
            os_version=_str_or_none(data, "os_version"),
            wps_state=_int_or_none(data, "wps_state"),
            device_password_id=_int_or_none(data, "device_password_id"),
            enrollee_nonce=_str_or_none(data, "enrollee_nonce"),
            public_key=_str_or_none(data, "public_key"),
            vendor_extensions=_str_list(data, "vendor_extensions"),
            extras={k: v for k, v in data.items() if k not in known_keys},
        )


@dataclass(frozen=True)
class Observation:
    bssid: str
    oui: str
    ssid: str | None = None
    freq_mhz: int | None = None
    signal_dbm: float | None = None
    security: list[str] | None = None
    wps: WpsInfo | None = None
    m1: M1Info | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Observation":
        if not isinstance(data, dict):
            raise ContractError("La entrada debe ser un objeto JSON")
        if "bssid" not in data or data["bssid"] in (None, ""):
            raise ContractError("Falta bssid")
        bssid = normalize_bssid(data["bssid"])

        freq = data.get("freq_mhz", data.get("freq"))
        freq_mhz = int(freq) if isinstance(freq, (int, float)) and not isinstance(freq, bool) else None
        signal = data.get("signal_dbm", data.get("signal"))
        signal_dbm = float(signal) if isinstance(signal, (int, float)) and not isinstance(signal, bool) else None
        security = _str_list(data, "security")

        wps = None
        if "wps" in data and data["wps"] is not None:
            wps = WpsInfo.from_dict(data["wps"])
        m1 = None
        if "m1" in data and data["m1"] is not None:
            m1 = M1Info.from_dict(data["m1"])

        return cls(
            bssid=bssid,
            oui=oui_from_bssid(bssid),
            ssid=_str_or_none(data, "ssid", ("essid",)),
            freq_mhz=freq_mhz,
            signal_dbm=signal_dbm,
            security=security,
            wps=wps,
            m1=m1,
        )

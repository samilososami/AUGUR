# Contrato JSON de AUGUR

Versión de esquema: `schema_version: 1`.

## Entrada

Un objeto JSON con la observación del router. `bssid` es obligatorio; el resto es opcional.

```json
{
  "bssid": "38:22:9D:11:22:33",
  "ssid": "Vodafone-1122",
  "freq_mhz": 2437,
  "signal_dbm": -58,
  "security": ["WPA2"],
  "wps": {
    "present": true,
    "enabled": true,
    "version": "1.0",
    "state": 2,
    "ap_setup_locked": false,
    "selected_registrar": 0,
    "device_password_id": 0,
    "response_type": 3,
    "uuid": "00000000-0000-0000-0000-000000000000",
    "manufacturer": "Arcadyan",
    "model_name": "EasyBox",
    "model_number": "802",
    "device_name": "EasyBox",
    "serial_number": "R----1122",
    "primary_device_type": "6-0050f204-1",
    "config_methods": ["Label", "PBC"],
    "rf_bands": "0x3",
    "vendor_extensions": ["..."]
  },
  "m1": {
    "manufacturer": "Arcadyan",
    "model_name": "EasyBox",
    "model_number": "802",
    "device_name": "EasyBox",
    "serial_number": "R----1122",
    "uuid": "...",
    "primary_device_type": "6-0050f204-1",
    "config_methods": ["Label", "PBC"],
    "rf_bands": "0x3",
    "os_version": "0",
    "wps_state": 2,
    "device_password_id": 0,
    "enrollee_nonce": "...",
    "public_key": "...",
    "vendor_extensions": ["..."]
  }
}
```

- `bssid` acepta `AA:BB:CC:DD:EE:FF`, `AA-BB-...` o 12 hex; se normaliza a mayúsculas con
  dos puntos.
- `wps` ausente/`null` significa **no observado** (no equivale a WPS desactivado). Para decir
  que el AP no anuncia/ no tiene WPS: `{"present": false}` o `{"enabled": false}`.
- `m1` es opcional y contiene los campos de identidad de la sonda M1 (sin PIN ni
  criptografía). Los campos ausentes se tratan como desconocidos.
- Los alias `essid`, `freq`, `signal` y `serial` se aceptan por comodidad.

## Salida

```json
{
  "schema_version": 1,
  "verdict": "predicted",
  "reason_code": "known_profile_match",
  "message": "PIN predecible a partir de evidencia conocida del router.",
  "candidates": [
    {
      "pin": "08413147",
      "probability": 0.25,
      "checksum_valid": true,
      "algorithms": ["pinEasyBox"],
      "tables": [],
      "evidence": ["prefijo 38:22:9D: -> Vodafone EasyBox (catálogo 3WiFi)"]
    }
  ],
  "actions": [],
  "max_candidates": 10,
  "calibrated": false,
  "router": {
    "bssid": "38:22:9D:11:22:33",
    "oui": "38229D",
    "ssid": "Vodafone-1122",
    "matched_prefixes": ["38:22:9D:"],
    "matched_algorithms": [{"id": "pinEasyBox", "name": "Vodafone EasyBox"}],
    "profile": {
      "brand": null,
      "model_family": null,
      "chipset": null,
      "wps_stack": null,
      "confidence": null,
      "model_hints": ["Vodafone EasyBox 802", "Vodafone EasyBox 803", "Vodafone EasyBox 803 A"]
    },
    "management_defaults": []
  }
}
```

### Veredictos

| `verdict` | `candidates` | Significado |
| --- | --- | --- |
| `predicted` | 1..`max_candidates` | Hay evidencia de perfil/algoritmo/tabla; lista ordenada por probabilidad descendente. No se rellena hasta el máximo. |
| `insufficient_evidence` | `[]` | No hay evidencia suficiente de que este router tenga un PIN predecible con los datos disponibles. `message` lo dice explícitamente; `actions` puede proponer obtener M1 o comprobar Pixie con M1-M3. |
| `not_predictable` | `[]` | El router/perfil no permite predecir el PIN: `wps_disabled_or_absent` o, en fases posteriores, perfil con PIN aleatorio. |
| `wait_unlock` | `[]` | WPS bloqueado temporalmente (`reason_code: wps_locked`). No dice que el PIN sea impredecible: indica que ahora no se puede intentar; la acción es `wait_unlock`. |

### `max_candidates`

- Valor por defecto: **10**.
- Configurable en ajustes de la app; los valores mayores que 10 se recortan al tope duro 10.
- Debe ser un entero ≥ 1; booleanos, texto y valores ≤ 0 se rechazan.
- `candidates` nunca se paddea: si solo hay 2 candidatos con evidencia, la lista tiene 2.

### `probability` y `calibrated`

En la línea base, `probability` es la normalización del peso heurístico de cada candidato
(evidencia de prefijo/algoritmo, modelo, fuentes de tabla...). **No es una probabilidad de
éxito calibrada** y por eso `calibrated` es `false`. El prototipo neuronal actual devuelve
probabilidades entrenadas solo con corpus sintético; siguen marcándose `calibrated: false`
hasta calibrarlas con capturas e intentos reales.

### `reason_code` y `model`

`reason_code` principales: `known_profile_match` (línea base), `model_prediction` y
`model_low_predictability` (modelo), `no_known_profile_match`, `wps_disabled_or_absent`,
`wps_locked`.

Cuando responde la red neuronal se añade el objeto opcional:

```json
{
  "name": "augur-tiny",
  "version": 1,
  "predictability": 0.999424,
  "threshold": 0.25,
  "brand": "UNKNOWN",
  "brand_probability": 0.439408,
  "family": "static_table",
  "family_probability": 0.527127,
  "calibrated_on_real_data": false
}
```

La probabilidad final de cada candidato es `predictability * softmax_del_ranker`, de modo que
la suma de los candidatos mostrados nunca supera la probabilidad de que el router tenga un
PIN predecible según el modelo.

### `actions`

Cada acción es un objeto `{ "type": ..., "priority": 1, "reason": "..." }`:

| `type` | Uso |
| --- | --- |
| `probe_wps_m1` | Asociarse como registrador externo y leer M1 para obtener modelo/serial/vendor extension/device password ID. |
| `pixie_m1_m3` | Completar la captura M1-M3 y comprobar offline con `pixiewps` si el PRNG es débil. |
| `try_candidates` | (reservado para la app/modelo) validar los candidatos ordenados con control de bloqueos. |
| `wait_unlock` | El AP anuncia `AP setup locked`; no insistir ahora. |

### `router.profile`

En la línea base `brand`, `model_family`, `chipset`, `wps_stack` y `confidence` son `null`;
`model_hints` son las pistas del catálogo 3WiFi para los algoritmos cuyo prefijo coincide.
Con el modelo neuronal se rellenan `brand` (si no es `UNKNOWN`/`OTHER`), `wps_stack` (nombre
legible del algoritmo o `static_table`), `confidence`/`predictability`,
`brand_probability` y `wps_stack_confidence`; `model_family` y `chipset` siguen reservados
para etiquetas de entrenamiento más ricas.

### `router.management_defaults`

Lista (máximo 5) de credenciales de acceso a la web de gestión que coinciden con la marca/modelo
observados en ESSID, IEs WPS o M1, cruzando el catálogo Drumworks de contraseñas por defecto:

```json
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
  "source_url": "https://..."
}
```

Se devuelve vacío si no hay coincidencia de modelo (una coincidencia solo de marca no basta).
AUGUR proporciona el dato; la app lo muestra cuando obtiene la contraseña de la red del router
mediante un PIN WPS válido, como ayuda para entrar en el panel de gestión. No implica que la
credencial siga siendo válida (el usuario puede haberla cambiado).

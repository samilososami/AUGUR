# AUGUR

> *Nihil latet eum qui signa legere didicit.*

Predictor offline de PINs WPS orientado a **entender el router** antes de proponer candidatos:
perfila marca/familia/chipset, combina algoritmos conocidos y tablas de PINs por defecto, y
se abstiene cuando no hay evidencia de que el PIN sea predecible.

## Estado actual: fase 1 (esqueleto)

- Contrato JSON de entrada/salida con cuatro veredictos (`predicted`, `insufficient_evidence`,
  `not_predictable`, `wait_unlock`), `max_candidates` por defecto **10** (tope duro 10) y candidatos que
  **nunca se rellenan** para llegar al máximo.
- Línea base determinista: 51 generadores de PIN (port de 3WiFi `wpspin.html`) + PIN vacío
  modelado aparte, catálogo de prefijos OUI/modelo de 3WiFi y tablas estáticas por OUI
  (airgeddon + Default-WPS-PINs, solo en caché local).
- Manifiesto de fuentes con licencias en `data/sources.json`; ingesta reproducible a
  `data/cache/` (ignorada por git).
- CLI `python -m augur predict` y 23 tests unitarios.
- Pendiente de siguientes fases: las **dos cabezas neuronales** (perfilado del router y
  predicción/ranking de PIN), corpus sintético/laboratorio/feedback y empaquetado para la app.
  La línea base devuelve `calibrated: false`: sus probabilidades son pesos heurísticos
  normalizados, no probabilidades de éxito calibradas.

## Uso rápido

```bash
python3 scripts/fetch_sources.py
python3 scripts/build_knowledge.py
python3 -m augur predict -i examples/router.json
python3 -m augur predict -i examples/router.json --max-candidates 5
python3 -m unittest discover -s tests -v
```

`fetch_sources.py` descarga las fuentes a `data/cache/raw/` y `build_knowledge.py` genera
`data/cache/knowledge.json`. Nada de `data/cache/` se versiona.

## Contrato de salida (resumen)

```json
{
  "schema_version": 1,
  "verdict": "predicted",
  "reason_code": "known_profile_match",
  "message": "PIN predecible a partir de evidencia conocida del router.",
  "candidates": [
    {"pin": "08413147", "probability": 0.25, "checksum_valid": true,
     "algorithms": ["pinEasyBox"], "tables": [], "evidence": ["..."]}
  ],
  "actions": [],
  "max_candidates": 10,
  "calibrated": false,
  "router": {"bssid": "...", "oui": "...", "ssid": "...", "profile": {"model_hints": ["..."]}}
}
```

- `predicted`: 1..`max_candidates` candidatos ordenados por probabilidad; nunca se rellena
  la lista hasta el máximo.
- `insufficient_evidence`: sin candidatos; mensaje explícito de que no hay evidencia
  suficiente de PIN predecible y, si aplica, acción para obtener más datos (p. ej. sonda M1
  o comprobación Pixie con M1-M3).
- `not_predictable`: sin candidatos; motivo concreto (`wps_disabled_or_absent` o, en fases
  posteriores, perfil con PIN aleatorio).
- `wait_unlock`: WPS bloqueado temporalmente (`reason_code: wps_locked`); sin candidatos y
  con acción `wait_unlock`. Está separado de `not_predictable` porque el bloqueo es un estado
  temporal, no una afirmación sobre si el PIN es predecible.
- `calibrated`: `false` en la línea base; la red neuronal devolverá `true` cuando las
  probabilidades estén calibradas.

Detalle completo en [`docs/CONTRACT.md`](docs/CONTRACT.md) y diseño en
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Datos y licencias

Las fórmulas y el catálogo de prefijos proceden de `binarymaster/3WiFi` (Apache-2.0). Las
tablas de airgeddon, Default-WPS-PINs y kcdtv/WPSPIN son GPL-3.0 y se descargan únicamente a
caché local: **no se redistribuyen en el repositorio**. Antes de empaquetar un knowledge pack
para distribuirlo hay que revisar las obligaciones de cada licencia. Ver
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

# AUGUR

> *Nihil latet eum qui signa legere didicit.*

Predictor offline de PINs WPS orientado a **entender el router** antes de proponer candidatos:
perfila marca/familia/chipset, combina algoritmos conocidos y tablas de PINs por defecto, y
se abstiene cuando no hay evidencia de que el PIN sea predecible.

## Estado actual: fase 2 (prototipo compacto entrenado)

- Contrato JSON de entrada/salida con cuatro veredictos (`predicted`, `insufficient_evidence`,
  `not_predictable`, `wait_unlock`), `max_candidates` por defecto **10** (tope duro 10) y
  candidatos que **nunca se rellenan** para llegar al máximo.
- Línea base determinista: 51 generadores de PIN (port de 3WiFi `wpspin.html`) + PIN vacío
  aparte, catálogo de prefijos OUI/modelo de 3WiFi y tablas estáticas por OUI (airgeddon +
  Default-WPS-PINs + wipwn; **1.577 OUIs y 7.285 pares PIN/OUI** en caché local). El corpus
  incluye además 315 dispositivos OpenWrt, 637 routers con credenciales por defecto y 262
  dispositivos afectados por la firma Broadcom WPS.
- **Prototipo neuronal propio desde cero** en NumPy (`augur/model.py`, `augur/features.py`):
  encoder de observaciones con n-gramas de carácter hasheados + flags de protocolo; cabeza de
  marca, cabeza de familia/algoritmo WPS y logit de predictibilidad; ranker de candidatos con
  softmax sobre el pool determinista. ~49k parámetros, checkpoint de ~186 KB.
  Es el esqueleto que valida el pipeline, no el techo del proyecto.
- Corpus sintético reproducible (`augur/synthetic.py`) con positivos de prefijo, positivos de
  tablas estáticas y negativos fuera de catálogo; splits separados por OUI (vistas vs. no
  vistas) y métricas en `data/cache/model_metrics.json`.
- CLI `python -m augur predict` (carga `models/augur_tiny_v1.npz` por defecto; `--no-model`
  usa solo la línea base) y **26 tests** unitarios.
- Probabilidades del prototipo: **`calibrated: false`**; son sintéticas y todavía no están
  calibradas con routers reales. Pendiente: ampliar corpus con las fuentes del subagente,
  entrenar `augur-max` (transformer compacto propio, objetivo 10–30M parámetros) en GPU, y
  hacer pruebas reales de campo (incluida la acción `probe_wps_m1`).

### Métricas del prototipo (solo corpus sintético, no son rendimiento real)

| split | brand acc | family acc | predictibilidad F1 | ranker top-1 | baseline top-1 |
| --- | --- | --- | --- | --- | --- |
| OUIs vistas (control) | 0,970 | 0,816 | 0,996 | 0,774 | 0,732 |
| OUIs no vistas (held-out) | 0,966 | 0,793 | 0,975 | 0,797 | 0,759 |

Las métricas altas de marca responden a que el generador sintético mete pistas de modelo
demasiado limpias; sirven para comparar arquitecturas, no como promesa de campo.

## Uso rápido

```bash
python3 scripts/fetch_sources.py
python3 scripts/build_knowledge.py
python3 scripts/train_model.py              # genera models/augur_tiny_v1.npz
python3 -m augur predict -i examples/router.json
python3 -m augur predict -i examples/router.json --no-model      # solo línea base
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
  "reason_code": "model_prediction",
  "message": "PIN predecible a partir de evidencia conocida del router.",
  "candidates": [
    {"pin": "08413147", "probability": 0.25, "checksum_valid": true,
     "algorithms": ["pinEasyBox"], "tables": [], "evidence": ["..."]}
  ],
  "actions": [],
  "max_candidates": 10,
  "calibrated": false,
  "model": {"name": "augur-tiny", "version": 1, "predictability": 0.999, "threshold": 0.25},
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
- `model`: presente cuando responde la red neuronal (perfil, predictibilidad, umbral y
  probabilidades de marca/familia). `calibrated` sigue `false` hasta calibrar con datos reales.

Detalle completo en [`docs/CONTRACT.md`](docs/CONTRACT.md) y diseño en
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Datos y licencias

Las fórmulas y el catálogo de prefijos proceden de `binarymaster/3WiFi` (Apache-2.0); wipwn,
broadcom-wps y Hidaro/wpspin son MIT; OpenWrt device data es CC-BY-SA-4.0 y Drumworks
CC-BY-4.0. Las tablas de airgeddon, Default-WPS-PINs y kcdtv/WPSPIN son GPL-3.0 y se
descargan únicamente a caché local: **no se redistribuyen en el repositorio**. Antes de
empaquetar un knowledge pack para distribuirlo hay que revisar las obligaciones de cada
licencia. Ver [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

# AUGUR

> *Nihil latet eum qui signa legere didicit.*

Predictor offline de PINs WPS orientado a **entender el router** antes de proponer candidatos:
perfila marca/familia/chipset, combina algoritmos conocidos y tablas de PINs por defecto, y
se abstiene cuando no hay evidencia de que el PIN sea predecible.

## Estado actual: fase 2 (prototipo compacto + augur-max entrenado en GPU)

- Contrato JSON de entrada/salida con cuatro veredictos (`predicted`, `insufficient_evidence`,
  `not_predictable`, `wait_unlock`), `max_candidates` por defecto **10** (tope duro 10) y
  candidatos que **nunca se rellenan** para llegar al máximo.
- Línea base determinista: 51 generadores de PIN (port de 3WiFi `wpspin.html`) + PIN vacío
  aparte, catálogo de prefijos OUI/modelo de 3WiFi y tablas estáticas por OUI (airgeddon +
  Default-WPS-PINs + wipwn + kcdtv; **1.577 OUIs y 7.285 pares PIN/OUI** en caché local).
  El corpus completo está detallado abajo.
- `router.management_defaults` en la salida: si marca/modelo del router coinciden con el
  catálogo Drumworks de credenciales de gestión por defecto, se devuelven IP de gateway,
  usuario y contraseña por defecto (hasta 5 coincidencias) para que la app los muestre al
  obtener la contraseña de la red.
- **Prototipo neuronal propio desde cero** en NumPy (`augur/model.py`, `augur/features.py`):
  encoder de observaciones con n-gramas de carácter hasheados + flags de protocolo; cabeza de
  marca, cabeza de familia/algoritmo WPS y logit de predictibilidad; ranker de candidatos con
  softmax sobre el pool determinista. ~49k parámetros, checkpoint de ~186 KB.
  Es el esqueleto que valida el pipeline, no el techo del proyecto.
- Corpus sintético reproducible (`augur/synthetic.py`) con positivos de prefijo, positivos de
  tablas estáticas y negativos fuera de catálogo; splits separados por OUI (vistas vs. no
  vistas) y métricas en `data/cache/model_metrics.json`.
- CLI `python -m augur predict` (carga `models/augur_tiny_v1.npz` por defecto; `--no-model`
  usa solo la línea base; `--max-model models/augur_max_v1.pt` usa el transformer si torch
  está instalado) y **35 tests** unitarios (2 requieren torch y se saltan sin él).
- **`augur-max`** (`augur/max_model.py`, `scripts/train_max.py`): transformer byte-level
  propio entrenado desde cero en la RTX 4070 Super sobre el corpus completo. **11.149.885
  parámetros** (6 capas, `d_model=384`, 6 cabezas, FFN 1536, contexto de 384 bytes), AMP
  bf16, dos etapas (encoder+cabezas y ranker de candidatos con encoder congelado). Checkpoint
  `models/augur_max_v1.pt` (44,6 MB, fp32) con metadatos `created_by` e `identity: AUGUR`.
- Probabilidades de ambos modelos: **`calibrated: false`**; son sintéticas y todavía no están
  calibradas con routers reales. Pendiente: exportar/quantizar `augur-max` para Android y
  hacer pruebas reales de campo (incluida la acción `probe_wps_m1`).

### Métricas del prototipo (solo corpus sintético, no son rendimiento real)

| split | brand acc | family acc | predictibilidad F1 | ranker top-1 | baseline top-1 |
| --- | --- | --- | --- | --- | --- |
| OUIs vistas (control) | 0,970 | 0,816 | 0,996 | 0,774 | 0,732 |
| OUIs no vistas (held-out) | 0,966 | 0,793 | 0,975 | 0,797 | 0,759 |

Las métricas altas de marca responden a que el generador sintético mete pistas de modelo
demasiado limpias; sirven para comparar arquitecturas, no como promesa de campo.

### Métricas de `augur-max` (solo corpus sintético, no son rendimiento real)

Entrenado sobre 30.187 ejemplos sintéticos del catálogo completo (20.366 train / 5.104 val /
4.717 test OUI-heldout; 5.586 de control con OUIs vistas), 12 épocas de encoder (mejor
`val_loss` 0,3114) y 8 de ranker (`val_loss` 0,7115), umbral de predictibilidad 0,65.
Checkpoint: `models/augur_max_v1.pt` (44.630.037 bytes; fuera de git, se distribuye por
release). Métricas completas en `models/augur_max_v1_metrics.json`.

| split | brand acc | family acc | predictibilidad F1 | ranker top-1 | baseline top-1 | top-5 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OUIs vistas (control) | 0,9925 | 0,8887 | 0,9919 | 0,6821 | 0,6370 | 0,9431 | 0,7901 |
| OUIs no vistas (held-out) | 0,9754 | 0,8955 | 0,9705 | 0,6982 | 0,6676 | 0,9386 | 0,7966 |

`augur-max` mejora la precisión de familia/algoritmo WPS frente al prototipo tiny (0,896 vs
0,793 en held-out) y al ranker sobre la línea base; la comparación con tiny no es exactamente
1:1 porque el corpus sintético y el test son distintos. Sigue siendo un techo de laboratorio:
el sesgo del generador sintético (campos limpios, ausencia de capturas reales) significa que
sus probabilidades no deben interpretarse como éxito de campo hasta calibrar con routers
reales.

## Corpus (caché local compilada)

Todo se compila desde **27 fuentes catalogadas** en [`data/sources.json`](data/sources.json)
hacia `data/cache/knowledge.json` (~686 KB), que no se versiona por licencias GPL/CC de
algunos orígenes.

| Bloque | Contenido |
| --- | --- |
| Algoritmos | **52** definiciones (51 generadores + PIN vacío) portadas de 3WiFi; **512** entradas prefijo OUI/modelo (**393 prefijos únicos**), 33 algoritmos con prefijos |
| Tablas estáticas por OUI | **1.577 OUIs**, **7.285 pares PIN/OUI**, **4.573 PINs únicos** (máx. 86 PINs/OUI, media 4,6, mediana 3) |
| Origen de las tablas | airgeddon: 536 OUIs / 1.809 entradas; Default-WPS-PINs: 579 OUIs / 3.037 válidas (3.333 filas); wipwn: 1.563 OUIs / 7.227 entradas; kcdtv: 58 pares literales ya cubiertos por la tabla combinada |
| Integridad | 1.708 filas de origen con checksum WPS inválido (se conservan marcadas y penalizadas ×0,25) |
| Catálogo de dispositivos | **1.252 fichas**: 315 OpenWrt (47 marcas, 286 modelos), 637 routers Drumworks (239 marcas, 636 modelos), 262 dispositivos Broadcom (30 vendors), 38 ramas kcdtv (22 marcas, 32 modelos) |
| Unión de catálogos | **299 etiquetas de marca** y **1.209 pares marca-modelo** (sin deduplicar variantes de mayúsculas) |
| Credenciales de gestión | 637 routers Drumworks, **50 pares usuario/contraseña únicos**; tipos: 216 `static`, 207 `label-unique`, 154 `set-on-setup`, 60 `app-only` |
| Secuencia D-Link 5K | **5.000 PINs**, todos con checksum válido (`dlink_seq.php`) |
| Firma Broadcom WPS | IE propietario `00101802`, UUID WPS fijo `000102030405060708090A0B0C0D0EBB`, vendor/model por defecto `Broadcom`/`BroadcomAP`, model_number `1234`/`123456` |
| Licencias | 3WiFi Apache-2.0; wipwn/broadcom-wps/Hidaro MIT; OpenWrt CC-BY-SA-4.0; Drumworks CC-BY-4.0; airgeddon/Default-WPS-PINs/kcdtv GPL-3.0 solo en caché local |

## Uso rápido

```bash
python3 scripts/fetch_sources.py
python3 scripts/build_knowledge.py
python3 scripts/train_model.py              # genera models/augur_tiny_v1.npz (NumPy)
python3 scripts/train_max.py                # entrena augur-max (requiere PyTorch + CUDA)
python3 -m augur predict -i examples/router.json
python3 -m augur predict -i examples/router.json --no-model      # solo línea base
python3 -m augur predict -i examples/router.json --max-model models/augur_max_v1.pt
python3 -m augur predict -i examples/router.json --max-candidates 5
python3 -m unittest discover -s tests -v
```

`fetch_sources.py` descarga las fuentes a `data/cache/raw/` y `build_knowledge.py` genera
`data/cache/knowledge.json`. Nada de `data/cache/` se versiona.

## Evaluación offline y scan real

- `python3 scripts/eval_battery.py`: batería reproducible de **100 casos held-out** (splits
  por OUI `test`): 35 positivos de prefijo, 25 de tabla estática, 20 negativos fuera de
  catálogo (15 + 5 con M1), 5 negativos de catálogo, 10 WPS bloqueados y 5 con WPS
  desactivado. Evalúa línea base, tiny y `augur-max`; guarda resultados en
  `data/cache/battery_results.json`.
- `python3 scripts/scan_eval.py --scan data/cache/iw_scan.txt`: parsea un volcado real de
  `iw dev <iface> scan` (BSSID, SSID, frecuencia, señal, seguridad y campos de identidad WPS
  decodificados por iw) y muestra qué respondería AUGUR para cada AP sin tocar ningún router.
- `python3 scripts/probe_m1.py --iface wlan1`: sonda activa **solo para entornos autorizados**.
  Construye la lista de APs con WPS (iw scan + wash), usa `reaver` en una interfaz monitor
  dedicada y corta en cuanto llega M1 (sin ataque de PIN ni fuerza bruta); decodifica los
  atributos WSC (fabricante, modelo, número, serial, UUID-E, config methods, etc.) desde la
  salida `-vvv`/pcap. Con `--eval-only` evalúa las observaciones antes/después de M1 con
  baseline, tiny y `augur-max`.
- `python3 scripts/pixie_test.py`: prueba Pixie Dust M1-M3 (`bully -d` + `pixiewps`, claves
  DH pequeñas) sobre los APs con M1 capturada, también solo en entornos autorizados; no
  escribe la PSK en los resultados.

Resultados de la batería (seed 20261217): baseline y tiny 100/100 veredictos correctos y
top-1 0,65 en los 60 positivos; `augur-max` 98/100 (se abstiene en 2 de 60 positivos) y top-1
0,633, con 0 falsos positivos en los 25 negativos en los tres modelos. El primer `iw scan`
real de la red local vio 19 APs (11 con WPS: fabricantes ZTE, Ralink y ARLT); ninguno
coincide con el catálogo de prefijos/tablas. Los 8 APs sin IE WPS salen `not_predictable`
(`wps_disabled_or_absent`); los 11 con WPS salen `insufficient_evidence`
(`no_known_profile_match`) y proponen `probe_wps_m1`, sin candidatos inventados. Solo 2 APs
(Livebox de Orange) tienen `management_defaults` por coincidencia de SSID/dispositivo. El
scan real también confirma que las cabezas de marca/familia de `augur-max` aún no son fiables
fuera del corpus sintético y no deben usarse como identificación de campo sin calibración.

Sonda M1 real en el entorno autorizado (19 APs con WPS activo): **10 M1 recibidas** y 9 sin M1
(señal débil, deauth/timeout, rate limiting o AP que no contesta al registrador externo).
Ninguna identidad M1 coincide con prefijos o tablas del catálogo, así que AUGUR mantiene
`insufficient_evidence` / `no_known_profile_match` y 0 candidatos en los 19; en los 10 con M1
cambia la acción propuesta de `probe_wps_m1` a `pixie_m1_m3`.

Prueba Pixie Dust M1-M3 sobre esos 10 APs (autorizados): **0 PIN recuperados**. 6 APs
rechazan el M2D con claves DH pequeñas (`WPSFail` / fuera de secuencia), 1 está en WPS
lockout y 3 no completan el intercambio M1-M3 (timeouts/deauth/no WPS IE en 5 GHz). La
comprobación de sonda + abstención del contrato se comporta como se esperaba; la
calibración del modelo con capturas reales es el siguiente paso.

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

# Arquitectura de AUGUR

## Objetivo

Convertir la observación de un router (BSSID, ESSID, IEs WPS, probe response y, si existe,
datos M1) en:

1. un **perfil del router** con marca, familia/modelo, chipset y pila WPS plausibles, con
   confianza y evidencia; y
2. una **predicción de PIN** de 1..N candidatos con probabilidad calibrada, o una abstención
   explícita cuando no hay evidencia de que el PIN sea predecible.

Principio rector: **no inventar**. Si el perfil apunta a un PIN aleatorio por dispositivo o
no hay evidencia suficiente, `candidates` queda vacío y se explica el motivo. El usuario
ahorra falsas esperanzas.

## Capas

```
observación JSON (scan + IEs WPS + M1 opcional)
        │
        ▼
  validación / normalización (augur.contract)
        │
        ├──► base de conocimiento (data/cache/knowledge.json)
        │      ├─ prefijo OUI/modelo -> algoritmo (3WiFi)
        │      ├─ OUI -> PINs estáticos (airgeddon, Default-WPS-PINs)
        │      └─ pistas de modelo por algoritmo
        │
        ▼
  línea base determinista (augur.predictor)
  [51 generadores + tablas + dedupe + pesos heurísticos]
        │
        ▼
  (fase 2) encoder neuronal compartido
        ├─ cabeza 1: perfilador del router
        │     marca, familia/modelo, versión/rev si consta, chipset, pila WPS,
        │     confianza y evidencia
        ├─ cabeza 2: predictor/ranker de PIN
        │     familia de algoritmo, decoder de 7 dígitos + checksum, ranking calibrado
        └─ cabeza de acción
              probe_wps_m1 / pixie_m1_m3 / try_candidates / wait_unlock
        │
        ▼
  política de salida (augur.contract)
     tope max_candidates (default 10, máximo 10), sin relleno,
     abstención si no hay evidencia o el perfil es de PIN aleatorio
```

## Las dos tareas neuronales

La red no es un modelo conversacional ni un generador de texto libre. El prototipo NumPy
tiene ~49k parámetros y `augur-max` es un transformer compacto propio de ~11,15M parámetros
(entrenado en GPU; la app Android requerirá cuantización/exportación posterior), con un
encoder compartido para:

- bytes del BSSID y embedding de OUI;
- tokenización a nivel de carácter de SSID, `manufacturer`, `model_name`,
  `model_number`, `device_name`, `serial_number` y `uuid`;
- features numéricas/binarias: frecuencia/banda, estado WPS, `ap_setup_locked`,
  `device_password_id`, `config_methods`, flags de capacidades;
- máscaras de campo ausente (un serial ausente no es lo mismo que un serial desconocido).

**Tarea 1 — entender el router.** Clasificación/retrieval multi-clase de marca, familia de
modelo, versión o revisión cuando esté disponible, chipset y pila WPS, más confianza y
evidencia. Sirve para resolver OUIs compartidos, nombres sucios (`DIR615`, `DIR-615 rev.B`),
beacons con campos mínimos y modelos que no aparecen en tablas exactas. La salida alimenta
tanto la UI como el ranker de PIN.

**Tarea 2 — predecir el PIN, si se puede.** A partir de la representación del encoder y de
las familias de algoritmo compatibles:

- cabeza de clasificación entre familia de algoritmo conocida, bucket de tabla estática,
  PIN aleatorio/desconocido y casos especiales (PBC, bloqueado, sin WPS);
- decoder autorregresivo diminuto de 7 dígitos (el 8.º es el checksum WPS, determinista)
  solo como apoyo para patrones poco cubiertos;
- ranker/calibrador que puntúa el pool determinista y devuelve probabilidad calibrada.

La línea base determinista sigue siendo el suelo: la red debe superarla en familias no
vistas y en selección/orden, o no se justifica. Sin ejemplos negativos de routers con PIN
aleatorio, el modelo sobrepredecirá; por eso forman parte obligatoria del plan de datos.

## Política de candidatos y abstención

- `max_candidates` por defecto **10**, configurable en ajustes hacia abajo y con tope duro
  **10**. La lista se recorta, nunca se rellena.
- Si no hay evidencia de perfil predecible: `verdict = insufficient_evidence`,
  `candidates = []`, mensaje explícito y acción opcional para desambiguar (`probe_wps_m1`
  si falta M1; `pixie_m1_m3` si ya hay M1 y sigue sin candidato determinista).
- Si el perfil apunta a PIN aleatorio o WPS desactivado: `verdict = not_predictable`,
  `candidates = []` y motivo concreto.
- Si WPS está bloqueado (`ap_setup_locked`): `verdict = wait_unlock`, `candidates = []` y
  acción `wait_unlock`. El bloqueo es un estado temporal y no debe confundirse con
  `not_predictable`.
- Todas las probabilidades de la línea base salen con `calibrated: false`; el prototipo
  neuronal actual también, porque su calibración es solo sintética. Se marcará `true` cuando
  se calibre con capturas e intentos reales.

## Datos

- **Fuentes**: registro con URL, licencia, rol y notas en `data/sources.json`. Las fuentes
  con `raw_files` se descargan a `data/cache/raw/` (ignorada por git); las GPL no se
  redistribuyen en el repo.
- **Ingesta**: `scripts/build_knowledge.py` parsea 3WiFi `wpspin.html` (512 entradas de
  prefijo, 393 prefijos únicos, 52 definiciones de algoritmo) y `dlink_seq.php` (secuencia
  D-Link 5K de 5.000 PINs con checksum válido); `known_pins.db` de airgeddon (536 OUIs /
  1.809 entradas), `pins.csv` de Default-WPS-PINs (579 OUIs / 3.037 filas válidas de 3.333)
  y `pins.csv` de wipwn (1.563 OUIs / 7.227 entradas), más 58 pares literales de kcdtv
  `WPSPIN.sh` ya cubiertos: **1.577 OUIs, 7.285 pares PIN/OUI y 4.573 PINs únicos** tras
  deduplicar. También ingiere 315 dispositivos OpenWrt (47 marcas, 286 modelos), 637 routers
  Drumworks (239 marcas, 636 modelos; 50 pares usuario/contraseña únicos), 262 filas de
  dispositivos Broadcom (30 vendors) e indicadores de firma WPS, y 38 dispositivos/ramas de
  kcdtv (22 marcas, 32 modelos). El resultado métrico se imprime en cada build.
- **Pendiente de ingesta**: tabla completa de OpenWrt TOH (el `toh.json` del wiki bloquea
  curl con Anubis; hay snapshot de 315 filas), `vulnwsc.txt` (164 modelos Pixie, sin licencia
  SPDX, solo referencia local) y bases comunitarias externas como 3WiFi online (requiere
  revisar términos y permiso; no se scrapea a ciegas). El manifiesto `data/sources.json`
  cataloga 27 fuentes.
- **Fases siguientes de datos**: pares sintéticos generados desde fórmulas y perfiles,
  capturas propias/autorizadas en laboratorio, feedback de intentos reales de la app
  (aceptado/rechazado/NACK/bloqueo) y negativos de PIN aleatorio. Evaluación separando por
  OUI/modelo: recall@1/@5, cobertura vs. precisión de abstención, calibración (ECE).

## Implementación fase 2 (prototipo actual)

- **Features** (`augur/features.py`): 192 dimensiones de n-gramas de carácter hasheados
  (SSID, BSSID, fabricante, modelo, número de modelo, device name, serial, UUID, vendor
  extensions) + 29 flags numéricos de protocolo/estado (BSSID, WPS, M1, bloqueo,
  config methods, banda, checksum...). Vector de observación de 221 dimensiones.
  Cada candidato del pool se describe con 63 features: multi-hot de algoritmos, tablas
  estáticas, peso heurístico normalizado, especificidad de prefijo, match de pista de modelo,
  checksum, tamaño del pool, serial requerido y origen solo-estático.
- **Modelo** (`augur/model.py`): `TwoHeadNet`, MLP compartido (221→128→64) y cabezas de marca,
  familia/algoritmo WPS y logit de predictibilidad; ranker MLP sobre `[latente; features del
  candidato]` con softmax sobre el pool. ~49k parámetros, checkpoint `.npz` de ~186 KB; se
  entrena en dos etapas (encoder+cabezas y después ranker con encoder congelado).
- **Corpus** (`augur/synthetic.py`): ejemplos reproducibles desde el catálogo con splits por
  OUI (`train`/`val`/`test`), positivos de prefijo, positivos de tabla estática y negativos
  fuera de catálogo. Se reportan OUIs vistas y OUIs held-out por separado.
- **Limitaciones**: datos sintéticos con campos demasiado limpios; sin capturas reales ni
  feedback; los PINs siguen generándose con fórmulas/checksum deterministas y la red solo
  ordena/se abstiene. El salto a `augur-max` mantiene la base de conocimiento como memoria
  externa exacta y recuperación de candidatos en vez de memorizar los PINs en los pesos.

## Implementación augur-max (transformer propio)

- **Entrada**: el JSON canónico de la observación se serializa en UTF-8 y se tokeniza a
  nivel de byte (vocabulario de 259: 256 bytes + PAD/BOS/EOS). Los campos hex enormes que no
  aportan identidad (`public_key`, `enrollee_nonce`) se resumen por longitud para no gastar
  contexto; longitud máxima 384 tokens. No hay tokenizer ni pesos preentrenados externos.
- **Modelo** (`augur/max_model.py`): transformer encoder de 6 capas, `d_model=384`, 6
  cabezas, FFN 1536, pre-norm, activación GELU y dropout 0,08 (~11,15M parámetros). El token
  BOS resume la observación; tres cabezas lineales predicen marca (27 clases), familia WPS
  (34) y logit de predictibilidad. El ranker es un MLP sobre `[embedding del router; 63
  features del candidato]` con softmax enmascarado sobre el pool determinista.
- **Entrenamiento** (`scripts/train_max.py`): PyTorch 2.11 + CUDA 12.8 en la RTX 4070 Super
  (12 GB), AMP bf16, AdamW con scheduler coseno y dos etapas (encoder+cabezas, después ranker
  con encoder congelado). Corpus sintético de 30.187 ejemplos construido desde todo el
  catálogo: positivos de prefijo, positivos de tablas estáticas, negativos fuera de catálogo y
  metadatos de los 1.252 dispositivos OpenWrt/Drumworks/kcdtv/Broadcom; splits por OUI y
  control de OUIs vistas. Entrenamiento final: 12 épocas de encoder (mejor `val_loss` 0,3114),
  8 de ranker (`val_loss` 0,7115), umbral 0,65, 20.366/5.104/4.717 ejemplos
  train/val/test-OUI-heldout. Métricas en `models/augur_max_v1_metrics.json` (y en la
  caché `data/cache/model_metrics_max.json`).
- **Persistencia e inferencia**: checkpoint `.pt` (44,6 MB en fp32) con `state_dict`,
  configuración, etiquetas, umbral y metadatos (`name: augur-max`, `version`, `created_by`,
  `identity: AUGUR`, `calibrated_on_real_data: false`). `AugurMaxModel` implementa el mismo
  `score()` que `TwoHeadNet` y el CLI lo selecciona con `--max-model`. Requiere torch; para
  la app Android hará falta exportación/quantización y empaquetado posterior.
- **Nota sobre licencias**: el checkpoint se entrena con ejemplos derivados del catálogo
  compilado (incluye tablas GPL-3.0 en caché local); antes de publicar pesos o un knowledge
  pack distribuible hay que resolver las obligaciones de cada fuente y elegir licencia propia.

## Fases

1. **Fase 1 (hecha)**: contrato, catálogo de fuentes, línea base determinista, CLI y tests.
2. **Fase 2 (hecha)**: corpus ampliado a 27 fuentes y 1.577 OUIs, prototipo NumPy,
   transformer `augur-max` entrenado en GPU, CLI con `--max-model`, lookup de credenciales
   de gestión por defecto (`router.management_defaults`) y 35 tests. `calibrated` sigue
   `false` hasta calibrar con capturas e intentos reales.
3. **Fase 3**: integración en la app (perfil + candidatos + acciones + mostrar
   `management_defaults` al obtener la contraseña de la red), feedback loop,
   `probe_wps_m1` contra routers reales y empaquetado offline.

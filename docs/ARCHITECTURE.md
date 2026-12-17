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

La red no es un modelo conversacional ni un generador de texto libre. Es un modelo pequeño
**(objetivo: 3–10M parámetros, int8 de unos pocos MB, <100 MB de RAM, decenas de ms por
JSON)** con un encoder compartido para:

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
- **Ingesta**: `scripts/build_knowledge.py` parsea 3WiFi `wpspin.html` (512 prefijos únicos),
  `known_pins.db` de airgeddon, `pins.csv` de Default-WPS-PINs y `pins.csv` de wipwn (1.577
  OUIs y 7.285 pares PIN/OUI tras cruzar y deduplicar). También ingiere 315 dispositivos
  OpenWrt, 637 routers con credenciales por defecto y 262 filas de dispositivos afectados
  por la firma Broadcom WPS. El resultado métrico se imprime en cada build.
- **Pendiente de ingesta**: `kcdtv/WPSPIN` (tabla shell), `dlink_seq.php` (secuencia D-Link
  de 5000 PINs), tabla completa de OpenWrt TOH (el `toh.json` del wiki bloquea curl con
  Anubis; hay snapshot de 315 filas), parser de `vulnwsc.txt` (164 modelos Pixie, sin
  licencia) y bases comunitarias externas como 3WiFi online (requiere revisar términos y
  permiso; no se scrapea a ciegas). El manifiesto `data/sources.json` ya cataloga 27 fuentes.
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
  ordena/se abstiene. El siguiente salto (`augur-max`) es un transformer compacto propio
  (objetivo inicial 10–30M parámetros, ajustado con curvas de escalado y entrenado en una
  RTX 4070 Super de 12 GB) sobre el corpus completo ampliado, con la base de conocimiento
  como memoria externa exacta y recuperación de candidatos; nunca un 0.5B para el predictor.

## Fases

1. **Fase 1 (hecha)**: contrato, catálogo de fuentes, línea base determinista, CLI y tests.
2. **Fase 2 (prototipo hecho)**: corpus sintético, dos cabezas neuronales en NumPy,
   integración CLI y evaluación separada por OUI. Pendiente: ampliar fuentes, calibrar con
   datos reales y exportar a la app.
3. **Fase 3**: integración en la app (perfil + candidatos + acciones), feedback loop,
   `probe_wps_m1` contra routers reales y empaquetado offline.

# Third-party notices

AUGUR portea fórmulas públicas de generación de PIN WPS y descarga tablas empíricas para
construir una caché local de conocimiento. La caché (`data/cache/`) no se versiona en git.

## 3WiFi (binarymaster/3WiFi) — Apache-2.0

- Repositorio: https://github.com/binarymaster/3WiFi
- Uso: `wpspin.html` (definiciones de algoritmos y catálogo de prefijos OUI/modelo),
  `wpspin.php` y `dlink_seq.php`. Las fórmulas de `augur/algorithms.py` son un port en Python
  escrito para este proyecto a partir del catálogo de `wpspin.html`. `dlink_seq.php` se ingiere
  como secuencia D-Link 5K de 5.000 PINs en la caché local.
- Licencia: Apache License 2.0. Copia del texto en `LICENSES/Apache-2.0.txt`.
- Créditos: 3WiFi / Stas'M y colaboradores del proyecto Router Scan.

## airgeddon (`known_pins.db`) — GPL-3.0

- Repositorio: https://github.com/v1s1t0r1sh3r3/airgeddon
- Uso: tabla OUI -> PINs estáticos, descargada a `data/cache/raw/airgeddon-known-pins/`
  únicamente durante el build; no se redistribuye en el repositorio.
- Licencia: GNU GPL v3. Cualquier knowledge pack redistribuido que incorpore estos datos
  debe evaluar el cumplimiento GPL-3.0.

## Default-WPS-PINs (fulvius31) — GPL-3.0

- Repositorio: https://github.com/fulvius31/Default-WPS-PINs
- Uso: `pins.csv` (PIN de 8 dígitos + OUI), descargado solo a caché local; no se
  redistribuye en el repositorio.
- Licencia: GNU GPL v3. Misma consideración de cumplimiento antes de distribuir la caché
  compilada.

## kcdtv/WPSPIN — GPL-3.0

- Repositorio: https://github.com/kcdtv/WPSPIN
- Uso: descargado a caché local (`WPSPIN.sh`, `BSSID.txt`); el parser de `WPSPIN.sh` ingiere
  38 dispositivos y 58 pares prefijo→PIN en la caché local. No se redistribuye.
- Licencia: GNU GPL v3.

## Referencias no incluidas

`kcdtv/nmk`, `kcdtv/HG532cPIN`, `kcdtv/tdn`, `linkp2p/WPS-PIN`, `wifit3`,
`routerkeygenPC`, `pixiewps`, `reaver-wps-fork-t6x`, el paper de Viehböck (2011), el
advisory de SEC Consult sobre EasyBox y el hilo de wifi-libre sobre Livebox se citan en
`data/sources.json` como referencias de investigación/algoritmos; no se copia código ni
datos de ellos en este repositorio.

## Fuentes añadidas en la ampliación del corpus (2026-12-17)

- **anbuinfosec/wipwn** (`assets/pins.csv`) — MIT. 7.227 filas PIN/OUI; se ingiere el CSV
  como tabla estática, no se ejecuta `main.py` (ofuscado upstream). Atribución del aviso de
  copyright en `data/cache/raw/wipwn-pins/`.
- **qkaiser/broadcom-wps** — MIT. Se descargan `README.md`, `broadcom_fingerprint.py` y
  `broadcom_wps_monitor.yar` a caché local; se ingiere la tabla de 262 dispositivos afectados y
  se extraen los indicadores de firma WPS de `broadcom_fingerprint.py`.
- **deeddy/openwrt-device-data** — CC-BY-SA-4.0, snapshot de 315 dispositivos ingerido como
  catálogo de dispositivos. Atribución requerida por la licencia para cualquier distribución
  derivada.
- **Drumworks/router-default-passwords** — CC-BY-4.0, 637 routers ingeridos como catálogo y
  tabla de credenciales de gestión por defecto. Atribución requerida para cualquier
  distribución derivada.
- **Hidaro/wpspin** — MIT, copia de referencia del generador wpspin original para
  cross-check de vectores; no se ejecuta en el pipeline.

## Referencias no incluidas (ampliación)

`LowSkillDeveloper/WIFI-Frankenstein` (GPL-3.0), `Wi-Fi Alliance` WPS 2.0 Best Practices,
Bongard (hack.lu 2014), `Exposed by Default` (AsiaCCS 2024 / IoTJ 2025),
`kimocoder/OneShot` (`vulnwsc.txt`, sin licencia SPDX detectada; no se ingiere) e IEEE OUI
MA-L (términos por verificar) se citan en `data/sources.json` como referencias; no se copian
datos al repositorio.

## Licencia del código propio de AUGUR

Pendiente de decisión antes de publicar contenido en el repositorio.

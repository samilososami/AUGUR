# Third-party notices

AUGUR portea fórmulas públicas de generación de PIN WPS y descarga tablas empíricas para
construir una caché local de conocimiento. La caché (`data/cache/`) no se versiona en git.

## 3WiFi (binarymaster/3WiFi) — Apache-2.0

- Repositorio: https://github.com/binarymaster/3WiFi
- Uso: `wpspin.html` (definiciones de algoritmos y catálogo de prefijos OUI/modelo),
  `wpspin.php` y `dlink_seq.php` como referencia. Las fórmulas de `augur/algorithms.py` son
  un port en Python escrito para este proyecto a partir del catálogo de `wpspin.html`.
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
- Uso: descargado a caché local (`WPSPIN.sh`, `BSSID.txt`), **pendiente de parser e
  ingesta**; no se redistribuye.
- Licencia: GNU GPL v3.

## Referencias no incluidas

`kcdtv/nmk`, `kcdtv/HG532cPIN`, `kcdtv/tdn`, `linkp2p/WPS-PIN`, `wifit3`,
`routerkeygenPC`, `pixiewps`, `reaver-wps-fork-t6x`, el paper de Viehböck (2011), el
advisory de SEC Consult sobre EasyBox y el hilo de wifi-libre sobre Livebox se citan en
`data/sources.json` como referencias de investigación/algoritmos; no se copia código ni
datos de ellos en este repositorio.

## Licencia del código propio de AUGUR

Pendiente de decisión antes de publicar contenido en el repositorio.

# noche_ciudad

> Sunset LED Matrix Cityscape — Antigravity Edition

Reproducción fiel y versión mejorada del diseño animado de atardecer en matriz LED pixel-art con código en vivo (`sunset.py`).

## Qué incluye este proyecto

1. **`sunset.py`** *(Reproducción fiel)*
   - Renderizado en matriz LED con dithering ordenado Bayer 8x8, paleta cálida de atardecer, máscara de puntos circulares y bloom aditivo.
   - Skyline en dos profundidades, puente colgante con torres góticas y arcos ojivales, cables catenarios y tirantes, autos con faros/luces traseras, bandadas de pájaros, avión con estela y baliza, reflejo ondulante en el río con destello solar, y bote con estela en V.
   - Panel inferior con el código fuente real de `sunset.py` resaltado con sintaxis y scroll en vivo.

2. **`sunset_pro.py`** *(Versión Mejorada)*
   - **4 temas atmosféricos en vivo** (`1`-`4` o `T`):
     1. *Golden Dusk* (atardecer clásico)
     2. *Cyberpunk Neon* (synthwave cian & magenta)
     3. *Arctic Aurora* (noche estrellada con auroras boreales animadas)
     4. *Sakura Dawn* (amanecer rosado y lavanda)
   - **Audio sintético ambiental en tiempo real** (`M` para silenciar/activar): progresión de acordes lo-fi cálidos generados en vivo con `sounddevice` + `numpy`.
   - **Estrellas parpadeantes, estrellas fugaces, luciérnagas/brasas flotantes (`E`), ferry con luces de navegación**, 60 FPS, modo cine sin código (`C`) y seguimiento inteligente del código según el evento activo (`A`).

3. **`web/index.html`** *(Edición Web sin instalación)*
   - Versión HTML5 Canvas + Web Audio API lista para abrir directamente en cualquier navegador moderno.

## Cómo ejecutar

- **Versión fiel (Python):** haz doble clic en `run_sunset.bat` o ejecuta:
  ```powershell
  .venv\Scripts\python.exe sunset.py
  ```
- **Versión mejorada (Python Pro):** haz doble clic en `run_pro.bat` o ejecuta:
  ```powershell
  .venv\Scripts\python.exe sunset_pro.py
  ```
- **Versión Web:** abre `web/index.html` en tu navegador.

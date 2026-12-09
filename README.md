# MoCap ADB

Captura de movimiento de cuerpo completo usando la cámara de un teléfono Android conectado por USB,
o a partir de un clip de vídeo. Todo corre en local, en CPU, sin servicios externos.

![Panel procesando un clip de vídeo](docs/img/panel_clip.jpg)

- Cuerpo (33 puntos de MediaPipe BlazePose), dedos (21 puntos por mano) y cabeza con 52 expresiones ARKit.
- Retarget a cualquier rig humanoide (Mixamo, Rigify, Unreal, VRM, Unity Humanoid) en T-pose o A-pose.
- Panel web con vista previa 3D (three.js), grabación y reproducción de tomas.
- Exporta BVH, FBX (si tienes Blender instalado) y clips para Unity (`.anim` Humanoid o Generic).
- Addon de Blender y paquete de Unity para recibir la captura en vivo.
- Funciona en Windows y Linux.

```
teléfono / vídeo ─► captura ─► segmentación ─► pose + manos + cara ─► enhancer ─► retarget ─► panel web
                                                                                             ├► Blender (UDP)
                                                                                             └► Unity (UDP)
```

## Requisitos

- Python 3.10 o superior (probado con 3.11 en Windows 11 y 3.14 en Ubuntu 26.04).
- Para la cámara del teléfono: `adb` y Android 12 o superior.
- Opcional: Blender 3.6+ para exportar FBX, Unity 2021.3+ para el paquete de Unity.

## Instalación

### Windows

Usa una ruta corta (por ejemplo `C:\mocap`); con rutas muy largas PyAV no consigue cargar sus DLL.

```powershell
git clone https://github.com/Underh0st/Mocap-In-android-via-ADB.git C:\mocap
cd C:\mocap
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` crea `.venv`, instala `requirements-windows.txt` y descarga los modelos (unos 60 MB).
A mano sería:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-windows.txt
.venv\Scripts\python tools\download_assets.py
```

`adb` viene con [platform-tools](https://developer.android.com/tools/releases/platform-tools) o con
[scrcpy](https://github.com/Genymobile/scrcpy). Si el teléfono sale como `unauthorized` u `offline`, instala el
[Google USB Driver](https://developer.android.com/studio/run/win-usb) o el del fabricante.

### Linux

```bash
git clone https://github.com/Underh0st/Mocap-In-android-via-ADB.git
cd Mocap-In-android-via-ADB
./setup.sh
```

`setup.sh` instala con `apt` lo que falte (`libgl1 libgles2 libegl1 libglib2.0-0 adb python3-venv`), crea
`.venv`, instala `requirements-linux.txt` y descarga los modelos. En otras distribuciones instala esos paquetes
con tu gestor (en Fedora: `mesa-libGL mesa-libEGL android-tools`). MediaPipe necesita `libGLESv2.so.2` aunque
no use la GPU.

Para que `adb` vea el teléfono sin root, tu usuario tiene que estar en el grupo `plugdev`
(`sudo usermod -aG plugdev $USER` y vuelve a iniciar sesión). En WSL el USB no llega por defecto: usa
[usbipd-win](https://github.com/dorssel/usbipd-win) o trabaja solo con clips.

## Uso

```bash
python run.py
```

Abre `http://127.0.0.1:8080`. Opciones útiles: `--rotate 90`, `--model lite`, `--webcam 0`, `--file video.mp4`,
`--port 8090`, `--no-browser`.

### Con el teléfono

1. En el teléfono activa las opciones de desarrollador y la depuración USB, conecta el cable y acepta el aviso.
2. En el panel elige el dispositivo y la cámara trasera, y pulsa Iniciar.
3. Deja el teléfono fijo a la altura de la cadera, a 2–3 m, con todo el cuerpo en cuadro. Si lo pones en
   vertical, "Auto-orientar" gira la imagen solo.
4. Pulsa "Calibrar T-pose" y quédate en T-pose mirando a la cámara con las palmas hacia abajo. Mide tus huesos,
   la inclinación de la cámara y la cara neutra. Se guarda en `calibration.json`.
5. Grabar / Parar guarda `recordings/take_*.bvh` y `take_*.npz`. El botón ▶ reproduce la toma en el visor,
   en Blender y en Unity.

### Con un clip de vídeo

En la sección "Clip de vídeo" del panel sube un archivo (`mp4`, `mov`, `mkv`, `avi`, `webm`…), elige las
opciones y pulsa "Procesar clip". Mientras procesa verás el esqueleto sobre el vídeo y el personaje
moviéndose; al terminar la toma aparece en la lista de grabaciones con su BVH, FBX y el clip de Unity, y se
reproduce en bucle.

Desde la terminal:

```bash
python tools/process_clip.py baile.mp4
python tools/process_clip.py baile.mp4 --start 2 --end 14 --mirror --no-fbx
```

Al no tener que ir en tiempo real, el modo clip hace cosas que la cámara no puede:

- procesa todos los fotogramas, sin saltarse ninguno, con su marca de tiempo real (también vídeo de fps variable);
- en precisión "Máxima" pasa cada fotograma por dos modelos de pose (full y heavy) y también por su imagen
  espejada, y combina los resultados descartando los puntos que no concuerdan;
- dedos y cara se calculan en el mismo fotograma que el cuerpo (en vivo llegan con un fotograma de retraso);
- suaviza hacia delante y hacia atrás, así que el filtro no añade retraso;
- rellena huecos cortos interpolando entre los fotogramas buenos;
- mide las longitudes de los huesos con todo el clip;
- si en el clip hay una T-pose la usa para calibrar; si no, estima la inclinación de la cámara y las
  proporciones a partir del propio clip;
- lee la rotación guardada en los vídeos de móvil y, si la persona sale de lado o al revés, lo detecta solo.

![Fotogramas del vídeo y el resultado obtenido del clip](docs/img/clip_comparacion.jpg)

Arriba, fotogramas del vídeo; abajo, la pose que sale del clip aplicada al mismo maniquí. El último es un giro
con los brazos cruzados, el tipo de pose donde más se equivoca.

En una prueba con un personaje animado por una toma real (renderizado en Blender, 338 fotogramas, con la
animación original como referencia) el error medio por segmento fue:

| Modo | Mediana | Media | Velocidad (Ryzen 9 7940HX) |
|---|---|---|---|
| Cámara en vivo (mismo vídeo) | 10.4° | 13.1° | 30 fps |
| Clip, precisión equilibrada | 10.1° | 12.7° | ≈18 fps |
| Clip, precisión máxima | 8.8° | 12.3° | ≈8 fps |

Parte de ese error es fijo y viene de las proporciones del personaje, que no coinciden con las del esqueleto
canónico.

Consejos para grabar el clip: cámara fija, cuerpo entero en cuadro, buena luz y ropa que contraste con el
fondo. Si empiezas con 2 segundos en T-pose mirando a la cámara, la calibración sale mejor.

### Tu personaje en el visor

Copia la carpeta del personaje (`.fbx` o `.glb` con sus texturas) dentro de `characters/` y elígelo en el panel.
Se mapean 21 huesos de cuerpo y 30 de dedos. Si el modelo tiene blendshapes con nombres ARKit (`jawOpen`,
`eyeBlinkLeft`…), las expresiones se aplican solas.

## Exportar

| Formato | Cómo |
|---|---|
| BVH | Se genera siempre. Nombres Mixamo, Y arriba, mirando a +Z, en centímetros. |
| FBX | Automático si se encuentra Blender (o con el botón +FBX de cada toma). Ruta propia: `export.blender_path` en `config.json` o la variable `BLENDER`. |
| Unity | `*.mocap.json` (botón +Unity) para el paquete de Unity. |
| NPZ | La toma completa (puntos crudos y procesados), para re-procesarla con `tools/export_session.py`. |

FBX a mano: `blender --background --python tools/bvh_to_fbx.py -- recordings/take.bvh`.

### Unity

En Unity: Window › Package Manager › + › Add package from disk… y elige `unity/package.json`.

- Clip a animación: arrastra el `.mocap.json` a `Assets`, abre Tools › MoCap ADB › Bake Clip to Animation, elige
  el personaje de la escena y pulsa "Bake .anim". Con un avatar Humanoid se guarda como curvas de músculo
  (sirve para cualquier humanoide); con un rig Generic, como curvas de los huesos de esa jerarquía (los nombres
  tienen que ser tipo Mixamo). Incluye root motion y blendshapes.
- Reproducir sin hornear: componente `MocapClipPlayer` con el `.mocap.json`.
- En vivo: componente `MocapReceiver` en el personaje y `python run.py` corriendo (UDP 39540).

Probado en Unity 6000.3 en modo batch: el clip horneado reproduce la dirección de las extremidades con 0°
de diferencia en el cuerpo y unos pocos grados en los dedos (los límites de músculo de Unity los recortan).

### Blender

```bash
python tools/package_addon.py
```

Instala `dist/mocap_live.zip` en Edit › Preferences › Add-ons. En la vista 3D, tecla N › pestaña MoCap: crea el
maniquí o conecta tu armature, recibe en vivo y graba keyframes. Con Rigify usa el metarig.

## Configuración

Cualquier campo de `mocap/config.py` se puede fijar en `config.json`:

```json
{
  "capture": {"rotate": 90, "max_size": 960},
  "pose": {"model": "full"},
  "retarget": {"root_motion": "xy", "foot_lock": false},
  "clip": {"model": "full+heavy", "tta_flip": true, "min_cutoff": 1.6, "calibration": "auto"},
  "export": {"blender_path": "/opt/blender/blender"},
  "bridge": {"udp_targets": ["127.0.0.1:39540"]}
}
```

## Protocolo UDP

Un datagrama JSON por fotograma al puerto 39540:

```json
{"v":1,"type":"pose","t":5.231,"q":96.5,"root":[0.02,0.98,0.0],
 "rot":{"Hips":[x,y,z,w],"Spine":[x,y,z,w]},"face":{"jawOpen":0.4}}
```

`rot` es la rotación en espacio mundo respecto a la T-pose canónica (diestro, Y arriba, mirando a +Z, la
izquierda del personaje en +X). Para cada hueso: `mundo = rot · C · mundo_reposo`, con
`C = desde_hasta(dirección_reposo_del_rig, dirección_canónica)`. El formato `.mocap.json` usa el mismo espacio.

## Rendimiento

En vivo, con un Ryzen 9 7940HX y entrada de 640 px: unos 27 ms por fotograma con el modelo full (≈37 fps), con
manos y cara en hilos aparte. Con un teléfono a 960×720 y 30 fps la latencia interna es de 15–30 ms. En una CPU
de gama media cuenta con el doble; si no llegas a 30 fps usa `--model lite` y desactiva el filtro de fondo.

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| "Esperando dispositivo ADB" | Cable de datos, depuración USB activa, comprueba `adb devices`. |
| "Dispositivo NO autorizado" | Desbloquea el teléfono y acepta el aviso. |
| "El teléfono no pudo abrir la cámara" | Android < 12 o la cámara está en uso; prueba la fuente screenrecord. |
| `libGLESv2.so.2: cannot open shared object file` | Linux: `sudo apt install libgles2 libegl1`. |
| `DLL load failed` en Windows | Mueve el proyecto a una ruta corta y recrea `.venv`. |
| Clip con poca persona detectada | Cuerpo entero en cuadro y mejor luz; prueba la precisión "Máxima". |
| No se genera el FBX | Instala Blender o fija `export.blender_path`. |
| Pies que patinan | Activa IK de pies; desactiva el movimiento de raíz si no te desplazas. |
| Jitter | Baja el suavizado (min_cutoff 0.6–0.8). |

## Limitaciones

- Con una sola cámara lo que queda oculto detrás del cuerpo se estima, no se mide.
- Los dedos necesitan las manos razonablemente cerca y bien iluminadas; si no se ven, pasan a una pose relajada.
- Las expresiones finas requieren la cara grande en el encuadre.
- La profundidad del movimiento de raíz (modo `xyz`) es aproximada.

## Estructura

```
run.py                  servidor y panel
mocap/                  captura, pose, manos, cara, enhancer, retarget, clips, exportación
web/                    panel (three.js en web/vendor, se descarga)
unity/                  paquete de Unity (Runtime + Editor)
blender_addon/          addon de Blender
tools/                  descarga de modelos, procesado de clips, exportación, benchmark
tests/                  tests sin cámara
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Terceros

Los modelos de MediaPipe, scrcpy-server y three.js no se incluyen en el repositorio: los descarga
`tools/download_assets.py` y mantienen sus licencias (Apache 2.0 y MIT).

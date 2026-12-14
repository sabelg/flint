# Plataforma privada de Flint

El servicio de procesamiento vive fuera de `src/flint`. Los clientes necesitan HTTP y un navegador con WebGL 2. El motor Mojo conserva sus comandos y su compilación independiente. El servidor piloto usa Python 3.12, FastAPI, SQLite WAL y un directorio de objetos SHA-256 en un mismo sistema de archivos. Cada captura y resultado tiene identificadores de proyecto y procedencia. Los cambios de parámetros generan trabajos distintos.

## Arranque en Linux

Se requieren systemd de usuario, util-linux, bubblewrap con espacios de nombres de usuario habilitados y Node/npm para instalar el visor. Se probaron Ubuntu aarch64, COLMAP 3.13 con CPU, Brush 0.3 con Vulkan NVIDIA y Python en un entorno virtual. El visor y el cliente estándar no dependen de la arquitectura del servidor.

```sh
python3 -m venv ~/.local/share/flint-platform-env
~/.local/share/flint-platform-env/bin/pip install -r tools/platform/requirements.txt
npm ci --prefix tools/platform --ignore-scripts
# FLINT_COLMAP apunta al ejecutable de un prefijo dedicado con sus bibliotecas.
# FLINT_BRUSH activa el entrenador experimental en el equipo NVIDIA validado.
bash tools/platform/install-user-service.sh
systemctl --user status flint-platform-api flint-platform-worker
journalctl --user -u flint-platform-worker --since today
```

El enlace predeterminado es loopback en el puerto 8463. Para instalar en la dirección del host dentro de una tailnet autorizada, definir `FLINT_BIND="$(tailscale ip -4)"` al invocar el instalador. Mantener los permisos de red en la administración de la tailnet. Para arranque sin sesión abierta, verificar `loginctl show-user "$USER" -p Linger`. El servicio acepta únicamente hosts configurados. Las integraciones desde páginas HTTPS también requieren HTTPS privado para servir el componente y el visor.

## Acceso e integración

Abrir la raíz del servicio e introducir un código generado en el host con `python3 -m tools.platform.admin login-code`. Caduca a los cinco minutos. Para otra aplicación, usar desde el host `create-app NOMBRE RUTA_CLAVE` o `issue-token NOMBRE ARCHIVO --scope read --days 7` bajo el mismo módulo. La clave se conserva en el backend cliente. Cada aplicación ve sus propios proyectos. El código del navegador recibe un ticket de lectura de cinco minutos para los recursos visuales de un único trabajo.

La documentación en `/docs` y el contrato en `/v1/openapi.json` se sirven localmente. Consultar `/health` y `/v1/capabilities`. Un ejemplo de cliente independiente está en [client.py](client.py). Puede copiarse a otro equipo con Python y acceso a la red privada.

```sh
export FLINT_URL=http://127.0.0.1:8463
export FLINT_KEY_FILE=/ruta/privada/clave
python3 client.py /ruta/fotos --name "Objeto de prueba" --kind object \
  --source "Captura propia" --license "Uso interno autorizado"
```

Con un proyecto y un trabajo completado, el backend obtiene la URL del visor.

```python
from client import Flint
from urllib.parse import urljoin

client = Flint(origin, app_key)
ticket = client.request(f"/v1/projects/{project}/jobs/{job}/viewer-ticket", {})
viewer_url = urljoin(origin, ticket["viewer"])
```

Cargar `/sdk/v1/flint-viewer.js` desde el origen privado. Crear `<flint-viewer id="modelo"></flint-viewer>` y asignar `modelo.src = viewer_url`. El componente emite `flint-ready` y acepta `frame()` y `setPose(fracción)`. También se puede usar la URL directamente en un iframe. Después de abrir un modelo desde el dashboard, la dirección `/?project=…&job=…` se puede guardar para reabrirlo con una sesión autenticada. El dashboard permite comparar las métricas guardadas de dos trabajos del proyecto en Laboratorio.

## Datos y procesamiento

| Operación | Entradas y salidas verificables |
| --- | --- |
| Captura y análisis | Originales inmutables, procedencia, licencia, referencias, EXIF y GPS disponibles, duplicados por hash, contraste/exposición, nitidez y correspondencias entre imágenes consecutivas. Los sectores del teléfono se registran manualmente. |
| Reconstrucción | JPEG/PNG, extracción de características, matching y SfM COLMAP. Devuelve cámaras, puntos PLY/GLB y error de reproyección. Perfiles fast, mobile, standard, ultra, precision, geospatial y custom. La escala SfM local requiere una referencia independiente. |
| RGB-D calibrado | `depth-clouds` recibe una captura con pares RGB/PNG de profundidad axial de 16 bits alineados, intrínsecos rectificados en píxeles y matrices cámara-a-mundo rígidas en metros (cámara óptica X derecha, Y abajo, Z adelante). Se indica la escala por unidad, el marco y el muestreo. Exporta puntos coloreados PLY/GLB, descarta profundidad cero y comprueba dimensiones y presupuesto. |
| Gaussianas | Desde una reconstrucción calibrada. Se rectifican las fotos, se separan entrenamiento, validación y prueba, y se generan semillas con imágenes de entrenamiento. Preview, standard y ultra. Un fallo posterior a una exportación válida conserva un resultado parcial identificado. El ajuste conjunto de cámaras usa todas las vistas registradas. |
| Objetos y articulación | Importa GLB autocontenido, PLY y splat compacto. MARK proyecta tipografía o logotipo sobre un cilindro dimensionado y exporta GLB, SVG y contornos DXF en mm. La bisagra sintética transforma centros y covarianzas junto a la malla. |
| Aéreo | Desde un SfM con GPS. Orientación por similitud, puntos GPS de cámara reservados, superficie visible interpolada y ortoproyección sobre los triángulos admitidos. El GeoTIFF conserva huecos. Para estimar exactitud de suelo se necesitan puntos de comprobación terrestres. |
| Elevación y propuestas | Desde GeoTIFF proyectado en metros con tipo DSM/DTM, datum vertical y error declarados. Genera curvas, pendientes, transectos y relieve. Se puede añadir un polígono de nivelación en el CRS del raster a un trabajo nuevo. El visor conserva la colocación conceptual de casas en el navegador. |

Las capturas pueden conservar DNG y vídeos como originales. El análisis fotográfico trabaja con JPEG/PNG. Los modelos y proyectos son privados por defecto. Una aplicación que quiera usar fotos de clientes para entrenamiento compartido debe disponer de autorización propia. El piloto no incluye ningún proceso automático de entrenamiento compartido.

## Operación y recuperación

La cola asigna trabajos por prioridad y antigüedad. Se puede cambiar la prioridad de un trabajo en cola con PUT sobre `/v1/projects/{project}/jobs/{job}/priority`. La API devuelve estado, etapa, intentos, errores y resultados. Las etapas SfM completadas guardan la base de características o de correspondencias. Al reiniciarse, el worker reclama los trabajos interrumpidos. Los resultados publicados siguen disponibles durante el procesamiento.

El instalador configura límites de CPU, memoria residente, tareas e instancias. En `~/.config/flint-platform.env` se pueden establecer `FLINT_WORKERS` (1–4), `FLINT_THREADS`, `FLINT_JOB_RAM`, `FLINT_JOB_DISK`, `FLINT_JOB_SECONDS`, `FLINT_APP_BYTES`, `FLINT_UPLOAD_BYTES`, `FLINT_RESERVE_BYTES`, `FLINT_GPU_MAX_SPLATS` y `FLINT_REQUESTS_PER_MINUTE`. Las cantidades de almacenamiento se expresan en bytes. El entrenador usa un candado exclusivo entre workers de Flint, además del límite de gaussianas. En la GB10 la CPU y la GPU comparten memoria. La cuantía de memoria gráfica asignada por otros procesos queda fuera del control del servicio.

```sh
python3 -m tools.platform.admin backup /disco-privado/copias/flint-001
python3 -m tools.platform.admin restore /disco-privado/copias/flint-001 /ruta/nueva/flint-restaurado
```

El instalador activa el temporizador de usuario `flint-platform-backup.timer`. Por defecto guarda copias diarias en `~/.local/share/flint-platform-backups`. Para otro volumen indicar `FLINT_BACKUP_DIR` al instalar. Cada copia diaria comprueba sus hashes y enlaza los blobs ya verificados de la copia anterior. Conserva el espacio de reserva y todos los snapshots previos.

La copia usa un snapshot SQLite y verifica todos los blobs referenciados por SHA-256. La restauración exige un directorio nuevo, comprueba integridad y revoca sesiones, tokens de acceso y tickets. Las claves maestras de aplicaciones deben custodiarse aparte. Para actualizar, guardar la revisión y una copia verificada, probar el nuevo checkout con datos separados y cambiar las unidades mediante el instalador. Para volver, usar el checkout anterior y los datos compatibles o el directorio restaurado. La copia realizada en el piloto está en el mismo dispositivo físico. Las copias externas y su política de conservación quedan a cargo del operador.

Para las pruebas de integración se requieren `httpx` y, para el navegador, `playwright` con Chromium o Chrome. Ejecutar `python -m tools.platform.test_platform`, `node tools/platform/test_splats.cjs` y, con un proyecto real, `python -m tools.platform.test_viewer PROJECT JOB` (lee `FLINT_URL`, `FLINT_KEY_FILE` y opcionalmente `CHROME_BIN`). El historial de [ensayos y limitaciones](../../docs/research/platform-pilot.md) contiene los resultados con datos reales.

## Studio y reconstrucción profesional

La sesión v1 conserva el almacén, la cola y las claves existentes. Abre un proyecto y selecciona un recurso en el inspector. El visor ocupa la columna central. Los casos revisados incluyen observaciones, comparativas y órbitas descargables en **Archivos y mediciones**. Una revisión visual identifica el recurso como parcial, experimental, conceptual o de referencia. El estado del worker se conserva por separado.

Las rutas de la tabla son relativas a `/v1/projects/{project}`. El esquema completo está en `/v1/openapi.json`. Las operaciones de procesamiento devuelven un trabajo consultable.

| Operación | Entrada y resultado |
| --- | --- |
| `POST /dense-surfaces` | ID de reconstrucción SfM y resolución 480, 640 o 960. COLMAP rectifica las cámaras, estima profundidad, fusiona observaciones y exporta PLY, parches texturizados GLB y mapas geométricos. Acepta de 3 a 64 vistas registradas. |
| `POST /dense-surfaces` con `georeference` | Añade DSM, ortomosaico RGBA y malla georreferenciada a partir de las observaciones fusionadas y los GPS de las cámaras. El resultado comunica el CRS, la referencia vertical declarada o desconocida y la fracción respaldada. |
| `POST /terrain-tiles` | ID del trabajo de levantamiento en `survey`. El visor carga la vista general y, al acercarse, pide sólo regiones visibles. Hasta dos peticiones simultáneas y seis regiones detalladas residentes. |
| `POST /terrain-proposals` | ID del levantamiento y lista de operaciones con tipo, posición local en metros y giro. Devuelve una escena GLB y operaciones JSON en una versión independiente. El catálogo incluye casa, piscina, camino, muro y árbol conceptuales. |
| `POST /video-frames` y `/foreground-masks` | Selección de fotogramas de un MP4/MOV por ventana temporal, nitidez, exposición y semejanza de imagen. Las máscaras GrabCut requieren un rectángulo normalizado aportado por el usuario. Revisa las máscaras antes de indicar su `mask_job` en SfM. |
| `POST /capture-merges` | Entre 2 y 12 sesiones compatibles del proyecto. Deduplica referencias a originales y conserva las sesiones de procedencia. |
| `POST /metric-models` | Trabajo y GLB originales, dos puntos en su espacio y distancia medida en mm. Publica una versión con escala métrica y conserva la referencia. Una medida establece escala uniforme; la validación dimensional necesita medidas independientes. |
| `POST /gaussian-splats` | Admite `resume_job`, `steps`, `max_splats` y `sh_degree` 0 o 1. La recuperación Brush desde PLY restaura los parámetros de gaussianas e inicializa de nuevo el optimizador. |
| `POST /jobs/{job}/opening-views` | Guarda la posición, objetivo, vertical y campo de visión para la apertura. El campo opcional `reference_aspect` conserva el encuadre horizontal en un panel estrecho o teléfono. Las posiciones anteriores permanecen versionadas. La cámara fotográfica se puede seleccionar por separado. |
| `POST /jobs/{job}/visual-reviews` | Registra una comparación JPEG/PNG, una órbita WebP, una grabación MP4 opcional, observaciones y mediciones del visor. Los permisos del proyecto protegen estas evidencias. |

El SDK añade `camera("side")`, `lighting("product")`, `orbit(45)`, `zoom(0.8)` y `component("left", 0.6)`. Los eventos `flint-design`, `flint-proposal` y `flint-scale` permiten al cliente guardar la edición como otra versión desde su backend. Para una escena híbrida, importa un GLB y un splat compacto con el mismo marco y `metadata.alignment="shared-coordinate-frame"`. Las mallas opacas y gaussianas comparten el búfer de profundidad de WebGL 2. Los materiales transparentes complejos requieren evaluación por recurso.

Cuando una captura ya tiene cámaras, `metadata.colmap_cameras` acepta un registro por ID de foto. Cada registro contiene `qwxyz`, `translation` (mundo a cámara óptica COLMAP) y `pinhole=[width,height,fx,fy,cx,cy]` en los píxeles originales. Las dimensiones y rotaciones se verifican en el worker. Con `metadata.axis="Z-up"`, el análisis compara las inclinaciones de las cámaras y el gimbal DJI declarado en XMP, cuando está presente.

### Servicio privado y recuperación

Ejecuta `bash tools/platform/install-private-tls.sh` después de instalar el servicio principal. Añade un listener en la dirección IPv4 de Tailscale, puerto 8464. Para conectar un navegador o cliente externo hay que confiar en el certificado público `~/.local/share/flint-platform-tls/ca.crt` de esta instalación. Las claves de la CA y del servidor deben permanecer en la ThinkStation. El listener privado previo continúa en 8463.

`FLINT_DENSE_JOB_DISK` limita el directorio temporal de un trabajo MVS en bytes. Si se omite se usa `FLINT_JOB_DISK`. El despliegue de prueba asignó 3 GiB por trabajo denso, una sola ranura GPU, CPUQuota de 200 % y 6 GiB de memoria residente para el worker. Los mapas privados de un intento interrumpido se conservan bajo `dense-resume/{job}`. En un reintento se verifica la longitud de los mapas de profundidad y normales antes de reutilizarlos. Las copias de seguridad del producto cubren originales y resultados registrados. Los mapas temporales recuperables están fuera de esas copias.

Para transferir el Honda desde el Mac, copia `tools/automotive/transfer-honda.sh` y ejecútalo desde el proyecto de Auto Genial con `bash /ruta/transfer-honda.sh "$PWD" usuario@thinkstation`. El script selecciona la unidad Honda, los experimentos preparados y sus recursos de visualización. Usa rsync reanudable y genera hashes en origen para los derivados visuales. En el servidor, desde este checkout y con `FLINT_URL` y `FLINT_KEY_FILE` configurados, ejecuta `python -m tools.platform.recover_honda ~/.local/share/flint-honda-transfer PROJECT_ID`. Contrasta las fotografías, poses, escaneo y gaussianas con los digests publicados, guarda los archivos disponibles y reúne el par alineado del Mac cuando ambos están presentes.

La captura web actual admite fotos, vídeo y sectores manuales. Los paquetes RGB-D registrados se procesan mediante el contrato de profundidad de la API. ARKit y ARCore exponen capacidades de profundidad en dispositivos compatibles; la prueba nativa requiere el dispositivo físico. [ARKit](https://developer.apple.com/documentation/arkit/displaying-a-point-cloud-using-scene-depth) · [ARCore Depth](https://developers.google.com/ar/develop/depth)

Los resultados y las limitaciones reproducibles de esta fase están en el [informe de ensayos](../../docs/research/platform-phase-ii.md).

Las cámaras de referencia, la paridad de Yokohama y la batería de regresiones del visor se describen en [Restauración gráfica de Flint Studio](../../docs/research/graphics-restoration.md).

### Presentación y revisión de escenas

Una aplicación autenticada puede proponer un trabajo visual terminado con `POST /v1/projects/{project}/presentation` y el cuerpo `{"job":"<job>","status":"candidate"}`. La consulta GET devuelve los identificadores de la candidata y la aprobada. Studio abre la aprobada y, hasta la primera aprobación, identifica la candidata como pendiente. La aprobación requiere una sesión del operador y revisión visual. La selección y las versiones del proyecto se conservan en SQLite. La URL estable de cada proyecto termina en `/?project=<project>`.

Studio y el componente externo informan de la compilación, el transporte y el backend realmente inicializado en el evento `flint-render`. `/v1/build` informa de la revisión del proceso. Configure `FLINT_STUDIO_HTTPS` con la URL privada del servicio. WebGPU necesita un origen seguro y un adaptador compatible del cliente. Las galerías históricas de Stage3D y PLATEAU conservan sus shaders WebGL2.

Para recuperar un estudio histórico de Stage3D, ejecute `python -m tools.platform.native_stage PROJECT hilux-2005 GALLERY_DIRECTORY` en el almacenamiento privado del servicio. El instalador comprueba la huella del exportador y de sus recursos progresivos. El contenido ejecutable está limitado a las compilaciones revisadas.

El trabajo `POST /v1/projects/{project}/terrains` acepta el identificador opcional `orthophoto` de una ortofoto RGB GeoTIFF incluida en la captura. El visor muestra la fuente georreferenciada, pendiente, elevación, relieve y curvas sobre el área con datos. El SDK expone `terrainLayer("topo")` y `contourInterval(5)`. Los intervalos disponibles dependen de la resolución de las curvas generadas. La exactitud territorial local requiere puntos independientes de comprobación.

### Producción nativa

Instale el ejecutable compilado localmente con `bash tools/platform/install-native-render.sh /path/to/flint-render-sequence`. Configure `FLINT_NATIVE_DIR` en el worker y el servicio API e instale los HDRI identificados mediante `python -m tools.platform.install_lighting`. El worker usa el mismo bloqueo de GPU que la reconstrucción. Elija **PNG 4K** en un modelo GLB editable o envíe una solicitud autenticada a `POST /v1/projects/{project}/production-renders`.

```json
{"source_job":"JOB_ID","model":"GLB_ASSET_ID","camera":{"eye":[0,25,17.6],"target":[-1.5,8.7,-72],"up":[0,1,0],"vertical_fov_deg":50},"environment":"alder-river.hdr","sun":[-71,28,3.95],"exposure":1.84,"resolution":"production"}
```

El resultado se consulta en la ruta habitual del trabajo. Las imágenes usan resoluciones de 960 × 540, 1920 × 1080 y 3840 × 2160. Para un MP4 de hasta 72 fotogramas a 24 fps, envíe también `end_camera`, `frames` y resolución `preview` o `high`. La producción utiliza la cámara y el GLB del trabajo seleccionado. El sombreado del renderizador nativo y el del navegador requieren revisión independiente.

### Recursos de referencia

La Hilux HL3 2005 es el estudio digital de ingeniería de Flint. La Tacoma, Civic, Corolla Cross, Land Cruiser Prado, Ranger, CR-V, Fortuner, BT-50, Corolla, Frontier y Elantra siguen pendientes de disponer de un modelo identificado, con licencia y calidad verificadas. Las capturas de Honda se conservan en el laboratorio.

La villa y el dúplex son diseños de Innerscene (CC0). El jardín opcional combina vegetación y suelo CC0 con la villa original mediante `garden_reference.mjs` y glTF-Transform. El interior *The White Room*, de Jay-Artist, utiliza CC BY 3.0 y la conversión de Benedikt Bitterli. Las escenas licenciadas se guardan con su procedencia en el almacenamiento privado. [Innerscene](https://www.innerscene.com/tools/library/3d-parts/modern-four-bedroom-villa-with-pool-3d-model-ec51544e) · [Poly Haven](https://polyhaven.com/license) · [The White Room](https://benedikt-bitterli.me/resources/)

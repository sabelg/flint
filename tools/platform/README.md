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

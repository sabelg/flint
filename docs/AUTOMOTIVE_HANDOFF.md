# Continuidad de Flint Automotive

La rama de consolidación del repositorio original es `feat/automotive-capture-consolidation`, basada en `tweak-panel`. El motor, el procesamiento nativo, los controles de investigación y el contrato de visualización viven en Flint. La aplicación conserva inventario, fotografías comerciales, diseño, textos, configuración de sus dos modelos de demostración y la compilación estática del cliente.

## Qué se recuperó

| Procedencia | Contenido incorporado o preservado |
| --- | --- |
| Flint `d8d2b85`, `ff4a15a`, `45d8a0a`, `01e9943` | GLB dinámico en WebGPU, texturas y limpieza de recursos, controles de cámara y exposición, clips y pivotes, color de captura y capa de gaussianas con la cámara de Flint. Los commits originales forman parte del historial de la rama. |
| Flint `27f7927`, rama de correcciones generales | Herramientas LLVM y LLD para Wasm fijadas en Pixi en Apple Silicon. Al integrar `a1af908` de upstream se conservó la invalidación regional de sombras mediante `invalidate_world_aabb`. La integración conserva además la inicialización actual de los componentes nativos. La corrección para arrays vacíos con Bash 3 mantiene el modo estricto. |
| Cliente privado `cd6762d` y rama de investigación `44a1ce4` | El cliente incluía copias del empaquetador y del runtime Flint, scripts Python/Swift/C y experimentos. Otros programas y datos de medida sólo estaban en el árbol de trabajo. Las rutas canónicas actuales están en la tabla siguiente. |
| Laboratorio original y archivos locales transitorios | Se cotejaron variantes del adaptador GLB, diagnóstico de errores y compilación nativa. Se preservaron la API común de geometría, el evento de error existente, su stack consultable y las pruebas de rig y captura. El cambio local de Flint Casa en main quedó en su árbol de trabajo original. |

La restauración local anterior sigue identificada por `stable-before-realcar-2026-12-07` en los repositorios que la contienen. El paquete privado de referencia es `ag-4624ab1d4c6f729d`, con fuente de Auto Genial `cd6762d`. La adaptación del consumidor vive en la rama local de Auto Genial `refactor/flint-capture-client`. Su commit local es dd1ec13934ef3a4df363abcb5f5adde009ea93f9. El paquete comprobado es ag-2c70abca884fa661 y flint.lock fija el motor f52997b72a04b82568300e32359f09fe53b39ff9. Los 59 registros del inventario coinciden con la base y se verificaron los 42 hashes del paquete. Sus pruebas de extremo a extremo se ejecutan contra su carpeta dist servida en loopback. La publicación de esta rama de Flint y el despliegue del cliente son operaciones independientes.

| Función | Implementación canónica |
| --- | --- |
| Importación, materiales, matrices, sombras, escena y raycasting | tools/sketch_web.py, sketch_web.html y los módulos sketch_geometry, sketch_glb, sketch_models, sketch_groups, sketch_camera, sketch_pick, sketch_webgpu y sketch_webgpu_assets. |
| Interacción automotriz | tools/flint_automotive.js valida clips o pivotes, muestrea animación reversible, asocia handles con componentes, distingue click y arrastre y aplica estaciones de cámara interior o exterior. Los modelos y sus posiciones concretas se configuran en el cliente. |
| Apariencia y selección híbrida | tools/flint_splats.js y flint_capture_view.js sincronizan color y cámara, preparan y liberan las representaciones y utilizan la malla para la selección. El splat es WebGL 2; la malla puede renderizarse mediante WebGL 2 o WebGPU. |
| Procesamiento fuera del navegador | [Herramientas nativas](../tools/automotive/README.md) para importación, máscaras, poses, cobertura, superficies, texturas, alineación, proxy de geometría, validación y exportación. |
| Investigación y procedencia | [Controles reproducibles](research/automotive/README.md), código y métricas por vista, conjuntos de entrenamiento y validación, parámetros, digest de recursos y licencia de 3DRealCar, [alternativas estudiadas](research/automotive/evaluated-tools.md) y [protocolo de captura](research/automotive/field-capture.md). |

## Continuar por SSH

Ejecutar en la otra computadora una vez establecida la sesión SSH. La primera alternativa crea un checkout. La segunda actualiza uno existente con el remoto original.

```sh
git clone --branch feat/automotive-capture-consolidation https://github.com/sabelg/flint.git
cd flint
git rev-parse HEAD
```

```sh
cd flint
git remote -v
git status --short --branch
git fetch origin
git switch feat/automotive-capture-consolidation
git pull --ff-only origin feat/automotive-capture-consolidation
```

Comprobar plataforma, arquitectura y GPU. Sólo se midió el Mac M4 con memoria unificada de 16 GB. La configuración del equipo de 128 GB se determinará en la sesión SSH.

```sh
uname -srm
command -v lscpu >/dev/null && lscpu
command -v nvidia-smi >/dev/null && nvidia-smi
command -v rocminfo >/dev/null && rocminfo
command -v system_profiler >/dev/null && system_profiler SPHardwareDataType SPDisplaysDataType
```

Pixi dispone de resolución para linux-64, linux-aarch64 y osx-arm64. El entorno fijado en el Mac contiene Mojo 1.2.0. Instalar el entorno correspondiente a la arquitectura de destino y ejecutar el diagnóstico desde él.

```sh
pixi install --locked
pixi run bash tools/flint.sh doctor
pixi run bash tools/flint.sh gate
node tools/test_webgpu_dynamic_glb.mjs
node tools/test_sketch_groups_import_race.mjs
node tools/test_flint_automotive.cjs
node tools/test_flint_capture_view.cjs
node tests/e2e_creative_3d/common/web_skin_clips_test.mjs
node tests/e2e_creative_3d/common/web_pick_tree_check.js
```

Para el procesador Python y los resultados de control, seguir los dos documentos enlazados en la tabla. CPU, OpenCV y COLMAP cubren la reconstrucción por siluetas y SfM. En Linux, la ruta nativa necesita máscaras registradas si Apple Vision no está disponible. Depth y las poses métricas son entradas opcionales del equipo de captura. El exportador de checkpoint a .splat usa CPU. El experimento de entrenamiento usó Brush sobre Metal. En una NVIDIA o AMD comprobar primero que la compilación de Brush detecta un adaptador compatible y repetir un control pequeño. CUDA es opcional para herramientas compatibles como COLMAP en Linux. El servidor por SSH y el dispositivo que renderiza el visor pueden tener GPU y sistemas operativos distintos.

## Verificación de esta consolidación

- En macOS, las pruebas JS de GLB dinámico WebGPU, carreras de importación, skinning, picking, pivotes, clips, cambios de cámara y liberación de capas pasaron. Las pruebas Python ejecutaron una captura sintética desde máscaras hasta GLB y caché, y una exportación de registros gaussianos.
- Se cotejaron las dos regiones de archivo HQ200 y los 149 pares de hashes de foto y pose contra capture.json. Se reconstruyó la superficie real de 48 vistas. Se obtuvieron 56.400 triángulos e IoU .95119 con el rasterizador independiente sobre 15 cámaras reservadas. El checkpoint guardado produjo las mismas 45.123 gaussianas y el SHA-256 `d0072002698d061994d6b8585803e8a16d50c5b9baeb3760d92923013e5111f5`. La comparación del render del navegador con las 15 fotos reservadas reprodujo PSNR de primer plano 17.274 dB y SSIM .59761. En esta consolidación se reutilizó el entrenamiento anterior.
- Se compiló el paquete local de Auto Genial directamente desde Flint. Chrome con Metal abrió WebGPU y WebGL 2 en el laboratorio con GLB real, cámara compartida, gaussianas y picking de superficie. Se comprobaron las transformaciones reversibles del concepto, la entrada y salida de la cámara interior y la órbita del piloto comercial. Se incluyeron WebKit de escritorio y emulación móvil. El hardware de prueba es el Mac; las pruebas móviles son emuladas. La maqueta privada desplegada conserva la versión anterior.
- En el gate general, los controles de aislamiento de 547 módulos y registro de suites pasaron. En la suite de publicación web pasaron 15/16, incluido Wasm. El build de la plantilla sketch requiere el compilador Metal de Xcode. En este equipo `xcrun --find metal` falla y el gate se detiene antes de ejecutar las suites restantes. En macOS con Xcode completo, seleccionar la instalación que corresponda, instalar su componente Metal Toolchain si falta, verificar `xcrun --find metal` y repetir el gate. El uso de Metal por Chrome o Brush utiliza el driver del sistema y ya funciona en este Mac.

La prueba nativa aislada test_render_shaders_and_localized_vsm_invalidation de tests/test_flint_v5_wave1_track1.mojo pasó en el M4 con el entorno Mojo activo. Al ejecutar el módulo Wave 1 completo por separado, su JIT requiere sched_getcpu y __errno_location de Linux al enlazar física y plataforma. En Darwin faltan ambos símbolos. Esta segunda limitación es independiente de xcrun metal. Repetir el módulo en el nuevo host y coordinar el port nativo de Darwin con el trabajo en curso en el árbol main. El resultado aislado prueba la invalidación regional de sombras y las aserciones de shaders, exclusivamente.

## Próximas prioridades

Verificar el hardware y los drivers de la computadora de 128 GB, reproducir el gate completo en su plataforma, descargar sólo el control autorizado de HQ200 y cotejar el primer resultado con los baselines. El escaneo real mantiene huecos, reflejos dependientes de vista y ausencia de interior u otros estados mecánicos. La capa híbrida actual usa geometría para interacción y apariencia superpuesta. La oclusión mutua por componente, gaussianas articuladas y captura móvil guiada pertenecen a trabajo posterior. El alcance pendiente y la estrategia del servidor se encuentran en el [registro de estado](roadmap/pending/STATUS.md) y la [propuesta centralizada](roadmap/central-platform.md).

El [informe del piloto en la ThinkStation](research/platform-pilot.md) registra el despliegue privado, la reconstrucción parcial del Honda y las métricas independientes del edificio.

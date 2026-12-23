# Restauración gráfica de Flint Studio

## Yokohama como control de fidelidad

La galería conservaba 97 fragmentos de geometría PLATEAU, 46 atlas, cámaras y shaders específicos de WebGL 2. El agua usa un pase de reflejos, y el cielo, las ventanas, la niebla y el bloom forman parte de esa escena. El visor genérico de Studio importaba mallas con Three.js y omitía esos pases. Se recuperó el renderer original como perfil del visor v1. Las escenas se abren con el mismo SDK, ticket de proyecto y controles de Studio. El ejemplo nativo de la bahía ejecutó Vulkan tier 2 en la GB10. Su geometría diseñada es distinta de los edificios medidos del recurso web. [Galería original](https://flint-yokohama-twilight.netlify.app/?v=2) · [Revisión de los recursos](https://github.com/sabelg/flint/commit/54601db581cae91a108ccfc6faf4686876b16c9c)

Cuatro fotogramas de dos condiciones de luz coincidieron píxel por píxel con la galería a 960 × 540, con cámara y reloj bloqueados. Cada uno dio SSIM 1 y RMSE 0. La exportación PNG desplegada se rasterizó a 3840 × 2160 con ocho muestras. Estas mediciones cubren las cámaras y condiciones ensayadas.

## Referencias disponibles en Studio

| Referencia | Restauración y procedencia |
| --- | --- |
| Vehículo conceptual | Car Concept de Eric Chadwick, Darmstadt Graphics Group GmbH. La variante desmarcada recupera los mapas normales de la pintura y la transmisión del cristal del original. Conserva el rig y 213.347 triángulos. |
| Edificio fotogramétrico | Se recuperaron la textura original de 8192 × 8192 y 659.890 triángulos. La referencia anterior usaba una textura de 2048 × 2048 y 241.982 triángulos. La apariencia fotográfica se conserva sin luces de estudio. [Fuente de Matthew Guertin](https://github.com/Matt1Up/drone-building-scans-dataset) |
| Aukerman | Relieve USGS 3DEP con celdas de 1 m, referencia vertical NAVD88, y ortofotografía USDA NAIP de junio de 2025 con resolución nominal de 0,6 m. Se alinearon dos teselas para cubrir los 400 × 400 m de la escena. Este producto de referencia tiene procedencia independiente de la reconstrucción aérea parcial de Flint. [NAIP](https://registry.opendata.aws/naip/) |
| MARK | El mismo objeto paramétrico conserva su escala, la personalización y la exportación dimensional. El visor calcula normales cuando faltan y añade iluminación de producto con sombras sobre un suelo de presentación. |
| Alder Pass | Paisaje diseñado de Flint, con 894.077 triángulos. Se recuperaron las texturas, la emisión, los colores de vértice, la luz y la profundidad atmosférica. Las diferencias con Vulkan siguen siendo visibles. |

El acabado de productos y vehículos combina el entorno HDR de Flint, iluminación de estudio, sombras y reflejos prefiltrados. Los materiales editables y el perfil fotográfico siguen rutas distintas. El perfil fotográfico conserva la luz registrada en el edificio y el terreno. El navegador selecciona WebGPU cuando está disponible para las mallas fotográficas compatibles. WebGL 2 conserva los pases especializados de ciudad y materiales de estudio. La comparación WebGPU/WebGL 2 con cámara fija dio SSIM 0,988 en el edificio y 0,999 en Aukerman. La GPU que ejecuta el navegador determina el backend efectivo. [Entorno de estudio de Sergej Majboroda](https://polyhaven.com/a/studio_small_09)

Con el mismo recurso, cámara, iluminación y resolución en las dos versiones del visor, los controles dieron SSIM 0,998 en vehículo y 0,994 en MARK en modo inspección, y 1,000 redondeado en edificio y 0,983 en terreno en modo fotográfico. Estas cifras miden cuánto cambió la imagen. Las comparativas de presentación incluyen también las mejoras identificadas en los recursos y el encuadre.

## Reproducción y regresiones

Con un proyecto privado, dos directorios de resultados distintos, una pantalla con aceleración y las variables de entorno del cliente configuradas, ejecuta lo siguiente. El fichero de casos asigna cada nombre de escena a un par de identificadores de proyecto y trabajo.

```bash
python -m tools.platform.visual_review casos.json referencia --hardware
python -m tools.platform.visual_review casos.json candidata --hardware
python -m tools.platform.graphics_gate referencia candidata
python -m tools.platform.portrait_review "$PROYECTO" "$TRABAJO_ENCUADRADO" retrato
python -m tools.platform.plateau_parity "$URL_ARCHIVO_LOCAL" "$PROYECTO" "$TRABAJO" paridad
```

Conserva la primera referencia aceptada. El control compara apertura, órbita, acercamiento y restablecimiento. Verifica cámara, recursos, adaptador, resolución y perfil, además de la distribución de tiempos de fotograma y el tiempo de apertura. La validación desplegada recorrió seis escenas a 860 × 560 en Chrome sobre la GB10, con una mediana cercana a 30 FPS. Las capturas, órbitas y grabaciones pertenecen al proyecto privado. Studio las enlaza desde Archivos y mediciones. El coche y el edificio conservan la composición en un panel vertical de 390 × 700. Se comparó la franja central con una vista horizontal de igual densidad de píxeles. La revisión humana sigue siendo necesaria al proponer un cambio intencional de aspecto.

En el Honda se ensayó la selección de texturas por visibilidad con geometría fija. En una vista de validación, sobre 30.252 centros de cara comunes, el PSNR pasó de 9,546 a 9,721 dB y la cobertura bajó en 306 centros de cara. La variante queda en el laboratorio. La comparación de exteriores completos requiere los derivados originales del Mac. La validación móvil física y la equivalencia visual del trazado de rayos nativo en Studio siguen pendientes.

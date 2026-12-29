# Flint Studio · ensayos de la fase II

ThinkStation PGX, Ubuntu 24.04.5 ARM64, 20 núcleos y 121 GiB de RAM visibles. NVIDIA GB10 de memoria compartida, driver 615.71.09. El ejecutable COLMAP 3.13.0 de este entorno ejecutó PatchMatch CUDA y stereo fusion. Se reutilizaron los originales, cámaras, checkpoint de Brush, marco de articulaciones y materiales ya existentes. Las primeras cuatro pruebas densas reutilizaron SfM ya terminado.

| Ensayo | Resultado del worker | Limitación observada |
| --- | --- | --- |
| Honda, cinco cámaras registradas | 55.282 puntos fusionados y 91.632 triángulos en 39,0 s | Cobertura parcial del exterior |
| Objeto real, ocho cámaras | 95.944 puntos y 189.337 triángulos en 44,2 s | También reconstruye el soporte del objeto |
| Fachada, 18 cámaras, 960 px | 153.768 puntos y 102.980 triángulos en 94,2 s | Pérdidas en cristal, superficies lisas y ángulos ausentes |
| Aukerman, 26 cámaras, 640 px | 241.751 puntos y 456.956 triángulos fotográficos en 131,0 s | DSM de superficie visible con referencia vertical EXIF desconocida |
| Lote ampliado del edificio | 47 originales verificados por SHA-256. SfM autónomo recuperó cinco grupos. MVS sobre el grupo mayor de 11 cámaras produjo 215.275 puntos y 139.905 triángulos en 72,8 s | Cobertura local de cubierta. El edificio completo del autor se identifica como referencia externa |
| Cámaras del autor en el lote ampliado | 47 poses suministradas y 72 puntos triangulados. Sin superficie densa utilizable | En 27 de 47 originales, la inclinación de la pose difiere del gimbal XMP en más de 15°. Mediana de 42,75°. La selección explícita de vistas y el presupuesto temporal ampliado tampoco consiguieron suficiente consistencia geométrica |

El ensayo aéreo amplió la cuadrícula respaldada del 31,78 % al 51,11 % con celdas de 0,5 m. Se midieron 3,12 m de RMSE horizontal y 12,07 m vertical sobre seis cámaras GPS reservadas. Faltan puntos independientes en suelo para validar la altimetría. El detalle territorial se distribuye en 15 regiones. La vista general tiene 10.271 caras y las regiones detalladas, 74.720 en total. Una prueba de red contó una malla al abrir y seis peticiones adicionales después del zoom. La propuesta guardada añade casa, piscina y árbol al GLB derivado. Las fotos de Aukerman y el DTM LiDAR del piloto conservan procedencias independientes. [Aukerman](https://github.com/OpenDroneMap/odm_data_aukerman) · [Edificio y licencia de Matthew Guertin](https://github.com/Matt1Up/drone-building-scans-dataset) · [COLMAP MVS](https://colmap.github.io/tutorial.html)

La caché Honda permitió verificar por hash 12 JPEG y diez JSON que figuran en el manifiesto histórico. El rango parcial incluía otros metadatos de la secuencia y mapas de profundidad. Con 60 mapas útiles, ocho poses de profundidad exactas, 52 interpoladas y once fotos fuera de la reserva se obtuvo una malla exterior de 122.794 triángulos. En la vista inicial se distinguen carrocería, capó y habitáculo exterior, con huecos y errores de textura visibles. El escaneo completo, las 149 fotografías y el checkpoint de 45.123 gaussianas del Mac siguen pendientes de transferencia. La herramienta conserva en la ThinkStation los recursos parciales y el escaneo histórico puede incorporarse posteriormente como otra versión. El concepto con dos puertas, capó y portón sigue siendo una demostración aparte. [Fuente Honda](https://xiaobiaodu.github.io/3drealcar/download.html) · [Manifiestos y baseline del Mac](automotive/README.md)

## Gaussianas

| Medición en la misma cámara de validación de 640 × 480 | PSNR RGB | SSIM |
| --- | ---: | ---: |
| Brush, paso 5.000, 46.891 gaussianas SH1 frente a la foto | 20,003 dB | 0,4641 |
| Flint WebGL 2, mismo checkpoint y foto | 19,821 dB | 0,4607 |
| Flint frente a la imagen nativa de Brush | 33,053 dB | 0,9790 |
| Flint con los coeficientes direccionales desactivados frente a la foto | 19,824 dB | 0,4607 |

SSIM de esta tabla se calculó con scikit-image sobre RGB completo, no con la implementación interna de Brush. La diferencia del replay nativo frente al web es pequeña en esta vista y el desenfoque también aparece en la salida del entrenador. Una cámara de validación limita cualquier conclusión sobre vistas nuevas. La reserva final del ensayo anterior quedó fuera del ajuste de parámetros.

El primer intento de continuación terminó con estado 139 después del refinamiento del paso 6.201 con 79.812 gaussianas. El checkpoint íntegro de 6.000 conservó 68.682. Una continuación hasta 6.500 con el refinamiento deshabilitado produjo 19,47 dB frente a la foto. Otra continuación supervisada con GDB llegó a 7.000 pasos y 93.531 gaussianas, con 19,30 dB de validación. El proceso depurado finalizó normalmente y no dejó una traza de fallo. La causa de la caída intermitente continúa abierta. En otra prueba por API, un trabajo que había sufrido SIGSEGV se recuperó del paso 1.000 al 1.500 en 17,0 s y produjo SH1 con 19,38 dB. La versión anterior de 40.000 gaussianas obtuvo 20,11 dB de validación y permanece en el laboratorio. Los datos disponibles desaconsejan aumentar el presupuesto hasta un millón para esta captura.

En una segunda prueba por API, Brush recibió SIGABRT después de guardar el checkpoint íntegro del paso 2.000 y su vista de validación. El worker lo registró como parcial, reanudó desde ese checkpoint y llegó al paso 2.500 con 5.491 gaussianas, 19,998 dB y salida 0. El servicio conserva un diagnóstico acotado de Brush con el estado del proceso y sus últimos mensajes.

## Interacción y aceptación

Las verificaciones usaron el servicio desplegado y tickets reales. En Chromium con WebGL 2 por software a 860 × 560 se registraron aperturas de 2,10 s para el Honda parcial, 2,01 s para MARK y 1,98 s para el terreno por regiones. Las medianas durante el giro fueron aproximadamente 10, 30 y 60 FPS respectivamente. La referencia arquitectónica texturizada alcanzó 3,5 FPS y el concepto articulado alrededor de 1 FPS en esta configuración. Las medidas incluyen el navegador de prueba y su carga concurrente. Falta comparar con navegadores clientes de GPU física.

El exportador de MARK produjo el termo de diámetro 74 mm, pared imprimible 148 mm y altura total 165,32 mm. Se verificó arrastre en el visor, guardado como nueva versión y contornos SVG y DXF. La pieza paramétrica es un control dimensional, pendiente de validación profesional en una máquina y un material concretos. En móvil emulado se comprobó un visor de 390 × 382 y en escritorio, 905 × 777. La selección de fotogramas procesó un vídeo de control generado con los originales autorizados y recuperó 12 imágenes. GrabCut generó máscaras en el lote del objeto, con ocho de dieciséis vistas registradas en el SfM enmascarado.

La comparación visual y la órbita se guardan bajo la autorización del proyecto y fuera de Git. Para repetir la captura, define `FLINT_URL`, `FLINT_KEY_FILE` y ejecuta `python -m tools.platform.visual_review casos.json carpeta-privada`. El archivo de casos mapea etiquetas a pares proyecto/trabajo. Para reproducir la comparación calibrada ejecuta `python -m tools.platform.score_replay modelo.splat transforms_val.json carpeta-nueva --sh1 modelo.sh1`. Continúan pendientes el conjunto completo del Honda, las capturas de puertas abiertas, los originales del Autel con puntos terrestres, los recorridos interiores y la medición de rendimiento en teléfonos físicos.

# Flint como plataforma central

**Estado propuesto para una fase posterior.** El equipo de 128 GB será el primer host previsto. Auto Genial y las aplicaciones de personalización, simulación y comercio consumirán un visor reutilizable y SDK ligeros. Los cambios compatibles del servicio llegarán a los clientes a través del mismo contrato. Los incompatibles exigirán otra versión de API y un procedimiento de migración.

El servicio recibirá imágenes, videos, modelos y datos de profundidad. Podrá reconstruir, generar mallas y gaussianas, proyectar texturas, editar materiales y geometrías, segmentar y articular, componer y simular escenas, optimizar y exportar resultados. La aplicación cliente consultará el estado y podrá reutilizar un recurso compatible ya generado.

Se prevén API versionada, autenticación por aplicación, autorización por recurso, cola asíncrona, workers por especialidad y capacidad, almacenamiento de objetos y una base de metadatos. Cada ejecución deberá identificar entradas, código, parámetros, versiones y recursos asociados. La caché debe considerar los permisos del cliente, la procedencia y la versión del algoritmo. Los workers informarán tiempos, estado, errores, uso de CPU, RAM y GPU. El visor y su documentación de integración evolucionarán con los contratos de lectura.

## Conservación del conocimiento

Registrar originales autorizados, videos, máscaras, cámaras, mallas, texturas, splats, segmentaciones, articulaciones, resultados, correcciones y métricas junto a sus derechos y condiciones de retención. Aislar esos recursos por cliente, incluso en colas, caché, copias y registros. El propietario debe autorizar explícitamente el uso compartido para entrenamiento.

El almacenamiento permite trazabilidad y recuperación. La reutilización evita repetir un procesamiento validado. La mejora de un algoritmo requiere experimentos comparables con referencias y conjuntos reservados. El entrenamiento de un modelo exige un proceso separado de selección y autorización de datos, particiones independientes, evaluación, versionado y publicación de pesos. La presente consolidación entrega bibliotecas y herramientas locales y conserva esta arquitectura para la etapa posterior.

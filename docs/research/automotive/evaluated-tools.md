# Registro de alternativas estudiadas

Evaluación histórica anterior a la prueba de Brush. Las versiones y combinaciones que llegaron a ejecutarse están en el [informe de controles](README.md). Verificar los términos de la versión y de los pesos elegidos antes de incorporar otra herramienta.

| Herramienta | Uso propuesto | Compatibilidad y licencia verificadas |
| --- | --- | --- |
| [Apple Object Capture](https://developer.apple.com/documentation/realitykit/capturing-photographs-for-realitykit-object-capture/) | Segunda vía de malla con captura guiada de alta superposición | Nativo macOS; salida USDZ que requiere conversión/validación a GLB. |
| [COLMAP](https://colmap.github.io/install.html) | Registro de cámaras y base SfM/MVS, primera vía seleccionada | Homebrew en Mac, Linux; licencia [BSD](https://github.com/colmap/colmap/blob/main/README.md). CPU probado en Mac M4/16 GB; GPU CUDA relevante en Linux. |
| [OpenMVG](https://github.com/openMVG/openMVG) | Alternativa SfM si COLMAP no registra cámaras | Código MPL 2.0; no integrado aún. |
| [OpenMVS](https://github.com/cdcseacave/openMVS/blob/develop/LICENSE) | Densificación/malla tras SfM válido | AGPL 3.0: revisar obligaciones antes de servicio comercial; no integrado. |
| [Meshroom](https://github.com/alicevision/meshroom/releases) | Evaluación secundaria de flujo visual | MPL 2.0; sin versión oficial Mac, MVS completo favorece NVIDIA CUDA. |
| [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio/blob/main/docs/quickstart/installation.md) / [gsplat](https://github.com/nerfstudio-project/gsplat/blob/main/LICENSE) | NeRF o Gaussian Splatting una vez registradas cámaras suficientes | Apache 2.0; configuración oficial Pixi de Nerfstudio indica Linux; no instalados ni probados aquí. |
| [DUSt3R](https://github.com/naver/dust3r/blob/main/LICENSE) / [MASt3R](https://github.com/naver/mast3r) | Estudio de poses con pocos fotogramas | CC BY-NC-SA: excluidos del pipeline comercial sin licencia alternativa. |

# Material workbench

Drag to orbit the bench. Slide the work light to move the three shadows, or switch off **Cast shadows** to inspect the direct light. Both steel spheres share the same base color and metallic factor. Their roughness is 0.08 and 0.74. The third sphere uses a colored cloth sheen and reduced dielectric specular.

Build the offline page from the Flint repository root.

```sh
bash tools/flint.sh sketch examples/sketches/learn/work_light/main.mojo --web --release --out build/material-workbench.html
```

The original workshop.hdr contains two colored strip lights. `Stage3D.set_environment_map(path)` accepts equirectangular Radiance HDR and supported OpenEXR images. It bakes diffuse spherical harmonics and a GGX-filtered cube in linear light. The web take embeds both, so visitors can open the exported HTML offline.

In a Mojo browser callback, `set_spot_shadow(light, strength)` selects one captured spotlight by its index in the light table. `set_spot_pose` moves the light and aims it at a world-space target. Opaque geometry and alpha-cutout surfaces can cast shadows. Blended surfaces transmit the light. The existing directional shadow map can run alongside the spot map.

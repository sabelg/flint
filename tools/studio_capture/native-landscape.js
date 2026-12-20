// Flint's native GLB writer stored sRGB vertex tints. The native shader applies them
// to diffuse and emission (aaa_gi_svgf.mojo). Limit the conversion to this authored profile.
import * as T from "three";

export function restoreVertexTints(model) {
  const geometrySeen = new Set(),
    materialSeen = new Set(),
    linear = new T.Color();
  model.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const geo = mesh.geometry,
      src = geo.getAttribute("color");
    if (src && !geometrySeen.has(geo)) {
      geometrySeen.add(geo);
      const colors = new Float32Array(src.count * src.itemSize);
      for (let i = 0; i < src.count; i++) {
        linear.setRGB(src.getX(i), src.getY(i), src.getZ(i), T.SRGBColorSpace);
        linear.toArray(colors, i * src.itemSize);
        if (src.itemSize === 4) colors[i * 4 + 3] = src.getW(i);
      }
      geo.setAttribute("color", new T.BufferAttribute(colors, src.itemSize));
    }
    for (const material of [].concat(mesh.material)) {
      if (materialSeen.has(material)) continue;
      materialSeen.add(material);
      material.onBeforeCompile = (shader) => {
        shader.fragmentShader = shader.fragmentShader.replace(
          "#include <emissivemap_fragment>",
          "#include <emissivemap_fragment>\n#if defined(USE_COLOR) || defined(USE_COLOR_ALPHA)\n totalEmissiveRadiance *= vColor.rgb;\n#endif",
        );
        // Distance haze and squared-light air mix from Alder Pass finish_overlook.mojo.
        shader.fragmentShader = shader.fragmentShader.replace(
          "#include <fog_fragment>",
          `
          #include <fog_fragment>
          float metres = 1.0 / gl_FragCoord.w;
          float haze = metres > 550.0 ? 0.22 : 0.25 * clamp((metres - 54.0) / 121.0, 0.0, 1.0);
          vec3 rgb=gl_FragColor.rgb;
          float sky=clamp((dot(rgb,vec3(.24,.59,.17))*255.0-55.0)/150.0,0.0,1.0);
          vec3 air=(vec3(155.0,167.0,168.0)+sky*vec3(50.0,40.0,31.0))/255.0;
          gl_FragColor.rgb=sqrt(mix(rgb*rgb,air*air,haze));
        `,
        );
      };
      material.customProgramCacheKey = () => "flint-native-vertex-emission-v1";
      material.needsUpdate = true;
    }
  });
}

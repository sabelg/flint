// Studio lighting is display-only. Ground, contact shadows and emitters never enter model coordinates or exports.
import * as T from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";

export async function studioLight(
  renderer,
  scene,
  model,
  bounds,
  center,
  size,
  source,
  architecture,
  Generator,
) {
  const hdr = await new HDRLoader().loadAsync("/renderer/v1/workshop.hdr");
  hdr.mapping = T.EquirectangularReflectionMapping;
  const pmrem = new Generator(renderer);
  const strips = pmrem.fromEquirectangular(hdr);
  let photo, sky;
  if (source) {
    const map = await new HDRLoader().loadAsync(source);
    photo = pmrem.fromEquirectangular(map);
    if (architecture) {
      sky = map;
      sky.mapping = T.EquirectangularReflectionMapping;
    } else map.dispose();
  }
  hdr.dispose();
  pmrem.dispose();
  const neutral = scene.environment;
  const key = new T.DirectionalLight(0xffedda, 2.1);
  key.position
    .copy(center)
    .addScaledVector(new T.Vector3(-1.3, 2.1, 1.4), size);
  key.target.position.copy(center);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -size,
    right: size,
    top: size,
    bottom: -size,
    near: size * 0.1,
    far: size * 6,
  });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = size * 0.00045;
  key.shadow.bias = -0.00012;
  key.shadow.radius = 3;
  const hemi = new T.HemisphereLight(0xedf3ff, 0x514841, 0.6);
  const ground = new T.Mesh(
    new T.PlaneGeometry(size * 90, size * 90),
    new T.MeshStandardMaterial({ roughness: 0.91, metalness: 0.02 }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(center.x, bounds.min.y - size * 0.00055, center.z);
  ground.receiveShadow = true;
  const edge = new T.DirectionalLight(0xe2ecff, 1.25);
  edge.position
    .copy(center)
    .addScaledVector(new T.Vector3(1.6, 1.15, -1.1), size);
  edge.target.position.copy(center);
  scene.add(key, key.target, edge, edge.target, hemi, ground);
  model.traverse((o) => {
    if (!o.isMesh) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    o.castShadow = mats.some((m) => !m.transparent && !(m.transmission > 0.5));
    o.receiveShadow = true;
  });
  return {
    quality(q) {
      const size = q === "ultra" ? 4096 : q === "high" ? 2048 : 1024;
      if (key.shadow.mapSize.x === size) return;
      key.shadow.mapSize.set(size, size);
      key.shadow.map?.dispose();
      key.shadow.map = null;
      key.shadow.needsUpdate = true;
    },
    apply(profile) {
      const active = ["showroom", "workshop", "product", "daylight"].includes(
        profile,
      );
      ground.visible = key.visible = hemi.visible = active;
      edge.visible = profile === "product";
      renderer.shadowMap.enabled = active;
      scene.environment =
        profile === "workshop"
          ? strips.texture
          : active && photo
            ? photo.texture
            : neutral;
      scene.environmentRotation.y = active ? 1.1 : 0;
      scene.background = null;
      scene.fog = null;
      if (profile === "daylight" && photo) {
        const inside = architecture === "interior";
        scene.background = sky || photo.texture;
        scene.backgroundBlurriness = 0.045;
        scene.backgroundIntensity = 0.76;
        scene.environmentIntensity = inside ? 0.42 : 0.9;
        ground.visible = !inside;
        ground.material.color.setHex(0x758265);
        key.intensity = inside ? 0.7 : 2.25;
        hemi.intensity = inside ? 0.22 : 0.45;
        renderer.toneMappingExposure = inside ? 0.77 : 0.98;
        return;
      }
      key.intensity = 2.1;
      hemi.intensity = 0.6;
      if (!active) return;
      const product = profile === "product";
      const bg = product ? 0x828b95 : 0x49505c;
      scene.fog = new T.FogExp2(bg, 0.076 / size);
      renderer.setClearColor(bg);
      ground.material.color.setHex(product ? 0x626971 : 0x333940);
      scene.environmentIntensity =
        profile === "workshop" ? 1.35 : product ? 1.12 : 1.18;
    },
    dispose() {
      sky?.dispose();
      photo?.dispose();
      strips.dispose();
      ground.geometry.dispose();
      ground.material.dispose();
      key.shadow.dispose();
    },
  };
}

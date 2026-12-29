// Procedural content never enters the capture hierarchy, map, or exporters.
import * as T from "three";
import { vegetationMaps } from "./villa.js";
const $ = (id) => document.getElementById(id);
const V = T.Vector3;
export function completion({ meta, flight, stage, draw, notice }) {
  const data = meta.navigation,
    root = new T.Group(),
    key = "flint-completion-v1/" + flight.key;
  let seed = data.seed,
    released = false,
    desired = false,
    loading,
    patch = {},
    ground;
  const pending = new AbortController(),
    parts = [],
    disposables = new Set();
  const random = () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  try {
    patch = JSON.parse(localStorage.getItem(key) || "{}") || {};
  } catch {}
  root.name = "Generated visualization";
  root.visible = false;
  const previous = { background: stage.background, fog: stage.fog };
  const add = (item, label, evidence, radius = 0) => {
    const index = parts.length;
    item.name = label;
    item.userData = { provenance: "generated", evidence };
    parts.push({
      item,
      label,
      evidence,
      radius,
      center: item.position.clone(),
    });
    root.add(item);
    apply(index);
  };
  function apply(i) {
    const { item, center } = parts[i],
      v = patch[i] || {};
    item.position.copy(center).add(new V(v.x || 0, 0, -(v.y || 0)));
    item.scale.setScalar(v.size || 1);
    item.visible = v.visible !== false;
  }
  function edit() {
    const i = +$("component").value,
      v = patch[i] || {};
    $("included").checked = v.visible !== false;
    $("east").value = v.x || 0;
    $("north").value = v.y || 0;
    $("factor").value = v.size || 1;
    $("provenance").textContent = parts[i].evidence;
  }
  function change(reset = false) {
    const i = +$("component").value;
    if (reset) delete patch[i];
    else
      patch[i] = {
        visible: $("included").checked,
        x: T.MathUtils.clamp(+$("east").value, -20, 20),
        y: T.MathUtils.clamp(+$("north").value, -20, 20),
        size: +$("factor").value,
      };
    try {
      localStorage.setItem(key, JSON.stringify(patch));
    } catch {
      notice("Local variant could not be saved");
    }
    apply(i);
    edit();
    draw();
  }
  function build(maps, bytes) {
    for (const t of Object.values(maps)) disposables.add(t);
    const bark = new T.MeshStandardMaterial({
      map: maps.bark,
      normalMap: maps.normal,
      roughness: 0.96,
      color: 0xd6c5ae,
      emissive: 0x261b12,
    });
    const leaf = new T.MeshStandardMaterial({
      map: maps.leaf,
      emissiveMap: maps.leaf,
      emissive: 0x82a461,
      emissiveIntensity: 0.42,
      roughness: 0.91,
      alphaTest: 0.42,
      side: T.DoubleSide,
    });
    const wood = new T.CylinderGeometry(0.55, 1, 1, 7),
      card = new T.PlaneGeometry(1, 1),
      up = new V(0, 1, 0);
    const shadowCanvas = document.createElement("canvas");
    shadowCanvas.width = shadowCanvas.height = 128;
    const ctx = shadowCanvas.getContext("2d"),
      fade = ctx.createRadialGradient(64, 64, 3, 64, 64, 64);
    fade.addColorStop(0, "rgba(9,17,9,.63)");
    fade.addColorStop(1, "rgba(9,17,9,0)");
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, 128, 128);
    const shading = new T.CanvasTexture(shadowCanvas);
    disposables.add(shading);
    const contact = new T.MeshBasicMaterial({
      map: shading,
      transparent: true,
      depthWrite: false,
    });
    let trees = 0;
    for (const f of data.features) {
      const item = new T.Group();
      item.position.fromArray(f.center);
      const h = f.height;
      if (f.kind === "upright") {
        const tube = new T.Mesh(
          new T.CylinderGeometry(0.052, 0.052, h, 16),
          new T.MeshStandardMaterial({ color: 0xe3ece7, roughness: 0.54 }),
        );
        tube.position.y = h * 0.5;
        tube.castShadow = true;
        item.add(tube);
        add(item, "Goal · inferred upright", f.evidence, 0.052);
        continue;
      }
      if (f.kind !== "tree") continue;
      const branch = (start, end, width) => {
        const trunk = new T.Mesh(wood, bark),
          d = end.clone().sub(start);
        trunk.position.lerpVectors(start, end, 0.5);
        trunk.scale.set(width, d.length(), width);
        trunk.quaternion.setFromUnitVectors(up, d.normalize());
        trunk.castShadow = true;
        item.add(trunk);
      };
      const fork = new V(
        0.26 - random() * 0.52,
        0.38 * h,
        0.25 - random() * 0.5,
      );
      branch(new V(0, -0.38, 0), fork, 0.022 * h);
      const leaves = new T.InstancedMesh(card, leaf, 1400),
        pose = new T.Object3D();
      let count = 0;
      for (let j = 0; j < 10; j++) {
        const angle = j * 2.39996 + random() * 0.5;
        const tip = new V(Math.cos(angle), 0, Math.sin(angle))
          .multiplyScalar(h * (0.105 + random() * 0.16))
          .setY(h * (0.56 + random() * 0.25));
        branch(fork, tip, h * 0.0085);
        for (let k = 0; k < 5; k++) {
          const end = tip
            .clone()
            .add(
              new V(
                random() - 0.5,
                random() * 0.66,
                random() - 0.5,
              ).multiplyScalar(h * 0.23),
            );
          branch(tip, end, 0.004 * h);
          for (let n = 0; n < 28; n++) {
            pose.position
              .copy(end)
              .add(
                new V(
                  random() - 0.5,
                  random() - 0.53,
                  random() - 0.5,
                ).multiplyScalar(h * 0.16),
              );
            pose.rotation.set(random() * 3, random() * 6, random() * 6);
            pose.scale.setScalar((0.045 + random() * 0.06) * h);
            pose.updateMatrix();
            leaves.setMatrixAt(count, pose.matrix);
            leaves.setColorAt(
              count++,
              new T.Color().setRGB(
                0.55 + random() * 0.56,
                0.65 + random() * 0.48,
                0.48 + random() * 0.41,
              ),
            );
          }
        }
      }
      leaves.castShadow = true;
      item.add(leaves);
      const shadow = new T.Mesh(card, contact);
      shadow.rotation.x = -Math.PI / 2;
      shadow.position.y = -0.25;
      shadow.scale.setScalar(h * 0.96);
      item.add(shadow);
      add(item, "Tree " + ++trees + " · estimated", f.evidence, 0.022 * h);
    }
    // Preserve the tint distribution of low, green returns. No synthetic
    // blades over white field markings. Partition into 8 m culling cells.
    const cells = new Map(),
      raw = new Uint8Array(bytes),
      xyz = new Float32Array(bytes);
    const [dx, dy, dz] = meta.offset;
    let r = 0,
      g = 0,
      b = 0,
      n = 0;
    for (let i = 0; i < xyz.length; i += 4) {
      const y = xyz[i + 2] + dz,
        x = xyz[i] + dx,
        z = -xyz[i + 1] - dy;
      if (Math.abs(y - data.base) > 0.3) continue;
      const k = i * 4 + 12,
        R = raw[k],
        G = raw[k + 1],
        B = raw[k + 2];
      if (G < 55 || G < 1.12 * R || G < 1.06 * B || G > 198) continue;
      r += R;
      g += G;
      b += B;
      n++;
      if (random() > 0.4) continue;
      const key = Math.floor(x / 8) + "," + Math.floor(z / 8);
      if (!cells.has(key)) cells.set(key, []);
      cells.get(key).push([x, y, z, R, G, B]);
    }
    const grass = new T.Group(),
      blade = new T.BufferGeometry();
    blade.setAttribute(
      "position",
      new T.Float32BufferAttribute(
        [
          -0.009, -0.018, 0, 0.009, -0.018, 0, 0.017, 0.068, 0, 0, -0.018,
          -0.009, 0, -0.018, 0.009, -0.012, 0.056, 0.019,
        ],
        3,
      ),
    );
    const matte = new T.MeshBasicMaterial({
      side: T.DoubleSide,
      toneMapped: false,
    });
    const dummy = new T.Object3D();
    for (const points of cells.values()) {
      const mesh = new T.InstancedMesh(blade, matte, points.length);
      points.forEach(([x, y, z, r, g, b], i) => {
        dummy.position.set(x, y, z);
        dummy.rotation.y = random() * 6.28;
        dummy.scale.setScalar(0.48 + random() * 0.83);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        mesh.setColorAt(
          i,
          new T.Color()
            .setRGB(r / 255, g / 255, b / 255, T.SRGBColorSpace)
            .multiplyScalar(0.66 + random() * 0.48),
        );
      });
      mesh.computeBoundingSphere();
      grass.add(mesh);
    }
    add(
      grass,
      "Grass detail",
      "Generated tufts on green returns near the field plane.",
    );
    const pixels = new Uint8Array(512 * 512 * 4);
    const mean = n ? [r / n, g / n, b / n] : [110, 132, 101];
    for (let i = 0; i < pixels.length; i += 4) {
      const v = 0.67 + random() * 0.63;
      for (let c = 0; c < 3; c++) pixels[i + c] = Math.min(255, mean[c] * v);
      pixels[i + 3] = 255;
    }
    const tile = new T.DataTexture(pixels, 512, 512);
    disposables.add(tile);
    tile.colorSpace = T.SRGBColorSpace;
    tile.wrapS = tile.wrapT = T.RepeatWrapping;
    tile.repeat.set(45, 45);
    tile.generateMipmaps = true;
    tile.minFilter = T.LinearMipmapLinearFilter;
    tile.magFilter = T.LinearFilter;
    tile.anisotropy = 4;
    tile.needsUpdate = true;
    ground = new T.Mesh(
      new T.PlaneGeometry(240, 240),
      new T.MeshStandardMaterial({ map: tile, roughness: 1 }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = data.base - 0.28;
    ground.receiveShadow = true;
    add(
      ground,
      "Ground extension",
      "Flat visual continuation colored from nearby vegetation. Excluded from elevations.",
    );
    // Extrapolate a distant treeline only on bearings with green canopy evidence.
    const crowns = data.features.filter((f) => f.kind === "tree");
    if (crowns.length) {
      const far = new T.InstancedMesh(card, leaf, crowns.length * 380);
      const origin = new V(...data.stops[0].eye);
      let count = 0;
      for (const c of crowns) {
        const v = new V(...c.center).sub(origin);
        const angle = Math.atan2(v.z, v.x);
        const dist = Math.max(43, v.length() + 21);
        const paint = new T.Color().setRGB(
          ...c.tint.map((n) => n / 255),
          T.SRGBColorSpace,
        );
        for (let j = 0; j < 19; j++) {
          const bearing = angle + (random() - 0.5) * 1.12;
          const d = dist + random() * 23;
          const height = c.height * (0.42 + random() * 0.52);
          const x = origin.x + Math.cos(bearing) * d,
            z = origin.z + Math.sin(bearing) * d;
          for (let k = 0; k < 20; k++) {
            const m = k < 6 ? k / 8 : random();
            dummy.position.set(
              x + (random() - 0.5) * 5.5,
              data.base + height * m - 0.3,
              z + (random() - 0.5) * 5.5,
            );
            dummy.rotation.set(
              (random() - 0.5) * 0.65,
              -bearing + Math.PI * 0.5 + (random() - 0.5) * 2,
              random() * 0.8 - 0.4,
            );
            dummy.scale.setScalar(2.5 + random() * 3.8);
            dummy.updateMatrix();
            far.setMatrixAt(count, dummy.matrix);
            far.setColorAt(
              count++,
              paint.clone().multiplyScalar(3 + random() * 2),
            );
          }
        }
      }
      add(
        far,
        "Distant foliage",
        "Generated backdrop along observed canopy bearings. No surveyed positions or collision.",
      );
    }

    const sky = new T.Mesh(
      new T.SphereGeometry(425, 32, 20),
      new T.ShaderMaterial({
        side: T.BackSide,
        depthWrite: false,
        toneMapped: false,
        vertexShader:
          "varying vec3 dir; void main(){dir=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
        fragmentShader: `varying vec3 dir;
    void main(){float t=pow(clamp(normalize(dir).y,0.,1.),.46);
    gl_FragColor=vec4(mix(vec3(.78,.90,1.),vec3(.256,.496,.82),t),1.);
    #include <colorspace_fragment>
    }`,
      }),
    );
    add(
      sky,
      "Daylight horizon",
      "Procedural sky using Nature Villa's daylight horizon and zenith colors.",
    );
    $("component").replaceChildren(
      ...parts.map(({ label }, i) => new Option(label, String(i))),
    );
    $("component").onchange = edit;
    for (const id of ["included", "east", "north", "factor"])
      $(id).onchange = () => change();
    $("restoreItem").onclick = () => change(true);
    edit();
    stage.add(root);
  }
  async function load() {
    const [maps, response] = await Promise.all([
      vegetationMaps(),
      fetch("/file/" + flight.key + "/dense", { signal: pending.signal }),
    ]);
    if (!response.ok) throw Error("Color sample unavailable");
    const bytes = await response.arrayBuffer();
    if (released) {
      Object.values(maps).forEach((t) => t.dispose());
      return;
    }
    build(maps, bytes);
  }
  return {
    async toggle(show) {
      desired = show;
      if (show && !parts.length) {
        notice("Preparing estimated trees and ground…");
        await (loading ??= load());
      }
      if (released || desired !== show) return;
      root.visible = show;
      notice(
        show
          ? "Immersive · inferred elements enabled"
          : "Reality geometry only",
      );
      $("generatedTag").hidden = !show;
      stage.fog = show ? new T.FogExp2(0xd9edfa, 0.012) : previous.fog;
      draw();
    },
    get active() {
      return root.visible;
    },
    floor(p) {
      if (!ground?.visible) return null;
      return Math.max(
        Math.abs(p.x - ground.position.x),
        Math.abs(p.z - ground.position.z),
      ) <
        110 * ground.scale.x
        ? ground.position.y
        : null;
    },
    blocked(p, step) {
      return parts.some(({ item, radius }) => {
        if (!item.visible || !radius) return false;
        const x = p.x - item.position.x,
          z = p.z - item.position.z;
        const d = Math.hypot(x + step.x, z + step.z);
        return d < radius * item.scale.x + 0.22 && d < Math.hypot(x, z);
      });
    },
    dispose() {
      released = true;
      pending.abort();
      stage.remove(root);
      stage.fog = previous.fog;
      root.traverse((o) => {
        if (o.geometry) disposables.add(o.geometry);
        if (o.material) disposables.add(o.material);
        if (o.isInstancedMesh) disposables.add(o);
      });
      disposables.forEach((r) => r.dispose());
      for (const id of ["component", "included", "east", "north", "factor"])
        $(id).onchange = null;
      $("restoreItem").onclick = null;
    },
  };
}

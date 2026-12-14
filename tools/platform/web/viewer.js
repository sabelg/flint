import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { configureOrbit, installWalk } from "./navigation.js";
const el = (id) => document.getElementById(id);
let canvas = document.querySelector("canvas");
const [project, job] = location.pathname.split("/").slice(-2);
const ticket = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
let mapControls,
  layer,
  model,
  clip,
  mixer,
  metrics,
  controlMesh,
  viewReady = false;
const label = el("label");
async function checked(url) {
  const r = await fetch(url, { headers: { "X-Flint-Viewer": ticket } });
  if (!r.ok) throw Error("Acceso caducado. Abre el visor desde el proyecto.");
  return r;
}
async function main() {
  const manifest = await (
    await checked("/v1/view/" + project + "/" + job)
  ).json();
  let reportOrigin = location.origin;
  const report = (backend, profile, reason, origin = reportOrigin) => {
    reportOrigin = origin;
    parent.postMessage(
      {
        type: "flint-render",
        job,
        build: manifest.build,
        backend,
        profile,
        secure: window.isSecureContext,
        transport: location.protocol.replace(":", "").toUpperCase(),
        reason,
      },
      origin,
    );
  };
  if (manifest.presentation?.scene_profile === "flint-stage-v1") {
    const { openStage } = await import("./stage.js");
    return openStage({ manifest, checked, project, job, ticket, report });
  }
  const files = manifest.files;
  metrics = manifest.metrics;
  const presentation = manifest.presentation || {};
  if (presentation.scene_profile === "plateau-twilight-v1") {
    const { openPlateau } = await import("./plateau.js");
    return openPlateau({
      canvas,
      el,
      job,
      ticket,
      report,
      asset: (name) =>
        checked("/v1/projects/" + project + "/assets/" + files[name]),
    });
  }
  const terrainMode = Boolean(
    metrics.surface ||
      presentation.survey ||
      presentation.kind === "terrain" ||
      ["tiles", "aerial", "site_plan", "terrain"].includes(
        presentation.operation,
      ),
  );
  const homeView = presentation.opening_view || metrics.opening_view;
  const sceneUp = new T.Vector3(...(homeView?.up || [0, 1, 0])).normalize();
  const basis = new T.Quaternion().setFromUnitVectors(
    new T.Vector3(0, 1, 0),
    sceneUp,
  );
  const photographicMesh =
    !Object.keys(files).some((n) => n.endsWith(".splat")) &&
    (presentation.appearance === "photo" ||
      (terrainMode && !presentation.outdoor_profile));
  let renderer,
    Generator = T.PMREMGenerator;
  let fallback = "";
  const compatibleGPU =
    photographicMesh ||
    ((presentation.architectural_light || metrics.diameter_mm) &&
      !Object.keys(files).some((n) => n.endsWith(".splat")));
  if (compatibleGPU && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (adapter && !adapter.info?.isFallbackAdapter) {
        const gpu = await import("three/webgpu");
        const device = await adapter.requestDevice();
        renderer = new gpu.WebGPURenderer({
          canvas,
          device,
          antialias: true,
          alpha: false,
        });
        await renderer.init();
        if (!renderer.backend.isWebGPUBackend)
          throw Error("WebGPU backend unavailable");
        Generator = gpu.PMREMGenerator;
        canvas.dataset.adapter =
          adapter.info.vendor + " " + adapter.info.architecture;
        canvas.dataset.renderBackend = "WebGPU";
      }
    } catch (error) {
      fallback = "WebGPU: " + error.message;
      renderer?.dispose();
      renderer = null;
      const fresh = canvas.cloneNode(false);
      canvas.replaceWith(fresh);
      canvas = fresh;
    }
  }
  if (!renderer) {
    renderer = new T.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
    canvas.dataset.renderBackend = "WebGL2";
  }
  el("backend").textContent = canvas.dataset.renderBackend;
  el("backend").title =
    fallback ||
    (compatibleGPU
      ? !isSecureContext
        ? "WebGPU requiere HTTPS de confianza"
        : canvas.dataset.renderBackend === "WebGPU"
          ? "Adaptador WebGPU activo"
          : "El navegador no proporcionó un adaptador WebGPU compatible"
      : "Pipeline de materiales o gaussianas");
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.setClearColor(0x293b38);
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(
      homeView?.vertical_fov_deg || 44,
      1,
      0.001,
      10000,
    );
  for (const name of Object.keys(presentation.camera_views || {}))
    el("angle").add(new Option(name, "authored/" + name));
  cam.up.copy(sceneUp);
  if (metrics.opening_view)
    el("angle").add(new Option("Cámara fotográfica", "capture"));
  const orbit = configureOrbit(cam, canvas);
  const bounds = new T.Box3(),
    center = new T.Vector3();
  let size = 1;
  const pmrem = new Generator(renderer),
    room = new RoomEnvironment(),
    env = pmrem.fromScene(room, 0.04);
  scene.environment = env.texture;
  room.dispose();
  pmrem.dispose();
  function draw() {
    // Preserve depth precision at the product scale and while inspecting a distant survey.
    if (!bounds.isEmpty() && orbit.enabled) {
      const near = Math.max(
        size * 0.00008,
        Math.min(size * 0.025, cam.position.distanceTo(orbit.target) * 0.012),
      );
      if (Math.abs(cam.near - near) > near * 0.02) {
        cam.near = near;
        cam.updateProjectionMatrix();
      }
    }
    layer?.update?.(cam, canvas);
    renderer.render(scene, cam);
  }
  let referenceAspect = null;
  function fitProjection(aspect) {
    cam.aspect = aspect;
    // Preserve both axes of an authored composition in portrait and split panes.
    cam.zoom = referenceAspect ? Math.min(1, aspect / referenceAspect) : 1;
    cam.updateProjectionMatrix();
  }
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    fitProjection(w / h);
    draw();
  }
  new ResizeObserver(resize).observe(canvas);
  orbit.addEventListener("change", draw);
  function frame(view = "home") {
    leaveWalk();
    const direction = {
      front: [0, 0, 1],
      rear: [0, 0, -1],
      side: [1, 0, 0],
      top: [0, 1, 0.0001],
      iso: [1, 0.62, 1],
    };
    const home = metrics.diameter_mm
      ? [0.15, 0.16, -1]
      : terrainMode
        ? [0.48, 0.85, 0.7]
        : presentation.kind === "automotive"
          ? [0.75, 0.28, 1]
          : [1, 0.4, 1];
    const axis = new T.Vector3(...(direction[view] || home))
      .applyQuaternion(basis)
      .normalize();
    const chosen =
      view === "home"
        ? homeView
        : view === "capture"
          ? metrics.opening_view
          : presentation.camera_views?.[view.replace(/^authored\//, "")];
    referenceAspect = chosen?.reference_aspect || null;
    cam.fov = chosen?.vertical_fov_deg || homeView?.vertical_fov_deg || 44;
    cam.up.copy(sceneUp);
    orbit.target.copy(center);
    cam.position.copy(center).add(axis);
    cam.lookAt(center);
    const right = new T.Vector3(1, 0, 0).applyQuaternion(cam.quaternion),
      up = new T.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
    const tangent = Math.tan(T.MathUtils.degToRad(cam.fov / 2));
    let distance = size;
    if (!bounds.isEmpty())
      for (const x of [bounds.min.x, bounds.max.x])
        for (const y of [bounds.min.y, bounds.max.y])
          for (const z of [bounds.min.z, bounds.max.z]) {
            const delta = new T.Vector3(x, y, z).sub(center);
            distance = Math.max(
              distance,
              delta.dot(axis) +
                Math.max(
                  Math.abs(delta.dot(right)) / (tangent * cam.aspect),
                  Math.abs(delta.dot(up)) / tangent,
                ) *
                  1.12,
            );
          }
    cam.position.copy(center).addScaledVector(axis, distance);
    if (chosen) {
      cam.up.fromArray(chosen.up);
      cam.position.fromArray(chosen.eye);
      orbit.target.fromArray(chosen.target);
    }
    cam.near = Math.max(0.00001, size / 10000);
    cam.far = Math.max(distance * 6, size * 120);
    orbit.minDistance = size * 0.008;
    orbit.maxDistance = size * 30;
    orbit.rotateSpeed = 0.72;
    orbit.zoomSpeed = 0.9;
    fitProjection(cam.aspect);
    orbit.update();
    draw();
  }
  function protectDolly() {
    if (!orbit.enabled || !model || terrainMode) return;
    const ray = new T.Raycaster(),
      delta = orbit.target.clone().sub(cam.position),
      distance = delta.length();
    ray.set(cam.position, delta.normalize());
    ray.far = distance;
    const hit = ray.intersectObject(model, true)[0];
    orbit.minDistance = hit
      ? Math.min(
          distance,
          Math.max(size * 0.008, distance - hit.distance + size * 0.008),
        )
      : size * 0.008;
  }
  canvas.addEventListener("wheel", protectDolly, {
    capture: true,
    passive: true,
  });
  canvas.addEventListener("pointerdown", protectDolly, true);
  el("angle").onchange = (e) => frame(e.target.value);
  el("full").onclick = () =>
    document.fullscreenElement
      ? document.exitFullscreen()
      : document.documentElement.requestFullscreen();
  const leaveWalk = installWalk({
    camera: cam,
    orbit,
    canvas,
    button: el("walk"),
    status: el("pick"),
    size: () => size,
    model: () => model,
    draw,
  });
  el("frame").onclick = () => frame();
  const light = new T.DirectionalLight(0xfff2df, 2.6);
  light.position.set(4, 7, 5);
  const ambient = new T.HemisphereLight(0xfff9e8, 0x9eada5, 2);
  scene.add(light, ambient);
  const asset = (name) =>
    checked("/v1/projects/" + project + "/assets/" + files[name]);
  const glb =
      (files["overview.glb"] ? "overview.glb" : null) ||
      (files["survey.glb"] ? "survey.glb" : null) ||
      Object.keys(files).find((n) => n.endsWith(".glb")),
    splat = Object.keys(files).find((n) => n.endsWith(".splat"));
  if (glb) {
    const manager = new T.LoadingManager();
    manager.setURLModifier((url) => {
      if (!url.startsWith("blob:")) throw Error("Referencia externa en GLB");
      return url;
    });
    const doc = await new GLTFLoader(manager).parseAsync(
      await (await asset(glb)).arrayBuffer(),
      "",
    );
    model = doc.scene;
    // Old MARK GLBs omitted normals. Preserve the UV seam and the hard edge of each cap.
    if (metrics.diameter_mm) {
      const { toCreasedNormals } = await import(
        "three/addons/utils/BufferGeometryUtils.js"
      );
      model.traverse((o) => {
        if (!o.isMesh || o.geometry.attributes.normal) return;
        const g = o.geometry;
        if (o.material.map) {
          const p = g.attributes.position,
            normals = [];
          for (let i = 0; i < p.count; i++) {
            const x = p.getX(i),
              z = p.getZ(i),
              r = Math.hypot(x, z) || 1;
            normals.push(x / r, 0, z / r);
          }
          g.setAttribute("normal", new T.Float32BufferAttribute(normals, 3));
        } else {
          o.geometry = toCreasedNormals(g, Math.PI / 5);
          if (o.geometry !== g) g.dispose();
        }
        o.material.flatShading = false;
        o.material.needsUpdate = true;
      });
    }
    const anisotropy = Math.min(
      8,
      renderer.capabilities?.getMaxAnisotropy() ?? renderer.getMaxAnisotropy(),
    );
    const seenPaint = new Set();
    model.traverse((object) => {
      const materials = Array.isArray(object.material)
        ? object.material
        : [object.material];
      for (const mat of materials) {
        if (
          presentation.rig &&
          mat?.normalMap &&
          /^Paint /.test(mat.name) &&
          !seenPaint.has(mat)
        ) {
          mat.normalScale.clampScalar(-0.07, 0.07);
          seenPaint.add(mat);
        }
        if (mat)
          for (const tex of Object.values(mat))
            if (tex?.isTexture) tex.anisotropy = anisotropy;
      }
    });
    scene.add(model);
    bounds.setFromObject(model, true);
    controlMesh = model.getObjectByName(metrics.node || "__missing");
    if (doc.animations.length) {
      clip = doc.animations[0];
      mixer = new T.AnimationMixer(model);
      const action = mixer.clipAction(clip);
      action.setLoop(T.LoopOnce, 1);
      action.clampWhenFinished = true;
      action.play();
      el("anim").hidden = false;
    }
  } else if (metrics.bounds) {
    bounds.min.fromArray(metrics.bounds[0]);
    bounds.max.fromArray(metrics.bounds[1]);
  }
  if (!bounds.isEmpty()) {
    bounds.getCenter(center);
    size = Math.max(0.001, bounds.getSize(new T.Vector3()).length() * 0.65);
  }
  model?.traverse((o) => {
    if (o.isPoints) {
      o.material.size = size * 0.004;
      o.material.sizeAttenuation = true;
    }
  });
  const editable =
    model &&
    !splat &&
    !terrainMode &&
    presentation.appearance !== "photo" &&
    !model.getObjectByProperty("isPoints", true);
  const stage = editable
    ? await (
        await import("./studio-light.js")
      ).studioLight(
        renderer,
        scene,
        model,
        bounds,
        center,
        size,
        presentation.daylight_environment || presentation.studio_environment,
        presentation.architectural_light,
        Generator,
      )
    : null;
  if (stage) el("look").add(new Option("Taller HDR · Flint", "workshop"));
  if (presentation.architectural_light)
    el("look").add(new Option("Luz arquitectónica", "daylight"));
  let landscapeEnv;
  if (presentation.outdoor_profile === "alder-natural") {
    (await import("./native-landscape.js")).restoreVertexTints(model);
    const { HDRLoader } = await import("three/addons/loaders/HDRLoader.js");
    const panorama = await new HDRLoader().loadAsync(
      "/renderer/v1/alder-river.hdr",
    );
    const filter = new Generator(renderer);
    landscapeEnv = filter.fromEquirectangular(panorama);
    panorama.dispose();
    filter.dispose();
  }
  const originals = new Map(),
    unlit = new Map();
  function look(value) {
    if (
      ![
        "photo",
        "showroom",
        "product",
        "outside",
        "inspect",
        "workshop",
        "daylight",
      ].includes(value)
    )
      return;
    el("look").value = value;
    report(
      canvas.dataset.renderBackend,
      (el("look").selectedOptions[0]?.text || value) +
        " · " +
        el("renderQuality").selectedOptions[0].text,
      el("backend").title,
    );
    const captured = value === "photo";
    renderer.toneMapping = captured ? T.NoToneMapping : T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = value === "outside" ? 1.08 : 1;
    renderer.setClearColor(
      captured
        ? 0x303638
        : value === "inspect"
          ? 0x293542
          : value === "outside"
            ? 0xc0ccd1
            : 0xbabdbb,
    );
    scene.environmentIntensity =
      value === "showroom" ? 1.8 : value === "product" ? 1.45 : 0.95;
    if (landscapeEnv) {
      scene.environment = landscapeEnv.texture;
      if (value === "outside") {
        const az = T.MathUtils.degToRad(-71),
          alt = T.MathUtils.degToRad(28);
        light.position.set(
          Math.cos(alt) * Math.cos(az),
          Math.sin(alt),
          Math.cos(alt) * Math.sin(az),
        );
        light.color.setHex(0xfff0de);
        light.intensity = 3.95;
        ambient.intensity = 0.55;
        scene.environmentIntensity = 0.65;
        renderer.toneMappingExposure = 0.45;
      }
    }
    stage?.apply(value);
    light.visible = ambient.visible =
      !stage ||
      !["product", "showroom", "workshop", "daylight"].includes(value);
    model?.traverse((o) => {
      if (!o.isMesh || Array.isArray(o.material)) return;
      if (!originals.has(o)) originals.set(o, o.material);
      const m = originals.get(o);
      if (captured && (m.map || m.vertexColors) && !unlit.has(o))
        unlit.set(
          o,
          new T.MeshBasicMaterial({
            map: m.map,
            color: m.color,
            side: m.side,
            alphaTest: m.alphaTest,
            transparent: m.transparent,
            opacity: m.opacity,
            depthWrite: m.depthWrite,
            vertexColors: m.vertexColors,
          }),
        );
      o.material = captured && unlit.has(o) ? unlit.get(o) : m;
    });
    draw();
  }
  el("look").onchange = (e) => look(e.target.value);
  look(
    presentation.architectural_light
      ? "daylight"
      : presentation.outdoor_profile
        ? "outside"
        : splat || presentation.appearance === "photo" || terrainMode
          ? "photo"
          : metrics.diameter_mm
            ? "product"
            : "showroom",
  );
  if (metrics.tiles && model) {
    const loaded = new Map(),
      pending = new Set(),
      failed = new Set();
    let desired = [];
    model.traverse((o) => {
      if (o.isMesh) {
        o.material.polygonOffset = true;
        o.material.polygonOffsetFactor = 3;
        o.material.polygonOffsetUnits = 3;
      }
    });
    function disposeTile(group) {
      model.remove(group);
      group.traverse((o) => {
        if (o.isMesh) {
          o.geometry.dispose();
          o.material.map?.dispose();
          o.material.dispose();
        }
      });
    }
    async function fetchTile(tile) {
      pending.add(tile.file);
      try {
        const data = await (await asset(tile.file)).arrayBuffer();
        const doc = await new GLTFLoader().parseAsync(data, "");
        const group = doc.scene;
        group.traverse((o) => {
          if (o.isMesh) {
            const old = o.material;
            o.material = new T.MeshBasicMaterial({
              map: old.map,
              side: T.DoubleSide,
            });
            old.dispose();
          }
        });
        if (desired.includes(tile.file)) {
          loaded.set(tile.file, group);
          model.add(group);
          draw();
        } else disposeTile(group);
      } catch {
        failed.add(tile.file);
        el("pick").textContent = "No se pudo cargar una región";
      } finally {
        pending.delete(tile.file);
        schedule();
      }
    }
    function schedule() {
      for (const file of desired) {
        if (pending.size >= 2) break;
        if (!pending.has(file) && !loaded.has(file) && !failed.has(file))
          fetchTile(metrics.tiles.find((t) => t.file === file));
      }
    }
    function regions() {
      const frustum = new T.Frustum().setFromProjectionMatrix(
        new T.Matrix4().multiplyMatrices(
          cam.projectionMatrix,
          cam.matrixWorldInverse,
        ),
      );
      const order = metrics.tiles
        .map((t) => ({
          file: t.file,
          box: new T.Box3(
            new T.Vector3(...t.bounds[0]),
            new T.Vector3(...t.bounds[1]),
          ),
        }))
        .filter((t) => frustum.intersectsBox(t.box))
        .sort(
          (a, b) =>
            a.box.distanceToPoint(cam.position) -
            b.box.distanceToPoint(cam.position),
        );
      desired =
        cam.position.distanceTo(orbit.target) < size * 1.8
          ? order.slice(0, 6).map((t) => t.file)
          : [];
      for (const [file, group] of loaded)
        if (!desired.includes(file)) {
          disposeTile(group);
          loaded.delete(file);
        }
      schedule();
    }
    orbit.addEventListener("change", regions);
  }
  let scaling = false;
  el("scaleRef").hidden =
    !glb || !!splat || terrainMode || !!metrics.diameter_mm;
  el("scaleRef").onclick = () => {
    scaling = true;
    measuring = true;
    measurement = null;
    el("pick").textContent = "Elige los extremos de una distancia conocida";
  };
  let measurement = null,
    measuring = false;
  if (metrics.diameter_mm || metrics.mesh_units === "m" || metrics.surface) {
    el("measure").hidden = false;
    el("measure").onclick = () => {
      measuring = true;
      measurement = null;
      el("pick").textContent = "Selecciona dos puntos";
    };
  }
  function applyQuality() {
    const q = el("renderQuality").value;
    const maxRatio = q === "ultra" ? 2.5 : q === "high" ? 2 : 1;
    const ratio = Math.min(
      q === "ultra" ? Math.max(1.5, devicePixelRatio) : devicePixelRatio,
      maxRatio,
      4096 / Math.max(1, canvas.clientWidth, canvas.clientHeight),
    );
    renderer.setPixelRatio(ratio);
    stage?.quality(q);
    resize();
    report(
      canvas.dataset.renderBackend,
      el("look").selectedOptions[0].text +
        " · " +
        el("renderQuality").selectedOptions[0].text,
      el("backend").title,
    );
  }
  el("renderQuality").onchange = applyQuality;
  applyQuality();
  frame();
  if (metrics.cartography?.origin) {
    mapControls = await (
      await import("./cartography.js")
    ).installCartography({
      meta: metrics.cartography,
      asset,
      model,
      scene,
      camera: cam,
      orbit,
      canvas,
      draw,
    });
  }
  if (splat && model) {
    layer = FlintSplats.shared(
      T,
      await (await asset(splat)).arrayBuffer(),
      renderer.capabilities.maxTextureSize,
    );
    scene.add(layer.mesh);
    el("layers").hidden = false;
    el("layers").onchange = () => {
      const v = el("layers").value;
      model.visible = v !== "splat";
      layer.mesh.visible = v !== "mesh";
      draw();
    };
    if (metrics.pivot) el("anim").hidden = false;
    draw();
  } else if (splat) {
    const url = URL.createObjectURL(await (await asset(splat)).blob());
    try {
      layer = await FlintSplats.attach({
        canvas,
        viewer: {
          getCameraState: () => ({
            eye: cam.position.toArray(),
            right: cam.matrixWorld.elements.slice(0, 3),
            up: cam.matrixWorld.elements.slice(4, 7),
            forward: cam.matrixWorld.elements.slice(8, 11).map((v) => -v),
            yaw: orbit.getAzimuthalAngle(),
            pitch: Math.PI / 2 - orbit.getPolarAngle(),
            distance: cam.position.distanceTo(orbit.target),
            target: orbit.target.toArray(),
          }),
        },
        shData: files["model.sh1"]
          ? await (await asset("model.sh1")).arrayBuffer()
          : undefined,
        fovDegrees: cam.fov,
        url,
      });
    } finally {
      URL.revokeObjectURL(url);
    }

    if (metrics.pivot) el("anim").hidden = false;
  }
  const rig = new Map();
  for (const [name, part] of Object.entries(presentation.rig || {})) {
    const node = model?.getObjectByName(part.node);
    if (!node) continue;
    rig.set(name, {
      node,
      base: node.quaternion.clone(),
      axis: new T.Vector3(...part.axis).normalize(),
      angle: part.open,
      value: 0,
    });
    el("part").add(
      new Option(
        {
          left: "Puerta izquierda",
          right: "Puerta derecha",
          hood: "Capó",
          trunk: "Portón",
        }[name] || name,
        name,
      ),
    );
  }
  if (rig.size) {
    el("part").hidden = false;
    el("anim").hidden = false;
    el("part").onchange = () =>
      (el("progress").value = 100 * rig.get(el("part").value).value);
  }
  function pose(v) {
    const part = rig.get(el("part").value);
    if (part) {
      part.value = v;
      part.node.quaternion
        .copy(part.base)
        .multiply(
          new T.Quaternion().setFromAxisAngle(part.axis, v * part.angle),
        );
      draw();
    }

    if (mixer) {
      mixer.setTime(clip.duration * Math.min(0.999999, v));
      draw();
    }
    if (layer && metrics.pivot) {
      const p = new T.Vector3(...metrics.pivot),
        mat = new T.Matrix4()
          .makeTranslation(p.x, p.y, p.z)
          .multiply(new T.Matrix4().makeRotationY(v * Math.PI * 0.55))
          .multiply(new T.Matrix4().makeTranslation(-p.x, -p.y, -p.z));
      if (controlMesh) {
        controlMesh.matrixAutoUpdate = false;
        controlMesh.matrix.copy(mat);
        controlMesh.matrixWorldNeedsUpdate = true;
      }
      layer.setComponentTransform(metrics.first, metrics.count, mat.elements);
      draw();
    }
  }
  el("progress").oninput = (e) => pose(+e.target.value / 100);
  let placing = false;
  const historyKey = "flint.proposals.v1." + job;
  let placements = [],
    cursor = 0;
  const buildings = new T.Group();
  scene.add(buildings);
  const presets = terrainMode
    ? await (await fetch("/ui/site-elements.json")).json()
    : {};
  for (const [kind, v] of Object.entries(presets))
    el("element").add(new Option(v.label, kind));
  function asElement(item) {
    return Array.isArray(item)
      ? { kind: "house", position: item, yaw: 0 }
      : item;
  }
  function proposals() {
    for (const old of [...buildings.children]) {
      old.geometry.dispose();
      old.material.dispose();
      buildings.remove(old);
    }
    for (const entry of placements.slice(0, cursor)) {
      const { kind, position, yaw } = asElement(entry);
      for (const [shape, dims, offset, color] of presets[kind]?.parts || []) {
        const geom =
          shape === "box"
            ? new T.BoxGeometry(...dims)
            : shape === "sphere"
              ? new T.SphereGeometry(1, 18, 12)
              : new T.CylinderGeometry(dims[0] / 2, dims[0] / 2, dims[1], 24);
        if (shape === "sphere") geom.scale(...dims.map((v) => v / 2));
        const part = new T.Mesh(geom, new T.MeshStandardMaterial({ color }));
        part.position
          .fromArray(offset)
          .applyAxisAngle(new T.Vector3(0, 1, 0), T.MathUtils.degToRad(yaw))
          .add(new T.Vector3(...position));
        part.rotation.y = T.MathUtils.degToRad(yaw);
        buildings.add(part);
      }
    }
    el("saveProposal").hidden = !cursor || !presentation.survey;
    try {
      localStorage.setItem(historyKey, JSON.stringify({ placements, cursor }));
    } catch {}
    draw();
  }
  if (terrainMode && !presentation.outdoor_profile) {
    el("proposal").hidden = false;
    try {
      const saved = JSON.parse(localStorage.getItem(historyKey));
      if (saved) {
        placements = saved.placements;
        cursor = saved.cursor;
        proposals();
      }
    } catch {}
  }
  el("place").onclick = () => {
    placing = true;
    el("pick").textContent = "Selecciona el emplazamiento";
  };
  el("undo").onclick = () => {
    cursor = Math.max(0, cursor - 1);
    proposals();
  };
  el("redo").onclick = () => {
    cursor = Math.min(placements.length, cursor + 1);
    proposals();
  };
  const design = presentation.design;
  let parentOrigin = document.referrer
    ? new URL(document.referrer).origin
    : null;
  try {
    if (parent !== window && parent.location.origin === location.origin)
      parentOrigin = location.origin;
  } catch {
    /* The SDK handshake supplies a cross-origin parent. */
  }
  const garden =
    model?.getObjectByProperty("name", "Garden_proposal") ||
    model?.getObjectByProperty("name", "Garden proposal");
  if (garden?.userData.flint_layer === "design") {
    el("garden").hidden = false;
    el("garden").onclick = () => {
      garden.visible = !garden.visible;
      el("garden").setAttribute("aria-pressed", String(garden.visible));
      draw();
    };
  }
  if (
    presentation.native_still &&
    glb &&
    sceneUp.y > 0.999 &&
    !splat &&
    !photographicMesh
  ) {
    el("nativeStill").hidden = false;
    el("nativeStill").onclick = () => {
      if (parent === window || !parentOrigin) return;
      const outdoor = presentation.outdoor_profile === "alder-natural";
      parent.postMessage(
        {
          type: "flint-native",
          job,
          model: files[glb],
          camera: {
            eye: cam.position.toArray(),
            target: orbit.target.toArray(),
            up: [0, 1, 0],
            vertical_fov_deg: cam.getEffectiveFOV(),
          },
          environment: outdoor
            ? "alder-river.hdr"
            : presentation.daylight_environment
              ? "daylight.hdr"
              : "studio-small-09.hdr",
          exposure: outdoor ? 1.84 : 1,
          sun: outdoor ? [-71, 28, 3.95] : [35, 48, 2.2],
        },
        parentOrigin,
      );
    };
  }
  el("saveProposal").onclick = () => {
    if (parentOrigin && parent !== window)
      parent.postMessage(
        {
          type: "flint-proposal",
          job,
          survey: presentation.survey,
          elements: placements.slice(0, cursor).map(asElement),
        },
        parentOrigin,
      );
    else el("pick").textContent = "Abre la propuesta en Studio para guardar";
  };
  if (design && model) {
    let wall;
    model.traverse((o) => {
      if (o.isMesh && o.material.map) wall = o;
    });
    if (wall) {
      let move = false,
        start = null,
        base = new T.Vector2(),
        shift = new T.Vector2();
      const button = el("dragDesign"),
        save = el("saveDesign");
      button.hidden = false;
      function hit(event) {
        const r = canvas.getBoundingClientRect(),
          ray = new T.Raycaster();
        ray.setFromCamera(
          {
            x: (2 * (event.clientX - r.left)) / r.width - 1,
            y: 1 - (2 * (event.clientY - r.top)) / r.height,
          },
          cam,
        );
        return ray.intersectObject(wall, false)[0]?.uv;
      }
      button.onclick = () => {
        move = !move;
        orbit.enabled = !move;
        button.setAttribute("aria-pressed", String(move));
      };
      canvas.addEventListener("pointerdown", (e) => {
        if (move) {
          start = hit(e);
          if (start) {
            base.copy(shift);
            canvas.setPointerCapture(e.pointerId);
          }
        }
      });
      const theta = T.MathUtils.degToRad(design.rotation_deg || 0);
      const limit = Math.max(
        0,
        0.5 -
          (Math.abs(Math.cos(theta)) * design.design_height_mm +
            Math.abs(Math.sin(theta)) * design.design_width_mm) /
            (2 * metrics.height_mm),
      );
      canvas.addEventListener("pointermove", (e) => {
        if (!start) return;
        const uv = hit(e);
        if (!uv) return;
        let dx = uv.x - start.x;
        dx -= Math.round(dx);
        shift.set(
          base.x + dx,
          T.MathUtils.clamp(
            base.y + uv.y - start.y + design.offset_y_mm / metrics.height_mm,
            -limit,
            limit,
          ) -
            design.offset_y_mm / metrics.height_mm,
        );
        wall.material.map.wrapS = T.RepeatWrapping;
        wall.material.map.offset.set(-shift.x, -shift.y);
        wall.material.map.needsUpdate = true;
        save.hidden = false;
        draw();
      });
      canvas.addEventListener("pointerup", () => {
        start = null;
      });
      canvas.addEventListener("pointercancel", () => {
        start = null;
      });
      save.onclick = () => {
        if (!parentOrigin || parent === window) {
          el("pick").textContent = "Abre este diseño en Studio para guardar";
          return;
        }
        const angle = ((design.angle_deg + shift.x * 360 + 540) % 360) - 180;
        parent.postMessage(
          {
            type: "flint-design",
            job,
            angle_deg: angle,
            offset_y_mm: design.offset_y_mm + shift.y * metrics.height_mm,
          },
          parentOrigin,
        );
      };
    }
  }
  let pointer;
  canvas.onpointerdown = (e) => (pointer = [e.clientX, e.clientY]);
  canvas.addEventListener("pointerup", (e) => {
    if (
      !model ||
      !pointer ||
      Math.hypot(pointer[0] - e.clientX, pointer[1] - e.clientY) > 5
    )
      return;
    const r = canvas.getBoundingClientRect(),
      ray = new T.Raycaster();
    ray.params.Points.threshold = size * 0.014;
    ray.setFromCamera(
      {
        x: (2 * (e.clientX - r.left)) / r.width - 1,
        y: 1 - (2 * (e.clientY - r.top)) / r.height,
      },
      cam,
    );
    const hit = ray.intersectObject(model, true)[0];
    if (!hit) return;
    if (measuring) {
      if (!measurement) {
        measurement = hit.point.clone();
        el("pick").textContent = "Selecciona el segundo punto";
      } else {
        if (scaling) {
          scaling = false;
          const raw = window.prompt(
            "Longitud medida entre los dos puntos (mm)",
          );
          const distance = Number(raw?.replace(",", "."));
          if (
            Number.isFinite(distance) &&
            distance > 0 &&
            parentOrigin &&
            parent !== window
          ) {
            parent.postMessage(
              {
                type: "flint-scale",
                job,
                model: files[glb],
                point_a: measurement.toArray(),
                point_b: hit.point.toArray(),
                distance_mm: distance,
              },
              parentOrigin,
            );
            el("pick").textContent = "Referencia enviada";
          }
        } else
          el("pick").textContent =
            measurement.distanceTo(hit.point).toFixed(3) + " m";
        measuring = false;
      }
      return;
    }
    if (placing) {
      placements.splice(cursor, Infinity, {
        kind: el("element").value,
        position: hit.point.toArray(),
        yaw: 0,
      });
      cursor++;
      placing = false;
      proposals();
    }
    el("pick").textContent = " · " + (hit.object.name || "Superficie");
  });
  canvas.addEventListener("dblclick", (e) => {
    if (!model || measuring || placing || !orbit.enabled) return;
    const r = canvas.getBoundingClientRect(),
      ray = new T.Raycaster();
    ray.setFromCamera(
      {
        x: (2 * (e.clientX - r.left)) / r.width - 1,
        y: 1 - (2 * (e.clientY - r.top)) / r.height,
      },
      cam,
    );
    const hit = ray.intersectObject(model, true)[0];
    if (!hit) return;
    const start = orbit.target.clone(),
      eye = cam.position.clone(),
      end = hit.point.clone();
    const finish = end
      .clone()
      .addScaledVector(
        eye.clone().sub(end).normalize(),
        Math.max(size * 0.035, eye.distanceTo(end) * 0.58),
      );
    const t0 = performance.now();
    let cancelled = false;
    const stop = () => {
      cancelled = true;
    };
    orbit.addEventListener("start", stop);
    function step(now) {
      if (cancelled) {
        orbit.removeEventListener("start", stop);
        return;
      }
      const t = Math.min(1, (now - t0) / 230),
        f = t * t * (3 - 2 * t);
      orbit.target.lerpVectors(start, end, f);
      cam.position.lerpVectors(eye, finish, f);
      orbit.update();
      if (t < 1) requestAnimationFrame(step);
      else orbit.removeEventListener("start", stop);
    }
    requestAnimationFrame(step);
  });
  el("png4k").onclick = async () => {
    const button = el("png4k");
    button.disabled = true;
    const previous = new T.Vector2();
    renderer.getSize(previous);
    const ratio = renderer.getPixelRatio(),
      aspect = cam.aspect;
    try {
      renderer.setPixelRatio(1);
      renderer.setSize(3840, 2160, false);
      const gl = renderer.getContext();
      if (
        (gl.drawingBufferWidth ?? canvas.width) !== 3840 ||
        (gl.drawingBufferHeight ?? canvas.height) !== 2160
      )
        throw Error("El dispositivo no admite este tamaño");
      fitProjection(3840 / 2160);
      draw();
      const png = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/png"),
      );
      if (!png) throw Error("Falló la exportación de imagen");
      const url = URL.createObjectURL(png),
        a = document.createElement("a");
      a.href = url;
      a.download = "flint-3840x2160.png";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (error) {
      el("pick").textContent = error.message;
    } finally {
      renderer.setPixelRatio(ratio);
      renderer.setSize(previous.x, previous.y, false);
      fitProjection(aspect);
      draw();
      button.disabled = false;
    }
  };
  // Only answer a parent that already holds the job-scoped ticket.
  window.addEventListener("message", (e) => {
    if (e.source !== parent || !e.data || e.data.ticket !== ticket) return;
    parentOrigin = e.origin;
    if (e.data.command === "terrainLayer") mapControls?.setMode(e.data.value);
    if (e.data.command === "contourInterval")
      mapControls?.setInterval(e.data.value);
    if (
      e.data.command === "quality" &&
      ["interactive", "high", "ultra"].includes(e.data.value)
    ) {
      el("renderQuality").value = e.data.value;
      applyQuality();
    }
    if (e.data.command === "frame") frame();
    if (
      e.data.command === "camera" &&
      ["home", "front", "rear", "side", "top", "iso", "capture"].includes(
        e.data.value,
      )
    )
      frame(e.data.value);
    if (e.data.command === "lighting") look(e.data.value);
    if (e.data.command === "orbit" && Number.isFinite(e.data.value)) {
      const delta = cam.position
        .clone()
        .sub(orbit.target)
        .applyAxisAngle(cam.up, T.MathUtils.degToRad(e.data.value));
      cam.position.copy(orbit.target).add(delta);
      orbit.update();
      draw();
    }
    if (e.data.command === "zoom" && Number.isFinite(e.data.value)) {
      protectDolly();
      const delta = cam.position.clone().sub(orbit.target);
      delta.setLength(
        T.MathUtils.clamp(
          delta.length() * e.data.value,
          orbit.minDistance,
          orbit.maxDistance,
        ),
      );
      cam.position.copy(orbit.target).add(delta);
      orbit.update();
      draw();
    }
    if (
      e.data.command === "component" &&
      rig.has(e.data.value?.name) &&
      Number.isFinite(e.data.value?.fraction)
    ) {
      el("part").value = e.data.value.name;
      pose(T.MathUtils.clamp(e.data.value.fraction, 0, 1));
      el("progress").value = 100 * rig.get(el("part").value).value;
    }
    if (e.data.command === "pose" && Number.isFinite(e.data.value))
      pose(Math.min(1, Math.max(0, e.data.value)));
    if (e.data.command === "ping") {
      report(
        canvas.dataset.renderBackend,
        el("look").selectedOptions[0]?.text,
        el("backend").title,
        e.origin,
      );
      e.source.postMessage({ type: "flint-ready", job }, e.origin);
    }
  });
  label.textContent =
    presentation.title || metrics.representation || metrics.surface || "Modelo";
  viewReady = true;
  document.body.dataset.ready = "true";
  window.addEventListener(
    "pagehide",
    () => {
      layer?.dispose();
      landscapeEnv?.dispose();
      stage?.dispose();
      env.dispose();
      renderer.dispose();
    },
    { once: true },
  );
}
main().catch((e) => {
  label.textContent = e.message;
  document.body.dataset.error = "true";
});

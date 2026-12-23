import * as T from "three";
import { control } from "/automotive/vehicle.js";
const $ = (id) => document.getElementById(id);
const views = {
  Match: [[-3.458, 1.465, 5.651], [0.52, 0.692, 0], 25.74, false, true],
  Wheel: [[2.22, 0.588, 2.086], [0.905, 0.42, 1.78], 43],
  Optics: [[1.19, 1.26, 3.28], [0.695, 1.085, 2.507], 37],
  Bed: [[1.54, 2.64, -4.45], [0, 1.018, -1.824], 45],
  Showroom: [[5.28, 1.69, 7.52], [0, 1.045, 0.272], 37, false, true],
  Photo: [[3.7873, 1.5243, 8.574], [-0.3339, 0.6921, 0], 22.3, false, true],
  Walk: [[2.5, 1.57, 3.6], [0, 1.21, 0.31], 60, true],
  Fly: [[3.1, 2.11, 3.81], [0, 0.975, 0], 60, true],
  Exterior: [[5.28, 2.44, 6.63], [0, 0.87, 0.245], 29, false, true],
  Rear: [[5.08, 2.65, -6.61], [0, 0.88, -0.215], 30, false, true],
  Side: [[9, 1.35, 0], [0, 0.95, 0], 28, false, true],
  Driver: [[0.411, 1.467, 0.117], [0.218, 1.071, 1.01], 78, true],
  Passenger: [[-0.42, 1.495, 0.11], [-0.247, 1.241, 1.14], 75, true],
  "Rear left": [[0.42, 1.51, -0.573], [0.08, 1.29, 1.05], 84, true],
  "Rear center": [[0, 1.536, -0.565], [0, 1.207, 1.03], 85, true],
  "Rear right": [[-0.42, 1.51, -0.573], [-0.08, 1.29, 1.05], 84, true],
  Dashboard: [[0.06, 1.455, 0.265], [0.07, 1.189, 0.86], 78, true],
  Console: [[-0.161, 1.504, 0.18], [0.016, 0.938, 0.442], 61, true],
  Engine: [[0.69, 2.5, 3.576], [0, 1.085, 1.9], 44],
  Underbody: [[1.65, -3.34, 1.14], [0, 0.44, 0.34], 69],
};
function studioRig(stage, renderer, baseline) {
  const set = new T.Group();
  stage.add(set);
  const room = new T.Scene();
  room.background = new T.Color(0.235, 0.25, 0.28);
  for (const [x, y, z, w, h, power] of [
    [0, 6, 0, 8, 4, 4],
    [5, 3, 1, 8, 0.81, 6],
    [-5, 2, -1, 7, 1.51, 4],
    [0, 3, -6, 6, 2, 4],
    [1, 1, 6, 6, 0.54, 3],
    [0, -3, 0, 14, 14, 0.05],
  ]) {
    const card = new T.Mesh(
      new T.PlaneGeometry(w, h),
      new T.MeshBasicMaterial({
        color: new T.Color(power, power, power),
        side: T.DoubleSide,
      }),
    );
    card.position.set(x, y, z);
    card.lookAt(0, 0, 0);
    room.add(card);
  }
  if (!baseline) {
    room.background.setRGB(0.097, 0.107, 0.125);
    for (const [x, y, z, w, h, intensity] of [
      [3, 1.7, 5, 3, 0.38, 8],
      [-5, 1, 0, 11, 0.23, 3],
      [1.6, 3.2, -4, 3, 2, 4],
      [4, 0.53, 0, 11, 1.02, 0.012],
      [-3, 5, 1, 3, 7, 3],
      [-4, 0.25, 2, 7, 0.72, 0.015],
    ]) {
      const card = new T.Mesh(
        new T.PlaneGeometry(w, h),
        new T.MeshBasicMaterial({
          side: T.DoubleSide,
          color: new T.Color(intensity, intensity * 0.996, intensity * 0.978),
        }),
      );
      card.position.set(x, y, z);
      card.lookAt(0, 0, 0);
      room.add(card);
    }
  }
  const gen = new T.PMREMGenerator(renderer),
    radiance = gen.fromScene(room, 0.026);
  gen.dispose();
  room.children.forEach((o) => {
    o.geometry.dispose();
    o.material.dispose();
  });
  const shadow = new T.Mesh(
    new T.PlaneGeometry(100, 100),
    new T.ShadowMaterial({
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetUnits: -2,
      opacity: baseline ? 0.115 : 0.16,
    }),
  );
  shadow.position.y = baseline ? -0.011 : -0.0008;
  shadow.rotation.x = -Math.PI / 2;
  shadow.receiveShadow = true;
  set.add(shadow);
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d"),
    grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "#000e");
  grad.addColorStop(0.53, "#000a");
  grad.addColorStop(1, "#0000");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const map = new T.CanvasTexture(c);
  for (const [x, z, w, h] of [
    [0, 0, 3.73, 8.15],
    ...[1, -1].flatMap((s) =>
      [1.78, -1.57].map((z) => [s * 0.826, z, 0.741, 0.985]),
    ),
  ]) {
    const contact = new T.Mesh(
      new T.PlaneGeometry(w, h),
      new T.MeshBasicMaterial({
        map,
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetUnits: -3,
        opacity: x ? 0.99 : baseline ? 0.74 : 0.61,
      }),
    );
    contact.rotation.x = -Math.PI / 2;
    contact.position.set(x, baseline ? -0.006 : 0.0001, z);
    set.add(contact);
  }
  return { set, radiance };
}
export function mount(host) {
  const {
    vehicle,
    stage,
    renderer,
    canvas,
    camera,
    orbit,
    sun,
    sky,
    editor,
    draw,
    renderScene,
    resize,
    quality,
    lighting,
    panel,
    dispose,
  } = host;
  const { parts, root } = vehicle;
  // Terrain-scale near planes cause depth banding between the showroom
  // floor and contact shadows. Keep the edit camera unchanged after exit.
  const priorNear = camera.near;
  camera.near = 0.036;
  camera.updateProjectionMatrix();
  document.body.classList.add("roam", "auto");
  editor.editing(false);
  const ui = document.createElement("div");
  ui.id = "auto";
  $("view").append(ui);
  const { set, radiance } = studioRig(stage, renderer, vehicle.baseline),
    workshop = stage.environment;
  const stand = new T.Group();
  stage.add(stand);
  for (const side of [-1, 1]) {
    const support = new T.Mesh(
      new T.BoxGeometry(0.152, 2.345, 0.224),
      new T.MeshStandardMaterial({
        color: 0x314053,
        metalness: 0.47,
        roughness: 0.421,
      }),
    );
    support.position.set(1.36 * side, 1.17, 0);
    stand.add(support);
    for (const z of [-0.74, 0.72]) {
      const arm = new T.Mesh(
        new T.BoxGeometry(1.189, 0.08, 0.112),
        new T.MeshStandardMaterial({ color: 0xd79028 }),
      );
      arm.position.set(0.946 * side, 1.81, z * 0.5);
      arm.rotation.y = Math.atan2(z, 0.883) * side;
      stand.add(arm);
    }
  }
  const fill = new T.HemisphereLight(0xe4ecff, 0xffede1, 1);
  stage.add(fill);
  const point = new T.PointLight(0xf7f8ff, 0, 6, 2);
  stage.add(point);
  ui.innerHTML = `<nav><button id="autoProjects">F &nbsp; / &nbsp; Projects</button><b>Tacoma &nbsp; 2024</b><small>TRD OFF-ROAD &nbsp; • &nbsp; DOUBLE CAB</small><span class="spacer"></span><select id="layers" aria-label="Evidence layer"><option>Immersive</option><option>Reference</option><option>Reality</option></select><output id="source">Modeled · no scan</output><small id="fpsAuto">WebGL2</small><button id="options">Lighting & quality</button><button id="editAuto">Edit ↗</button></nav>
 <section id="autoSettings" hidden><b>Lighting</b><select id="lightSet" aria-label="Environment"><option>Dealership</option><option>White showroom</option><option>Cinematic</option><option>Daylight</option><option>Workshop</option></select><label>Exposure <input type="range" id="ev" min=".25" max="2" step=".05" value="1"></label><b>Quality</b><select id="tier" aria-label="Quality"><option>Performance</option><option selected>High</option><option>Ultra</option></select><label>Walk speed <input id="pace" type="range" min=".5" max="4" step=".1" value="1.65"></label><label>Field of view <input type="range" id="lens" min="20" max="98" value="29"></label><button id="lamp">Exterior lights</button><label>Steer <input id="angle" type="range" min="-1" max="1" step=".05" value="0"></label><button id="spin">Rotate wheels</button><small>VIN · ${root.userData.identity.vin}</small><small>Reference proportions and inferred parts. Vehicle condition unknown.</small></section>
 <div id="blank" hidden>No registered capture for this VIN.<br>Reality contains no generated surfaces.</div>
 <nav><button data-view="Exterior">Exterior</button><select id="navAuto" aria-label="Explore"><option value="Exterior">Explore</option><option>Walk</option><option>Fly</option><option>Side</option><option>Rear</option><option>Photo</option><option>Match</option><option>Wheel</option><option>Optics</option><option>Bed</option><option>Showroom</option></select><select id="interior" aria-label="Interior"><option disabled selected>Interior</option>${Object.keys(
   views,
 )
   .filter((n) => views[n][3] && !["Walk", "Fly"].includes(n))
   .map((n) => "<option>" + n + "</option>")
   .join(
     "",
   )}</select><button data-view="Engine">Engine</button><button data-view="Underbody">Underbody</button><select id="components" aria-label="Components"><option disabled selected>Components</option>${[...parts.keys()].map((n) => "<option>" + n + "</option>").join("")}</select><button id="lift" hidden>Lift</button><button id="enter" hidden>Enter</button><button id="operate" hidden>Move</button><button id="closeAll">Close all</button><output id="selection">Drag to orbit · Tap a part</output></nav>`;
  resize();
  function change(s) {
    const under = s.camera === "Underbody",
      inside = views[s.camera][3],
      empty = s.layer === "Reality" && !s.hasCapture;
    $("blank").hidden = !empty;
    set.visible = (!under || !!s.lift) && !empty;
    set.children.slice(1).forEach((o) => (o.visible = !s.lift));
    stand.visible = !!s.lift && !empty;
    fill.intensity = under ? 2.8 : inside ? 1.48 : 0.34;
    point.position.set(
      0,
      under ? -1.2 + (s.lift || 0) : 1.642,
      under ? 0 : 1.917,
    );
    point.intensity = under ? 10 : s.camera === "Engine" ? 2.35 : 0;
    $("lamp").classList.toggle("active", s.lights);
    $("layers").value = s.layer;
    $("source").textContent = empty
      ? "Unavailable"
      : s.hasCapture && s.layer !== "Reference"
        ? "Capture · " + s.layer
        : s.layer === "Immersive"
          ? "Modeled · no scan"
          : "Reference only";
    $("navAuto").value = [
      "Walk",
      "Fly",
      "Rear",
      "Side",
      "Photo",
      "Match",
      "Bed",
      "Wheel",
      "Optics",
      "Showroom",
    ].includes(s.camera)
      ? s.camera
      : "Exterior";
    $("interior").selectedIndex = 0;
    if (inside && !["Walk", "Fly"].includes(s.camera))
      $("interior").value = s.camera;
    $("lens").value = s.presetFov ?? views[s.camera][2];
    ui.querySelectorAll("[data-view]").forEach((b) =>
      b.classList.toggle("active", b.dataset.view === s.camera),
    );
    refreshRoom();
    if (!vehicle.baseline)
      root.traverse((o) => {
        if (o.material?.name === "Solar glass" && !o.material.transmission)
          o.material.opacity = inside ? 0.145 : 0.54;
      });
    const part = parts.get(s.selected);
    $("lift").hidden = !under || !!s.hasCapture;
    $("lift").textContent = s.lift ? "Lower" : "Lift";
    $("enter").hidden = inside || !s.selected?.endsWith("door");
    $("operate").hidden = !part?.userData.motion;
    if (part) $("components").value = s.selected;
    $("selection").textContent = part
      ? part.userData.source
      : inside
        ? s.camera === "Fly"
          ? "WASD · Q/E height"
          : "Drag to look · WASD"
        : under
          ? "Inferred layout"
          : "Drag to orbit · Tap a part";
  }
  const api = control({ ...host, change, views });
  api.loadObservedGLB = async (buffer, manifest) => {
    if (
      !manifest ||
      !(buffer instanceof ArrayBuffer) ||
      buffer.byteLength < 20 ||
      new DataView(buffer).getUint32(0, true) !== 0x46546c67
    )
      throw Error("Expected self-contained GLB data");
    if (
      manifest.vin !== root.userData.identity.vin ||
      manifest.approval !== "Reviewed" ||
      !manifest.source ||
      !["Observed", "Reconstructed"].includes(manifest.provenance) ||
      !Array.isArray(manifest.matrix) ||
      manifest.matrix.length !== 4 ||
      manifest.matrix.some(
        (r) => !Array.isArray(r) || r.length !== 4 || !r.every(Number.isFinite),
      )
    )
      throw Error(
        "A matching VIN, source and reviewed four by four alignment are required",
      );
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
    const manager = new T.LoadingManager();
    manager.setURLModifier((path) => {
      if (!path.startsWith("blob:") && !path.startsWith("data:"))
        throw Error("External GLB resources are unsupported");
      return path;
    });
    const { scene } = await new GLTFLoader(manager).parseAsync(buffer, "");
    const matrix = new T.Matrix4().set(...manifest.matrix.flat());
    if (!(matrix.determinant() > 0) || !live) {
      dispose(scene);
      throw Error("Invalid orientation or inactive scene");
    }
    scene.applyMatrix4(matrix);
    scene.userData.evidence = structuredClone(manifest);
    try {
      api.attachReality(scene, manifest.regions);
    } catch (e) {
      dispose(scene);
      throw e;
    }
  };
  const ground = vehicle.baseline
    ? null
    : photoFloor(stage, camera, renderer, api);
  if (!vehicle.baseline) {
    for (const n of ["Preview", "Standard", "Cinematic"])
      $("tier").add(
        new Option(n === "Cinematic" ? "Photographic reference" : n, n),
      );
    sun.shadow.radius = 4;
  }
  const compare = document.createElement("button");
  compare.textContent = vehicle.baseline ? "Latest ↗" : "Baseline ↗";
  compare.onclick = () =>
    window.open(
      "/?project=tacoma&view=" +
        encodeURIComponent(api.state.camera) +
        (vehicle.baseline ? "" : "&revision=117dcd11"),
      "_blank",
      "noopener",
    );
  const review = document.createElement("button");
  review.textContent = "Visual lab ↗";
  review.onclick = () =>
    window.open(
      "/three/dealer-v1/review/index.html#" +
        encodeURIComponent(api.state.camera),
      "_blank",
      "noopener",
    );
  $("options").before(compare, review);
  let env = 0,
    room,
    pending;
  api.state.speed = 1.65;
  $("pace").oninput = (e) => (api.state.speed = +e.target.value);
  // Keep nearby display vehicles out of the inspection sightline.
  const priorRender = stage.onBeforeRender;
  const ray = new T.Line3(),
    nearest = new T.Vector3();
  stage.onBeforeRender = function (...args) {
    priorRender.apply(this, args);
    if (!room?.hall.visible || args[2] !== camera) return;
    const free = ["Walk", "Fly"].includes(api.state.camera);
    ray.set(camera.position, orbit.target);
    for (const car of room.cars) {
      ray.closestPointToPoint(car.position, true, nearest);
      car.visible =
        free ||
        Math.hypot(nearest.x - car.position.x, nearest.z - car.position.z) >
          3.12;
    }
  };
  function refreshRoom() {
    if (!room) return;
    const enabled =
      $("lightSet").value === "Dealership" &&
      api.state.camera !== "Underbody" &&
      api.state.layer !== "Reality";
    room.hall.visible = enabled;
    api.state.obstacles = enabled ? room.bounds : null;
    if ($("lightSet").value !== "Dealership") return;
    stage.environment = enabled ? room.probe.texture : radiance.texture;
    stage.background = enabled ? room.sky : new T.Color(0xc4c8ce);
    stage.backgroundBlurriness = 0.013;
    stage.backgroundIntensity = 2.39;
    stage.environmentIntensity = enabled ? 0.92 : 1;
    sky.intensity = enabled ? 0.38 : 0.62;
    sun.position.set(-7, 6, 4);
    sun.intensity = enabled ? 1.86 : 1.1;
  }
  async function environment(name) {
    if (
      ![
        "Dealership",
        "White showroom",
        "Cinematic",
        "Daylight",
        "Workshop",
      ].includes(name)
    )
      throw Error("Invalid environment");
    const token = ++env;
    $("lightSet").value = name;
    if (room) room.hall.visible = false;
    api.state.obstacles = null;
    sky.intensity = 0.62;
    if (name === "Dealership") {
      try {
        pending ??= import("/automotive/showroom.js").then(({ showroom }) =>
          showroom(host),
        );
        room = await pending;
        if (!live) {
          room.dispose();
          return;
        }
        refreshRoom();
        if (token !== env) return;
        renderer.toneMappingExposure = 0.96;
        $("ev").value = 0.96;
        renderScene();
      } catch (e) {
        console.warn("Showroom unavailable", e);
        if (live && token === env) await environment("White showroom");
      }
      return;
    }
    if (name === "Daylight") {
      $("environment").value = "Daylight";
      await lighting();
      if (token !== env) {
        if (live) environment($("lightSet").value);
        return;
      }
    } else {
      const dark = name === "Cinematic";
      stage.background = new T.Color(
        dark
          ? 0x111721
          : name === "Workshop"
            ? 0x525a64
            : vehicle.baseline
              ? 0xe6e8eb
              : 0xecedee,
      );
      stage.environment = name === "Workshop" ? workshop : radiance.texture;
      stage.environmentIntensity = dark
        ? 0.54
        : name === "Workshop"
          ? 0.82
          : 1.02;
      sun.intensity = dark ? 0.63 : 1.66;
      sun.position.set(dark ? -4 : 4, 7, dark ? -4 : 3);
    }
    renderer.toneMappingExposure = name === "Cinematic" ? 0.87 : 1;
    $("ev").value = renderer.toneMappingExposure;
    renderScene();
  }
  function preset(name) {
    if (
      ![
        "High",
        "Performance",
        "Ultra",
        "Preview",
        "Standard",
        "Cinematic",
      ].includes(name)
    )
      throw Error("Invalid rendering quality");
    api.state.quality = name;
    $("tier").value = name;
    $("quality").value =
      { Preview: "Performance", Standard: "Balanced", Cinematic: "Ultra" }[
        name
      ] || name;
    if (!vehicle.baseline) {
      root.traverse((o) => {
        if (o.material?.name === "Solar glass") {
          const transmit = ["Ultra", "Cinematic"].includes(name);
          Object.assign(o.material, {
            transmission: transmit ? 0.81 : 0,
            thickness: 0.004,
            attenuationDistance: 0.024,
            opacity: transmit ? 0.94 : 0.47,
            color: new T.Color(transmit ? 0xc3d3da : 0x273842),
            attenuationColor: new T.Color(0x67828a),
            needsUpdate: true,
          });
        }
      });
    }
    api.layer(api.state.layer);
    quality();
    if (name === "Cinematic") {
      renderer.setPixelRatio(
        Math.min(
          2,
          Math.sqrt(7200000 / (canvas.clientWidth * canvas.clientHeight)),
        ),
      );
      draw();
    }
  }
  Object.assign(api, {
    environment,
    quality: preset,
    metrics: () => ({ ...renderer.info.render, ...renderer.info.memory }),
  });
  window.flintVehicle = api;
  $("autoProjects").onclick = () => {
    document.body.classList.toggle("drawer");
    panel("library");
  };
  $("options").onclick = () =>
    ($("autoSettings").hidden = !$("autoSettings").hidden);
  $("lightSet").onchange = (e) => environment(e.target.value);
  $("tier").onchange = (e) => preset(e.target.value);
  $("ev").oninput = (e) => {
    renderer.toneMappingExposure = +e.target.value;
    draw();
  };
  $("lens").oninput = (e) => api.fov(+e.target.value);
  $("lamp").onclick = () => api.lights();
  $("angle").oninput = (e) => {
    api.articulate("Steering wheel", +e.target.value);
    for (const n of parts.keys())
      if (n.startsWith("Front") && n.endsWith("hub"))
        api.articulate(n, +e.target.value);
  };
  $("spin").onclick = () => {
    for (const n of parts.keys()) if (n.endsWith("wheel")) api.articulate(n);
  };
  $("components").onchange = (e) => api.select(e.target.value);
  $("lift").onclick = () => api.lift();
  $("enter").onclick = () => {
    const n = api.state.selected;
    api.articulate(n, 1);
    api.view(
      n.startsWith("Rear")
        ? n.replace(" door", "")
        : n.includes("left")
          ? "Driver"
          : "Passenger",
    );
  };
  $("operate").onclick = () => api.articulate(api.state.selected);
  $("closeAll").onclick = () => {
    for (const n of parts.keys()) api.articulate(n, 0);
    $("angle").value = 0;
  };
  $("navAuto").onchange = (e) => api.view(e.target.value);
  $("interior").onchange = (e) => api.view(e.target.value);
  $("layers").onchange = (e) => api.layer(e.target.value);
  ui.querySelectorAll("[data-view]").forEach(
    (b) => (b.onclick = () => api.view(b.dataset.view)),
  );
  let frames = 0,
    last = 0,
    start = 0;
  function countFrames() {
    const t = performance.now();
    if (t - last > 310) {
      frames = 0;
      start = t;
    }
    last = t;
    if (++frames > 7 && t - start > 480) {
      $("fpsAuto").textContent =
        Math.round(((frames - 1) * 1000) / (t - start)) +
        " FPS · " +
        canvas.width +
        " × " +
        canvas.height;
      frames = 0;
      start = t;
    }
  }
  let live = true,
    settle;
  function adapt() {
    if (api.state.quality === "Ultra" || canvas.width < 1500) return;
    clearTimeout(settle);
    renderer.setPixelRatio(Math.min(1, renderer.getPixelRatio()));
    settle = setTimeout(restore, 720);
  }
  orbit.addEventListener("start", adapt);
  function restore() {
    clearTimeout(settle);
    if (api.state.quality === "Cinematic") {
      renderer.setPixelRatio(
        Math.min(
          2,
          Math.sqrt(7200000 / (canvas.clientWidth * canvas.clientHeight)),
        ),
      );
      draw();
    } else resize();
  }
  orbit.addEventListener("end", restore);
  function stop() {
    if (!live) return;
    live = false;
    ++env;
    clearTimeout(settle);
    orbit.removeEventListener("start", adapt);
    orbit.removeEventListener("end", restore);
    root.position.y = 0;
    stage.onBeforeRender = priorRender;
    room?.dispose();
    sky.intensity = 0.62;
    stage.backgroundBlurriness = 0.4;
    ground?.dispose();
    sun.shadow.radius = 1;
    api.dispose();
    ui.remove();
    stage.remove(fill, point, set, stand);
    dispose(stand);
    dispose(set);
    stage.environment = workshop;
    radiance.dispose();
    document.body.classList.remove("auto", "roam", "drawer");
    editor.editing(true);
    camera.near = priorNear;
    camera.updateProjectionMatrix();
    delete window.flintVehicle;
    resize();
  }
  $("editAuto").onclick = () => {
    stop();
    $("space").value = "Edit";
    $("space").onchange();
    lighting();
  };
  environment("White showroom");
  preset("High");
  const initial = new URLSearchParams(location.search).get("view");
  api.view(Object.hasOwn(views, initial) ? initial : "Exterior", true);
  const query = new URLSearchParams(location.search);
  api.environmentReady = environment(
    query.get("studio") === "white" || vehicle.baseline
      ? "White showroom"
      : "Dealership",
  );
  return {
    get active() {
      return live;
    },
    beforeDraw: () => {
      countFrames();
      ground?.draw();
    },
    dispose: stop,
  };
}

// Render the actual articulated scene from the reflected camera. Only the
// ground samples this target. The blur footprint grows with viewing distance.
function photoFloor(stage, camera, renderer, api) {
  const target = new T.WebGLRenderTarget(640, 400, { depthBuffer: true });
  const reflected = new T.PerspectiveCamera(),
    direction = new T.Vector3();
  const uniforms = {
    reflection: { value: target.texture },
    size: { value: new T.Vector2() },
    dark: { value: false },
    dealer: { value: false },
    enabled: { value: true },
  };
  const mat = new T.ShaderMaterial({
    uniforms,
    vertexShader: `varying vec3 world;
  void main(){
    world=(modelMatrix*vec4(position,1.)).xyz;
    gl_Position=projectionMatrix*viewMatrix*vec4(world,1.);
  }`,
    fragmentShader: `varying vec3 world;
  uniform sampler2D reflection;
  uniform vec2 size;
  uniform bool dark;uniform bool dealer;
  uniform bool enabled;
  void main(){
    vec2 uv=gl_FragCoord.xy/size;
    float r=length(world.xz*vec2(.89,.66));
    float falloff=smoothstep(1.,11.,r);
    vec3 base=dark?mix(vec3(.048,.056,.069),vec3(.005,.007,.011),falloff):
     mix(vec3(.63,.661,.697),vec3(1.5,1.57,1.63),falloff);
    if(dealer){
     vec2 p=world.xz;
     if(abs(p.x)>12.02||abs(p.y)>10.13)discard;
     vec2 grid=abs(fract(p/1.38+.5)-.5)*1.38;
     vec2 aa=max(fwidth(p),vec2(.0001));
     vec2 line=1.-smoothstep(vec2(.0003),aa+.002,grid);
     float tileRandom=fract(sin(dot(floor(p/1.38+.5),vec2(37.,113.)))*2341.);
     base=vec3(.365,.36,.345)*(.94+.05*tileRandom-.42*max(line.x,line.y));
     float stripe=abs(mod(p.y+p.x*.41+.5,2.)-1.);
     base+=vec3(.37,.336,.273)*smoothstep(.054,.127,stripe)*smoothstep(1.,7.,-p.x);
     base*=1.-.52*smoothstep(6.,10.,abs(p.y));
     base*=.68+.32*smoothstep(.15,1.13,length(max(abs(p-vec2(-4.67,-7.95))-vec2(2.7,.55),vec2(0.))));
     for(int j=0;j<2;j++){
       vec2 q=abs(p-vec2(2.6+3.9*float(j),-6.94));
       base*=.32+.68*smoothstep(.1,1.16,length(max(q-vec2(1.61,.58),vec2(0.))));
     }
     for(int car=0;car<3;car++){
       vec2 q=p-(car==0?vec2(-6.68,-.87):car==1?vec2(6.35,-1.31):vec2(-6.21,6.44));
       float t=car==0?.405:car==1?-.52:2.65;
       float d=length((mat2(cos(t),sin(t),-sin(t),cos(t))*q)*vec2(.65,.34));
       base*=.25+.75*smoothstep(.35,1.15,d);
     }
    }
    if(enabled && (r<8.||dealer)){
      vec4 sum=vec4(0.);
      vec2 scale=vec2(.006,.022)*(1.+.32*r);
      for(int i=0;i<16;i++){
        float t=float(i)*2.4;
        vec2 offset=sqrt(float(i)/16.)*vec2(cos(t),sin(t))*scale;
        sum+=texture2D(reflection,vec2(1.-uv.x,uv.y)+offset);
      }
      sum/=16.;
      float power=dealer?.225:(dark?.37:.19)*(1.-smoothstep(2.,6.,r));
      base=mix(base,sum.rgb,power*sum.a);
    }
    float grain=fract(sin(dot(floor(world.xz*390.),vec2(13.74,75.23)))*3412.13);
    gl_FragColor=vec4(base*(.994+.012*grain),1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`,
  });
  const plane = new T.Mesh(new T.PlaneGeometry(220, 220), mat);
  plane.position.y = -0.002;
  plane.rotation.x = -Math.PI / 2;
  stage.add(plane);
  function draw() {
    const name = $("lightSet").value;
    plane.visible =
      api.state.camera !== "Underbody" &&
      camera.position.y > 0.025 &&
      api.state.layer !== "Reality" &&
      ["White showroom", "Cinematic", "Dealership"].includes(name);
    if (!plane.visible) return;
    renderer.getDrawingBufferSize(uniforms.size.value);
    uniforms.dealer.value = name === "Dealership";
    uniforms.dark.value = name === "Cinematic";
    uniforms.enabled.value =
      !["Performance", "Preview", "Standard"].includes(api.state.quality) &&
      !views[api.state.camera][3];
    if (!uniforms.enabled.value) return;
    reflected.copy(camera);
    reflected.position.y *= -1;
    camera.getWorldDirection(direction);
    direction.y *= -1;
    reflected.up.set(0, -1, 0);
    reflected.lookAt(direction.add(reflected.position));
    const bg = stage.background;
    plane.visible = false;
    stage.background = name === "Dealership" ? bg : null;
    try {
      renderer.setRenderTarget(target);
      renderer.render(stage, reflected);
    } finally {
      renderer.setRenderTarget(null);
      stage.background = bg;
      plane.visible = true;
    }
  }
  return {
    draw,
    dispose() {
      stage.remove(plane);
      plane.geometry.dispose();
      mat.dispose();
      target.dispose();
    },
  };
}

import * as T from "three";
import { explorer } from "./journey.js";
import { completion } from "./completion.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { configureOrbit, installWalk } from "/review-js/navigation.js?v=4";
import { restoreVertexTints } from "./native-landscape.js";
import { yokohama } from "./yokohama.js";
import { villa } from "./villa.js";
import { editing } from "./scene.js?v=4";
import { inspectLayers, layerMatrix } from "./volume.js?v=4";
import { capture } from "./capture.js?startup=2";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"),
  desk = $("desk"),
  view = $("view");
const say = (msg) => ($("status").textContent = msg);
const stage = new T.Scene(),
  renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
const sun = new T.DirectionalLight(0xfff3de, 2.1),
  sky = new T.HemisphereLight(0xe9f4ff, 0xffdfcd, 0.62);
sun.castShadow = true;
sun.shadow.normalBias = 0.002;
sun.shadow.bias = -0.00015;
// Display-only shadow receiver, following the platform studio lighting rig.
// The exported source hierarchy excludes this stage.
const floor = new T.Mesh(
  new T.PlaneGeometry(1, 1),
  new T.MeshStandardMaterial({
    color: 0x565d66,
    roughness: 0.91,
    metalness: 0.02,
  }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
floor.visible = false;
stage.add(sun, sky, sun.target, floor);
const perspective = new T.PerspectiveCamera(49, 1, 0.02, 5000);
const ortho = new T.OrthographicCamera(-1, 1, 1, -1, 0.02, 5000);
let camera = perspective,
  model,
  project,
  extent = 10,
  queued = false,
  turn = 0,
  keys = [],
  playing = 0,
  envTurn = 0;
const orbit = configureOrbit(camera, canvas);
const V = T.Vector3;
let volume,
  region,
  inspectionOnly = false,
  locked = false;
function lockSource(value) {
  locked = value;
  editor.editing(!value);
  document.body.classList.toggle("exploring", value);
  for (const target of document.querySelectorAll(
    "#tree,#properties,#undo,#redo,#motion,#save,#publish,#export,#tools [data-mode],#coords,#snap,#camera",
  )) {
    target.inert = value;
  }
  orbit.maxPolarAngle = value ? Math.PI * 0.493 : Math.PI;
  orbit.minDistance = value ? 1.2 : 0;
  orbit.maxDistance = value ? extent * 2.5 : Infinity;
  orbit.maxTargetRadius = value ? extent * 0.48 : Infinity;
  if (value) orbit.cursor.copy(region.getCenter(new V()));
}
function explore() {
  if (!volume) return;
  setCamera("Perspective");
  lockSource(true);
  $("interaction").value = "Explore";
}
function cameraPanel(flight) {
  const places = $("places");
  places.hidden = true;
  places.replaceChildren(new Option("Inspect a location", ""));
  $("cameraPanel").hidden = !flight?.products.frame;
  $("original").hidden = true;
  $("shot").replaceChildren(new Option("Choose a camera", ""));
  if (!flight?.products.frame) return;
  const id = flight.key;
  fetch((flight.partial ? "/inspection/" : "/file/") + id + "/frame")
    .then((r) => r.json())
    .then(({ views, bookmarks = [] }) => {
      if (project !== id) return;
      places.hidden = !bookmarks.length;
      bookmarks.forEach((v, i) => places.add(new Option(v.title, String(i))));
      places.onchange = () => {
        journey.orbit();
        if (!places.value) return aerial();
        exitFly();
        explore();
        $("shot").value = "";
        $("original").hidden = true;
        const spot = bookmarks[Number(places.value)];
        camera.fov = 48;
        camera.zoom = 1;
        camera.position.fromArray(spot.eye);
        orbit.target.fromArray(spot.target);
        camera.updateProjectionMatrix();
        orbit.update();
        draw();
        say("Inspection view · areas hidden from the cameras may be missing");
      };
      views.forEach((v, i) => $("shot").add(new Option(v.name, String(i))));
      $("shot").onchange = () => {
        journey.orbit();
        if (!$("shot").value) {
          aerial();
          return;
        }
        exitFly();
        explore();
        places.value = "";
        const view = views[Number($("shot").value)];
        const [x, y, z] = view.position;
        const R = view.rotation;
        const basis = new T.Matrix4().set(
          R[0][0],
          -R[0][1],
          -R[0][2],
          0,
          R[2][0],
          -R[2][1],
          -R[2][2],
          0,
          -R[1][0],
          R[1][1],
          R[1][2],
          0,
          0,
          0,
          0,
          1,
        );
        camera.position.set(x, z, -y);
        camera.quaternion.setFromRotationMatrix(basis);
        camera.zoom = 1;
        camera.fov = 2 * T.MathUtils.radToDeg(Math.atan(view.h / (2 * view.f)));
        camera.updateProjectionMatrix();
        orbit.target
          .copy(camera.position)
          .addScaledVector(camera.getWorldDirection(new V()), Math.max(1, z));
        const link = $("original");
        link.hidden = !flight.names.includes(view.name);
        link.href = "/original/" + id + "/" + encodeURIComponent(view.name);
        draw();
        say(
          "Registered viewpoint · vertical field of view matched · lens distortion excluded",
        );
      };
    })
    .catch(() => say("Registered cameras unavailable · retry the project"));
}
function chooseMode(mode) {
  if (inspectionOnly && !["Fly", "Explore"].includes(mode)) return;
  if (!volume) return;
  exitFly();
  if (mode === "Edit") {
    volume.select("ground");
    lockSource(false);
    $("interaction").value = "Edit";
    say("Editing ground · save changes as a separate version");
    return;
  }
  explore();
  if (mode === "Walk") $("walkGround").click();
  if (mode === "Fly") $("fly").click();
  if (mode === "Survey") $("contours").click();
}
$("interaction").onchange = (e) => chooseMode(e.target.value);
$("layer").onchange = (e) => {
  exitFly();
  if (journey.active) {
    journey.orbit();
    if (generated?.active) {
      generated.toggle(false);
      $("displayMode").value = "Reality";
      $("additions").hidden = true;
    }
  }
  explore();
  if (editor.rows().length && e.target.value !== "ground") {
    e.target.value = "ground";
    return say(
      "Save this edited version and reopen the original to inspect registered layers.",
    );
  }
  volume.select(e.target.value);
};
$("footprint").onclick = () => {
  $("tourTitle").textContent = projects[project][0] + " · Capture coverage";
  $("tourView").src = "/file/" + project + "/coverageMap";
  $("tour").showModal();
};
orbit.addEventListener("change", () => {
  if (!locked || !orbit.enabled || !region || !camera.isPerspectiveCamera)
    return;
  const old = orbit.target.clone();
  orbit.target.clamp(region.min, region.max);
  camera.position.add(orbit.target.clone().sub(old));
  const minimum = region.min.y + 0.5;
  if (camera.position.y < minimum) camera.position.y = minimum;
});

const lightMaps = new Map();
let automotive;
const projects = {
  "reality-vezel": [
    "Flint Automotive Reality — Honda Vezel · Year unknown",
    "3DRealCar · Captured exterior",
    "Workshop",
    null,
    "/three/reality-v1/",
  ],
  tacoma: [
    "Toyota Tacoma 2024 — Automotive Ultra",
    "TRD Off-Road · Reference",
    "Workshop",
  ],
  villa: ["Nature Villa", "Architecture", "Daylight"],
  car: ["Car Concept", "Automotive", "Workshop"],
  aspen: ["Aspen Square", "Layout geometry", "Daylight"],
  alder: ["Alder Pass", "Landscape", "Daylight"],
  room: ["White Room", "Interior", "Workshop"],
  yokohama: ["Yokohama", "MLIT PLATEAU 2024 · CC BY 4.0", "Daylight"],
  city: ["Building survey", "City geometry", "Daylight"],
  van: ["Postal van", "Product", "Workshop"],
};
const profiles = {
  Performance: [1, 512, 2],
  Balanced: [1.25, 1024, 4],
  High: [2, 2048, 8],
  Ultra: [3, 4096, 16],
};

function draw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    if (project === "tacoma" && !$("loading").hidden) return;
    volume?.beforeDraw(camera, canvas);
    if (automotive?.active) automotive.beforeDraw();
    renderer.render(stage, camera);
    $("stats").textContent =
      canvas.width +
      " × " +
      canvas.height +
      " · " +
      renderer.info.render.triangles.toLocaleString() +
      " drawn triangles";
  });
}
const editor = editing(stage, camera, orbit, canvas, renderScene);
function renderScene() {
  renderer.shadowMap.needsUpdate = true;
  draw();
}
editor.tool.addEventListener("objectChange", renderScene);
orbit.addEventListener("change", draw);
function resize() {
  const w = Math.max(1, view.clientWidth),
    h = Math.max(1, view.clientHeight);
  const ratio = Math.min(
    profiles[$("quality").value][0],
    devicePixelRatio,
    Math.sqrt(9000000 / (w * h)),
  );
  renderer.setPixelRatio(ratio);
  renderer.setSize(w, h, false);
  perspective.aspect = w / h;
  ortho.left = (-ortho.top * w) / h;
  ortho.right = -ortho.left;
  perspective.updateProjectionMatrix();
  ortho.updateProjectionMatrix();
  draw();
}
new ResizeObserver(resize).observe(view);
window.addEventListener("resize", resize);
function quality() {
  const [, size, a] = profiles[$("quality").value];
  sun.shadow.map?.dispose();
  sun.shadow.map = null;
  sun.shadow.mapSize.set(size, size);
  model?.traverse((o) => {
    for (const m of [o.material].flat())
      for (const k of [
        "map",
        "normalMap",
        "roughnessMap",
        "metalnessMap",
        "lightMap",
      ]) {
        if (m?.[k]) {
          m[k].anisotropy = Math.min(
            a,
            renderer.capabilities.getMaxAnisotropy(),
          );
          m[k].needsUpdate = true;
        }
      }
  });
  resize();
  renderScene();
}
$("quality").onchange = quality;
$("exposure").oninput = () => {
  renderer.toneMappingExposure = +$("exposure").value;
  draw();
};
$("shadows").onchange = () => {
  sun.castShadow = $("shadows").checked;
  renderScene();
};
async function lighting() {
  const token = ++envTurn;
  const day = $("environment").value === "Daylight";
  const path =
    day && project === "alder"
      ? "/library/river.hdr"
      : day
        ? "/library/day.hdr"
        : "/library/workshop.hdr";
  if (!lightMaps.has(path))
    lightMaps.set(path, new HDRLoader().loadAsync(path));
  try {
    const env = await lightMaps.get(path);
    if (token !== envTurn) return;
    env.mapping = T.EquirectangularReflectionMapping;
    stage.environment = env;
    stage.environmentIntensity = day ? 0.72 : 1.1;
    stage.background = day ? env : new T.Color(0x363e47);
    stage.backgroundBlurriness = 0.4;
    stage.backgroundIntensity = 0.82;
    sun.intensity = day ? 2.2 : 1.45;
    renderScene();
  } catch {
    say("HDR unavailable · using directional lighting");
  }
}
$("environment").onchange = lighting;
function cameraState() {
  return {
    position: camera.position.toArray(),
    target: orbit.target.toArray(),
    fov: perspective.fov,
    view: $("camera").value,
    zoom: camera.zoom,
    top: ortho.top,
  };
}
function setCamera(kind) {
  const next = kind === "Perspective" ? perspective : ortho;
  if (next !== camera) {
    next.position.copy(camera.position);
    next.quaternion.copy(camera.quaternion);
    if (next === ortho) {
      ortho.top =
        camera.position.distanceTo(orbit.target) *
        Math.tan(T.MathUtils.degToRad(perspective.fov / 2));
      ortho.bottom = -ortho.top;
      ortho.zoom = 1;
    }
    camera = next;
    orbit.object = next;
    editor.camera(next);
  }
  $("camera").value = kind;
  resize();
}
function recall(s) {
  setCamera(s.view);
  camera.position.fromArray(s.position);
  orbit.target.fromArray(s.target);
  perspective.fov = s.fov;
  camera.zoom = s.zoom;
  ortho.top = s.top;
  ortho.bottom = -s.top;
  orbit.update();
  resize();
}
function frame(all = false, dir = null) {
  if (locked) {
    aerial();
    return;
  }
  if (!model) return;
  const box = editor.bounds(
    all || !editor.selection.length ? [model] : editor.selection,
  );
  if (box.isEmpty()) return;
  const center = box.getCenter(new V()),
    radius = Math.max(0.005, box.getBoundingSphere(new T.Sphere()).radius);
  const size = (radius * 1.1) / Math.min(1, perspective.aspect);
  const angle = dir || camera.position.clone().sub(orbit.target).normalize();
  camera.position
    .copy(center)
    .addScaledVector(
      angle.normalize(),
      size / Math.sin(T.MathUtils.degToRad(perspective.fov / 2)),
    );
  orbit.target.copy(center);
  ortho.top = size;
  ortho.bottom = -size;
  camera.zoom = 1;
  orbit.update();
  resize();
}
$("frame").onclick = () => frame();
$("frameAll").onclick = () => frame(true);
$("camera").onchange = () => {
  exitFly();
  const kind = $("camera").value;
  setCamera(kind);
  const dir = {
    Top: [0, 1, 0.000001],
    Front: [0, 0, 1],
    Side: [1, 0, 0],
    Isometric: [1, 1, 1],
  }[kind];
  if (dir) frame(true, new V(...dir));
  else orbit.update();
};
let walking = false;
function aerial() {
  $("places").value = "";
  $("shot").value = "";
  $("original").hidden = true;
  perspective.fov = 48;
  exitFly();
  setCamera("Perspective");
  editor.select(null);
  const box = new T.Box3().setFromObject(model);
  const span = box.getSize(new V());
  const d = span.z > span.x ? new V(1, 3, 0.17) : new V(0.17, 3, 1);
  const width = Math.max(span.x, span.z),
    depth = Math.min(span.x, span.z);
  const distance =
    (Math.max(width / perspective.aspect, depth + width * 0.18) * 0.61) /
    Math.tan(T.MathUtils.degToRad(perspective.fov / 2));
  box.getCenter(orbit.target);
  camera.position
    .copy(orbit.target)
    .addScaledVector(d.normalize(), distance + span.y * 0.5);
  camera.zoom = 1;
  orbit.update();
  resize();
}
$("aerial").onclick = aerial;
$("walkGround").onclick = () => {
  if (walking && $("fly").ariaPressed === "true") {
    exitFly();
    return;
  }
  exitFly();
  explore();
  walking = true;
  setCamera("Perspective");
  editor.select(null);
  $("fly").onclick();
};
new MutationObserver(() => {
  const active = $("fly").ariaPressed === "true";
  $("walkGround").ariaPressed = String(active && walking);
  $("walkGround").textContent = active && walking ? "Exit walk" : "Walk";
  if (!active) walking = false;
  if (volume && locked)
    $("interaction").value = active ? (walking ? "Walk" : "Fly") : "Explore";
}).observe($("fly"), { attributes: true, attributeFilter: ["aria-pressed"] });
const exitFly = installWalk({
  camera: perspective,
  orbit,
  canvas,
  button: $("fly"),
  status: $("status"),
  size: () => extent,
  grounded: () => walking,
  obstacle: () => (walking && !editor.rows().length ? volume?.obstacle : null),
  limit: (p) =>
    !locked ||
    walking ||
    (region.getCenter(new V()).distanceTo(p) < extent * 2.5 &&
      p.y > region.min.y + 0.35),
  speed: () => (walking ? 2 : extent * 0.32),
  model: () =>
    walking && volume && !editor.rows().length ? volume.floor : model,
  draw,
});
$("fly").addEventListener(
  "click",
  () => {
    explore();
    setCamera("Perspective");
    editor.select(null);
  },
  true,
);
let promptTimer,
  generated = null;
function notice(message) {
  if ($("cue").textContent === message) return;
  $("cue").textContent = message;
  clearTimeout(promptTimer);
  promptTimer = setTimeout(() => ($("cue").textContent = ""), 3700);
}
const journey = explorer({ canvas, camera: perspective, orbit, draw, notice });
function dismiss() {
  document.body.classList.remove("drawer");
  $("worldOptions").hidden = true;
  $("moreKey").ariaExpanded = "false";
  $("radar").hidden = true;
}
function leaveWorld() {
  journey.end();
  dismiss();
  generated?.dispose();
  generated = null;
  $("world").hidden = true;
  document.body.classList.remove("roam");
  if ($("sourceTools").children.length) {
    $("terrainBar").prepend($("variants"), $("layer"));
    $("terrainBar").append($("footprint"));
    $("cameraPanel").append(
      $("places"),
      $("shot"),
      $("original"),
      $("jobNote"),
    );
    $("lighting").querySelector("label").append($("quality"));
  }
  perspective.fov = 48;
  perspective.updateProjectionMatrix();
}
function workflow(value) {
  if (value === "Explore") return;
  dismiss();
  if (value === "Capture") {
    document.body.classList.add("drawer");
    panel("reality");
    $("flow").value = "Explore";
    return;
  }
  if (value === "Survey") {
    generated?.toggle(false);
    $("displayMode").value = "Reality";
    $("additions").hidden = true;
    journey.orbit();
    aerial();
    $("flow").value = "Explore";
    $("contours").click();
    return;
  }
  if (value === "Edit") {
    leaveWorld();
    chooseMode("Edit");
    aerial();
    $("space").value = "Edit";
    panel("library");
  }
}
$("flow").onchange = (e) => workflow(e.target.value);
$("worldProjects").onclick = () => {
  const open = !document.body.classList.contains("drawer");
  dismiss();
  if (open) {
    document.body.classList.add("drawer");
    panel("library");
  }
};
$("moreKey").onclick = () => {
  const open = $("worldOptions").hidden;
  dismiss();
  $("worldOptions").hidden = !open;
  $("moreKey").ariaExpanded = String(open);
};
$("displayMode").onchange = async (e) => {
  const value = e.target.value;
  if (value === "Survey") return workflow(value);
  const show = value === "Immersive";
  $("additions").hidden = !show;
  if (show) $("generated").checked = true;
  if (generated) {
    try {
      await generated.toggle(show);
    } catch (err) {
      notice("Completion unavailable · " + err.message);
      $("displayMode").value = "Reality";
      $("additions").hidden = true;
    }
  }
  canvas.focus();
};
$("generated").onchange = () => generated?.toggle($("generated").checked);
async function enterWorld(flight, selected) {
  const id = flight.key,
    instance = volume;
  const res = await fetch(
    (flight.partial ? "/inspection/" : "/file/") + id + "/frame",
  );
  if (!res.ok) throw Error("Camera registration unavailable");
  const meta = await res.json();
  if (project !== id || volume !== instance) return;
  explore();
  dismiss();
  $("world").hidden = false;
  document.body.classList.add("roam");
  $("flow").value = "Explore";
  $("displayMode").value = "Reality";
  $("flow").options[2].disabled = !!flight.partial;
  $("flow").options[3].disabled = !flight.products.contours;
  $("displayMode").options[2].disabled = !flight.products.contours;
  $("additions").hidden = true;
  $("displayMode").options[1].disabled = !meta.navigation?.features?.length;
  $("generatedTag").hidden = true;
  $("sourceTools").append(
    $("footprint"),
    $("variants"),
    $("layer"),
    $("quality"),
    $("places"),
    $("shot"),
    $("original"),
    $("jobNote"),
  );
  $("landmark").replaceChildren(new Option("Go to…", ""));
  for (const [i, v] of (meta.navigation?.stops || []).entries())
    $("landmark").add(new Option(v.title, String(i)));
  $("landmark").add(new Option("Aerial overview", "aerial"));
  $("landmark").onchange = (e) => {
    const k = e.target.value;
    e.target.value = "";
    if (k === "aerial") {
      journey.orbit();
      aerial();
    } else if (k) journey.visit(meta.navigation.stops[Number(k)]);
  };
  if (meta.navigation?.features?.length)
    generated = completion({ meta, flight, stage, draw: renderScene, notice });
  resize();
  const config = {
    meta,
    volume,
    partial: !!flight.partial,
    extra: () => (generated?.active ? generated : null),
    box: region,
    top: region.max.y + extent,
    center: region.getCenter(new V()),
    radius: extent,
    bottom: region.min.y + 0.3,
    aerial,
    dismiss,
  };
  journey.start(config);
  if (
    !["volume", "hybrid", "appearance"].includes(selected) ||
    !meta.navigation
  ) {
    journey.orbit();
    aerial();
  }
  notice("Drag to look · WASD move · F fly · M map · R reset");
  canvas.focus();
}
$("enterWorld").onclick = async () => {
  if (editor.rows().length)
    return say(
      "Save the edited version and reopen the original to explore its registered layers.",
    );
  const flight = registry.get(project);
  if (!flight?.products.frame) return chooseMode("Explore");
  const key = flight.products.volume ? "volume" : "ground";
  exitFly();
  explore();
  await volume.select(key);
  if (project === flight.key) await enterWorld(flight, key);
};

function dispose(root) {
  const resources = new Set();
  root.traverse((o) => {
    if (o.geometry) resources.add(o.geometry);
    for (const m of [o.material].flat())
      if (m) {
        resources.add(m);
        for (const v of Object.values(m)) if (v?.isTexture) resources.add(v);
      }
  });
  for (const r of resources) r.dispose();
}
async function openProject(id, version) {
  const info = projects[id];
  const current = registry.get(id);
  const partial = !!current?.inspection?.length;
  const flight = partial
    ? {
        ...current,
        partial: true,
        products: Object.fromEntries(current.inspection.map((k) => [k, true])),
      }
    : current;
  if (!info) throw Error("Source is unavailable");
  const token = ++turn;
  ++envTurn;
  $("terrainBar").hidden = true;
  exitFly();
  playing = 0;
  $("loading").hidden = false;
  $("loading").textContent = "Loading " + info[0] + "…";
  say("Opening " + info[0] + "…");
  const timer = setTimeout(
    () => {
      if (token !== turn) return;
      ++turn;
      loadFailure("Timed out. Check the SSH connection.");
    },
    flight?.products.volume ? 180000 : 45000,
  );
  function loadFailure(reason) {
    const box = document.createElement("div"),
      retry = document.createElement("button");
    box.textContent = "Could not open " + info[0] + " · " + reason;
    retry.textContent = "Retry";
    retry.onclick = () => openProject(id, version);
    box.append(retry);
    $("loading").replaceChildren(box);
    say("Retry or choose another project");
  }
  try {
    let root, vehicle;
    if (id === "tacoma") {
      const prior =
        new URLSearchParams(location.search).get("revision") === "117dcd11";
      const recipe = prior
        ? await import("/three/vehicle-117dcd11/tacoma.js")
        : await import("/automotive/tacoma.js");
      vehicle = await recipe.build({
        baseline:
          new URLSearchParams(location.search).get("revision") === "8a9552ad",
      });
      vehicle.prior = prior;
      root = vehicle.root;
    } else if (id === "villa") root = await villa();
    else if (id === "yokohama")
      root = await yokohama((n, total) => {
        if (token === turn)
          $("loading").textContent = "Yokohama · " + n + " / " + total;
      });
    else {
      const url = partial
        ? "/inspection/" + id + "/volume"
        : info[4]
          ? info[4] + "measured.glb"
          : info[3] || "/library/" + id + ".glb";
      const manager = new T.LoadingManager();
      manager.setURLModifier((path) => {
        if (
          path === url ||
          path.startsWith("blob:") ||
          path.startsWith("data:")
        )
          return path;
        throw Error("Only embedded GLB resources are supported");
      });
      root = (
        await new GLTFLoader(manager).loadAsync(url, (e) => {
          if (token === turn && e.total)
            $("loading").textContent =
              info[0] + " · " + Math.floor((e.loaded * 100) / e.total) + "%";
        })
      ).scene;
    }
    if (partial) {
      const response = await fetch("/inspection/" + id + "/frame");
      root.applyMatrix4(layerMatrix((await response.json()).offset));
    }
    if (token !== turn) {
      dispose(root);
      return;
    }
    automotive?.dispose();
    automotive = null;
    leaveWorld();
    volume?.release();
    volume = null;
    lockSource(false);
    if (model) {
      stage.remove(model);
      dispose(model);
    }
    model = root;
    project = id;
    inspectionOnly = partial;
    for (const option of $("interaction").options)
      option.disabled = partial && !["Explore", "Fly"].includes(option.value);
    $("walkGround").hidden = partial;
    cameraPanel(flight);
    model.traverse((o) => {
      if (o.isMesh) {
        if ((info[3] || info[4]) && o.material?.map) {
          // The ortho already contains captured illumination.
          const original = o.material;
          original.map.anisotropy = Math.min(
            renderer.capabilities.getMaxAnisotropy(),
            8,
          );
          o.material = new T.MeshBasicMaterial({
            map: original.map,
            side: T.DoubleSide,
            toneMapped: false,
          });
          original.dispose();
          return;
        }
        o.castShadow =
          !o.material?.transparent && !(o.material?.transmission > 0.5);
        o.receiveShadow = true;
      }
    });
    stage.add(model);
    editor.initialize(model);
    if (id === "alder") restoreVertexTints(model);
    const box = new T.Box3().setFromObject(model),
      c = box.getCenter(new V());
    extent = Math.max(0.1, box.getSize(new V()).length());
    if (id === "alder") {
      extent = 240;
      c.set(-1.5, 8.7, -72);
    }
    if (id === "room")
      model.traverse((o) => {
        if (o.isLight) o.intensity = Math.min(o.intensity, 3);
      });
    for (const cam of [ortho, perspective]) {
      cam.near = Math.max(0.001, extent / 30000);
      cam.far = extent * 60;
    }
    floor.visible = ["car", "van", "aspen"].includes(id);
    floor.scale.setScalar(extent * 90);
    floor.position.set(c.x, box.min.y - extent * 0.00055, c.z);
    sun.position.copy(c).addScaledVector(new V(0.7, 1, 0.55), extent);
    sun.target.position.copy(c);
    const half = extent * 0.58;
    Object.assign(sun.shadow.camera, {
      left: -half,
      right: half,
      top: half,
      bottom: -half,
      near: 0.001,
      far: extent * 4,
    });
    sun.shadow.normalBias = extent * 0.00022;
    sun.shadow.camera.updateProjectionMatrix();
    setCamera("Perspective");
    perspective.fov = 48;
    frame(true, new V(0.84, 0.43, 1));
    if (id === "villa") {
      const a = root.userData.street;
      perspective.position.fromArray(a);
      perspective.fov = 2 * T.MathUtils.radToDeg(Math.atan(a[12]));
      orbit.target
        .copy(perspective.position)
        .addScaledVector(
          new V().fromArray(a, 3),
          c.distanceTo(perspective.position),
        );
      orbit.update();
      resize();
    }
    const opening = {
      yokohama: [[420, 235, 310], [-210, 95, -60], 46],
      alder: [[0, 25, 17.6], [-1.5, 8.7, -72], 50],
      room: [[2.25, 1.31, 6.18], [0.023, 1.124, 1.562], 58.7],
      tacoma: [[5.06, 2.59, 6.57], [0, 0.93, 0.22], 30],
      car: [[3.6, 1.55, 4.65], [0, 0.48, 0], 38],
    }[id];
    if (opening) {
      perspective.position.fromArray(opening[0]);
      orbit.target.fromArray(opening[1]);
      perspective.fov = opening[2];
      orbit.update();
      resize();
    }
    if (id === "van") {
      const point = c
        .clone()
        .addScaledVector(new V(1, 0.38, 1).normalize(), extent * 1.16);
      perspective.position.copy(point);
      orbit.update();
    }
    if (info[3]) {
      region = box.clone();
      aerial();
    }
    keys = version?.keys || [];
    keyCount();
    if (version) {
      editor.restore(version.nodes);
      recall(version.camera);
    }
    $("environment").value = version?.environment || info[2];
    $("exposure").value =
      version?.exposure ?? (id === "aspen" ? 0.58 : id === "room" ? 0.62 : 1);
    $("exposure").oninput();
    $("shadows").checked = version?.shadows ?? true;
    sun.castShadow = $("shadows").checked;
    $("label").textContent = info[0] + "  /  " + info[1];
    document
      .querySelectorAll("[data-asset]")
      .forEach((b) =>
        b.classList.toggle(
          "active",
          b.dataset.asset === (registry.get(id)?.group || id),
        ),
      );
    quality();
    if (info[3]) {
      stage.environment = null;
      stage.background = new T.Color(0x19262e);
      updateVersions();

      if (flight) {
        $("footprint").hidden = !flight.products.coverageMap;
        volume = inspectLayers({
          flight,
          ground: model,
          scene: stage,
          renderer,
          draw,
          dispose,
          say: (msg) => {
            say(msg);
            if (!$("loading").hidden)
              $("loading").textContent = info[0] + " · " + msg;
            else if (journey.active) notice(msg);
          },
          onChange: (title) => {
            $("label").textContent = info[0] + " / " + title;
          },
        });
        if (!version) {
          explore();
          const wanted = new URLSearchParams(location.search).get("layer");
          const selected = [...$("layer").options].some(
            (o) => o.value === wanted,
          )
            ? wanted
            : flight.products.volume
              ? "volume"
              : flight.products.canopy
                ? "canopy"
                : "ground";
          // The ground remains available even when another representation cannot load.
          const instance = volume;
          await instance.select(selected);
          if (token !== turn) return;
          if (flight.products.frame) await enterWorld(flight, instance.active);
        } else $("interaction").value = "Edit";
      }
      renderScene();
    } else await lighting();
    if (token !== turn) return;
    if (!volume || version)
      say(
        version
          ? "Version reopened"
          : info[3]
            ? "Estimated ground · Drag to orbit · Scroll to zoom · Walk or Fly with WASD"
            : "Editable source · save changes as a version",
      );
    if (info[4] && !version) {
      const { mount } = await import("/three/reality-v1/inspect3.js");
      if (token !== turn) return;
      automotive = mount({
        vehicle: { root: model, parts: new Map() },
        stage,
        renderer,
        canvas,
        camera: perspective,
        orbit,
        editor,
        draw,
        renderScene,
        resize,
        lighting,
        panel,
        dispose,
        base: info[4],
        title: info[0],
      });
    }
    if (vehicle && !version) {
      const { mount } = vehicle.prior
        ? await import("/three/vehicle-117dcd11/automotive.js")
        : await import("./automotive.js");
      if (token !== turn) return;
      automotive = mount({
        vehicle,
        stage,
        renderer,
        canvas,
        camera: perspective,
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
      });
    }
    $("loading").hidden = true;
    if (vehicle) renderScene();
  } catch (e) {
    if (token === turn) {
      loadFailure(e.message);
    }
  } finally {
    clearTimeout(timer);
  }
}
function keyCount() {
  $("keys").textContent = keys.length + " keys";
}
$("key").onclick = () => {
  keys.push(cameraState());
  keyCount();
};
$("resetKeys").onclick = () => {
  playing = 0;
  keys = [];
  keyCount();
};
$("play").onclick = () => {
  if (keys.length < 2) return say("Add two or more camera keys");
  if (playing) {
    playing = 0;
    return;
  }
  playing = performance.now();
  const tick = (t) => {
    if (!playing) return;
    const n = Math.min((t - playing) / 2200, keys.length - 1),
      i = Math.min(Math.floor(n), keys.length - 2);
    const mix = (k) =>
      keys[i][k].map((x, j) => T.MathUtils.lerp(x, keys[i + 1][k][j], n - i));
    recall({ ...keys[i], position: mix("position"), target: mix("target") });
    if (n < keys.length - 1) requestAnimationFrame(tick);
    else playing = 0;
  };
  requestAnimationFrame(tick);
};
async function versions() {
  const ids = await (await fetch("/designs")).json();
  $("saved").replaceChildren();
  for (const id of ids) {
    const b = document.createElement("button");
    b.textContent =
      id.slice(7, 15) + " · " + id.slice(15, 21) + " / " + id.slice(-4);
    b.onclick = async () => {
      const d = await (await fetch("/designs/" + id)).json();
      await openProject(d.source, d);
    };
    $("saved").append(b);
  }
  if (!ids.length) $("saved").textContent = "No saved versions";
}
async function saveVersion() {
  if (!model) return;
  const data = {
    format: "flint-workspace-1",
    source: project,
    camera: cameraState(),
    nodes: editor.rows(),
    keys,
    environment: $("environment").value,
    exposure: +$("exposure").value,
    shadows: $("shadows").checked,
  };
  const r = await fetch("/designs", {
    method: "POST",
    headers: { "X-Flight": "1", "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!r.ok) return say("Could not save · " + r.status);
  const key = await r.text();
  say("Saved " + key);
  await versions();
  return key;
}
$("save").onclick = saveVersion;
$("publish").onclick = async () => {
  if (!model) return;
  $("publish").disabled = true;
  try {
    const source = model;
    const key = await saveVersion();
    if (!key || model !== source) return;
    say("Preparing native asset…");
    const result = await new GLTFExporter().parseAsync(model, {
      binary: true,
      onlyVisible: true,
    });
    const res = await fetch("/designs/" + key + "/asset", {
      method: "POST",
      headers: { "X-Flight": "1" },
      body: result,
    });
    if (!res.ok) throw Error(await res.text());
    let meshes = 0;
    model.traverseVisible((o) => {
      if (o.isMesh) meshes++;
    });
    const name = await res.text();
    say(
      meshes > 1
        ? "Native Assets · " +
            name +
            " · Native placement shows only the first mesh. Keep the complete version in Web Studio."
        : "Native Assets · " + name + " · Refresh the native Assets panel",
    );
  } catch (e) {
    say(e.message);
  } finally {
    $("publish").disabled = false;
  }
};
function download(blob, name) {
  const a = document.createElement("a");
  a.download = name;
  a.href = URL.createObjectURL(blob);
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}
$("export").onclick = async () => {
  if (!model) return;
  say("Writing GLB…");
  try {
    const result = await new GLTFExporter().parseAsync(model, {
      binary: true,
      onlyVisible: true,
    });
    download(new Blob([result]), project + "-design.glb");
    say("GLB exported · original preserved");
  } catch (e) {
    say(e.message);
  }
};
$("resolution").onchange = () =>
  ($("dimensions").hidden = $("resolution").value !== "Custom");
$("render").onclick = () => {
  const choice = $("resolution").value;
  const [w, h] =
    choice === "Custom"
      ? [+$("width").value, +$("height").value]
      : choice === "4K"
        ? [3840, 2160]
        : [1920, 1080];
  if (
    ![w, h].every((v) => Number.isInteger(v) && v >= 64 && v <= 8192) ||
    w * h > 16777216
  )
    return say("Choose 64–8192 pixels per side, up to 16 MP");
  const cam = camera.clone();
  if (cam.isPerspectiveCamera) cam.aspect = w / h;
  else {
    cam.right = (cam.top * w) / h;
    cam.left = -cam.right;
  }
  cam.updateProjectionMatrix();
  const helper = editor.tool.getHelper(),
    show = editor.outline.visible,
    was = helper.visible;
  helper.visible = false;
  editor.outline.visible = false;
  try {
    renderer.setPixelRatio(1);
    renderer.setSize(w, h, false);
    const gl = renderer.getContext();
    if (gl.drawingBufferWidth !== w || gl.drawingBufferHeight !== h)
      throw Error("Requested size unavailable on this GPU");
    renderer.render(stage, cam);
    canvas.toBlob((blob) =>
      blob
        ? download(blob, project + "-" + w + "x" + h + ".png")
        : say("Render export failed"),
    );
  } catch (e) {
    say(e.message);
  } finally {
    helper.visible = was;
    editor.outline.visible = show;
    resize();
  }
};
function panel(name) {
  desk.classList.remove("no-bottom");
  for (const id of ["library", "saved", "reality"]) $(id).hidden = name !== id;
  document
    .querySelectorAll("[data-panel]")
    .forEach((b) => b.classList.toggle("active", b.dataset.panel === name));
  desk.style.setProperty(
    "--bh",
    name === "reality" ? "min(38vh,310px)" : "139px",
  );
}
for (const id of ["bottom", "left", "right"])
  $(id).onclick = () => desk.classList.toggle("no-" + id);
$("hide").onclick = () => {
  dismiss();
  desk.classList.add("no-bottom");
};
$("focus").onclick = () => document.body.classList.toggle("focus");
$("projects").onclick = () => panel("library");
$("capture").onclick = () => {
  $("space").value = "Reality Capture";
  $("space").onchange();
};
for (const b of document.querySelectorAll("[data-panel]"))
  b.onclick = () => panel(b.dataset.panel);
for (const [id, prop] of [
  ["leftGrip", "--lw"],
  ["rightGrip", "--rw"],
  ["bottomGrip", "--bh"],
]) {
  const g = $(id);
  g.onpointerdown = (e) => {
    g.setPointerCapture(e.pointerId);
  };
  g.onpointermove = (e) => {
    if (!g.hasPointerCapture(e.pointerId)) return;
    const r = desk.getBoundingClientRect(),
      v =
        prop === "--bh"
          ? r.bottom - e.clientY
          : prop === "--lw"
            ? e.clientX
            : r.right - e.clientX;
    desk.style.setProperty(
      prop,
      Math.max(
        105,
        Math.min(v, prop === "--bh" ? r.height * 0.64 : r.width * 0.36),
      ) + "px",
    );
  };
}
$("space").onchange = () => {
  const name = $("space").value;
  desk.classList.toggle(
    "no-left",
    ["Rendering", "Reality Capture", "Automotive"].includes(name),
  );
  desk.classList.toggle(
    "no-right",
    ["Reality Capture", "Terrain"].includes(name),
  );
  $("lighting").open = [
    "Automotive",
    "Architecture",
    "Materials",
    "Rendering",
  ].includes(name);
  $("motion").open = name === "Animation";
  $("output").open = name === "Rendering";
  panel(["Reality Capture", "Terrain"].includes(name) ? "reality" : "library");
  desk.classList.toggle(
    "no-bottom",
    ["Materials", "Animation", "Rendering"].includes(name),
  );
  if (name === "Architecture" || name === "Automotive") {
    $("environment").value = name === "Architecture" ? "Daylight" : "Workshop";
    lighting();
  }
};
function entry(id, title, sub, action) {
  const b = document.createElement("button");
  b.dataset.asset = id;
  const text = document.createElement("span"),
    label = document.createElement("small");
  text.textContent = title;
  label.textContent = id === "yokohama" ? "PLATEAU LOD3" : sub;
  b.append(text, label);
  if (!id.startsWith("flight-"))
    b.style.backgroundImage =
      "linear-gradient(180deg, #0d131924, #0d131920 15%, #10151af5 99%), url(" +
      (projects[id]?.[4]
        ? projects[id][4] + "measured.jpg"
        : "/library/" + id + ".jpg") +
      ")";
  b.onclick = action;
  $("library").append(b);
  return b;
}
for (const [id, info] of Object.entries(projects))
  entry(id, ...info.slice(0, 2), () => openProject(id));
for (const [id, title] of [
  ["villa", "Nature Villa"],
  ["aspen", "Aspen Square"],
  ["yokohama", "Yokohama"],
])
  entry(id + "-tour", title, "Original tour", () => {
    $("tourTitle").textContent = title + " · Original interactive renderer";
    $("tourView").src = "/reference/" + id + "?fixed&day";
    $("tour").showModal();
  });
$("closeTour").onclick = () => $("tour").close();
$("tour").onclose = () => {
  $("tourView").src = "about:blank";
  if (journey.active) canvas.focus();
};
let registry = new Map(),
  startup;
function preferred(id) {
  return (
    [...registry.values()].find(
      (f) =>
        f.group === id &&
        f.profile === "Ultra" &&
        f.products.volume &&
        f.state === "Ready",
    )?.key || id
  );
}
function addFlight(f) {
  if (projects[f.key]) return;
  const title = f.title && f.title !== f.key ? f.title : f.key.slice(7, 22);
  projects[f.key] = [
    title,
    "Estimated DTM",
    "Daylight",
    "/file/" + f.key + "/glb",
  ];
  if (f.group && f.group !== f.key) return;
  const b = entry(
    f.key,
    title,
    f.products.volume
      ? "3D capture"
      : f.profile === "Legacy"
        ? "Terrain"
        : f.profile + " · Terrain",
    () => openProject(preferred(f.key)),
  );
  if (f.thumbnail)
    b.style.backgroundImage =
      "linear-gradient(transparent,#111a20e6),url(/file/" +
      f.key +
      "/thumbnail)";
  if (f.startup) {
    startup = f.key;
    b.dataset.pinned = "";
    $("library").prepend(b);
    $("library").scrollLeft = 0;
  }
}
function inspectTerrain(suffix) {
  exitFly();
  $("tourTitle").textContent =
    projects[project][0] + " · " + (suffix ? "Survey" : "Ground review");
  $("tourView").src = "/review/" + project + suffix;
  $("tour").showModal();
}
$("contours").onclick = () => inspectTerrain("#contours");
function updateVersions() {
  const active = registry.get(project);
  if (!active || (!active.products.glb && !active.inspection?.length)) return;
  $("terrainBar").hidden = false;
  $("contours").hidden = inspectionOnly || !active.products.contours;
  $("jobNote").textContent = "";
  const select = $("variants"),
    options = [];
  for (const f of registry.values()) {
    if (f.group !== active.group) continue;
    if (f.profile === "Ultra") {
      const progress = f.last.match(/\d+(?:\.\d+)?%/);
      $("jobNote").textContent =
        "Ultra · " +
        (f.state === "Processing"
          ? f.stage + (progress ? " · " + progress[0] : "")
          : f.state === "Failed"
            ? f.last
            : f.state);
    }
    const ready = f.state === "Ready" && f.products.glb;
    const opt = new Option(
      (f.profile === "Legacy" ? "Terrain" : f.profile) +
        (f.inspection?.length ? " · 3D view" : ready ? "" : " · " + f.state),
      f.key,
    );
    opt.disabled = !ready && !f.inspection?.length;
    if (f.key === f.group) options.unshift(opt);
    else options.push(opt);
    if (f.products.splats && !f.products.appearance)
      options.push(new Option("Gaussian study · PLY ↓", "splats:" + f.key));
    if (f.products.surface && !f.products.volume && !f.inspection?.length)
      options.push(new Option("Textured surface", "surface:" + f.key));
  }
  const signature = options.map((o) => o.value + o.text).join();
  if (select.dataset.signature !== signature) {
    select.replaceChildren(...options);
    select.dataset.signature = signature;
  }
  select.value = project;
}
$("variants").onchange = (e) => {
  const value = e.target.value;
  e.target.value = project;
  if (value.startsWith("splats:")) {
    const a = document.createElement("a");
    a.href = "/file/" + value.split(":")[1] + "/splats";
    a.download = "experimental.ply";
    a.click();
  } else if (value.startsWith("surface:")) {
    $("tourTitle").textContent = "Textured surface";
    $("tourView").src = "/review/" + value.split(":")[1] + "?surface";
    $("tour").showModal();
  } else openProject(value);
};
document.addEventListener("keydown", (e) => {
  if (journey.active || automotive?.active) return;
  if (e.target.matches("input,select,textarea")) return;
  const ctrl = e.metaKey || e.ctrlKey,
    k = e.key.toLowerCase();
  if (k === "escape") {
    exitFly();
    $("menu").close();
    document.body.classList.remove("focus");
    playing = 0;
    editor.select(null);
    return;
  }
  if ($("fly").ariaPressed === "true") return;
  if (locked) {
    if (k === "f") aerial();
    return;
  }
  if (ctrl && ["s", "z", "d", "y"].includes(k)) {
    e.preventDefault();
    $(
      k === "s"
        ? "save"
        : k === "d"
          ? "duplicate"
          : k === "y" || e.shiftKey
            ? "redo"
            : "undo",
    ).click();
    renderScene();
    return;
  }
  if (k === "f") frame(e.shiftKey);
  if (!ctrl && ["w", "e", "r"].includes(k))
    editor.mode({ w: "translate", e: "rotate", r: "scale" }[k]);
  if (k === "tab" && e.target === canvas) {
    e.preventDefault();
    $("focus").click();
  }
});
$("backend").textContent = "WebGL2 · " + devicePixelRatio + "× display";
if (innerWidth < 940) desk.classList.add("no-left");
if (innerWidth < 740) desk.classList.add("no-right");
panel("library");
resize();
versions();
capture(addFlight, openProject, (flights) => {
  registry = new Map(flights.map((f) => [f.key, f]));
  if (!turn) {
    const query = new URLSearchParams(location.search);
    const requested = query.get("project");
    openProject(
      Object.hasOwn(projects, requested)
        ? query.has("layer") || query.has("version")
          ? requested
          : preferred(requested)
        : preferred(startup) || "villa",
    );
  } else if ($("loading").hidden) updateVersions();
}).catch((e) => {
  if (!turn)
    $("loading").textContent =
      "Project library unavailable. Check SSH and reload. " + e.message;
  say("Could not refresh projects. Check the connection and reload.");
});

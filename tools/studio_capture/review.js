import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { configureOrbit, installWalk } from "./navigation.js";
import { installCartography } from "./cartography.js";

const $ = (id) => document.getElementById(id);
const target = "/file/" + location.pathname.split("/").pop() + "/";
async function asset(kind) {
  const r = await fetch(target + kind);
  if (!r.ok) throw Error("Unavailable layer " + kind);
  return r;
}

async function review() {
  const meta = await (await asset("map")).json();
  const jobs = await (await fetch("/flights")).json();
  const active = jobs.find((f) => f.key === location.pathname.split("/").pop());
  const surface = new URLSearchParams(location.search).has("surface");
  if (active?.title && active.title !== active.key) {
    document.querySelector("h1").textContent = active.title;
    document.title = active.title + " · Flint Studio";
  }
  $("coverage").textContent = active?.coverage || "";
  if (active?.products.surface) {
    $("switch").hidden = false;
    $("switch").href = location.pathname + (surface ? "" : "?surface");
    $("switch").textContent = surface
      ? "Inspect estimated terrain"
      : "Inspect textured surface";
  }
  $("fullscreen").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch (e) {
      $("status").textContent = e.message;
    }
  };
  document.addEventListener("fullscreenchange", () => {
    $("fullscreen").textContent = document.fullscreenElement
      ? "Exit fullscreen"
      : "Fullscreen";
  });
  const canvas = $("view");
  const scene = new T.Scene(),
    perspective = new T.PerspectiveCamera(52, 1, 0.05, 5000);
  const parallel = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 5000);
  let camera = perspective,
    afterDraw = () => {},
    span = 1;
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setClearColor(0x1a272f);
  const orbit = configureOrbit(camera, canvas);
  const draw = () => {
    renderer.render(scene, camera);
    afterDraw();
  };
  const manager = new T.LoadingManager();
  manager.setURLModifier((url) => {
    if (!url.startsWith("blob:"))
      throw Error("Only embedded textures are supported");
    return url;
  });
  const loader = new GLTFLoader(manager);
  if (surface) {
    const { DRACOLoader } = await import("three/addons/loaders/DRACOLoader.js");
    loader.setDRACOLoader(
      new DRACOLoader().setDecoderPath("/three/examples/jsm/libs/draco/gltf/"),
    );
  }
  const file = await loader.parseAsync(
    await (await asset(surface ? "surface" : "glb")).arrayBuffer(),
    "",
  );
  const model = file.scene;
  scene.add(model);
  if (surface) {
    // ODX exports local Z-up geometry. Inspect separately from DTM measurements.
    model.rotation.x = -Math.PI / 2;
    model.position.sub(
      new T.Box3().setFromObject(model).getCenter(new T.Vector3()),
    );
    $("travel").disabled = true;
    $("eye").disabled = true;
    $("note").textContent =
      "Reconstructed surface · Free flight only. Return to estimated terrain for ground follow and measurements.";
  }
  const mesh = model.getObjectByProperty("isMesh", true);
  model.traverse((part) => {
    if (!part.isMesh) return;
    const map = part.material.map;
    if (map)
      map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    // Photographic colors already include lighting.
    part.material = new T.MeshBasicMaterial({ map, side: T.DoubleSide });
  });
  const box = new T.Box3().setFromObject(model);
  const center = box.getCenter(new T.Vector3());
  const extent = box.getSize(new T.Vector3()).length();
  camera.far = Math.max(500, extent * 10);
  orbit.addEventListener("change", draw);
  const viewport = $("viewport");
  const resize = () => {
    const w = viewport.clientWidth,
      h = viewport.clientHeight;
    if (!w || !h) return;
    perspective.aspect = w / h;
    perspective.updateProjectionMatrix();
    parallel.left = -(parallel.right = (span * w) / h / 2);
    parallel.bottom = -(parallel.top = span / 2);
    parallel.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setSize(w, h, false);
    draw();
  };
  new ResizeObserver(resize).observe(viewport);
  addEventListener("resize", resize);
  $("panel").onclick = () => {
    const panel = document.querySelector("aside");
    panel.hidden = !panel.hidden;
  };
  const number = (el) =>
    T.MathUtils.clamp(Number(el.value), Number(el.min), Number(el.max));
  const exit = installWalk({
    camera,
    orbit,
    canvas,
    button: $("walk"),
    status: $("status"),
    model: () => model,
    size: () => extent,
    draw,
    grounded: () => $("travel").value === "walk",
    eye: () => number($("eye")),
    speed: () => number($("speed")),
  });
  $("travel").onchange = $("eye").onchange = exit;
  const mode = $("projection"),
    size = box.getSize(new T.Vector3());
  const frame = (north = false, keep = false) => {
    exit();
    const flat = mode.value === "Orthographic",
      top = flat || mode.value === "Aerial";
    const rotate =
      top &&
      !north &&
      size.z > size.x * 1.4 &&
      viewport.clientWidth > viewport.clientHeight;
    const ratio = viewport.clientWidth / Math.max(1, viewport.clientHeight);
    span =
      1.09 *
      (top
        ? rotate
          ? Math.max(size.x, size.z / ratio)
          : Math.max(size.z, size.x / ratio)
        : extent / Math.min(1, ratio));
    camera = orbit.object =
      flat || mode.value === "Orbit 3D" ? parallel : perspective;
    camera.far = Math.max(500, extent * 10, span * 6);
    camera.zoom = 1;
    orbit.enableRotate = !flat;
    orbit.mouseButtons.LEFT = flat ? T.MOUSE.PAN : T.MOUSE.ROTATE;
    orbit.touches.ONE = flat ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    orbit.maxPolarAngle = Math.PI * 0.49;
    if (!keep) orbit.target.copy(center);
    camera.position
      .copy(orbit.target)
      .addScaledVector(
        top
          ? new T.Vector3(rotate ? 0.00001 : 0, 1, rotate ? 0 : 0.00001)
          : new T.Vector3(0.75, 0.62, 0.25).normalize(),
        span * 1.08,
      );
    orbit.update();
    resize();
    $("status").textContent =
      (flat ? "Drag to pan" : "Drag to orbit · Right drag to pan") +
      " · Scroll to zoom";
  };
  mode.value =
    surface || !meta.metric || !location.hash ? "Perspective" : "Orthographic";
  $("home").onclick = () => frame();
  $("north").onclick = () => {
    mode.value = "Orthographic";
    frame(true);
  };
  mode.onchange = () => frame(false, true);
  $("walk").addEventListener(
    "click",
    () => {
      if (camera === parallel) {
        mode.value = "Perspective";
        frame(false, true);
      }
    },
    true,
  );
  frame();
  $("progress").hidden = true;
  if (surface || !meta.metric) {
    if (!surface)
      $("note").textContent =
        "Local frame · Scale, geographic position and elevation unavailable.";
    $("movement").open = true;
    $("north").hidden = true;
    return;
  }
  const controls = await installCartography({
    meta,
    active,
    mesh,
    scene,
    camera: () => camera,
    orbit,
    canvas,
    draw,
    exit,
  });
  afterDraw = controls.compass;
  draw();
  // ODX reports projected camera centers in the same metric frame as the terrain.
  const shots = active?.products.shots ? await fetch(target + "shots") : null;
  if (shots?.ok) {
    const [east, north, base] = meta.origin;
    const locations = [];
    for (const f of (await shots.json()).features) {
      const t = f.properties.translation;
      if (!Array.isArray(t) || t.length !== 3 || !t.every(Number.isFinite))
        continue;
      locations.push(new T.Vector3(t[0] - east, t[2] - base, north - t[1]));
    }
    if (locations.length) {
      const cameras = new T.Points(
        new T.BufferGeometry().setFromPoints(locations),
        new T.PointsMaterial({
          color: 0xff8027,
          size: 8,
          sizeAttenuation: false,
        }),
      );
      scene.add(cameras);
      cameras.visible = false;
      $("poseControl").hidden = false;
      $("poses").onchange = () => {
        cameras.visible = $("poses").checked;
        $("poseCount").textContent = cameras.visible
          ? locations.length +
            " estimated camera centers. Visibility below foliage is unknown."
          : "";
        draw();
      };
    }
  }
}
review().catch((e) => {
  $("progress").textContent = e.message;
  $("status").textContent =
    "Survey unavailable · Check terrain outputs and reload";
  console.error(e);
});

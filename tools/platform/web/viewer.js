import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const el = (id) => document.getElementById(id),
  canvas = document.querySelector("canvas");
const [project, job] = location.pathname.split("/").slice(-2);
const ticket = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
let layer,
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
  const files = manifest.files;
  metrics = manifest.metrics;
  const renderer = new T.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: "low-power",
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x293b38);
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(
      metrics.opening_view?.vertical_fov_deg || 44,
      1,
      0.001,
      10000,
    );
  if (metrics.opening_view) cam.up.fromArray(metrics.opening_view.up);
  const orbit = new OrbitControls(cam, canvas);
  const bounds = new T.Box3(),
    center = new T.Vector3();
  let size = 1;
  const pmrem = new T.PMREMGenerator(renderer),
    room = new RoomEnvironment(),
    env = pmrem.fromScene(room, 0.04);
  scene.environment = env.texture;
  room.dispose();
  pmrem.dispose();
  function draw() {
    renderer.render(scene, cam);
  }
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
    draw();
  }
  new ResizeObserver(resize).observe(canvas);
  orbit.addEventListener("change", draw);
  function frame() {
    orbit.target.copy(center);
    cam.position
      .copy(center)
      .add(
        (metrics.diameter_mm
          ? new T.Vector3(0.1, 0.27, -1)
          : new T.Vector3(0.95, 0.63, 1.3)
        )
          .normalize()
          .multiplyScalar(
            size /
              (0.88 *
                Math.sin((cam.fov * Math.PI) / 360) *
                Math.min(1, cam.aspect)),
          ),
      );
    if (metrics.opening_view) {
      cam.position.fromArray(metrics.opening_view.eye);
      orbit.target.fromArray(metrics.opening_view.target);
    }
    cam.near = size / 3000;
    cam.far = size * 60;
    cam.updateProjectionMatrix();
    orbit.update();
    draw();
  }
  el("frame").onclick = frame;
  const light = new T.DirectionalLight(0xfff2df, 2.6);
  light.position.set(4, 7, 5);
  scene.add(light, new T.HemisphereLight(0xfff9e8, 0x9eada5, 2));
  const asset = (name) =>
    checked("/v1/projects/" + project + "/assets/" + files[name]);
  const glb = Object.keys(files).find((n) => n.endsWith(".glb")),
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
    scene.add(model);
    bounds.setFromObject(model);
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
  resize();
  frame();
  if (splat) {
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
        fovDegrees: cam.fov,
        url,
      });
    } finally {
      URL.revokeObjectURL(url);
    }
    if (model) model.visible = false;
    if (metrics.pivot) el("anim").hidden = false;
  }
  function pose(v) {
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
  function proposals() {
    for (const old of [...buildings.children]) {
      old.geometry.dispose();
      old.material.dispose();
      buildings.remove(old);
    }
    for (const pos of placements.slice(0, cursor)) {
      const box = new T.Mesh(
        new T.BoxGeometry(8, 4, 6),
        new T.MeshStandardMaterial({ color: 0xdcb989 }),
      );
      box.position.fromArray(pos);
      box.position.y += 2;
      box.name = "Casa conceptual · 8 × 6 m";
      buildings.add(box);
    }
    try {
      localStorage.setItem(historyKey, JSON.stringify({ placements, cursor }));
    } catch {}
    draw();
  }
  if (metrics.surface || metrics.mesh_units === "m") {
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
    if (placing) {
      placements.splice(cursor, Infinity, hit.point.toArray());
      cursor++;
      placing = false;
      proposals();
    }
    el("pick").textContent = " · " + (hit.object.name || "Superficie");
  });
  // Only answer a parent that already holds the job-scoped ticket.
  window.addEventListener("message", (e) => {
    if (e.source !== parent || !e.data || e.data.ticket !== ticket) return;
    if (e.data.command === "frame") frame();
    if (e.data.command === "pose" && Number.isFinite(e.data.value))
      pose(Math.min(1, Math.max(0, e.data.value)));
    if (e.data.command === "ping")
      e.source.postMessage({ type: "flint-ready", job }, e.origin);
  });
  label.textContent = metrics.representation || metrics.surface || "Modelo";
  viewReady = true;
  document.body.dataset.ready = "true";
  window.addEventListener(
    "pagehide",
    () => {
      layer?.dispose();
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

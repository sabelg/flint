import { shared } from "/workspace/splats.js";
import * as T from "three";
import { control } from "/automotive/vehicle.js";
const $ = (id) => document.getElementById(id);
const views = {
  Exterior: [[4.13, 1.17, 5.72], [-0.04, 0.03, 0.6], 31, false, true],
  Front: [[0, 0.75, 6.1], [0, 0, 0.5], 36, false, true],
  Side: [[6.32, 0.76, 0.5], [0, 0.05, 0.5], 31, false, true],
  Rear: [[-3.6, 0.88, -4.9], [0, 0, 0.31], 33, false, true],
  Walk: [[2.65, 0.9, 3.78], [0, 0.08, 0.5], 61, true],
  Wheel: [[2.05, -0.05, 2.31], [0.858, -0.355, 1.61], 43],
  Detail: [[1.31, 0.46, 3.23], [0.63, 0.09, 2.24], 42],
  Fly: [[2.7, 1.4, 4.2], [0, 0, 0.35], 58, true],
};
export function mount(host) {
  const {
    vehicle,
    stage,
    camera,
    renderer,
    canvas,
    orbit,
    editor,
    draw,
    renderScene,
    resize,
    lighting,
    panel,
    dispose,
    base,
  } = host;
  document.body.classList.add("auto", "roam");
  editor.editing(false);
  const ui = document.createElement("div");
  ui.id = "auto";
  ui.innerHTML = `<nav><button id="arProjects">F &nbsp; / &nbsp; Projects</button><b>Honda Vezel</b><small>Automotive Reality · Year unknown</small><span class="spacer"></span><select aria-label="Representation" id="arRep"><option>Mesh</option><option>Hybrid</option><option>Gaussians</option><option>Surface</option></select>
<select aria-label="Scene" id="arScene"><option>Neutral</option><option>Dealership</option><option>Daylight</option><option>Dark</option></select>
<output id="arState">Loading appearance</output><button id="arCompare" hidden>Compare ↗</button><button id="arEdit">Edit ↗</button></nav>
 <nav>${Object.keys(views)
   .map((n) => '<button data-view="' + n + '">' + n + "</button>")
   .join("")}<small id="arRegion">Closed exterior only</small></nav>`;
  $("view").append(ui);
  const floor = new T.Mesh(
    new T.PlaneGeometry(125, 125),
    new T.MeshBasicMaterial({ color: 0xbfc5c9, toneMapped: false }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.704;
  stage.add(floor);
  const shadow = new T.Mesh(
    new T.PlaneGeometry(3.6, 6.3),
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader:
        "varying vec2 at;void main(){at=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader:
        "varying vec2 at;void main(){vec2 d=max(abs(at-.5)-vec2(.174,.216),0.);gl_FragColor=vec4(.02,.025,.03,.78*exp(-dot(d,d)*65.));}",
    }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(0, -0.698, 0.415);
  stage.add(shadow);
  const bg = stage.background;
  const priorEnv = stage.environment,
    priorBrightness = stage.backgroundIntensity;

  stage.background = new T.Color(0xdde2e5);
  const old = camera.near;
  camera.near = 0.032;
  const api = control({
    ...host,
    views,
    change: (s) => {
      ui.querySelectorAll("[data-view]").forEach((el) =>
        el.classList.toggle("active", el.dataset.view === s.camera),
      );
    },
  });
  const params = new URLSearchParams(location.search);
  ui.querySelectorAll("[data-view]").forEach(
    (b) => (b.onclick = () => api.view(b.dataset.view)),
  );
  $("arProjects").onclick = () => {
    document.body.classList.toggle("drawer");
    panel("library");
  };
  let active = true;
  let appearance, coeffs, hall, roomLoading;
  const root = vehicle.root;
  const surfaces = [];
  const plain = new T.MeshStandardMaterial({
    color: 0xbfc5c9,
    side: T.DoubleSide,
    roughness: 0.75,
  });
  root.traverse((o) => {
    if (o.isMesh) surfaces.push([o, o.material]);
  });
  function mode(name) {
    if (!["Mesh", "Hybrid", "Gaussians", "Surface"].includes(name))
      throw Error("Unknown representation");
    if (!appearance && ["Hybrid", "Gaussians"].includes(name)) return;
    api.state.mode = name;
    $("arRep").value = name;
    if (appearance)
      appearance.mesh.visible = name === "Hybrid" || name === "Gaussians";
    for (const [o, m] of surfaces) {
      o.visible = name !== "Gaussians";
      o.material = name === "Surface" ? plain : m;
      m.depthWrite = name !== "Hybrid";
    }
    draw();
  }
  api.state.layer = "Reality";
  api.state.scene = "Neutral";
  const controller = new AbortController();
  const review = base + "review/index.html";
  fetch(review, { signal: controller.signal })
    .then((r) => {
      if (active && r.ok) {
        $("arCompare").hidden = false;
        $("arCompare").onclick = () =>
          window.open(review, "_blank", "noopener");
      }
    })
    .catch(() => {});
  const ray = new T.Raycaster();
  let down;
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      down = [e.clientX, e.clientY];
    },
    { signal: controller.signal },
  );
  canvas.addEventListener(
    "pointerup",
    (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4)
        return;
      const box = canvas.getBoundingClientRect();
      ray.setFromCamera(
        {
          x: (2 * (e.clientX - box.left)) / box.width - 1,
          y: 1 - (2 * (e.clientY - box.top)) / box.height,
        },
        camera,
      );
      const hit = ray.intersectObjects(
        surfaces.map(([mesh]) => mesh),
        false,
      )[0];
      if (!hit) return;
      const { x, y, z } = root.worldToLocal(hit.point.clone());
      const across = x * 0.99449 - z * 0.10481 + 0.1,
        long = z * 0.99449 + x * 0.10481;
      const side = across > 0 ? "left" : "right";
      const out = Math.abs(across);
      const wheel = long > 0.5 ? "front" : "rear";
      let id = "body";
      if (
        y < -0.06 &&
        out > 0.61 &&
        Math.hypot(long - (long > 0.5 ? 1.74 : -0.875), y + 0.37) < 0.34
      )
        id = wheel + "-" + side + "-wheel";
      else if (long > 2.12 && y < 0.22)
        id = y > -0.18 && out > 0.5 ? side + "-headlamp" : "front-fascia";
      else if (long < -1.37)
        id = y > -0.03 && out > 0.48 ? side + "-taillamp" : "tailgate-area";
      else if (y > 0.67) id = "roof";
      else if (out > 0.67 && long > -0.72 && long < 1.26)
        id = wheel + "-" + side + "-door-area";
      else if (long > 1.25 && y > 0.05) id = "hood";
      api.state.selected = id;
      api.state.hit = {
        id,
        triangle: hit.faceIndex,
        position: [x, y, z],
        provenance: "estimated region",
      };
      $("arRegion").textContent = "Approx. " + id.replaceAll("-", " ");
      canvas.dispatchEvent(
        new CustomEvent("flint-region", {
          detail: api.state.hit,
          bubbles: true,
        }),
      );
    },
    { signal: controller.signal },
  );
  // Validation uses the same scene, shader and renderer as free exploration.
  // Calibrations refer to the 960 x 720 OpenCV images, with Y pointing down.
  let principal = null;
  api.matchCamera = ({ K, c2w }) => {
    orbit.enabled = false;
    const pose = new T.Matrix4()
      .set(...c2w.flat())
      .multiply(new T.Matrix4().makeScale(1, -1, -1));
    camera.position.setFromMatrixPosition(pose);
    camera.quaternion.setFromRotationMatrix(pose);
    camera.fov = T.MathUtils.radToDeg(2 * Math.atan(360 / K[1][1]));
    camera.zoom = 1;
    camera.updateProjectionMatrix();
    const p = camera.projectionMatrix.elements;
    p[0] = (2 * K[0][0]) / 960;
    p[8] = 1 - (2 * K[0][2]) / 960;
    p[9] = (2 * K[1][2]) / 720 - 1;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    principal = new T.Vector2(K[0][2] - 480, 360 - K[1][2]);
    stage.background = new T.Color(0);
    floor.visible = shadow.visible = false;
    ui.style.display = "none";
    draw();
  };

  async function bytes(path) {
    const r = await fetch(base + path, { signal: controller.signal });
    if (!r.ok) throw Error("Missing " + path);
    return r.arrayBuffer();
  }
  const asset = ["bounded", "run1", "run2", "run3"].includes(
    params.get("asset"),
  )
    ? params.get("asset")
    : "run3";
  async function load() {
    const [raw, sh] = await Promise.all([
      bytes(asset + ".splat"),
      bytes(asset + (asset === "run1" ? ".sh" : ".shbin")),
    ]);
    if (!active) return;
    if (sh.byteLength !== raw.byteLength)
      throw Error("Inconsistent coefficients");
    appearance = shared(T, raw, renderer.capabilities.maxTextureSize);
    const uniforms = appearance.mesh.material.uniforms;
    const { width, height } = uniforms.properties.value.image;
    const padded = new Uint16Array(width * height * 4);
    padded.set(new Uint16Array(sh));
    coeffs = new T.DataTexture(
      padded,
      width,
      height,
      T.RGBAFormat,
      T.HalfFloatType,
    );
    coeffs.needsUpdate = true;
    uniforms.harmonics.value = coeffs;
    uniforms.directional.value = true;
    stage.add(appearance.mesh);
    $("arState").textContent =
      (raw.byteLength / 32).toLocaleString() + " splats";
    $("arRep").disabled = false;
    const initial = params.get("mode");
    mode(
      ["Mesh", "Hybrid", "Gaussians", "Surface"].includes(initial)
        ? initial
        : "Hybrid",
    );
  }
  $("arRep").disabled = true;
  $("arRep").onchange = (e) => mode(e.target.value);
  async function environment(name) {
    if (!["Neutral", "Dark", "Daylight", "Dealership"].includes(name))
      throw Error("Unknown environment");
    $("arScene").value = name;
    api.state.scene = name;
    if (hall) hall.hall.visible = false;
    stage.environment = priorEnv;
    stage.backgroundIntensity = priorBrightness;
    api.state.obstacles = null;
    stage.background = new T.Color(name === "Dark" ? 0x16181c : 0xdde2e5);
    floor.material.color.setHex(name === "Dark" ? 0x343635 : 0xbfc5c9);
    if (name === "Daylight") {
      $("environment").value = "Daylight";
      await lighting();
    }
    if (name === "Dealership") {
      roomLoading ??= (async () => {
        const [{ showroom }, { build }] = await Promise.all([
          import("/three/dealer-v1/showroom.js"),
          import("/automotive/tacoma.js"),
        ]);
        const display = await build();
        try {
          return await showroom({ ...host, vehicle: display });
        } finally {
          dispose(display.root);
        }
      })();
      hall = await roomLoading;
      if (!active) {
        hall.dispose();
        return;
      }
      if (api.state.scene !== name) {
        hall.hall.visible = false;
        return;
      }
      hall.hall.position.y = floor.position.y;
      hall.hall.visible = true;
      stage.background = hall.sky;
      stage.backgroundIntensity = 1.9;
      stage.environment = hall.probe.texture;
      api.state.obstacles = hall.bounds;
    }
    renderScene();
  }
  $("arScene").onchange = (e) => environment(e.target.value);
  api.environment = environment;
  api.mode = mode;
  api.metrics = () => ({ ...renderer.info.render, ...renderer.info.memory });
  api.ready = load().catch((e) => {
    if (active) {
      console.warn(e);
      $("arState").textContent = "Mesh only";
      mode("Mesh");
    }
  });
  function stop() {
    if (!active) return;
    active = false;
    api.dispose();
    controller.abort();
    if (appearance) {
      stage.remove(appearance.mesh);
      appearance.dispose();
      coeffs.dispose();
    }
    hall?.dispose();
    plain.dispose();
    for (const [o, m] of surfaces) {
      o.material = m;
      o.visible = true;
      m.depthWrite = true;
    }
    stage.remove(floor, shadow);
    dispose(floor);
    dispose(shadow);
    stage.background = bg;
    stage.environment = priorEnv;
    stage.backgroundIntensity = priorBrightness;
    camera.near = old;
    ui.remove();
    document.body.classList.remove("auto", "roam", "drawer");
    editor.editing(true);
    delete window.flintReality;
    resize();
  }
  $("arEdit").onclick = () => {
    stop();
    $("space").value = "Edit";
    $("space").onchange();
    lighting();
  };
  api.view(
    Object.hasOwn(views, params.get("view")) ? params.get("view") : "Exterior",
    true,
  );
  window.flintReality = api;
  resize();
  renderScene();
  return {
    get active() {
      return active;
    },
    dispose: stop,
    beforeDraw() {
      if (api.state.camera === "Walk" && camera.position.y === 1.57)
        camera.position.y = 0.91;
      if (appearance?.mesh.visible) {
        appearance.update(camera, canvas);
        if (principal)
          appearance.mesh.material.uniforms.principalOffset.value
            .copy(principal)
            .multiplyScalar(canvas.height / 720);
      }
    },
  };
}

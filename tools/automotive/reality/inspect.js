import * as T from "three";
import { control } from "/automotive/vehicle.js";
const $ = (id) => document.getElementById(id);
const views = {
  Exterior: [[4.13, 1.17, 5.72], [-0.04, 0.03, 0.6], 31, false, true],
  Front: [[0, 0.75, 6.1], [0, 0, 0.5], 36, false, true],
  Side: [[6.32, 0.76, 0.5], [0, 0.05, 0.5], 31, false, true],
  Rear: [[-3.6, 0.88, -4.9], [0, 0, 0.31], 33, false, true],
  Walk: [[2.65, 0.9, 3.78], [0, 0.08, 0.5], 61, true],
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
  ui.innerHTML = `<nav><button id="arProjects">F &nbsp; / &nbsp; Projects</button><b>Honda Vezel</b><small>Automotive Reality · Year unknown</small><span class="spacer"></span><output id="arState">Photographic mesh</output><button id="arEdit">Edit ↗</button></nav>
 <nav>${Object.keys(views)
   .map((n) => '<button data-view="' + n + '">' + n + "</button>")
   .join("")}<small>Closed exterior only</small></nav>`;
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
  function stop() {
    if (!active) return;
    active = false;
    api.dispose();
    stage.remove(floor, shadow);
    dispose(floor);
    dispose(shadow);
    stage.background = bg;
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
    beforeDraw() {},
  };
}

// Studio adapter for Aspen Square's shared two-pointer controls. Distances in metres.
import * as T from "three";
const $ = (id) => document.getElementById(id);
const V = T.Vector3;
const movement = new Set([
  "w",
  "a",
  "s",
  "d",
  "q",
  "e",
  "shift",
  " ",
  "arrowup",
  "arrowdown",
  "arrowleft",
  "arrowright",
]);

export function explorer({ canvas, camera, orbit, draw, notice }) {
  let site = null,
    mode = "",
    frame = 0,
    last = 0,
    lift = 0,
    air = false,
    sx = 0,
    sy = 0;
  const keys = new Set(),
    velocity = new V(),
    ray = new T.Raycaster(),
    down = new V(0, -1, 0),
    heading = new V(),
    right = new V(),
    next = new V(),
    direction = new V(),
    eye = 1.68;
  const controls = createFlintWalkControls({
    surface: canvas,
    pad: $("stick"),
    enabled: () => !!mode,
    onStick(x, y) {
      sx = x;
      sy = y;
      schedule();
    },
    onLook: look,
    onTap() {},
    onReset: stop,
  });
  function stop() {
    keys.clear();
    velocity.set(0, 0, 0);
    sx = sy = 0;
    cancelAnimationFrame(frame);
    frame = 0;
  }
  function schedule() {
    if (mode && !frame) {
      last = performance.now();
      frame = requestAnimationFrame(move);
    }
  }
  function release() {
    if (document.pointerLockElement === canvas) document.exitPointerLock();
  }
  function floor(p) {
    ray.set(next.copy(p).setY(site.top), down);
    ray.far = Infinity;
    const h = ray.intersectObject(site.volume.floor, true)[0];
    if (h) return Math.abs(h.face.normal.y) >= 0.707 ? h.point.y : null;
    return site.extra()?.floor(p) ?? null;
  }
  function hit(p, step) {
    const object = site.volume.obstacle;
    const dist = step.length();
    if (dist < 1e-6) return false;
    const unit = direction.copy(step).normalize();
    if (site.extra()?.blocked(p, step)) return true;
    if (!object) return false;
    ray.far = dist + 0.21;
    for (const y of mode === "Walk" ? [0.22, 1.04] : [0]) {
      ray.set(next.copy(p).addScaledVector(down, y), unit);
      if (ray.intersectObject(object, true).length) return true;
    }
    return false;
  }
  function move(t) {
    frame = 0;
    if (!mode) return;
    const dt = Math.min(0.05, Math.max(0.001, (t - last) * 0.001));
    last = t;
    camera.getWorldDirection(heading);
    if (mode === "Walk") heading.setY(0).normalize();
    right.crossVectors(heading, camera.up).normalize();
    const k = (...args) => +args.some((a) => keys.has(a));
    const wish = heading
      .multiplyScalar(k("w", "arrowup") - k("s", "arrowdown") + sy)
      .addScaledVector(right, k("d", "arrowright") - k("a", "arrowleft") + sx);
    if (mode === "Fly") wish.y += k("e", " ") - k("q");
    const speed =
      T.MathUtils.clamp(+$("pace").value || 2.47, 0.4, 10) *
      (mode === "Fly" ? 3 : 1) *
      (keys.has("shift") ? 5 / 2.47 : 1);
    velocity.lerp(
      wish.clampLength(0, 1).multiplyScalar(speed),
      1 - Math.exp(-dt * 15),
    );
    const pos = camera.position,
      step = velocity.clone().multiplyScalar(dt);
    if (hit(pos, step)) {
      velocity.set(0, 0, 0);
      step.set(0, 0, 0);
    }
    const to = pos.clone().add(step);
    if (mode === "Walk") {
      const old = floor(pos),
        y = floor(to);
      if (old === null || y === null || Math.abs(y - old) > 0.36) {
        velocity.set(0, 0, 0);
        to.copy(pos);
        if (wish.lengthSq()) notice("Steep or missing ground · F to fly");
      }
      const target = to.equals(pos) ? old : y;
      if (target === null) {
        setMode("Fly");
        return;
      }
      if (air) {
        lift = Math.max(-8, lift - 9.81 * dt);
        to.y = pos.y + lift * dt;
        if (to.y <= target + eye) {
          lift = 0;
          air = false;
          to.y = target + eye;
        }
      } else to.y = target + eye;
    } else if (
      to.distanceTo(site.center) > site.radius * 2.5 ||
      to.y < site.bottom
    ) {
      to.copy(pos);
      velocity.set(0, 0, 0);
    } else {
      const h = floor(to);
      if (h !== null) to.y = Math.max(h + 0.38, to.y);
    }
    pos.copy(to);
    refresh();
    if (air || velocity.lengthSq() > 0.0001 || keys.size || sx || sy)
      frame = requestAnimationFrame(move);
  }
  function look(x, y) {
    if (!mode) return;
    const e = new T.Euler().setFromQuaternion(camera.quaternion, "YXZ");
    const rate = +$("sensitivity").value * 0.0025;
    e.y -= x * rate;
    e.x = T.MathUtils.clamp(e.x - y * rate, -1.545, 1.545);
    e.z = 0;
    camera.quaternion.setFromEuler(e);
    refresh();
  }
  function refresh() {
    draw();
    if (!$("radar").hidden) paintMap();
  }
  function paintMap() {
    const map = $("radar"),
      g = map.getContext("2d"),
      p = camera.position;
    const scale = 332 / site.radius,
      center = site.center;
    const x = (a) => 130 + (a - center.x) * scale,
      z = (a) => 196 + (a - center.z) * scale;
    g.fillStyle = "#10191fe8";
    g.fillRect(0, 0, 260, 400);
    g.save();
    g.beginPath();
    g.rect(0, 25, 260, 350);
    g.clip();
    g.fillStyle = "#435e55";
    g.fillRect(
      x(site.box.min.x),
      z(site.box.min.z),
      scale * (site.box.max.x - site.box.min.x),
      scale * (site.box.max.z - site.box.min.z),
    );
    for (const v of site.meta.views) {
      g.fillStyle = "#8fac97";
      g.fillRect(x(v.position[0]) - 1, z(-v.position[1]) - 1, 2, 2);
    }
    g.fillStyle = "#fff";
    g.font = "12px system-ui";
    for (const v of site.meta.navigation?.stops || [])
      g.fillText(v.title, Math.max(2, Math.min(174, x(v.eye[0]))), z(v.eye[2]));
    const f = camera.getWorldDirection(new V());
    g.translate(x(p.x), z(p.z));
    g.rotate(Math.atan2(f.x, -f.z));
    g.fillStyle = "#64ffcf";
    g.beginPath();
    g.moveTo(0, -11);
    g.lineTo(7, 8);
    g.lineTo(0, 5);
    g.lineTo(-7, 8);
    g.fill();
    g.restore();
    g.fillStyle = "#fff";
    g.fillText("↑ North   ·   Capture bounds", 14, 18);
    const label =
      "E " + p.x.toFixed(1) + " · N " + (-p.z).toFixed(1) + " m · local";
    map.setAttribute("aria-label", label);
    g.fillText(label, 14, 389);
  }
  function map() {
    if (!site) return;
    $("radar").hidden = !$("radar").hidden;
    refresh();
  }
  function setMode(value) {
    if (!site || (!value && !mode)) return;
    const p = camera.position;
    let landing = false;
    if (value === "Walk") {
      if (site.partial) {
        notice("Ground still processing · Fly available");
        return false;
      }
      const y = floor(p);
      if (y === null) {
        notice("Move over known ground or press R");
        return false;
      }
      landing = mode === "Fly" && p.y > y + eye + 0.04;
      if (landing && site.volume.obstacle) {
        ray.set(p, down);
        ray.far = p.y - y - 0.36;
        if (ray.intersectObject(site.volume.obstacle, true).length) {
          notice("Move clear of the obstacle below before landing");
          return false;
        }
      }
      if (!landing) p.y = y + eye;
    }
    controls.reset();
    lift = 0;
    air = landing;
    if (!value) {
      release();
      if (mode)
        orbit.target
          .copy(p)
          .addScaledVector(camera.getWorldDirection(new V()), 4);
    }
    mode = value;
    orbit.enabled = !mode;
    document.body.dataset.travel = mode;
    $("travel").value = mode || "Orbit";
    if (mode) canvas.focus({ preventScroll: true });
    else orbit.update();
    if (landing) schedule();
    refresh();
    return true;
  }
  function visit(stop) {
    if (!site || !stop) return;
    controls.reset();
    mode = "";
    camera.position.fromArray(stop.eye);
    camera.lookAt(...stop.target);
    camera.zoom = 1;
    camera.fov = +$("fieldAngle").value;
    camera.updateProjectionMatrix();
    if (site.partial || stop.fly || !setMode("Walk")) setMode("Fly");
  }
  function reset() {
    if (!site) return;
    const stop = site.meta.navigation?.stops[0];
    if (stop) visit(stop);
    else {
      setMode("");
      site.aerial();
    }
  }
  function toggle() {
    if (site) setMode(mode === "Fly" ? "Walk" : "Fly");
  }
  function wheel(e) {
    if (!mode) return;
    e.preventDefault();
    if (e.ctrlKey) {
      $("fieldAngle").value = String(camera.fov + Math.sign(e.deltaY) * 2);
      $("fieldAngle").oninput();
    } else look(e.deltaX * 0.68, e.deltaY * 0.68);
  }
  canvas.addEventListener("wheel", wheel, { capture: true, passive: false });
  $("fieldAngle").oninput = () => {
    camera.fov = +$("fieldAngle").value;
    camera.updateProjectionMatrix();
    draw();
  };
  $("radar").onclick = $("mapKey").onclick = map;
  $("travel").onchange = (e) => {
    if (!setMode(e.target.value === "Orbit" ? "" : e.target.value))
      e.target.value = mode || "Orbit";
  };
  $("homeKey").onclick = reset;
  $("mouseKey").onclick = async () => {
    if (!mode) return;
    if (document.pointerLockElement === canvas) {
      release();
      return;
    }
    canvas.focus();
    try {
      await canvas.requestPointerLock();
    } catch {
      notice("Mouse lock unavailable · drag to look");
    }
  };
  document.addEventListener("pointerlockchange", () => {
    controls.reset();
    $("mouseKey").textContent =
      document.pointerLockElement === canvas ? "Esc · Release" : "Lock mouse";
  });
  document.addEventListener("pointerlockerror", () =>
    notice("Mouse lock unavailable · drag to look"),
  );
  document.addEventListener("mousemove", (e) => {
    if (document.pointerLockElement === canvas) look(e.movementX, e.movementY);
  });
  canvas.addEventListener("blur", () => {
    if (air) {
      keys.clear();
      velocity.set(0, 0, 0);
    } else controls.reset();
  });
  window.addEventListener(
    "keydown",
    (e) => {
      if (
        !site ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        e.target.matches("input,textarea,select") ||
        document.querySelector("dialog[open]")
      )
        return;
      const key = e.key.toLowerCase();
      if (
        !["escape", "r", "f", "m"].includes(key) &&
        !(mode && movement.has(key))
      )
        return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (e.repeat) return;
      if (key === "escape") {
        release();
        controls.reset();
        site.dismiss();
        canvas.focus();
        return;
      }
      if (key === "r") return reset();
      if (key === "m") return map();
      if (key === "f") return toggle();
      if (key === " " && !air && mode === "Walk") {
        lift = 3.4;
        air = true;
      }
      keys.add(key);
      schedule();
    },
    true,
  );
  window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  return {
    start(config) {
      site = config;
      $("travel").options[0].disabled = config.partial;
      reset();
    },
    visit,
    orbit: () => setMode(""),
    reset,
    end() {
      if (!site) return;
      setMode("");
      site = null;
      $("radar").hidden = true;
    },
    get active() {
      return !!site;
    },
    get mode() {
      return mode;
    },
  };
}

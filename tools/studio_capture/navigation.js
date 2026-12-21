// Adapted from the platform camera controls at 6ca069f.
import { Vector3, Raycaster } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export function configureOrbit(camera, canvas) {
  const controls = new OrbitControls(camera, canvas);
  controls.screenSpacePanning = true;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.82;
  controls.panSpeed = 0.8;
  canvas.style.touchAction = "none";
  return controls;
}

// First-person look around the eye; the orbit pivot is restored on exit.
export function installWalk({
  camera,
  orbit,
  canvas,
  button,
  status,
  size,
  model,
  obstacle = () => null,
  limit = () => true,
  draw,
  speed = () => size() * 0.32,
  grounded = () => false,
  eye = () => 1.7,
}) {
  let active = false,
    drag = null,
    last = 0,
    request = 0,
    reach = 1;
  const keys = new Set(),
    forward = new Vector3(),
    right = new Vector3(),
    delta = new Vector3(),
    ray = new Raycaster();
  const directions = new Set([
    "w",
    "a",
    "s",
    "d",
    "q",
    "e",
    "arrowup",
    "arrowdown",
  ]);
  // Probe the displayed triangles. A missing hit means unknown ground.
  const probe = new Raycaster(),
    down = new Vector3(0, -1, 0);
  const candidate = new Vector3();
  function ground(p) {
    probe.set(candidate.copy(p).setY(size() * 2), down);
    const hit = probe.intersectObject(model(), true)[0];
    if (!hit || Math.abs(hit.face.normal.y) < 0.707) return null;
    return hit.point.y;
  }
  function tick(now) {
    request = 0;
    if (!active || !keys.size) return;
    const dt = Math.min(0.045, Math.max(0.001, (now - last) / 1000));
    last = now;
    camera.getWorldDirection(forward);
    if (grounded()) forward.setY(0).normalize();
    right.crossVectors(forward, camera.up).normalize();
    delta.set(0, 0, 0);
    for (const k of keys) {
      if (k === "w" || k === "arrowup") delta.add(forward);
      if (k === "s" || k === "arrowdown") delta.sub(forward);
      if (k === "a") delta.sub(right);
      if (k === "d") delta.add(right);
      if (!grounded() && k === "q") delta.sub(camera.up);
      if (!grounded() && k === "e") delta.add(camera.up);
    }
    if (delta.lengthSq()) {
      delta.normalize();
      let move = dt * speed();
      const root = model(),
        gap = Math.max(camera.near * 2, size() * 0.002);
      if (root) {
        ray.set(camera.position, delta);
        ray.near = 0;
        ray.far = move + gap;
        const hit = ray.intersectObject(root, true)[0];
        if (hit) move = Math.max(0, hit.distance - gap);
      }
      const barrier = obstacle();
      if (barrier && grounded()) {
        // Use reconstructed faces only. The DTM remains the foot-height reference.
        for (const ratio of [0.35, 0.9]) {
          ray.set(
            candidate
              .copy(camera.position)
              .addScaledVector(down, eye() * ratio),
            delta,
          );
          ray.far = move + 0.23;
          if (ray.intersectObject(barrier, true).length) {
            move = 0;
            break;
          }
        }
      }
      const to = camera.position.clone().addScaledVector(delta, move);
      if (!limit(to)) {
        keys.clear();
        status.textContent = "Capture boundary · use Aerial to reset";
        return;
      }
      if (grounded()) {
        const y = ground(to);
        if (y === null || Math.abs(y + eye() - camera.position.y) > 0.42) {
          status.textContent = "Stopped at a steep step or missing ground";
          keys.clear();
          return;
        }
        to.y = y + eye();
      }
      camera.position.copy(to);
      draw();
    }
    request = requestAnimationFrame(tick);
  }
  function stop() {
    keys.clear();
    cancelAnimationFrame(request);
    request = 0;
    drag = null;
  }
  function change(value) {
    if (value === active) return;
    stop();
    active = value;
    orbit.enabled = !value;
    if (active) {
      reach = Math.max(
        camera.position.distanceTo(orbit.target),
        size() * 0.035,
      );
      if (grounded()) {
        const target = orbit.target.clone();
        const y = ground(target);
        if (y === null) {
          active = false;
          orbit.enabled = true;
          button.setAttribute("aria-pressed", "false");
          status.textContent =
            "Pan the orbit center onto continuous terrain first.";
          return;
        }
        // Build any obstacle index before the first movement step.
        obstacle();
        camera.getWorldDirection(forward);
        camera.position.copy(target).setY(y + eye());
        camera.lookAt(
          candidate.copy(camera.position).add(forward.setY(-0.12).normalize()),
        );
        reach = eye() * 2;
      }
      canvas.tabIndex = 0;
      canvas.focus();
    } else {
      camera.getWorldDirection(forward);
      orbit.target.copy(camera.position).addScaledVector(forward, reach);
      orbit.update();
    }
    button.setAttribute("aria-pressed", String(active));
    status.textContent = active
      ? "Drag to look · WASD to move · Q/E in flight · Esc for orbit"
      : "";
  }
  button.onclick = () => change(!active);
  canvas.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (k === "escape") {
      change(false);
      return;
    }
    if (!active || !directions.has(k)) return;
    e.preventDefault();
    keys.add(k);
    if (!request) {
      last = performance.now();
      request = requestAnimationFrame(tick);
    }
  });
  canvas.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  canvas.addEventListener("blur", stop);
  canvas.addEventListener("pointerdown", (e) => {
    if (active) {
      drag = [e.pointerId, e.clientX, e.clientY];
      canvas.setPointerCapture(e.pointerId);
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!active || !drag || drag[0] !== e.pointerId) return;
    camera
      .getWorldDirection(forward)
      .applyAxisAngle(camera.up, -0.003 * (e.clientX - drag[1]));
    right.crossVectors(forward, camera.up).normalize();
    const pitch = Math.asin(Math.max(-1, Math.min(1, forward.dot(camera.up))));
    forward.applyAxisAngle(
      right,
      Math.max(
        -1.53 - pitch,
        Math.min(1.53 - pitch, -0.003 * (e.clientY - drag[2])),
      ),
    );
    camera.lookAt(delta.copy(camera.position).add(forward));
    drag = [e.pointerId, e.clientX, e.clientY];
    draw();
  });
  canvas.addEventListener("lostpointercapture", () => {
    drag = null;
  });
  return () => change(false);
}

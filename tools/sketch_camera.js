// Invert the viewer's projection with the same basis and lens as the vertex shader.
function createFlintCamera() {
  let memory, output, eye, forward, right, up;
  let tanHalfFov, aspect, orthoHalfHeight;

  function setView(viewEye, viewForward, viewRight, viewUp, tangent, viewAspect, halfHeight) {
    eye = viewEye;
    forward = viewForward;
    right = viewRight;
    up = viewUp;
    tanHalfFov = tangent;
    aspect = viewAspect;
    orthoHalfHeight = halfHeight;
  }

  function pointerRay(u, v, address) {
    if (!eye || !memory || !(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return 0;
    // A Wasm pointer arrives as a signed i32, but indexes unsigned linear memory.
    const offset = address >>> 0;
    if (!offset || offset % 4 || offset + 24 > memory.buffer.byteLength) return 0;
    if (!output || output.buffer !== memory.buffer) output = new Float32Array(memory.buffer);
    const base = offset / 4;
    const ray = rayAt(u,v);
    if (!ray) return 0;
    output.set(ray, base);
    return 1;
  }

  function rayAt(u, v) {
    if (!eye || !(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return null;
    const parallel = orthoHalfHeight > 0;
    const halfHeight = parallel ? orthoHalfHeight : tanHalfFov;
    const sx = (2*u-1)*halfHeight*aspect, sy = (1-2*v)*halfHeight;
    const ray = new Float32Array(6);
    for (let i=0; i<3; i++) {
      const d = right[i]*sx + up[i]*sy;
      ray[i] = eye[i] + (parallel ? d : 0);
      ray[i+3] = forward[i] + (parallel ? 0 : d);
    }
    const len = Math.hypot(ray[3], ray[4], ray[5]);
    if (!len || !Number.isFinite(len)) return null;
    for (let i=3; i<6; i++) ray[i] /= len;
    return ray;
  }

  // Normalized viewport coordinates for labels placed on simulation objects.
  function project(x,y,z) {
    if (!eye) return null;
    const dx=x-eye[0],dy=y-eye[1],dz=z-eye[2];
    const dot=axis=>dx*axis[0]+dy*axis[1]+dz*axis[2];
    const depth=dot(forward);
    if (!(depth>0)) return null;
    const half=orthoHalfHeight>0?orthoHalfHeight:tanHalfFov*depth;
    return [.5+dot(right)/(2*half*aspect),.5-dot(up)/(2*half)];
  }

  return {
    setView, rayAt, project,
    setMemory(value) { memory = value; },
    imports: { flint_pointer_ray: pointerRay },
  };
}

function evaluateFlintCameraSpline(spline, tSec, handedness = -1) {
  const kfs = spline?.keyframes;
  if (!Array.isArray(kfs) || kfs.length === 0) return null;
  const n = kfs.length;
  const dur = Number.isFinite(spline.duration_s) && spline.duration_s > 0
    ? spline.duration_s
    : (Number(kfs[n - 1]?.t) || 0);
  const safeT = Number.isFinite(tSec) ? tSec : 0;
  const t = (spline.loop && dur > 0)
    ? (((safeT % dur) + dur) % dur)
    : Math.max(0, Math.min(dur > 0 ? dur : 0, safeT));

  const cr1 = (p0, p1, p2, p3, u) => {
    const u2 = u * u, u3 = u2 * u;
    return 0.5 * (
      2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3
    );
  };
  const cr3 = (a, b, c, d, u) => [
    cr1(a[0], b[0], c[0], d[0], u),
    cr1(a[1], b[1], c[1], d[1], u),
    cr1(a[2], b[2], c[2], d[2], u),
  ];

  let pos, lookAt, rollDeg, fovDeg;
  if (n === 1 || t <= (kfs[0].t ?? 0)) {
    pos = (kfs[0].pos || [0, 2, 5]).slice(0, 3);
    lookAt = (kfs[0].look_at || [0, 0, 0]).slice(0, 3);
    rollDeg = Number(kfs[0].roll_deg) || 0;
    fovDeg = Number.isFinite(kfs[0].fov_deg) ? kfs[0].fov_deg : 55;
  } else if (t >= (kfs[n - 1].t ?? 0)) {
    const kl = kfs[n - 1];
    pos = (kl.pos || [0, 2, 5]).slice(0, 3);
    lookAt = (kl.look_at || [0, 0, 0]).slice(0, 3);
    rollDeg = Number(kl.roll_deg) || 0;
    fovDeg = Number.isFinite(kl.fov_deg) ? kl.fov_deg : 55;
  } else {
    let seg = 0;
    while (seg + 1 < n && (kfs[seg + 1].t ?? 0) < t) seg++;
    const i0 = Math.max(0, seg - 1);
    const i1 = seg;
    const i2 = Math.min(n - 1, seg + 1);
    const i3 = Math.min(n - 1, seg + 2);
    const t1 = Number(kfs[i1].t) || 0;
    const t2 = Number(kfs[i2].t) || 0;
    const dt = Math.max(1e-5, t2 - t1);
    const u = Math.max(0, Math.min(1, (t - t1) / dt));
    pos = cr3(kfs[i0].pos, kfs[i1].pos, kfs[i2].pos, kfs[i3].pos, u);
    lookAt = cr3(kfs[i0].look_at, kfs[i1].look_at, kfs[i2].look_at, kfs[i3].look_at, u);
    rollDeg = cr1(kfs[i0].roll_deg || 0, kfs[i1].roll_deg || 0, kfs[i2].roll_deg || 0, kfs[i3].roll_deg || 0, u);
    fovDeg = cr1(kfs[i0].fov_deg || 55, kfs[i1].fov_deg || 55, kfs[i2].fov_deg || 55, kfs[i3].fov_deg || 55, u);
  }
  fovDeg = Math.max(20, Math.min(110, Number.isFinite(fovDeg) ? fovDeg : 55));

  const norm = (v, fb) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return l > 1e-8 && Number.isFinite(l) ? [v[0] / l, v[1] / l, v[2] / l] : fb;
  };
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const fwd = norm([lookAt[0] - pos[0], lookAt[1] - pos[1], lookAt[2] - pos[2]], [0, 0, -1]);
  const worldUp = [0, 1, 0];
  const h = handedness === -1 ? -1 : 1;
  const rawRight = h === -1 ? cross(worldUp, fwd) : cross(fwd, worldUp);
  const right0 = norm(rawRight, [1, 0, 0]);
  const up0 = norm(h === -1 ? cross(fwd, right0) : cross(right0, fwd), [0, 1, 0]);
  const rollRad = (Number.isFinite(rollDeg) ? rollDeg : 0) * (Math.PI / 180);
  const cr = Math.cos(rollRad), sr = Math.sin(rollRad);
  const right = [
    right0[0] * cr + up0[0] * sr,
    right0[1] * cr + up0[1] * sr,
    right0[2] * cr + up0[2] * sr,
  ];
  const up = [
    up0[0] * cr - right0[0] * sr,
    up0[1] * cr - right0[1] * sr,
    up0[2] * cr - right0[2] * sr,
  ];
  return { eye: pos, target: lookAt, forward: fwd, right, up, rollDeg, fovDeg };
}

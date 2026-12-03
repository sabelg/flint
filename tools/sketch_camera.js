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

  return {
    setView, rayAt,
    setMemory(value) { memory = value; },
    imports: { flint_pointer_ray: pointerRay },
  };
}

// Shared WebGL2 path from tools/flint_splats.js at 6ca069f.
const vertex = `#version 300 es
    precision highp float;
    precision highp int;
    layout(location=0) in vec2 corner;
    layout(location=1) in uint id;
    uniform highp sampler2D properties;
    uniform highp sampler2D harmonics;
    uniform bool directional;
    uniform int width;
    uniform vec2 clipping;
    vec3 harmonic(int coefficient) {
      int t=int(id)*4+coefficient;
      return texelFetch(harmonics,ivec2(t%width,t/width),0).rgb;
    }
    uniform vec3 eye, right, up, forward;
    uniform vec2 viewport;
    uniform vec2 focal, principalOffset;
    out vec2 offset;
    out vec4 color;
    vec4 readProperty(int n) {
      int t = int(id)*4+n;
      return texelFetch(properties, ivec2(t%width,t/width),0);
    }
    void main() {
      vec3 delta = readProperty(0).xyz - eye;
      vec3 p = vec3(dot(delta,right),dot(delta,up),dot(delta,forward));
      if (p.z < (clipping.x>0.?clipping.x:.03)) {
        gl_Position=vec4(2.,2.,0.,1.);
        color=vec4(0.); offset=vec2(0.); return;
      }
      vec4 a=readProperty(1), b=readProperty(2);
      mat3 cov = mat3(a.x,a.y,a.z, a.y,a.w,b.x, a.z,b.x,b.y);
      // Limit the perspective derivative outside the padded frustum. Otherwise
      // a near-plane splat far off screen can cover the entire image.
      vec2 slope=clamp(p.xy/p.z,(-0.65*viewport-principalOffset)/focal,
                                (0.65*viewport-principalOffset)/focal);
      vec3 jx=focal.x/p.z*(right-slope.x*forward);
      vec3 jy=focal.y/p.z*(up-slope.y*forward);
      float xx=dot(jx,cov*jx)+.3, yy=dot(jy,cov*jy)+.3, xy=dot(jx,cov*jy);
      float mid=(xx+yy)*.5;
      float d=length(vec2((xx-yy)*.5,xy));
      vec2 principal=abs(xy)>1e-7 ? normalize(vec2(xy,mid+d-xx)) :
        (xx>=yy ? vec2(1.,0.) : vec2(0.,1.));
      vec2 major=principal*sqrt(max(.01,mid+d));
      vec2 minor=vec2(-principal.y,principal.x)*sqrt(max(.01,mid-d));
      color=readProperty(3);
      if (directional) {
        vec3 dir=normalize(delta);
        color.rgb=clamp(harmonic(0)+0.488602512*(-dir.y*harmonic(1)+dir.z*harmonic(2)-dir.x*harmonic(3)),0.,1.);
      }
      float radius=sqrt(max(0.,2.*log(max(1.,255.*color.a))));
      offset=corner*min(3.33,radius);
      vec2 pixel=principalOffset+focal*p.xy/p.z+major*offset.x+minor*offset.y;
      float z=clipping.y>clipping.x?(clipping.y+clipping.x-2.*clipping.y*clipping.x/p.z)/(clipping.y-clipping.x):0.;
      gl_Position=vec4(2.*pixel/viewport,z,1.);
    }`;
const fragment = `#version 300 es
    precision highp float;
    in vec2 offset;
    in vec4 color;
    out vec4 outColor;
    void main() {
      float a=min(.99,color.a*exp(-.5*dot(offset,offset)));
      if (a<1./255.) discard;
      outColor=vec4(color.rgb,a);
    }`;

function unpack(buffer, center, scale, maxWidth) {
  if (!buffer.byteLength || buffer.byteLength % 32)
    throw Error("Incomplete splat data");
  const count = buffer.byteLength / 32,
    width = Math.min(maxWidth, count * 4);
  const height = Math.ceil((count * 4) / width);
  if (height > maxWidth) throw Error("Texture limit exceeded");
  const properties = new Float32Array(width * height * 4),
    positions = new Float32Array(count * 3);
  const floats = new Float32Array(buffer),
    bytes = new Uint8Array(buffer);
  for (let i = 0; i < count; i++) {
    const p = i * 8,
      v = i * 16,
      b = i * 32;
    for (let k = 0; k < 3; k++) {
      const x = (floats[p + k] - center[k]) * scale;
      if (!Number.isFinite(x)) throw Error("Invalid Gaussian position");
      properties[v + k] = positions[3 * i + k] = x;
    }
    let w = bytes[b + 28] - 128,
      x = bytes[b + 29] - 128,
      y = bytes[b + 30] - 128,
      z = bytes[b + 31] - 128;
    const q = Math.hypot(w, x, y, z);
    if (!q) throw Error("Invalid Gaussian rotation");
    w /= q;
    x /= q;
    y /= q;
    z /= q;
    // Columns of the local-to-world rotation, scaled by each principal radius.
    const ax = floats[p + 3] * scale,
      ay = floats[p + 4] * scale,
      az = floats[p + 5] * scale;
    const ux = (1 - 2 * (y * y + z * z)) * ax,
      uy = 2 * (x * y + w * z) * ax,
      uz = 2 * (x * z - w * y) * ax;
    const vx = 2 * (x * y - w * z) * ay,
      vy = (1 - 2 * (x * x + z * z)) * ay,
      vz = 2 * (y * z + w * x) * ay;
    const wx = 2 * (x * z + w * y) * az,
      wy = 2 * (y * z - w * x) * az,
      wz = (1 - 2 * (x * x + y * y)) * az;
    properties[v + 4] = ux * ux + vx * vx + wx * wx;
    properties[v + 5] = ux * uy + vx * vy + wx * wy;
    properties[v + 6] = ux * uz + vx * vz + wx * wz;
    properties[v + 7] = uy * uy + vy * vy + wy * wy;
    properties[v + 8] = uy * uz + vy * vz + wy * wz;
    properties[v + 9] = uz * uz + vz * vz + wz * wz;
    for (let k = 0; k < 4; k++)
      properties[v + 12 + k] = bytes[b + 24 + k] / 255;
  }
  return { properties, positions, width, height, count };
}

// Apply an absolute bind-to-world affine transform (column-major, in display units).
// Packing the full symmetric covariance also preserves shear and nonuniform scale.
function poseRange(bind, properties, positions, first, count, matrix) {
  if (
    !Number.isInteger(first) ||
    !Number.isInteger(count) ||
    first < 0 ||
    count < 1 ||
    first + count > positions.length / 3 ||
    matrix?.length !== 16 ||
    !Array.from(matrix).every(Number.isFinite) ||
    matrix[3] !== 0 ||
    matrix[7] !== 0 ||
    matrix[11] !== 0 ||
    matrix[15] !== 1
  )
    throw new RangeError("Invalid Gaussian component or affine matrix");
  const pairs = [
    [0, 0],
    [0, 1],
    [0, 2],
    [1, 1],
    [1, 2],
    [2, 2],
  ];
  const index = [
    [4, 5, 6],
    [5, 7, 8],
    [6, 8, 9],
  ];
  for (let i = first; i < first + count; i++) {
    const v = i * 16;
    for (let k = 0; k < 3; k++)
      positions[3 * i + k] = properties[v + k] =
        matrix[12 + k] +
        matrix[k] * bind[v] +
        matrix[4 + k] * bind[v + 1] +
        matrix[8 + k] * bind[v + 2];
    for (let k = 0; k < 6; k++) {
      const [r, c] = pairs[k];
      let value = 0;
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++)
          value +=
            matrix[a * 4 + r] * bind[v + index[a][b]] * matrix[b * 4 + c];
      properties[v + 4 + k] = value;
    }
  }
}

function depthSorter(positions) {
  const count = positions.length / 3,
    order = new Uint32Array(count),
    depths = new Float32Array(count);
  const bins = new Uint16Array(count),
    offsets = new Uint32Array(65536);
  return (forward) => {
    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < count; i++) {
      const p = i * 3,
        d =
          positions[p] * forward[0] +
          positions[p + 1] * forward[1] +
          positions[p + 2] * forward[2];
      depths[i] = d;
      min = Math.min(d, min);
      max = Math.max(d, max);
    }
    const factor = 65535 / Math.max(1e-6, max - min);
    offsets.fill(0);
    for (let i = 0; i < count; i++) {
      const bin = Math.min(
        65535,
        Math.max(0, Math.floor((max - depths[i]) * factor)),
      );
      bins[i] = bin;
      offsets[bin]++;
    }
    let start = 0;
    for (let i = 0; i < offsets.length; i++) {
      const n = offsets[i];
      offsets[i] = start;
      start += n;
    }
    for (let i = 0; i < count; i++) order[offsets[bins[i]]++] = i;
    return order;
  };
}
// Render after opaque meshes in the same depth buffer. Three owns the GL state.
export function shared(T, buffer, maxTextureSize) {
  const { properties, positions, width, height, count } = unpack(
    buffer,
    [0, 0, 0],
    1,
    maxTextureSize,
  );
  const tex = new T.DataTexture(
    properties,
    width,
    height,
    T.RGBAFormat,
    T.FloatType,
  );
  tex.needsUpdate = true;
  const geometry = new T.InstancedBufferGeometry();
  geometry.setAttribute(
    "corner",
    new T.Float32BufferAttribute([-1, -1, 1, -1, -1, 1, 1, 1], 2),
  );
  geometry.setIndex([0, 1, 2, 2, 1, 3]);
  const ids = new T.InstancedBufferAttribute(new Uint32Array(count), 1);
  ids.gpuType = T.IntType;
  geometry.setAttribute("id", ids);
  geometry.instanceCount = count;
  const uniforms = {
    properties: { value: tex },
    harmonics: { value: tex },
    directional: { value: false },
    width: { value: width },
  };
  for (const n of ["clipping", "focal", "principalOffset", "viewport"])
    uniforms[n] = { value: new T.Vector2() };
  for (const n of ["eye", "forward", "right", "up"])
    uniforms[n] = { value: new T.Vector3() };
  const material = new T.RawShaderMaterial({
    glslVersion: T.GLSL3,
    vertexShader: vertex.replace("#version 300 es", ""),
    fragmentShader: fragment.replace("#version 300 es", ""),
    uniforms,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: T.DoubleSide,
  });
  material.forceSinglePass = true;
  const mesh = new T.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 10;
  const sort = depthSorter(positions);
  let last = "",
    bind;
  function update(camera, canvas) {
    camera.updateMatrixWorld();
    camera.getWorldDirection(uniforms.forward.value);
    uniforms.eye.value.copy(camera.position);
    uniforms.right.value.setFromMatrixColumn(camera.matrixWorld, 0);
    uniforms.up.value.setFromMatrixColumn(camera.matrixWorld, 1);
    uniforms.viewport.value.set(canvas.width, canvas.height);
    const focal =
      (canvas.height / (2 * Math.tan((camera.fov * Math.PI) / 360))) *
      camera.zoom;
    uniforms.focal.value.set(focal, focal);
    uniforms.clipping.value.set(camera.near, camera.far);
    const direction = uniforms.forward.value.toArray(),
      key = direction.join(",");
    if (key !== last) {
      ids.array.set(sort(direction));
      ids.needsUpdate = true;
      last = key;
    }
  }
  return {
    mesh,
    update,
    setComponentTransform(first, length, matrix) {
      bind ||= properties.slice();
      poseRange(bind, properties, positions, first, length, matrix);
      tex.needsUpdate = true;
      last = "";
    },
    dispose() {
      geometry.dispose();
      material.dispose();
      tex.dispose();
    },
  };
}

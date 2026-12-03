// One orthographic depth map for the captured sun. Allocate on first use.
function createFlintShadows(gl, shader) {
  const size = 1024;
  const matrix = new Float32Array(16), center = [0, 0, 0];
  let extent = 1, strength = 0, pass, depth, target, uniforms;

  function initialize() {
    const vertex = shader(gl.VERTEX_SHADER, `#version 300 es
      layout(location=0) in vec3 position;
      layout(location=2) in vec2 uv;
      layout(location=3) in vec4 vertexColor;
      uniform mat4 model, lightMatrix;
      out vec2 texcoord;
      out float alpha;
      void main(){
        texcoord=uv; alpha=vertexColor.a;
        gl_Position=lightMatrix*model*vec4(position,1.);
      }`);
    const fragment = shader(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec2 texcoord; in float alpha;
      uniform sampler2D albedo;
      uniform vec2 uvScale, opacityCutoff;
      void main(){
        if(opacityCutoff.y>0. && texture(albedo,texcoord*uvScale).a*alpha*opacityCutoff.x<opacityCutoff.y) discard;
      }`);
    pass = gl.createProgram();
    gl.attachShader(pass, vertex);
    gl.attachShader(pass, fragment);
    gl.linkProgram(pass);
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    if (!gl.getProgramParameter(pass, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(pass));
    uniforms = Object.fromEntries(["model", "lightMatrix", "albedo", "uvScale", "opacityCutoff"]
      .map(name => [name, gl.getUniformLocation(pass, name)]));
    depth = gl.createTexture();
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, depth);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    target = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) throw Error("The browser could not create the sun shadow map.");
  }

  function setMatrix(sun) {
    const length = Math.hypot(...sun);
    if (!(length > 0)) return false;
    const [x,y,z] = sun.map(n => n / length);
    // Use the alternate up axis for a sun directly above the scene.
    const right = Math.abs(y) < 0.99 ? [z, 0, -x] : [0, -z, y];
    const r = Math.hypot(...right);
    const rx = right[0]/r, ry = right[1]/r, rz = right[2]/r;
    const up = [y*rz-z*ry, z*rx-x*rz, x*ry-y*rx];
    const axes = [[rx, ry, rz], up, [-x, -y, -z]];
    axes.forEach((axis, i) => {
      for (let j = 0; j < 3; j++) matrix[4*j+i] = axis[j] / extent;
      matrix[12+i] = -(axis[0]*center[0] + axis[1]*center[1] + axis[2]*center[2]) / extent;
    });
    matrix[15] = 1;
    return true;
  }

  function render(sun, draws, meshes, textures, mainProgram, width, height) {
    if (!setMatrix(sun)) return;
    gl.useProgram(pass);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.viewport(0, 0, size, size);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    gl.uniformMatrix4fv(uniforms.lightMatrix, false, matrix);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(uniforms.albedo, 0);
    for (const draw of draws) {
      if (draw.blend) continue;
      gl.uniformMatrix4fv(uniforms.model, false, draw.matrix);
      gl.uniform2fv(uniforms.uvScale, draw.uvScale);
      gl.uniform2f(uniforms.opacityCutoff, draw.surface[2], draw.surface[3]);
      gl.bindTexture(gl.TEXTURE_2D, textures[draw.maps[0]]);
      const mesh = meshes[draw.id];
      gl.bindVertexArray(mesh.vao);
      if (mesh.indices) gl.drawElements(gl.TRIANGLES, mesh.indices, gl.UNSIGNED_INT, 0);
      else gl.drawArrays(gl.TRIANGLES, 0, mesh.vertices);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.useProgram(mainProgram);
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, depth);
  }

  return {
    matrix, render,
    restore() { pass = null; if (strength > 0) initialize(); },
    get enabled() { return strength > 0; },
    get strength() { return strength; },
    imports: {
      flint_set_sun_shadow(x, y, z, halfExtent, value) {
        if (![x,y,z,halfExtent,value].every(Number.isFinite) || halfExtent <= 0) return 0;
        strength = Math.max(0, Math.min(1, value));
        center[0] = x; center[1] = y; center[2] = z;
        extent = halfExtent;
        if (strength > 0 && !pass) initialize();
        return 1;
      },
    },
  };
}

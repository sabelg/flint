// ── Shaders ─────────────────────────────────────────────────────────────────

const packers = {
  f32: (view, at, v) => view.setFloat32(at, v, true),
  i32: (view, at, v) => view.setInt32(at, v, true),
  u32: (view, at, v) => view.setUint32(at, v, true),
};

// Bytes of a uniform struct. `values` holds a number, or an array for a vector, for each field by name.
export function packUniforms(shader, name, values) {
  const { size, fields } = shader.uniforms[name];
  const view = new DataView(new ArrayBuffer(size));
  for (const [field, value] of Object.entries(values)) {
    if (!fields[field]) throw new Error(`Uniform ${name} has no field ${field}`);
    const [type, offset] = fields[field];
    const [, count, scalar] = type.match(/^vec([234])<(\w+)>$/) || [null, "1", type];
    const pack = packers[scalar];
    if (!pack) throw new Error(`${name}.${field}: set ${type} fields through your own buffer`);
    const list = count === "1" ? [value] : value;
    if (list.length !== Number(count)) throw new Error(`${name}.${field} needs ${count} numbers`);
    list.forEach((v, i) => pack(view, offset + i * 4, v));
  }
  return view.buffer;
}

export function createUniformBuffer(device, shader, name) {
  return device.createBuffer({ size: shader.uniforms[name].size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
}

export function writeUniforms(device, buffer, shader, name, values) {
  device.queue.writeBuffer(buffer, 0, packUniforms(shader, name, values));
}

// Pipeline for a shader with @vertex and @fragment. `options` adds to or replaces the descriptor.
export function createRenderPipeline(device, shader, format, { target = {}, ...options } = {}) {
  const module = device.createShaderModule({ code: shader.wgsl });
  return device.createRenderPipelineAsync({
    layout: "auto",
    vertex: { module, entryPoint: shader.entries.vertex },
    fragment: { module, entryPoint: shader.entries.fragment, targets: [{ format, ...target }] },
    ...options,
  });
}

export function createComputePipeline(device, shader) {
  const module = device.createShaderModule({ code: shader.wgsl });
  return device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: shader.entries.compute } });
}

// Bind group from buffers, texture views and samplers by their names in the shader
export function createBindGroup(device, pipeline, shader, resources, group = 0) {
  const entries = Object.entries(resources).map(([name, resource]) => {
    if (!shader.bindings[name]) throw new Error(`The shader has no binding ${name}`);
    return { binding: shader.bindings[name][1], resource: resource instanceof GPUBuffer ? { buffer: resource } : resource };
  });
  return device.createBindGroup({ layout: pipeline.getBindGroupLayout(group), entries });
}

// ── WASM ────────────────────────────────────────────────────────────────────

const math = {
  ...Object.fromEntries(Object.getOwnPropertyNames(Math).filter((k) => typeof Math[k] === "function").map((k) => [k, Math[k]])),
  fabs: Math.abs,
  fmin: Math.min,
  fmax: Math.max,
  fmod: (a, b) => a % b,
  fma: (a, b, c) => a * b + c,
  exp2: (x) => 2 ** x,
  copysign: (a, b) => (b < 0 || Object.is(b, -0) ? -Math.abs(a) : Math.abs(a)),
  round: (x) => Math.sign(x) * Math.floor(Math.abs(x) + 0.5),
  rint: (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x)),
};

// Loads app.wasm. The result has the functions of app.mojo and these helpers for its memory.
export async function load(url = new URL("./app.wasm", import.meta.url)) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const module = await WebAssembly.compile(await response.arrayBuffer());
  const env = {};
  for (const { name } of WebAssembly.Module.imports(module)) env[name] = math[name] || math[name.replace(/f$/, "")];
  const { memory, flint_heap_alloc, flint_heap_free, ...functions } = new WebAssembly.Instance(module, { env }).exports;
  return {
    ...functions,
    memory,
    alloc: flint_heap_alloc, // bytes -> address
    free: flint_heap_free,
    // Views of `length` numbers at an address. Ask again after each call: memory can move when it grows.
    f32: (address, length) => new Float32Array(memory.buffer, address, length),
    i32: (address, length) => new Int32Array(memory.buffer, address, length),
    u32: (address, length) => new Uint32Array(memory.buffer, address, length),
    u8: (address, length) => new Uint8Array(memory.buffer, address, length),
  };
}

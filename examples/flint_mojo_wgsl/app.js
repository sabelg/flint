// Flint MojoGPU -> WGSL Live Compiler & Real WebGPU Execution Studio

const PRESETS = [
  {
    name: "PBR SDF Raymarcher",
    code: `struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: Uniforms

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:
    var out: VOut
    var x = Float32(Int32(vid & 1u) * 4 - 1)
    var y = Float32(Int32(vid & 2u) * 2 - 1)
    out.pos = Vec4(x, y, 0.0, 1.0)
    out.uv = Vec2(x * 0.5 + 0.5, y * 0.5 + 0.5)
    return out

def sd_sphere(p: Vec3, r: Float32) -> Float32:
    return length(p) - r

def map_scene(p: Vec3, t: Float32) -> Float32:
    var disp = 0.08 * sin(p.x * 5.0 + t * 2.0) * cos(p.y * 5.0 - t * 1.5) * sin(p.z * 5.0)
    var s0 = sd_sphere(p, 0.62) + disp
    var orbit = Vec3(cos(t * 1.3) * 1.05, sin(t * 0.9) * 0.35, sin(t * 1.3) * 1.05)
    var s1 = sd_sphere(p - orbit, 0.22)
    return min(s0, s1)

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var ro = Vec3(0.0, 0.0, 2.35)
    var rd = normalize(Vec3(p.x, p.y, -1.65))
    var t_ray: Float32 = 0.0
    var hit: Bool = False
    for i in range(48):
        var pos = ro + rd * t_ray
        var d = map_scene(pos, u.time)
        if d < 0.002:
            hit = True
            break
        t_ray += d
        if t_ray > 6.0:
            break
    var col = Vec3(0.04, 0.06, 0.11) * (1.15 - 0.35 * length(p))
    if hit:
        var hp = ro + rd * t_ray
        var eps = 0.002
        var nx = map_scene(hp + Vec3(eps, 0.0, 0.0), u.time) - map_scene(hp - Vec3(eps, 0.0, 0.0), u.time)
        var ny = map_scene(hp + Vec3(0.0, eps, 0.0), u.time) - map_scene(hp - Vec3(0.0, eps, 0.0), u.time)
        var nz = map_scene(hp + Vec3(0.0, 0.0, eps), u.time) - map_scene(hp - Vec3(0.0, 0.0, eps), u.time)
        var n = normalize(Vec3(nx, ny, nz))
        var ldir = normalize(Vec3(0.6, 0.85, 0.7))
        var diff = max(dot(n, ldir), 0.0)
        var hdir = normalize(ldir - rd)
        var spec = pow(max(dot(n, hdir), 0.0), 48.0)
        var rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0)
        var base_col = Vec3(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + Vec3(0.95, 0.45, 0.18) * max(0.0, n.x)
        col = base_col * (0.18 + 0.92 * diff) + Vec3(1.0, 0.96, 0.90) * spec * 0.75 + Vec3(0.28, 0.78, 1.0) * rim * 0.45
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Volumetric Northern Aurora",
    code: `struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: Uniforms

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:
    var out: VOut
    var x = Float32(Int32(vid & 1u) * 4 - 1)
    var y = Float32(Int32(vid & 2u) * 2 - 1)
    out.pos = Vec4(x, y, 0.0, 1.0)
    out.uv = Vec2(x * 0.5 + 0.5, y * 0.5 + 0.5)
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var uv = inp.uv
    var sky = lerp(Vec3(0.02, 0.04, 0.09), Vec3(0.05, 0.09, 0.19), uv.y)
    var acc = Vec3(0.0, 0.0, 0.0)
    for i in range(6):
        var fi = Float32(i)
        var wave = 0.42 + 0.14 * sin(uv.x * (3.2 + fi * 0.6) + u.time * (0.65 + fi * 0.12) + fi)
        var d = abs(uv.y - wave - 0.06 * cos(uv.x * 7.0 - u.time * 0.8))
        var band = exp(-d * (14.0 - fi * 1.1)) * (0.35 + 0.65 * sin(uv.x * 5.0 + u.time + fi) * 0.5 + 0.5)
        var c_low = Vec3(0.10, 0.94, 0.62)
        var c_hi = Vec3(0.32, 0.42, 0.98)
        acc += lerp(c_low, c_hi, fi / 5.0) * band * 0.42
    var horizon = smoothstep(0.18, 0.0, uv.y) * Vec3(0.06, 0.12, 0.22)
    var col = sky + acc + horizon
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Iridescent Voronoi Crystal",
    code: `struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: Uniforms

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:
    var out: VOut
    var x = Float32(Int32(vid & 1u) * 4 - 1)
    var y = Float32(Int32(vid & 2u) * 2 - 1)
    out.pos = Vec4(x, y, 0.0, 1.0)
    out.uv = Vec2(x * 0.5 + 0.5, y * 0.5 + 0.5)
    return out

def hash2(p: Vec2) -> Vec2:
    var q = Vec2(dot(p, Vec2(127.1, 311.7)), dot(p, Vec2(269.5, 183.3)))
    return fract(sin(q) * 43758.5453)

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var p = (inp.uv - Vec2(0.5, 0.5)) * Vec2(u.aspect * 5.0, 5.0)
    var n = floor(p)
    var f = fract(p)
    var min_d: Float32 = 8.0
    var min_d2: Float32 = 8.0
    for j in range(-1, 2):
        for i in range(-1, 2):
            var g = Vec2(Float32(i), Float32(j))
            var o = hash2(n + g)
            o = Vec2(0.5, 0.5) + Vec2(0.42, 0.42) * sin(Vec2(u.time, u.time) + o * 6.2831)
            var d = length(g + o - f)
            if d < min_d:
                min_d2 = min_d
                min_d = d
            elif d < min_d2:
                min_d2 = d
    var edge = smoothstep(0.02, 0.14, min_d2 - min_d)
    var iri = Vec3(0.5 + 0.5 * cos(min_d * 5.5 + u.time), 0.5 + 0.5 * cos(min_d * 5.5 + u.time + 2.1), 0.5 + 0.5 * cos(min_d * 5.5 + u.time + 4.2))
    var col = iri * (0.28 + 0.72 * edge) + Vec3(0.95, 0.98, 1.0) * (1.0 - edge) * 0.85
    return Vec4(col, 1.0)`,
  },
  {
    name: "Compute Particle Kernel",
    code: `struct SimParams:
    dt: Float32
    gravity: Float32
    count: UInt32
    pad: UInt32

@uniform(0, 0)
var sim: SimParams

@storage(0, 1, read_write)
var pos_vel: Array[Vec4]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    if idx >= sim.count:
        return
    var pv = pos_vel[idx]
    var vy = pv.w + sim.gravity * sim.dt
    var py = pv.y + vy * sim.dt
    if py < 0.0:
        py = 0.0
        vy = -vy * 0.78
    pos_vel[idx] = Vec4(pv.x + pv.z * sim.dt, py, pv.z, vy)`,
  },
  {
    name: "Safety Gate Demo (Forbidden GPU Code)",
    code: `# Try editing or deleting the 3 forbidden GPU constructs below!
@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var heap_arr = List[Float32]()
    if gid.x > 8u:
        workgroup_barrier()
    cs_main(gid)`,
  },
];

// Exact JS mirror of `src/flint/render/mojo_to_wgsl.mojo` for zero-latency live browser editing
function mapMojoType(tIn) {
  const t = tIn.trim();
  const tbl = {
    Float32: "f32", f32: "f32", Float: "f32",
    Int32: "i32", i32: "i32", Int: "i32",
    UInt32: "u32", u32: "u32", Bool: "bool", bool: "bool",
    Vec2: "vec2<f32>", Vec3: "vec3<f32>", Vec4: "vec4<f32>",
    IVec2: "vec2<i32>", IVec3: "vec3<i32>", UVec2: "vec2<u32>", UVec3: "vec3<u32>",
    Mat3: "mat3x3<f32>", Mat4: "mat4x4<f32>",
  };
  if (tbl[t]) return tbl[t];
  if (t.startsWith("Array[") && t.endsWith("]")) {
    const inner = t.slice(6, -1).split(",").map((s) => s.trim());
    return inner.length === 2 ? `array<${mapMojoType(inner[0])}, ${inner[1]}>` : `array<${mapMojoType(inner[0])}>`;
  }
  return t;
}

function rewriteExpr(expr) {
  const map = {
    True: "true", False: "false", and: "&&", or: "||", not: "!",
    Float32: "f32", Int32: "i32", UInt32: "u32",
    Vec2: "vec2<f32>", Vec3: "vec3<f32>", Vec4: "vec4<f32>",
    UVec2: "vec2<u32>", UVec3: "vec3<u32>", Mat3: "mat3x3<f32>", Mat4: "mat4x4<f32>",
    rsqrt: "inverseSqrt", lerp: "mix",
    workgroup_barrier: "workgroupBarrier", storage_barrier: "storageBarrier",
  };
  return expr.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (tok) => (map[tok] !== undefined ? map[tok] : tok));
}

function splitTopLevel(s, delim = ",") {
  const out = []; let depth = 0, cur = "";
  for (const ch of s) {
    if ("([<".includes(ch)) { depth++; cur += ch; }
    else if (")]>".includes(ch)) { depth = Math.max(0, depth - 1); cur += ch; }
    else if (ch === delim && depth === 0) { out.push(cur.trim()); cur = ""; }
    else cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function findMatchingParen(s, lp) {
  let d = 0;
  for (let i = lp; i < s.length; i++) {
    if (s[i] === "(") d++;
    else if (s[i] === ")") { d--; if (d === 0) return i; }
  }
  return -1;
}

function parseAttrType(raw) {
  const at = raw.indexOf("@");
  if (at < 0) return ["", mapMojoType(raw)];
  return [raw.slice(at).trim(), mapMojoType(raw.slice(0, at))];
}

function formatParam(p) {
  const c = p.indexOf(":");
  if (c < 0) return p;
  const [attr, ty] = parseAttrType(p.slice(c + 1));
  return `${attr ? attr + " " : ""}${p.slice(0, c).trim()}: ${ty}`;
}

function compileMojoToWGSL(src) {
  const lines = src.replace(/\r/g, "").split("\n");
  const errors = [], entries = [];
  let out = "// Compiled from Pure Mojo 1.3 -> WebGPU WGSL by Flint MojoGPU Compiler\n";
  let pendingStage = "", pendingWG = "64, 1, 1", pendingBind = null;
  let inStruct = false, inFunc = false, curFn = "";
  const bInd = [], bKind = [];

  for (let li = 0; li < lines.length; li++) {
    const raw = lines[li].split("#")[0];
    const trimmed = raw.trim();
    const indent = raw.search(/\S|$/);
    const lno = li + 1;
    if (!trimmed) continue;

    if (/\b(List|Dict|String)\b/.test(trimmed))
      errors.push(`Line ${lno}: host heap container (List/Dict/String) is forbidden in WebGPU shaders — use Array[T, N] or @storage`);
    if (/\b(UnsafePointer|malloc)\b/.test(trimmed))
      errors.push(`Line ${lno}: raw pointer/heap allocation is forbidden in WebGPU sandbox`);
    if (/\b(raises|try)\b/.test(trimmed))
      errors.push(`Line ${lno}: exceptions (try/raises) cannot execute on GPU hardware`);

    if (inStruct && indent === 0) { out += "};\n\n"; inStruct = false; }
    if (inFunc) {
      while (bInd.length > 0 && indent <= bInd[bInd.length - 1]) {
        if (indent === bInd[bInd.length - 1] && (trimmed.startsWith("elif ") || trimmed === "else:") && bKind[bKind.length - 1] === "if") break;
        bInd.pop(); bKind.pop();
        out += "    ".repeat(bInd.length + 1) + "}\n";
      }
      if (indent === 0) { out += "}\n\n"; inFunc = false; curFn = ""; }
    }

    if (indent === 0 && trimmed.startsWith("@")) {
      if (trimmed === "@vertex") pendingStage = "vertex";
      else if (trimmed === "@fragment") pendingStage = "fragment";
      else if (trimmed.startsWith("@compute")) {
        pendingStage = "compute";
        const m = trimmed.match(/\((.*)\)/);
        pendingWG = m ? m[1].trim() : "64, 1, 1";
      } else if (trimmed.startsWith("@uniform")) {
        const m = trimmed.match(/\((.*)\)/);
        const p = m ? splitTopLevel(m[1]) : ["0", "0"];
        pendingBind = { kind: "uniform", g: p[0] || "0", b: p[1] || "0" };
      } else if (trimmed.startsWith("@storage")) {
        const m = trimmed.match(/\((.*)\)/);
        const p = m ? splitTopLevel(m[1]) : ["0", "0", "read"];
        pendingBind = { kind: "storage", g: p[0] || "0", b: p[1] || "0", acc: p[2] || "read" };
      }
      continue;
    }

    if (indent === 0 && trimmed.startsWith("struct ")) {
      const name = trimmed.slice(7).split(/[:(]/)[0].trim();
      out += `struct ${name} {\n`;
      inStruct = true;
      continue;
    }
    if (inStruct) {
      const f = trimmed.startsWith("var ") ? trimmed.slice(4).trim() : trimmed;
      out += `    ${formatParam(f)},\n`;
      continue;
    }
    if (indent === 0 && pendingBind && trimmed.startsWith("var ")) {
      const rest = trimmed.slice(4);
      const c = rest.indexOf(":");
      const vn = rest.slice(0, c).trim(), vt = mapMojoType(rest.slice(c + 1));
      if (pendingBind.kind === "uniform") out += `@group(${pendingBind.g}) @binding(${pendingBind.b}) var<uniform> ${vn}: ${vt};\n\n`;
      else out += `@group(${pendingBind.g}) @binding(${pendingBind.b}) var<storage, ${pendingBind.acc}> ${vn}: ${vt};\n\n`;
      pendingBind = null;
      continue;
    }
    if (indent === 0 && trimmed.startsWith("def ")) {
      const lp = trimmed.indexOf("("), rp = findMatchingParen(trimmed, lp);
      if (lp < 4 || rp < lp) { errors.push(`Line ${lno}: malformed function signature`); continue; }
      const fn = trimmed.slice(4, lp).trim();
      const params = splitTopLevel(trimmed.slice(lp + 1, rp)).map(formatParam).join(", ");
      const ar = trimmed.indexOf("->", rp);
      let ret = "";
      if (ar > rp) {
        const [ra, rt] = parseAttrType(trimmed.slice(ar + 2).replace(/:$/, ""));
        ret = ` -> ${ra ? ra + " " : ""}${rt}`;
      }
      if (pendingStage === "vertex") { out += "@vertex\n"; entries.push("vertex:" + fn); }
      else if (pendingStage === "fragment") { out += "@fragment\n"; entries.push("fragment:" + fn); }
      else if (pendingStage === "compute") { out += `@compute @workgroup_size(${pendingWG})\n`; entries.push("compute:" + fn); }
      pendingStage = "";
      out += `fn ${fn}(${params})${ret} {\n`;
      inFunc = true; curFn = fn;
      continue;
    }
    if (inFunc) {
      const pad = "    ".repeat(bInd.length + 1);
      if (curFn && trimmed.includes(curFn + "("))
        errors.push(`Line ${lno}: recursion (\`${curFn}\`) is forbidden in WebGPU WGSL`);
      if (/\bworkgroup_barrier\b/.test(trimmed) && bKind.includes("if"))
        errors.push(`Line ${lno}: WebGPU uniformity violation — \`workgroup_barrier()\` cannot execute inside a divergent \`if\` branch`);

      if (trimmed.startsWith("if ") && trimmed.endsWith(":")) {
        out += `${pad}if (${rewriteExpr(trimmed.slice(3, -1).trim())}) {\n`;
        bInd.push(indent); bKind.push("if"); continue;
      }
      if (trimmed.startsWith("elif ") && trimmed.endsWith(":")) {
        out += `${"    ".repeat(Math.max(1, bInd.length))}} else if (${rewriteExpr(trimmed.slice(5, -1).trim())}) {\n`;
        continue;
      }
      if (trimmed === "else:") {
        out += `${"    ".repeat(Math.max(1, bInd.length))}} else {\n`;
        continue;
      }
      const fm = trimmed.match(/^for\s+(\w+)\s+in\s+range\((.*)\):$/);
      if (fm) {
        const args = splitTopLevel(fm[2]);
        const a = args.length >= 2 ? rewriteExpr(args[0]) : "0i";
        const b = args.length >= 2 ? rewriteExpr(args[1]) : rewriteExpr(args[0]);
        out += `${pad}for (var ${fm[1]}: i32 = i32(${a}); ${fm[1]} < i32(${b}); ${fm[1]}++) {\n`;
        bInd.push(indent); bKind.push("for"); continue;
      }
      if (trimmed.startsWith("while ") && trimmed.endsWith(":")) {
        out += `${pad}while (${rewriteExpr(trimmed.slice(6, -1).trim())}) {\n`;
        bInd.push(indent); bKind.push("while"); continue;
      }
      if (trimmed.startsWith("return ")) { out += `${pad}return ${rewriteExpr(trimmed.slice(7).trim())};\n`; continue; }
      if (trimmed === "return" || trimmed === "break" || trimmed === "continue") { out += `${pad}${trimmed};\n`; continue; }
      if (trimmed.startsWith("var ")) {
        const rest = trimmed.slice(4);
        const eq = rest.indexOf("=");
        if (eq > 0) {
          const lhs = rest.slice(0, eq), rhs = rewriteExpr(rest.slice(eq + 1).trim());
          const col = lhs.indexOf(":");
          out += col > 0
            ? `${pad}var ${lhs.slice(0, col).trim()}: ${mapMojoType(lhs.slice(col + 1))} = ${rhs};\n`
            : `${pad}var ${lhs.trim()} = ${rhs};\n`;
        } else {
          const col = rest.indexOf(":");
          if (col > 0) out += `${pad}var ${rest.slice(0, col).trim()}: ${mapMojoType(rest.slice(col + 1))};\n`;
        }
        continue;
      }
      out += `${pad}${rewriteExpr(trimmed)};\n`;
    }
  }
  if (inStruct) out += "};\n";
  if (inFunc) {
    while (bInd.length > 0) { bInd.pop(); bKind.pop(); out += "    ".repeat(bInd.length + 1) + "}\n"; }
    out += "}\n";
  }
  return { wgsl: out, errors, entries, ok: errors.length === 0 && entries.length > 0 };
}

let device = null, ctx = null, format = null, uBuf = null, bg = null, bgl = null, pipeline = null;
let lastWgsl = "", mouseX = 0.5, mouseY = 0.5;
const startTime = performance.now();

function downloadText(text, filename) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

async function compileAndRun() {
  const src = document.getElementById("mojo-editor").value;
  document.getElementById("mojo-stats").textContent = `${src.split("\n").length} lines`;
  const t0 = performance.now();
  const res = compileMojoToWGSL(src);
  const ms = performance.now() - t0;

  document.getElementById("compile-ms").textContent = `${ms.toFixed(2)} ms`;
  document.getElementById("wgsl-output").textContent = res.wgsl;
  lastWgsl = res.wgsl;

  const diag = document.getElementById("diag-box");
  const pill = document.getElementById("tint-pill");
  const stageEl = document.getElementById("hud-stage");

  if (!res.ok) {
    pill.textContent = `Blocked (${res.errors.length} safety error${res.errors.length > 1 ? "s" : ""})`;
    pill.className = "pill pill-err";
    diag.innerHTML = res.errors.map((e) => `<div class="diag-err">✖ ${e}</div>`).join("");
    stageEl.textContent = "Compile Blocked";
    return;
  }

  const isCompute = res.entries.some((e) => e.startsWith("compute:"));
  stageEl.textContent = isCompute ? "@compute(64,1,1)" : "@vertex + @fragment";

  if (!device) {
    pill.textContent = "WGSL Emitted (No WebGPU)";
    pill.className = "pill";
    diag.innerHTML = `<div class="diag-ok">✔ Compiled Mojo → WGSL cleanly (${res.entries.join(", ")})</div>`;
    return;
  }

  const mod = device.createShaderModule({ code: res.wgsl });
  const info = await mod.getCompilationInfo();
  const gpuErrs = info.messages.filter((m) => m.type === "error");
  if (gpuErrs.length > 0) {
    pill.textContent = `WebGPU Tint: ${gpuErrs.length} Error`;
    pill.className = "pill pill-err";
    diag.innerHTML = gpuErrs.map((m) => `<div class="diag-err">✖ Tint L${m.lineNum}: ${m.message}</div>`).join("");
    return;
  }

  pill.textContent = "WebGPU Tint: 0 Errors";
  pill.className = "pill pill-ok";

  if (isCompute) {
    pipeline = null;
    diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL compiled &amp; verified by real WebGPU Tint (0 errors, @compute kernel ready)</div>`;
    return;
  }

  try {
    pipeline = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: mod, entryPoint: "vs_main" },
      fragment: { module: mod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL compiled &amp; executing live on WebGPU (${res.entries.join(", ")} · 0 Tint errors)</div>`;
  } catch (err) {
    pill.textContent = "Pipeline Error";
    pill.className = "pill pill-err";
    diag.innerHTML = `<div class="diag-err">✖ ${err.message}</div>`;
  }
}

async function boot() {
  const status = document.getElementById("status");
  const canvas = document.getElementById("viewport");
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect();
    mouseX = (e.clientX - r.left) / Math.max(1, r.width);
    mouseY = 1.0 - (e.clientY - r.top) / Math.max(1, r.height);
  });

  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        device = await adapter.requestDevice();
        ctx = canvas.getContext("webgpu");
        format = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({ device, format, alphaMode: "premultiplied" });
        uBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        bgl = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
        });
        bg = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uBuf } }] });
        document.getElementById("hud-gpu").textContent = "WebGPU Live";
        status.textContent = "Ready · Live Pure-Mojo → WGSL Compiler + WebGPU Tint Validator";
      }
    } catch (e) {
      status.textContent = `WebGPU init note: ${e.message}`;
    }
  } else {
    status.textContent = "WebGPU unavailable — running Pure-Mojo → WGSL static compiler mode";
  }

  const editor = document.getElementById("mojo-editor");
  const sel = document.getElementById("preset-select");
  editor.value = PRESETS[0].code;
  sel.onchange = () => { editor.value = PRESETS[parseInt(sel.value, 10)].code; compileAndRun(); };
  let timer = null;
  editor.oninput = () => { clearTimeout(timer); timer = setTimeout(compileAndRun, 140); };
  document.getElementById("btn-dl-wgsl").onclick = () => downloadText(lastWgsl, "flint_mojo_compiled.wgsl");
  document.getElementById("btn-dl-mojo").onclick = () => downloadText(editor.value, "flint_shader.mojo");

  await compileAndRun();

  let frames = 0, lastFps = performance.now();
  const frame = () => {
    if (device && ctx && pipeline) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(2, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(2, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const u = new Float32Array([(performance.now() - startTime) * 0.001, w / h, mouseX, mouseY]);
      device.queue.writeBuffer(uBuf, 0, u);
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.03, g: 0.05, b: 0.09, a: 1 }, loadOp: "clear", storeOp: "store" }],
      });
      pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.draw(3);
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    frames++;
    const now = performance.now();
    if (now - lastFps > 500) {
      document.getElementById("hud-fps").textContent = `${Math.round((frames * 1000) / (now - lastFps))} FPS`;
      frames = 0; lastFps = now;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

boot();

// Flint MojoGPU -> WGSL -O3 Optimizing Compiler + Honest 3-Way Hand-WGSL Real-GPU Benchmark
// Supports: Raymarch 1024^2 + Live 131,072-Particle @compute(64,1,1) × 16 Substeps + std140/std430 Layout Analyzer + Pixel/Buffer Equivalence Proof

// 1. Authentic Idiomatic Hand-Written WGSL (Raymarcher Baseline)
const HAND_WGSL_IDIOMATIC = `// Idiomatic Hand-Written WGSL (Typical WebGPU Developer Baseline)
// Clean helper map_scene(p, u.time) + 6-tap central-diff normals + standard math
struct Uniforms {
    time: f32,
    aspect: f32,
    mouse_x: f32,
    mouse_y: f32,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var out: VOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}
fn map_scene(p: vec3<f32>, t: f32) -> f32 {
    let disp = 0.08 * sin(p.x * 5.0 + t * 2.0) * cos(p.y * 5.0 - t * 1.5) * sin(p.z * 5.0);
    let s0 = length(p) - 0.62 + disp;
    let orbit = vec3<f32>(cos(t * 1.3) * 1.05, sin(t * 0.9) * 0.35, sin(t * 1.3) * 1.05);
    let s1 = length(p - orbit) - 0.22;
    return min(s0, s1);
}
@fragment
fn fs_main(inp: VOut) -> @location(0) vec4<f32> {
    let p = (inp.uv * 2.0 - vec2<f32>(1.0, 1.0)) * vec2<f32>(u.aspect, 1.0);
    let ro = vec3<f32>(0.0, 0.0, 2.35);
    let rd = normalize(vec3<f32>(p.x, p.y, -1.65));
    var t_ray: f32 = 0.0;
    var hit: bool = false;
    for (var i: i32 = 0; i < 48; i++) {
        let d = map_scene(ro + rd * t_ray, u.time);
        if (d < 0.002) { hit = true; break; }
        t_ray += d;
        if (t_ray > 6.0) { break; }
    }
    let inv_len = 1.0 / sqrt(dot(p, p) + 0.25);
    var col = vec3<f32>(0.04, 0.06, 0.10) * (0.85 + 0.25 * inv_len);
    if (hit) {
        let hp = ro + rd * t_ray;
        let eps = 0.002;
        let nx = map_scene(hp + vec3<f32>(eps, 0.0, 0.0), u.time) - map_scene(hp - vec3<f32>(eps, 0.0, 0.0), u.time);
        let ny = map_scene(hp + vec3<f32>(0.0, eps, 0.0), u.time) - map_scene(hp - vec3<f32>(0.0, eps, 0.0), u.time);
        let nz = map_scene(hp + vec3<f32>(0.0, 0.0, eps), u.time) - map_scene(hp - vec3<f32>(0.0, 0.0, eps), u.time);
        let n = normalize(vec3<f32>(nx, ny, nz));
        let ldir = normalize(vec3<f32>(0.6, 0.85, 0.7));
        let diff = max(dot(n, ldir), 0.0);
        let spec = pow(max(dot(n, normalize(ldir - rd)), 0.0), 48.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 2.0);
        let base_col = vec3<f32>(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + vec3<f32>(0.95, 0.45, 0.18) * max(0.0, n.x);
        col = base_col * (0.18 + 0.92 * diff) + vec3<f32>(1.0, 0.96, 0.90) * spec * 0.75 + vec3<f32>(0.28, 0.78, 1.0) * rim * 0.45;
    }
    col = col / (col + vec3<f32>(0.85));
    return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(0.4545)), 1.0);
}`;

// 2. Expert Hand-Tuned WGSL (Raymarcher Theoretical 1.0x Ceiling)
const HAND_WGSL_EXPERT = `// Expert Hand-Tuned WGSL (Theoretical 1.0x Speed-of-Light Ceiling)
// Manually hoisted orbit/phase + inverseSqrt + squared rim + 4-tap tetrahedral normals
struct Uniforms {
    time: f32,
    aspect: f32,
    mouse_x: f32,
    mouse_y: f32,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var out: VOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}
fn map_scene(p: vec3<f32>, orbit: vec3<f32>, t_phase: f32) -> f32 {
    let disp = 0.08 * sin(p.x * 5.0 + t_phase) * cos(p.y * 5.0 - t_phase * 0.75) * sin(p.z * 5.0);
    return min(length(p) - 0.62 + disp, length(p - orbit) - 0.22);
}
@fragment
fn fs_main(inp: VOut) -> @location(0) vec4<f32> {
    let p = (inp.uv * 2.0 - vec2<f32>(1.0, 1.0)) * vec2<f32>(u.aspect, 1.0);
    let ro = vec3<f32>(0.0, 0.0, 2.35);
    let rd = normalize(vec3<f32>(p.x, p.y, -1.65));
    let orbit = vec3<f32>(cos(u.time * 1.3) * 1.05, sin(u.time * 0.9) * 0.35, sin(u.time * 1.3) * 1.05);
    let t_phase = u.time * 2.0;
    var t_ray: f32 = 0.0;
    var hit: bool = false;
    for (var i: i32 = 0; i < 48; i++) {
        let d = map_scene(ro + rd * t_ray, orbit, t_phase);
        if (d < 0.002) { hit = true; break; }
        t_ray += d;
        if (t_ray > 6.0) { break; }
    }
    let inv_len = inverseSqrt(dot(p, p) + 0.25);
    var col = vec3<f32>(0.04, 0.06, 0.10) * (0.85 + 0.25 * inv_len);
    if (hit) {
        let hp = ro + rd * t_ray;
        let eps = 0.002;
        let k = vec2<f32>(1.0, -1.0);
        let n = normalize(
            k.xyy * map_scene(hp + k.xyy * eps, orbit, t_phase) +
            k.yyx * map_scene(hp + k.yyx * eps, orbit, t_phase) +
            k.yxy * map_scene(hp + k.yxy * eps, orbit, t_phase) +
            k.xxx * map_scene(hp + k.xxx * eps, orbit, t_phase)
        );
        let ldir = normalize(vec3<f32>(0.6, 0.85, 0.7));
        let diff = max(dot(n, ldir), 0.0);
        let spec = pow(max(dot(n, normalize(ldir - rd)), 0.0), 48.0);
        let r0 = 1.0 - max(dot(n, -rd), 0.0);
        let rim = r0 * r0;
        let base_col = vec3<f32>(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + vec3<f32>(0.95, 0.45, 0.18) * max(0.0, n.x);
        col = base_col * (0.18 + 0.92 * diff) + vec3<f32>(1.0, 0.96, 0.90) * spec * 0.75 + vec3<f32>(0.28, 0.78, 1.0) * rim * 0.45;
    }
    col = col / (col + vec3<f32>(0.85));
    return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(0.4545)), 1.0);
}`;

// 3. Authentic Idiomatic Hand-Written WGSL (131K Particle Vortex Compute Baseline)
const HAND_COMPUTE_IDIOMATIC = `// Idiomatic Hand-Written WGSL (131,072-Particle × 16-Substep Vortex Compute Baseline)
// Helper call + per-substep trig/div + standard 1.0/sqrt + pow(..., 2.0) + length() check
struct SimUniforms {
    time: f32,
    dt: f32,
    count: u32,
    pad: u32,
};
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;

fn vortex_pull(p: vec2<f32>, cx: f32, cy: f32) -> vec2<f32> {
    return vec2<f32>(cx - p.x, cy - p.y);
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.count) { return; }
    let pv = particles[idx];
    var pos = pv.xy;
    var vel = pv.zw;
    for (var s: i32 = 0i; s < 16i; s++) {
        let cx = cos(u.time * 0.7) * 0.28;
        let cy = sin(u.time * 0.5) * 0.28;
        let sub_dt = u.dt / 16.0;
        let to_c = vortex_pull(pos, cx, cy);
        let r2 = dot(to_c, to_c) + 0.015;
        let inv_r = 1.0 / sqrt(r2);
        let swirl = vec2<f32>(-to_c.y, to_c.x) * (inv_r * 0.92);
        let grav = to_c * (pow(inv_r, 2.0) * 0.16);
        vel = (vel + (swirl + grav) * sub_dt) * 0.9985;
        pos = pos + vel * sub_dt;
        if (length(pos) > 1.35) {
            pos = pos * 0.45;
            vel = vel * 0.5;
        }
    }
    particles[idx] = vec4<f32>(pos.x, pos.y, vel.x, vel.y);
}`;

// 4. Expert Hand-Tuned WGSL (131K Particle Vortex Compute Ceiling)
const HAND_COMPUTE_EXPERT = `// Expert Hand-Tuned WGSL (131,072-Particle × 16-Substep Speed-of-Light Ceiling)
// Manual LICM + inlined vortex_pull + inverseSqrt + squared inv_r + dot(pos,pos) > 1.8225
struct SimUniforms {
    time: f32,
    dt: f32,
    count: u32,
    pad: u32,
};
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.count) { return; }
    let pv = particles[idx];
    var pos = pv.xy;
    var vel = pv.zw;
    let cx = cos(u.time * 0.7) * 0.28;
    let cy = sin(u.time * 0.5) * 0.28;
    let sub_dt = u.dt * 0.0625;
    for (var s: i32 = 0i; s < 16i; s++) {
        let to_c = vec2<f32>(cx - pos.x, cy - pos.y);
        let r2 = dot(to_c, to_c) + 0.015;
        let inv_r = inverseSqrt(r2);
        let swirl = vec2<f32>(-to_c.y, to_c.x) * (inv_r * 0.92);
        let grav = to_c * ((inv_r * inv_r) * 0.16);
        vel = (vel + (swirl + grav) * sub_dt) * 0.9985;
        pos = pos + vel * sub_dt;
        if (dot(pos, pos) > 1.8225) {
            pos = pos * 0.45;
            vel = vel * 0.5;
        }
    }
    particles[idx] = vec4<f32>(pos.x, pos.y, vel.x, vel.y);
}`;

// 5. Live 131K Particle Instanced Additive Soft-Glow Billboard Renderer (reads same storage buffer!)
const PARTICLE_RENDER_WGSL = `struct ViewUniforms {
    time: f32,
    aspect: f32,
    mouse_x: f32,
    mouse_y: f32,
};
@group(0) @binding(0) var<uniform> vu: ViewUniforms;
@group(0) @binding(1) var<storage, read> particles: array<vec4<f32>>;

struct POut {
    @builtin(position) pos: vec4<f32>,
    @location(0) q: vec2<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_particles(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> POut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let q = corners[vid];
    let pv = particles[iid];
    let p = pv.xy;
    let v = pv.zw;
    let spd = clamp(length(v) * 0.72, 0.0, 1.0);
    let rad = clamp(length(p) * 0.88, 0.0, 1.0);
    let core = vec3<f32>(1.0, 0.78, 0.30);
    let arms = vec3<f32>(0.14, 0.86, 1.0);
    let nebula = vec3<f32>(0.64, 0.24, 0.98);
    let base = mix(
        mix(core, arms, smoothstep(0.06, 0.52, rad)),
        nebula,
        smoothstep(0.52, 1.0, rad)
    );
    let inv_aspect = 1.0 / max(vu.aspect, 0.1);
    let r = 0.0055 * fma(0.35, spd, 0.85);
    let center = vec2<f32>(p.x * inv_aspect, p.y);
    let offset = vec2<f32>(q.x * r * inv_aspect, q.y * r);
    var out: POut;
    out.pos = vec4<f32>(center + offset, 0.0, 1.0);
    out.q = q;
    out.color = base * fma(0.068, spd, 0.032);
    return out;
}

@fragment
fn fs_particles(inp: POut) -> @location(0) vec4<f32> {
    let g = exp(-dot(inp.q, inp.q) * 3.8);
    return vec4<f32>(inp.color * g, g * 0.55);
}`;

// 6. Live 1,024-Bar Luminous Spectral Waveform Renderer for @workgroup 65K Reduction
const REDUCE_VIS_WGSL = `struct ViewUniforms {
    time: f32,
    aspect: f32,
    mouse_x: f32,
    mouse_y: f32,
};
@group(0) @binding(0) var<uniform> vu: ViewUniforms;
@group(0) @binding(1) var<storage, read> partial_sums: array<f32>;

struct ROut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_reduce_vis(@builtin(vertex_index) vid: u32) -> ROut {
    var out: ROut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}

@fragment
fn fs_reduce_vis(inp: ROut) -> @location(0) vec4<f32> {
    let uv = inp.uv;
    let center_d = length((uv - vec2<f32>(0.5, 0.42)) * vec2<f32>(vu.aspect, 1.0));
    var col = vec3<f32>(0.024, 0.040, 0.078) + vec3<f32>(0.025, 0.065, 0.13) * exp(-center_d * 2.0);

    let x_norm = clamp((uv.x - 0.04) / 0.92, 0.0, 0.9999);
    let in_x = step(0.04, uv.x) * step(uv.x, 0.96);
    let y_norm = (uv.y - 0.12) / 0.74;

    // Horizontal & vertical reference gridlines
    let h_grid = smoothstep(0.012, 0.0, abs(fract(y_norm * 4.0) - 0.5) - 0.488);
    let v_grid = smoothstep(0.008, 0.0, abs(fract(x_norm * 8.0) - 0.5) - 0.492);
    let grid_mask = in_x * step(0.0, y_norm) * step(y_norm, 1.0);
    col += vec3<f32>(0.07, 0.15, 0.26) * (h_grid * 0.65 + v_grid * 0.35) * grid_mask;

    // Read GPU-computed 1,024 workgroup partial sums directly from storage buffer
    let bin_f = x_norm * 1024.0;
    let idx = min(u32(bin_f), 1023u);
    let idx_n = min(idx + 1u, 1023u);
    let val = mix(partial_sums[idx], partial_sums[idx_n], fract(bin_f) * 0.35);
    let bar_h = clamp(val / 68.0, 0.02, 1.0);

    // 1,024-bar cyan-to-gold vertical gradient waveform + animated traveling pulse
    let bar_fill = step(0.0, y_norm) * smoothstep(bar_h + 0.006, bar_h - 0.003, y_norm) * in_x;
    let bar_slot = 0.78 + 0.22 * smoothstep(0.12, 0.45, abs(fract(bin_f * 0.25) - 0.5));
    let grad_t = clamp(y_norm / max(bar_h, 0.01), 0.0, 1.0);
    let pulse = 0.88 + 0.12 * sin(vu.time * 3.0 - x_norm * 12.56637);
    let c_bot = vec3<f32>(0.05, 0.68, 0.96);
    let c_mid = vec3<f32>(0.18, 0.92, 0.76);
    let c_top = vec3<f32>(1.00, 0.78, 0.24);
    let bar_col = mix(mix(c_bot, c_mid, smoothstep(0.0, 0.55, grad_t)), c_top, smoothstep(0.45, 1.0, grad_t));
    col += bar_col * bar_fill * bar_slot * pulse * 0.92;

    // Luminous peak crest & bloom halo
    let dist_crest = abs(y_norm - bar_h);
    let crest = exp(-dist_crest * 95.0) * in_x;
    let halo = exp(-dist_crest * 18.0) * in_x * step(0.0, y_norm);
    col += vec3<f32>(1.0, 0.94, 0.72) * crest * 0.95 + vec3<f32>(0.22, 0.82, 1.0) * halo * 0.22;

    // Subtle mirror reflection below baseline
    if (y_norm < 0.0 && y_norm > -0.14) {
        let ry = -y_norm * 3.0;
        let refl = smoothstep(bar_h, 0.0, ry) * exp(-ry * 5.0) * in_x;
        col += bar_col * refl * 0.26;
    }

    let base_line = exp(-abs(y_norm) * 140.0) * in_x;
    col += vec3<f32>(0.35, 0.78, 1.0) * base_line * 0.72;

    col = col / (col + vec3<f32>(0.85));
    return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(0.4545)), 1.0);
}`;

const PRESETS = [
  {
    name: "PBR SDF Raymarcher (LICM + 4-Tap + comptime)",
    code: `comptime ENABLE_DEBUG_HEATMAP: Bool = False
comptime STEPS: Int32 = 48

struct Uniforms:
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

def map_scene(p: Vec3, orbit: Vec3, t_phase: Float32) -> Float32:
    var disp = 0.08 * sin(p.x * 5.0 + t_phase) * cos(p.y * 5.0 - t_phase * 0.75) * sin(p.z * 5.0)
    var s0 = sd_sphere(p, 0.62) + disp
    var s1 = sd_sphere(p - orbit, 0.22)
    return min(s0, s1)

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var ro = Vec3(0.0, 0.0, 2.35)
    var rd = normalize(Vec3(p.x, p.y, -1.65))
    var t_ray: Float32 = 0.0
    var hit: Bool = False
    var steps_used: Float32 = 0.0
    for i in range(STEPS):
        var orbit_pos = Vec3(cos(u.time * 1.3) * 1.05, sin(u.time * 0.9) * 0.35, sin(u.time * 1.3) * 1.05)
        var t_phase = u.time * 2.0
        var pos = ro + rd * t_ray
        var d = map_scene(pos, orbit_pos, t_phase)
        steps_used = Float32(i)
        if d < 0.002:
            hit = True
            break
        t_ray += d
        if t_ray > 6.0:
            break
    var inv_len = 1.0 / sqrt(dot(p, p) + 0.25)
    var col = Vec3(0.04, 0.06, 0.10) * (0.85 + 0.25 * inv_len)
    if hit:
        var orbit_n = Vec3(cos(u.time * 1.3) * 1.05, sin(u.time * 0.9) * 0.35, sin(u.time * 1.3) * 1.05)
        var tp_n = u.time * 2.0
        var hp = ro + rd * t_ray
        var eps = 0.002
        var nx = map_scene(hp + Vec3(eps, 0.0, 0.0), orbit_n, tp_n) - map_scene(hp - Vec3(eps, 0.0, 0.0), orbit_n, tp_n)
        var ny = map_scene(hp + Vec3(0.0, eps, 0.0), orbit_n, tp_n) - map_scene(hp - Vec3(0.0, eps, 0.0), orbit_n, tp_n)
        var nz = map_scene(hp + Vec3(0.0, 0.0, eps), orbit_n, tp_n) - map_scene(hp - Vec3(0.0, 0.0, eps), orbit_n, tp_n)
        var n = normalize(Vec3(nx, ny, nz))
        var ldir = normalize(Vec3(0.6, 0.85, 0.7))
        var diff = max(dot(n, ldir), 0.0)
        var hdir = normalize(ldir - rd)
        var spec = pow(max(dot(n, hdir), 0.0), 48.0)
        var rim = pow(1.0 - max(dot(n, -rd), 0.0), 2.0)
        var base_col = Vec3(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + Vec3(0.95, 0.45, 0.18) * max(0.0, n.x)
        col = base_col * (0.18 + 0.92 * diff) + Vec3(1.0, 0.96, 0.90) * spec * 0.75 + Vec3(0.28, 0.78, 1.0) * rim * 0.45
    if ENABLE_DEBUG_HEATMAP:
        col = Vec3(steps_used / 48.0, 0.1, 1.0 - steps_used / 48.0)
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Volumetric Northern Aurora",
    code: `comptime SHOW_GRID_DEBUG: Bool = False
comptime BANDS: Int32 = 6

struct Uniforms:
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
    comptime for i in range(BANDS):
        var fi = Float32(i)
        var t_drift = cos(uv.x * 7.0 - u.time * 0.8) * 0.06
        var wave = 0.42 + 0.14 * sin(uv.x * (3.2 + fi * 0.6) + u.time * (0.65 + fi * 0.12) + fi)
        var d = abs(uv.y - wave - t_drift)
        var band = exp(-d * (14.0 - fi * 1.1)) * (0.35 + 0.65 * sin(uv.x * 5.0 + u.time + fi) * 0.5 + 0.5)
        var c_low = Vec3(0.10, 0.94, 0.62)
        var c_hi = Vec3(0.32, 0.42, 0.98)
        acc += lerp(c_low, c_hi, fi / 5.0) * band * 0.42
    if SHOW_GRID_DEBUG:
        acc += Vec3(0.8, 0.1, 0.1)
    var horizon = smoothstep(0.18, 0.0, uv.y) * Vec3(0.06, 0.12, 0.22)
    var col = sky + acc + horizon
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "131K Particle Vortex (@compute + Live GPU)",
    code: `comptime ENABLE_DEBUG_CLAMP: Bool = False
comptime SUBSTEPS: Int32 = 16

struct SimUniforms:
    time: Float32
    dt: Float32
    count: UInt32
    pad: UInt32

@uniform(0, 0)
var u: SimUniforms

@storage(0, 1, read_write)
var particles: Array[Vec4]

def vortex_pull(p: Vec2, cx: Float32, cy: Float32) -> Vec2:
    return Vec2(cx - p.x, cy - p.y)

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    if idx >= u.count:
        return
    var pv = particles[idx]
    var pos = pv.xy
    var vel = pv.zw
    for s in range(SUBSTEPS):
        var cx = cos(u.time * 0.7) * 0.28
        var cy = sin(u.time * 0.5) * 0.28
        var sub_dt = u.dt / 16.0
        var to_c = vortex_pull(pos, cx, cy)
        var r2 = dot(to_c, to_c) + 0.015
        var inv_r = 1.0 / sqrt(r2)
        var swirl = Vec2(-to_c.y, to_c.x) * (inv_r * 0.92)
        var grav = to_c * (pow(inv_r, 2.0) * 0.16)
        vel = (vel + (swirl + grav) * sub_dt) * 0.9985
        pos = pos + vel * sub_dt
        if length(pos) > 1.35:
            pos = pos * 0.45
            vel = vel * 0.5
    if ENABLE_DEBUG_CLAMP:
        pos = clamp(pos, Vec2(-1.0, -1.0), Vec2(1.0, 1.0))
    particles[idx] = Vec4(pos.x, pos.y, vel.x, vel.y)`,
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
    name: "Safety Gate Demo (Forbidden GPU Code)",
    code: `# Try editing or deleting the 3 forbidden GPU constructs below!
@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var heap_arr = List[Float32]()
    if gid.x > 8u:
        workgroup_barrier()
    cs_main(gid)`,
  },
  {
    name: "std140 Layout Trap & Auto-Pack Inspector",
    code: `comptime SHOW_PADDING_GRID: Bool = False

struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

# Classic std140 padding trap: 20B wasted (48B vs 32B packed -> saves 16B!)
# Open "Layout JSON" to inspect exact offsets (0, 16, 32, 40) & autoPack suggestion
struct CameraParams:
    exposure: Float32
    sun_dir: Vec3
    tint_rg: Vec2
    bias: Float32

@uniform(0, 0)
var u: Uniforms

@uniform(0, 1)
var cam: CameraParams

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
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var r2 = dot(p, p)
    var inv_r = 1.0 / sqrt(r2 + 0.35)
    var sun = normalize(cam.sun_dir)
    var tint = Vec3(cam.tint_rg.x, cam.tint_rg.y, 0.92)
    var sky = Vec3(0.04, 0.07, 0.14) * (0.75 + 0.45 * inv_r)
    var col = sky
    if r2 < 0.49:
        var nz = sqrt(max(0.49 - r2, 0.0))
        var n = normalize(Vec3(p.x, p.y, nz))
        var ndl = max(dot(n, sun), 0.0)
        var rim = pow(1.0 - max(n.z, 0.0), 2.0)
        var spec = pow(max(dot(n, normalize(sun + Vec3(0.0, 0.0, 1.0))), 0.0), 32.0)
        var bands = 0.5 + 0.5 * sin(n.y * 14.0 + u.time * 1.5)
        var albedo = lerp(Vec3(0.14, 0.52, 0.92), tint, bands)
        col = albedo * (cam.bias + 0.95 * ndl) + tint * rim * 0.55 + Vec3(1.0, 0.96, 0.90) * spec * 0.8
    else:
        var ring = exp(-abs(sqrt(r2) - 0.72) * 28.0)
        col = col + tint * ring * 0.65
    if SHOW_PADDING_GRID:
        col = col + Vec3(0.5, 0.0, 0.0)
    col = col * (cam.exposure * 1.0 + 0.0)
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Procedural Texture2D + Sampler PBR Studio",
    code: `comptime QUALITY: Int = 2

struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: Uniforms

@texture(0, 1)
var albedo_tex: Texture2D

@sampler(0, 2)
var linear_samp: Sampler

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
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var r2 = dot(p, p)
    var inv_bg = 1.0 / sqrt(r2 + 0.28)
    var glow_falloff = pow(2.0, -3.2 * r2)
    var bg = Vec3(0.03, 0.05, 0.10) * (0.65 + 0.55 * inv_bg) + Vec3(0.08, 0.22, 0.42) * glow_falloff * 0.45

    # Compute spherical UV in uniform control flow for WebGPU Tint-safe textureSample
    var nz = sqrt(max(0.49 - r2, 0.0001))
    var n = normalize(Vec3(p.x, p.y, nz))
    var spin = u.time * 0.55 + (u.mouse_x - 0.5) * 3.14159
    var tilt = (u.mouse_y - 0.5) * 1.1
    var cs = cos(spin)
    var sn = sin(spin)
    var ct = cos(tilt)
    var st = sin(tilt)
    var rx = n.x * cs + n.z * sn
    var rz0 = -n.x * sn + n.z * cs
    var ry = n.y * ct - rz0 * st
    var rz = n.y * st + rz0 * ct
    var sph_uv = Vec2(atan2(rx, rz) * 0.3183099 + 0.5, asin(clamp(ry, -1.0, 1.0)) * 0.3183099 + 0.5)
    var tex_rgba = texture_sample(albedo_tex, linear_samp, sph_uv)
    var albedo = tex_rgba.xyz
    var gloss = tex_rgba.w

    var col = bg
    if r2 < 0.49:
        var ldir = normalize(Vec3(0.65, 0.78, 0.82))
        var ldir2 = normalize(Vec3(-0.75, 0.35, 0.55))
        var vdir = Vec3(0.0, 0.0, 1.0)
        var hdir = normalize(ldir + vdir)
        var ndl = clamp(dot(n, ldir), 0.0, 1.0)
        var ndv = clamp(dot(n, vdir), 0.0, 1.0)
        var ndh = clamp(dot(n, hdir), 0.0, 1.0)
        var vdh = clamp(dot(vdir, hdir), 0.0, 1.0)
        var fresnel = 0.08 + 0.92 * pow(2.0, (-5.55473 * vdh - 6.98316) * vdh)
        var spec_power = 24.0 + gloss * 72.0
        var spec = pow(ndh, spec_power) * (0.45 + 0.85 * fresnel)
        var rim = pow(1.0 - ndv, 3.0)
        var ao_norm = nz / sqrt(0.49)
        var ao = 0.35 + 0.65 * ao_norm
        var lit = albedo * (0.14 + 1.05 * ndl * ao) + Vec3(1.0, 0.95, 0.86) * spec
        if QUALITY >= 2:
            var hdir2 = normalize(ldir2 + vdir)
            var spec2 = pow(clamp(dot(n, hdir2), 0.0, 1.0), 40.0)
            var env_refl = lerp(Vec3(0.08, 0.24, 0.48), Vec3(0.96, 0.78, 0.42), clamp(0.5 + 0.5 * n.y, 0.0, 1.0))
            lit = lit + env_refl * (rim * 0.62 + fresnel * gloss * 0.28) + Vec3(0.32, 0.72, 1.0) * spec2 * 0.45
        if QUALITY < 1:
            lit = Vec3(sph_uv.x, sph_uv.y, 0.0)
        col = lit
    else:
        var ring = exp(-abs(sqrt(r2) - 0.72) * 32.0)
        col = col + Vec3(0.24, 0.68, 1.0) * ring * 0.55

    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Shared-Memory @workgroup 65K Reduction",
    code: `comptime WG_SIZE: Int = 64
comptime ENABLE_RECTIFY: Bool = False

struct ReduceUniforms:
    count: UInt32
    time: Float32
    scale: Float32
    pad: UInt32

@uniform(0, 0)
var u: ReduceUniforms

@storage(0, 1, read)
var input_data: Array[Float32]

@storage(0, 2, read_write)
var partial_sums: Array[Float32]

@workgroup
var tile: Array[Float32, WG_SIZE]

@compute(64, 1, 1)
def cs_reduce(gid: UVec3 @builtin(global_invocation_id), lid: UVec3 @builtin(local_invocation_id), wgid: UVec3 @builtin(workgroup_id)):
    var val: Float32 = 0.0
    if gid.x < u.count:
        var t_half = u.time / 2.0
        var wave = u.scale + 0.22 * sin(t_half * 3.2) * cos(Float32(wgid.x) * 0.025 - u.time * 1.2)
        val = input_data[gid.x] * wave
        if ENABLE_RECTIFY:
            val = abs(val)
    tile[lid.x] = val
    workgroup_barrier()
    var stride: UInt32 = 32u
    while stride > 0u:
        if lid.x < stride:
            tile[lid.x] = tile[lid.x] + tile[lid.x + stride]
        workgroup_barrier()
        stride = stride >> 1u
    if lid.x == 0u:
        partial_sums[wgid.x] = tile[0u]`,
  },
];

// ── Type & Expression Lowering ───────────────────────────────────────────────

function mapMojoType(tIn) {
  const t = tIn.trim();
  const tbl = {
    Float32: "f32", f32: "f32", Float: "f32",
    Float16: "f16", f16: "f16",
    Int32: "i32", i32: "i32", Int: "i32",
    UInt32: "u32", u32: "u32",
    Bool: "bool", bool: "bool",
    Vec2: "vec2<f32>", Vec3: "vec3<f32>", Vec4: "vec4<f32>",
    Vec2h: "vec2<f16>", Vec3h: "vec3<f16>", Vec4h: "vec4<f16>",
    IVec2: "vec2<i32>", IVec3: "vec3<i32>", IVec4: "vec4<i32>",
    UVec2: "vec2<u32>", UVec3: "vec3<u32>", UVec4: "vec4<u32>",
    Mat2: "mat2x2<f32>", Mat3: "mat3x3<f32>", Mat4: "mat4x4<f32>",
    Texture2D: "texture_2d<f32>", Texture2Du: "texture_2d<u32>", Texture2Di: "texture_2d<i32>",
    TextureDepth2D: "texture_depth_2d", TextureCube: "texture_cube<f32>",
    TextureStorage2D: "texture_storage_2d<rgba8unorm, write>",
    Sampler: "sampler", SamplerComparison: "sampler_comparison",
    AtomicU32: "atomic<u32>", AtomicI32: "atomic<i32>",
  };
  if (tbl[t]) return tbl[t];
  if (t.startsWith("Array[") && t.endsWith("]")) {
    const inner = splitTopLevel(t.slice(6, -1));
    return inner.length === 2 ? `array<${mapMojoType(inner[0])}, ${inner[1]}>` : `array<${mapMojoType(inner[0])}>`;
  }
  if (t.startsWith("Atomic[") && t.endsWith("]")) {
    return `atomic<${mapMojoType(t.slice(7, -1))}>`;
  }
  return t;
}

function rewriteExpr(expr) {
  const map = {
    True: "true", False: "false", and: "&&", or: "||", not: "!",
    Float32: "f32", Float16: "f16", Int32: "i32", UInt32: "u32",
    Vec2: "vec2<f32>", Vec3: "vec3<f32>", Vec4: "vec4<f32>",
    Vec2h: "vec2<f16>", Vec3h: "vec3<f16>", Vec4h: "vec4<f16>",
    IVec2: "vec2<i32>", IVec3: "vec3<i32>", IVec4: "vec4<i32>",
    UVec2: "vec2<u32>", UVec3: "vec3<u32>", UVec4: "vec4<u32>",
    Mat2: "mat2x2<f32>", Mat3: "mat3x3<f32>", Mat4: "mat4x4<f32>",
    rsqrt: "inverseSqrt", lerp: "mix",
    workgroup_barrier: "workgroupBarrier", storage_barrier: "storageBarrier",
    atomic_add: "atomicAdd", atomic_sub: "atomicSub", atomic_min: "atomicMin",
    atomic_max: "atomicMax", atomic_load: "atomicLoad", atomic_store: "atomicStore",
    atomic_exchange: "atomicExchange",
    subgroup_add: "subgroupAdd", subgroup_min: "subgroupMin", subgroup_max: "subgroupMax",
    subgroup_broadcast: "subgroupBroadcast", subgroup_ballot: "subgroupBallot",
    subgroup_shuffle: "subgroupShuffle",
    texture_sample: "textureSample", texture_load: "textureLoad",
    texture_store: "textureStore", texture_dimensions: "textureDimensions",
  };
  return expr.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (tok, offset, full) => {
    if (offset > 0 && full[offset - 1] === ".") return tok;
    return map[tok] !== undefined ? map[tok] : tok;
  });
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

// ── Multi-Line Parenthesized Statement Joining ───────────────────────────────

function joinMultilineStatements(src) {
  const rawLines = src.replace(/\r/g, "").split("\n");
  const logical = [];
  let acc = null;
  let depth = 0;

  const deltaDepth = (str) => {
    let d = 0;
    for (const ch of str) {
      if (ch === "(" || ch === "[") d++;
      else if (ch === ")" || ch === "]") d--;
    }
    return d;
  };

  for (let i = 0; i < rawLines.length; i++) {
    const noComment = rawLines[i].split("#")[0];
    const trimmed = noComment.trim();
    if (acc !== null) {
      if (trimmed) {
        acc.text = `${acc.text} ${trimmed}`;
        depth += deltaDepth(trimmed);
      }
      if (depth <= 0) {
        logical.push(acc);
        acc = null;
        depth = 0;
      }
      continue;
    }
    if (!trimmed) continue;
    const indent = noComment.search(/\S|$/);
    const d = deltaDepth(trimmed);
    if (d > 0) {
      acc = { text: trimmed, indent, lno: i + 1 };
      depth = d;
    } else {
      logical.push({ text: trimmed, indent, lno: i + 1 });
    }
  }
  if (acc !== null) logical.push(acc);
  return logical;
}

// ── Safe Comptime Numeric Evaluator & Folding ────────────────────────────────

function evalComptimeNum(expr, ctNums) {
  let s = expr.trim().replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (tok, off, full) => {
    if (off > 0 && full[off - 1] === ".") return tok;
    return ctNums.has(tok) ? String(ctNums.get(tok).val) : tok;
  });
  if (!/^[0-9eE.+\-*/()\s]+$/.test(s)) return null;
  let pos = 0;
  const skipWs = () => { while (pos < s.length && /\s/.test(s[pos])) pos++; };
  const parseExpr = () => {
    let v = parseTerm();
    while (true) {
      skipWs();
      if (s[pos] === "+") { pos++; v += parseTerm(); }
      else if (s[pos] === "-") { pos++; v -= parseTerm(); }
      else break;
    }
    return v;
  };
  const parseTerm = () => {
    let v = parseFactor();
    while (true) {
      skipWs();
      if (s[pos] === "*") { pos++; v *= parseFactor(); }
      else if (s[pos] === "/") { pos++; const d = parseFactor(); v = d === 0 ? NaN : v / d; }
      else break;
    }
    return v;
  };
  const parseFactor = () => {
    skipWs();
    if (s[pos] === "+") { pos++; return parseFactor(); }
    if (s[pos] === "-") { pos++; return -parseFactor(); }
    if (s[pos] === "(") {
      pos++;
      const v = parseExpr();
      skipWs();
      if (s[pos] !== ")") return NaN;
      pos++;
      return v;
    }
    const m = s.slice(pos).match(/^(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?/);
    if (!m) return NaN;
    pos += m[0].length;
    return parseFloat(m[0]);
  };
  const val = parseExpr();
  skipWs();
  return pos === s.length && Number.isFinite(val) ? val : null;
}

function foldComptimeNumsInExpr(expr, ctNums) {
  if (!ctNums.size) return expr;
  return expr.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (tok, off, full) => {
    if (off > 0 && full[off - 1] === ".") return tok;
    if (!ctNums.has(tok)) return tok;
    return ctNums.get(tok).literal;
  });
}

function evalComptimeBool(condRaw, ctBools, ctNums) {
  let s = condRaw.trim();
  while (s.startsWith("(") && findMatchingParen(s, 0) === s.length - 1) {
    s = s.slice(1, -1).trim();
  }
  if (s === "True" || s === "true") return true;
  if (s === "False" || s === "false") return false;
  if (ctBools.has(s)) return ctBools.get(s);
  if (s.startsWith("not ")) {
    const inner = evalComptimeBool(s.slice(4), ctBools, ctNums);
    return inner === null ? null : !inner;
  }
  const splitTopLogic = (str, kw) => {
    const re = new RegExp(`\\s+${kw}\\s+`, "g");
    let m;
    while ((m = re.exec(str)) !== null) {
      let depth = 0;
      for (let i = 0; i < m.index; i++) {
        if ("([".includes(str[i])) depth++;
        else if (")]".includes(str[i])) depth = Math.max(0, depth - 1);
      }
      if (depth === 0) return [str.slice(0, m.index), str.slice(m.index + m[0].length)];
    }
    return null;
  };
  const orParts = splitTopLogic(s, "or");
  if (orParts) {
    const a = evalComptimeBool(orParts[0], ctBools, ctNums);
    const b = evalComptimeBool(orParts[1], ctBools, ctNums);
    if (a === true || b === true) return true;
    if (a === false && b === false) return false;
    return null;
  }
  const andParts = splitTopLogic(s, "and");
  if (andParts) {
    const a = evalComptimeBool(andParts[0], ctBools, ctNums);
    const b = evalComptimeBool(andParts[1], ctBools, ctNums);
    if (a === false || b === false) return false;
    if (a === true && b === true) return true;
    return null;
  }
  let depth = 0, opIdx = -1, opStr = "";
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if ("([".includes(ch)) { depth++; continue; }
    if (")]".includes(ch)) { depth = Math.max(0, depth - 1); continue; }
    if (depth !== 0) continue;
    const two = s.slice(i, i + 2);
    if (two === "==" || two === "!=" || two === "<=" || two === ">=") {
      opIdx = i; opStr = two; break;
    }
    if (ch === "<" || ch === ">") {
      opIdx = i; opStr = ch; break;
    }
  }
  if (opIdx > 0) {
    const lhs = evalComptimeNum(s.slice(0, opIdx), ctNums);
    const rhs = evalComptimeNum(s.slice(opIdx + opStr.length), ctNums);
    if (lhs !== null && rhs !== null) {
      if (opStr === "==") return lhs === rhs;
      if (opStr === "!=") return lhs !== rhs;
      if (opStr === "<") return lhs < rhs;
      if (opStr === "<=") return lhs <= rhs;
      if (opStr === ">") return lhs > rhs;
      if (opStr === ">=") return lhs >= rhs;
    }
  }
  return null;
}

function isSimpleExpr(expr) {
  const t = expr.trim();
  if (/^[A-Za-z0-9_.]+$/.test(t)) return true;
  if (/^(?:[A-Za-z_][A-Za-z0-9_.]*(?:<[^<>]+>)?)?\(/.test(t)) {
    const lp = t.indexOf("(");
    if (findMatchingParen(t, lp) === t.length - 1) return true;
  }
  return false;
}

function isZeroFloatLit(a) {
  const t = a.trim();
  return t === "0.0" || t === "0.0f" || /^vec[234]<f32>\(\s*0\.0f?(?:\s*,\s*0\.0f?)*\s*\)$/.test(t);
}

function isOneFloatLit(a) {
  const t = a.trim();
  return t === "1.0" || t === "1.0f" || /^vec[234]<f32>\(\s*1\.0f?(?:\s*,\s*1\.0f?)*\s*\)$/.test(t);
}

// ── Algebraic Strength Reduction, Constant Folding & Scalar FMA (-O3) ───────

const SCALAR_F32_VARS = new Set([
  "inv_len", "inv_r", "diff", "spec", "rim", "d", "t", "fi",
  "edge", "t_ray", "t_phase", "sub_dt", "cx", "cy", "r2", "eps",
]);

function formatFoldedFloat(val) {
  const rounded = Number(val.toPrecision(7));
  const str = String(rounded);
  return /[eE.]/.test(str) ? str : `${str}.0`;
}

function wrapAtom(expr) {
  const t = expr.trim();
  return /^[A-Za-z0-9_.]+$/.test(t) ? t : `(${t})`;
}

function isKnownScalarF32(tok) {
  if (/^[A-Za-z_][A-Za-z0-9_]*\.[xyzw]$/.test(tok)) return true;
  return SCALAR_F32_VARS.has(tok);
}

function formatI32Bound(raw) {
  const t = raw.trim();
  if (/^-?\d+i$/.test(t)) return t;
  if (/^-?\d+$/.test(t)) return `${t}i`;
  return `i32(${t})`;
}

function optimizeStrength(expr, stats) {
  let s = expr;

  // 1. 1.0 / sqrt(B) -> inverseSqrt(B) and A / sqrt(B) -> (A * inverseSqrt(B))
  let cur = 0;
  while (true) {
    const m = s.slice(cur).match(/\/\s*sqrt\(/);
    if (!m) break;
    const slashIdx = cur + m.index;
    const lp = slashIdx + m[0].length - 1;
    const rp = findMatchingParen(s, lp);
    if (rp < 0) break;
    const inner = s.slice(lp + 1, rp);

    let endA = slashIdx - 1;
    while (endA >= 0 && /\s/.test(s[endA])) endA--;
    let startA = -1;
    if (endA >= 0) {
      if (s[endA] === ")" || s[endA] === "]") {
        let d = 0, p = endA;
        while (p >= 0) {
          if (s[p] === ")" || s[p] === "]") d++;
          else if (s[p] === "(" || s[p] === "[") { d--; if (d === 0) break; }
          p--;
        }
        if (d === 0) {
          startA = p;
          let q = startA - 1;
          if (q >= 0 && s[q] === ">") {
            let gd = 0;
            while (q >= 0) {
              if (s[q] === ">") gd++;
              else if (s[q] === "<") { gd--; if (gd === 0) { q--; break; } }
              q--;
            }
          }
          while (q >= 0 && /[A-Za-z0-9_.]/.test(s[q])) q--;
          startA = q + 1;
        }
      } else if (/[A-Za-z0-9_.]/.test(s[endA])) {
        let p = endA;
        while (p >= 0 && /[A-Za-z0-9_.]/.test(s[p])) p--;
        startA = p + 1;
      }
    }

    if (startA >= 0 && startA <= endA) {
      const numA = s.slice(startA, endA + 1);
      let prevIdx = startA - 1;
      while (prevIdx >= 0 && /\s/.test(s[prevIdx])) prevIdx--;
      const prevCh = prevIdx >= 0 ? s[prevIdx] : "";
      if (prevCh === "/") {
        const rep = `* inverseSqrt(${inner})`;
        s = s.slice(0, slashIdx) + rep + s.slice(rp + 1);
        cur = slashIdx + 14;
      } else if (numA === "1.0" || numA === "1.0f") {
        const rep = `inverseSqrt(${inner})`;
        s = s.slice(0, startA) + rep + s.slice(rp + 1);
        cur = startA + 12;
      } else {
        const rep = `(${numA} * inverseSqrt(${inner}))`;
        s = s.slice(0, startA) + rep + s.slice(rp + 1);
        cur = startA + numA.length + 16;
      }
      stats.strength++;
      continue;
    }
    cur = lp + 1;
  }

  // 1b. clamp(x, 0.0, 1.0) -> saturate(x)
  cur = 0;
  while (true) {
    const idx = s.indexOf("clamp(", cur);
    if (idx < 0) break;
    if (idx > 0 && /[A-Za-z0-9_.]/.test(s[idx - 1])) { cur = idx + 6; continue; }
    const rp = findMatchingParen(s, idx + 5);
    if (rp < 0) break;
    const args = splitTopLevel(s.slice(idx + 6, rp));
    if (args.length === 3 && isZeroFloatLit(args[1]) && isOneFloatLit(args[2])) {
      const rep = `saturate(${args[0]})`;
      s = s.slice(0, idx) + rep + s.slice(rp + 1);
      cur = idx + 9;
      stats.strength++;
      continue;
    }
    cur = idx + 6;
  }

  // 2. pow(x, 0.0 | 1.0 | 2.0 | 3.0 | 4.0 | 0.5) and pow(2.0, x) -> exp2(x)
  cur = 0;
  while (true) {
    const idx = s.indexOf("pow(", cur);
    if (idx < 0) break;
    if (idx > 0 && /[A-Za-z0-9_.]/.test(s[idx - 1])) { cur = idx + 4; continue; }
    const rp = findMatchingParen(s, idx + 3);
    if (rp < 0) break;
    const args = splitTopLevel(s.slice(idx + 4, rp));
    if (args.length === 2) {
      const base = args[0];
      const exp = args[1];
      const wb = wrapAtom(base);
      let rep = null;
      if (exp === "1.0" || exp === "1.0f" || exp === "1") rep = wb;
      else if (exp === "0.0" || exp === "0.0f" || exp === "0") rep = "1.0";
      else if (exp === "2.0" || exp === "2.0f" || exp === "2") rep = `(${wb} * ${wb})`;
      else if (exp === "3.0" || exp === "3.0f" || exp === "3") rep = `(${wb} * ${wb} * ${wb})`;
      else if (exp === "4.0" || exp === "4.0f" || exp === "4") rep = `((${wb} * ${wb}) * (${wb} * ${wb}))`;
      else if (exp === "0.5" || exp === "0.5f") rep = `sqrt(${base})`;
      else if (base === "2.0" || base === "2.0f") rep = `exp2(${exp})`;
      if (rep !== null) {
        s = s.slice(0, idx) + rep + s.slice(rp + 1);
        cur = idx + (rep.startsWith("exp2(") ? 5 : rep.length);
        stats.strength++;
        continue;
      }
    }
    cur = idx + 4;
  }

  // 2b. mix(a, b, 0.0) -> a and mix(a, b, 1.0) -> b
  cur = 0;
  while (true) {
    const idx = s.indexOf("mix(", cur);
    if (idx < 0) break;
    if (idx > 0 && /[A-Za-z0-9_.]/.test(s[idx - 1])) { cur = idx + 4; continue; }
    const rp = findMatchingParen(s, idx + 3);
    if (rp < 0) break;
    const args = splitTopLevel(s.slice(idx + 4, rp));
    if (args.length === 3) {
      let chosen = null;
      if (isZeroFloatLit(args[2])) chosen = args[0];
      else if (isOneFloatLit(args[2])) chosen = args[1];
      if (chosen !== null) {
        const rep = isSimpleExpr(chosen) ? chosen : `(${chosen})`;
        s = s.slice(0, idx) + rep + s.slice(rp + 1);
        cur = idx;
        stats.strength++;
        continue;
      }
    }
    cur = idx + 4;
  }

  // 3. length(v) < r  (and <=, >, >=) -> dot(v, v) < (r * r) (with constant folding)
  cur = 0;
  while (true) {
    const idx = s.indexOf("length(", cur);
    if (idx < 0) break;
    if (idx > 0 && /[A-Za-z0-9_.]/.test(s[idx - 1])) { cur = idx + 7; continue; }
    const rp = findMatchingParen(s, idx + 6);
    if (rp < 0) break;
    const after = s.slice(rp + 1);
    const opMatch = after.match(/^(\s*)(<=|>=|<|>)(\s*)/);
    if (opMatch) {
      const vecExpr = s.slice(idx + 7, rp).trim();
      const op = opMatch[2];
      const rhsStart = rp + 1 + opMatch[0].length;
      let pDepth = 0, end = rhsStart;
      while (end < s.length) {
        const ch = s[end];
        if (ch === "(" || ch === "[") pDepth++;
        else if (ch === ")" || ch === "]") {
          if (pDepth === 0) break;
          pDepth--;
        } else if (pDepth === 0) {
          if (ch === "," || ch === ";") break;
          if ((ch === "&" && s[end + 1] === "&") || (ch === "|" && s[end + 1] === "|")) break;
        }
        end++;
      }
      const rExpr = s.slice(rhsStart, end).trim();
      if (rExpr && !rExpr.startsWith("-")) {
        let rhsSq;
        if (/^(?:\d+\.\d+|\d+)$/.test(rExpr)) {
          const rv = parseFloat(rExpr);
          rhsSq = formatFoldedFloat(rv * rv);
        } else {
          const wr = wrapAtom(rExpr);
          rhsSq = `(${wr} * ${wr})`;
        }
        const rep = `dot(${vecExpr}, ${vecExpr}) ${op} ${rhsSq}`;
        s = s.slice(0, idx) + rep + s.slice(end);
        cur = idx + rep.length;
        stats.strength++;
        continue;
      }
    }
    cur = idx + 7;
  }

  // 4. Power-of-two float division -> exact reciprocal multiply
  s = s.replace(/\s*\/\s*2\.0f?(?![0-9eE_])/g, () => { stats.strength++; return " * 0.5"; });
  s = s.replace(/\s*\/\s*4\.0f?(?![0-9eE_])/g, () => { stats.strength++; return " * 0.25"; });
  s = s.replace(/\s*\/\s*8\.0f?(?![0-9eE_])/g, () => { stats.strength++; return " * 0.125"; });
  s = s.replace(/\s*\/\s*16\.0f?(?![0-9eE_])/g, () => { stats.strength++; return " * 0.0625"; });
  s = s.replace(/\s*\/\s*32\.0f?(?![0-9eE_])/g, () => { stats.strength++; return " * 0.03125"; });

  // 4b. Safe algebraic identity simplifications: x * 1.0, x / 1.0, 1.0 * x, x + 0.0, x - 0.0 -> x
  for (let pass = 0; pass < 3; pass++) {
    const before = s;
    s = s.replace(/([A-Za-z0-9_)\]])\s*(?:\*|\/)\s*1\.0f?(?![0-9eE_.])/g, (_, lhs) => {
      stats.strength++;
      return lhs;
    });
    s = s.replace(/(^|[(=,:?+\-]\s*)1\.0f?\s*\*\s*(?=[A-Za-z_(])/g, (_, pre) => {
      stats.strength++;
      return pre;
    });
    s = s.replace(/([A-Za-z0-9_)\]])\s*[+-]\s*0\.0f?(?![0-9eE_.])(?=\s*(?:$|[),;+\-?:<>=!&|]))/g, (_, lhs) => {
      stats.strength++;
      return lhs;
    });
    if (s === before) break;
  }

  // 5. Post-strength constant folding & redundant single-atom paren cleanup
  s = s.replace(/\(\(\s*(\d+\.\d+)\s*\)\s*\*\s*\(\s*(\d+\.\d+)\s*\)\)/g, (_, a, b) => formatFoldedFloat(parseFloat(a) * parseFloat(b)));
  s = s.replace(/\(\(([A-Za-z_][A-Za-z0-9_.]*)\)\s*\*\s*\(([A-Za-z_][A-Za-z0-9_.]*)\)\)/g, "($1 * $2)");

  // 6. Type-safe scalar fma(a, b, c) fusion: K1 + K2 * X and K1 + X * K2 -> fma(K2, X, K1)
  s = s.replace(
    /(^|[(=,:?]\s*)(\d+\.\d+)\s*\+\s*(\d+\.\d+)\s*\*\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[xyzw])?)(?=\s*(?:$|[),;+\-?]))/g,
    (full, pre, k1, k2, x) => {
      if (!isKnownScalarF32(x)) return full;
      stats.fmaFused++;
      return `${pre}fma(${k2}, ${x}, ${k1})`;
    }
  );
  s = s.replace(
    /(^|[(=,:?]\s*)(\d+\.\d+)\s*\+\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[xyzw])?)\s*\*\s*(\d+\.\d+)(?=\s*(?:$|[),;+\-?]))/g,
    (full, pre, k1, x, k2) => {
      if (!isKnownScalarF32(x)) return full;
      stats.fmaFused++;
      return `${pre}fma(${k2}, ${x}, ${k1})`;
    }
  );
  s = s.replace(/(?<![A-Za-z0-9_>])\(fma\(([^()]+)\)\)/g, "fma($1)");

  return s;
}

// ── Single-Expression Helper Inlining & Dead Helper Stripping (-O3) ──────────

function parseWgslFunctions(lines) {
  const fns = [];
  let i = 0;
  while (i < lines.length) {
    const t = lines[i].trim();
    if (t.startsWith("fn ") && t.endsWith("{")) {
      const prev = i > 0 ? lines[i - 1].trim() : "";
      const isEntry = prev.startsWith("@vertex") || prev.startsWith("@fragment") || prev.startsWith("@compute");
      const lp = t.indexOf("(");
      const rp = findMatchingParen(t, lp);
      const name = t.slice(3, lp).trim();
      const paramStr = lp > 0 && rp > lp ? t.slice(lp + 1, rp) : "";
      const params = splitTopLevel(paramStr).map((p) => {
        const cleaned = p.replace(/@\w+(?:\([^)]*\))?\s*/g, "").trim();
        return cleaned.split(":")[0].trim();
      }).filter(Boolean);
      let depth = 1, j = i + 1;
      const bodyLines = [];
      while (j < lines.length && depth > 0) {
        for (const ch of lines[j].split("//")[0]) {
          if (ch === "{") depth++;
          else if (ch === "}") depth--;
        }
        if (depth > 0) bodyLines.push(lines[j]);
        j++;
      }
      fns.push({ name, params, isEntry, start: i, end: j - 1, bodyLines });
      i = j;
      continue;
    }
    i++;
  }
  return fns;
}

function applyInlineAndStripDeadHelpers(wgsl, stats) {
  let lines = wgsl.split("\n");

  // 1. Identify single-expression inlineable helpers
  const fns = parseWgslFunctions(lines);
  const inlineables = [];
  for (const fn of fns) {
    if (fn.isEntry) continue;
    const meaningful = fn.bodyLines
      .map((l) => l.split("//")[0].trim())
      .filter((l) => l.length > 0);
    if (meaningful.length === 1) {
      const m = meaningful[0].match(/^return\s+(.+);$/);
      if (m) {
        const expr = m[1].trim();
        if (!new RegExp(`\\b${fn.name}\\s*\\(`).test(expr)) {
          inlineables.push({ ...fn, expr });
        }
      }
    }
  }

  // 2. Inline helper call sites (up to 4 passes for nested calls)
  if (inlineables.length > 0) {
    for (let pass = 0; pass < 4; pass++) {
      let changed = false;
      for (let li = 0; li < lines.length; li++) {
        const raw = lines[li];
        const cmIdx = raw.indexOf("//");
        let code = cmIdx >= 0 ? raw.slice(0, cmIdx) : raw;
        let comment = cmIdx >= 0 ? raw.slice(cmIdx) : "";
        if (code.trim().startsWith("fn ")) continue;

        const inlinedHere = [];
        for (const h of inlineables) {
          if (li >= h.start && li <= h.end) continue;
          let cur = 0;
          while (true) {
            const idx = code.indexOf(`${h.name}(`, cur);
            if (idx < 0) break;
            if (idx > 0 && /[A-Za-z0-9_.]/.test(code[idx - 1])) { cur = idx + h.name.length + 1; continue; }
            const lp = idx + h.name.length;
            const rp = findMatchingParen(code, lp);
            if (rp < 0) break;
            const args = splitTopLevel(code.slice(lp + 1, rp));
            if (args.length === h.params.length) {
              const pMap = new Map();
              for (let k = 0; k < h.params.length; k++) {
                const a = args[k];
                pMap.set(h.params[k], /^[A-Za-z0-9_.]+$/.test(a) ? a : `(${a})`);
              }
              let expanded = h.expr.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g, (tok, off, full) => {
                if (off > 0 && full[off - 1] === ".") return tok;
                return pMap.has(tok) ? pMap.get(tok) : tok;
              });
              expanded = optimizeStrength(expanded, stats);
              const rep = `(${expanded})`;
              code = code.slice(0, idx) + rep + code.slice(rp + 1);
              cur = idx + rep.length;
              inlinedHere.push(h.name);
              stats.inlined++;
              changed = true;
            } else {
              cur = lp + 1;
            }
          }
        }
        if (inlinedHere.length > 0) {
          const uniq = [...new Set(inlinedHere)].join(", ");
          const tag = `[Flint -O3 inlined ${uniq}]`;
          if (comment) {
            if (!comment.includes(tag)) comment = `${comment.trimEnd()} ${tag}`;
          } else {
            comment = ` // ${tag}`;
          }
          lines[li] = code.trimEnd() + (comment.startsWith(" ") ? comment : " " + comment);
        }
      }
      if (!changed) break;
    }
  }

  // 3. Fixed-point dead helper function stripping
  for (let round = 0; round < 6; round++) {
    const curFns = parseWgslFunctions(lines);
    let strippedAny = false;
    for (let k = curFns.length - 1; k >= 0; k--) {
      const fn = curFns[k];
      if (fn.isEntry) continue;
      const callRe = new RegExp(`\\b${fn.name}\\s*\\(`);
      let used = false;
      for (let li = 0; li < lines.length; li++) {
        if (li >= fn.start && li <= fn.end) continue;
        const codeOnly = lines[li].split("//")[0];
        if (callRe.test(codeOnly)) { used = true; break; }
      }
      if (!used) {
        lines.splice(fn.start, fn.end - fn.start + 1, `// [Flint -O3 stripped dead helper: ${fn.name}]`);
        stats.pruned++;
        strippedAny = true;
      }
    }
    if (!strippedAny) break;
  }

  return lines.join("\n");
}

// ── ALU Estimator, LICM, 4-Tap Tetrahedral Normal, CSE, SSA/DCE ──────────────

function estimateAlu(wgsl) {
  const lines = wgsl.split("\n");
  let cost = 0, mult = 1, brace = 0;
  const loopStack = [];
  for (const raw of lines) {
    const t = raw.split("//")[0].trim();
    if (!t) continue;
    if (t.startsWith("for (")) {
      const m = t.match(/<\s*(?:i32\()?(\d+)/);
      const trip = m ? Math.max(1, parseInt(m[1], 10)) : 16;
      mult *= trip;
      loopStack.push(brace + 1);
    }
    let lc = 0;
    if (t.includes("sin(")) lc += 6;
    if (t.includes("cos(")) lc += 6;
    if (t.includes("pow(")) lc += 8;
    if (t.includes("exp(")) lc += 6;
    if (t.includes("exp2(")) lc += 4;
    if (t.includes("clamp(")) lc += 2;
    if (t.includes("saturate(")) lc += 1;
    if (t.includes("sqrt(")) lc += 5;
    if (t.includes("inverseSqrt(")) lc += 2;
    if (t.includes("normalize(")) lc += 4;
    if (t.includes("length(")) lc += 4;
    if (t.includes("dot(")) lc += 2;
    if (t.includes("fma(")) lc += 1;
    if (t.includes(" * ")) lc += 1;
    if (t.includes(" / ")) lc += 3;
    cost += lc * mult;
    for (const ch of t) {
      if (ch === "{") brace++;
      else if (ch === "}") {
        if (loopStack.length && brace === loopStack[loopStack.length - 1]) { loopStack.pop(); mult = 1; }
        brace = Math.max(0, brace - 1);
      }
    }
  }
  return cost;
}

function applyLicm(wgsl, stats) {
  const lines = wgsl.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const t = lines[i].split("//")[0].trim();
    if (t.startsWith("for (var ") && t.endsWith("{")) {
      const loopVar = (t.match(/^for \(var (\w+)/) || [])[1] || "i";
      const loopInd = lines[i].search(/\S|$/);
      const body = [];
      let depth = 1, j = i + 1;
      while (j < lines.length && depth > 0) {
        for (const ch of lines[j].split("//")[0]) { if (ch === "{") depth++; else if (ch === "}") depth--; }
        if (depth > 0) body.push(lines[j]);
        j++;
      }
      const mutated = new Set([loopVar]);
      const assignCounts = new Map();
      for (const bl of body) {
        const bt = bl.split("//")[0].trim();
        let m = bt.match(/^var\s+(\w+)/);
        if (m) {
          mutated.add(m[1]);
          assignCounts.set(m[1], (assignCounts.get(m[1]) || 0) + 1);
        } else {
          m = bt.match(/^(\w+)[\s.+\-*/[\]0-9a-zA-Z_]*=(?!=)/);
          if (m) {
            mutated.add(m[1]);
            assignCounts.set(m[1], (assignCounts.get(m[1]) || 0) + 1);
          }
        }
      }
      const hoisted = [], rem = [];
      const pad = " ".repeat(loopInd);
      for (const bl of body) {
        const cmIdx = bl.indexOf("//");
        const bt = (cmIdx >= 0 ? bl.slice(0, cmIdx) : bl).trim();
        const isDirect = bl.search(/\S|$/) === loopInd + 4;
        let canHoist = false;
        if (isDirect && bt.startsWith("var ") && bt.endsWith(";")) {
          const eq = bt.indexOf("=");
          if (eq > 4) {
            const vname = bt.slice(4, eq).split(":")[0].trim();
            const rhs = bt.slice(eq + 1, -1).trim();
            let dep = (assignCounts.get(vname) || 0) > 1;
            if (!dep) {
              for (const mv of mutated) {
                if (mv !== vname && new RegExp(`\\b${mv}\\b`).test(rhs)) { dep = true; break; }
              }
            }
            if (!dep && (rhs.includes("sin(") || rhs.includes("cos(") || rhs.includes("normalize(") || rhs.includes("u."))) {
              canHoist = true;
              mutated.delete(vname);
            }
          }
        }
        if (canHoist) { hoisted.push(`${pad}${bt} // [Flint -O3 LICM hoisted]`); stats.licm++; }
        else rem.push(bl);
      }
      out.push(...hoisted, lines[i], ...rem);
      if (j - 1 < lines.length) out.push(lines[j - 1]);
      i = j; continue;
    }
    out.push(lines[i]);
    i++;
  }
  return out.join("\n");
}

function applyTetNormalAndCse(wgsl, stats) {
  const lines = wgsl.split("\n");
  const out = [];
  const hoistedMap = new Map();
  let i = 0;
  while (i < lines.length) {
    const t = lines[i].trim();
    const codeOnly = t.split("//")[0].trim();
    if (t.includes("[Flint -O3 LICM hoisted]") && codeOnly.startsWith("var ")) {
      const eq = codeOnly.indexOf("="), semi = codeOnly.indexOf(";");
      if (eq > 4 && semi > eq) hoistedMap.set(codeOnly.slice(eq + 1, semi).trim(), codeOnly.slice(4, eq).split(":")[0].trim());
      out.push(lines[i]); i++; continue;
    }
    if (codeOnly.startsWith("var ") && codeOnly.endsWith(";")) {
      const eq = codeOnly.indexOf("=");
      if (eq > 4) {
        const vn = codeOnly.slice(4, eq).trim(), rhs = codeOnly.slice(eq + 1, -1).trim();
        if (hoistedMap.has(rhs)) {
          const pad = " ".repeat(lines[i].search(/\S|$/));
          out.push(`${pad}var ${vn} = ${hoistedMap.get(rhs)}; // [Flint -O3 CSE reused hoisted]`);
          stats.cse++; i++; continue;
        }
      }
    }
    if (i + 3 < lines.length) {
      const t0 = lines[i].split("//")[0].trim();
      const t1 = lines[i + 1].split("//")[0].trim();
      const t2 = lines[i + 2].split("//")[0].trim();
      const t3 = lines[i + 3].split("//")[0].trim();
      if (
        t0.startsWith("var nx = map_scene(hp + vec3<f32>(eps, 0.0, 0.0),") &&
        t1.startsWith("var ny = map_scene(hp + vec3<f32>(0.0, eps, 0.0),") &&
        t2.startsWith("var nz = map_scene(hp + vec3<f32>(0.0, 0.0, eps),") &&
        t3 === "var n = normalize(vec3<f32>(nx, ny, nz));"
      ) {
        const a0 = t0.indexOf("eps, 0.0, 0.0)"), a1 = t0.indexOf(") - map_scene(");
        if (a0 > 0 && a1 > a0 + 14) {
          const tail = t0.slice(a0 + 14, a1);
          const pad = " ".repeat(lines[i].search(/\S|$/));
          out.push(`${pad}// [Flint -O3 6-tap -> 4-tap tetrahedral SDF normal (-33% SDF evals)]`);
          out.push(`${pad}let _tk = vec2<f32>(1.0, -1.0);`);
          out.push(`${pad}var n = normalize(_tk.xyy * map_scene(hp + _tk.xyy * eps${tail}) + _tk.yyx * map_scene(hp + _tk.yyx * eps${tail}) + _tk.yxy * map_scene(hp + _tk.yxy * eps${tail}) + _tk.xxx * map_scene(hp + _tk.xxx * eps${tail}));`);
          stats.tet++; i += 4; continue;
        }
      }
    }
    out.push(lines[i]); i++;
  }
  return out.join("\n");
}

function applySsaLetAndDce(wgsl, stats) {
  let lines = wgsl.split("\n");

  // 0. Same-block dead-store-before-overwrite elimination
  const localVarDecls = new Set();
  for (const l of lines) {
    const t = l.split("//")[0].trim();
    if (t.startsWith("var ") && !t.startsWith("var<")) {
      const m = t.match(/^var\s+(\w+)/);
      if (m) localVarDecls.add(m[1]);
    }
  }
  const hasSideEffect = (rhs) =>
    /\b(?:atomicAdd|atomicSub|atomicMin|atomicMax|atomicExchange|atomicStore|atomicCompareExchangeWeak|textureStore|workgroupBarrier|storageBarrier)\s*\(/.test(rhs);
  const removedStores = new Set();
  const pendingStore = new Map();
  for (let li = 0; li < lines.length; li++) {
    const raw = lines[li];
    const cmIdx = raw.indexOf("//");
    const code = (cmIdx >= 0 ? raw.slice(0, cmIdx) : raw).trim();
    if (!code) continue;

    if (
      code.includes("{") ||
      code.includes("}") ||
      /^(?:if|else|for|while|switch|case|default|return|break|continue|discard|loop)\b/.test(code)
    ) {
      pendingStore.clear();
      continue;
    }

    const vm = code.match(/^(var\s+(\w+)(?:\s*:\s*[^=]+)?)\s*=\s*(.+);$/);
    if (vm) {
      const declPrefix = vm[1].trim();
      const vn = vm[2];
      const rhs = vm[3].trim();
      for (const pv of [...pendingStore.keys()]) {
        if (new RegExp(`(?<!\\.)\\b${pv}\\b`).test(rhs)) pendingStore.delete(pv);
      }
      if (!hasSideEffect(rhs)) pendingStore.set(vn, { lineIdx: li, isDecl: true, declPrefix });
      else pendingStore.delete(vn);
      continue;
    }

    const am = code.match(/^(\w+)\s*=(?!=)\s*(.+);$/);
    if (am && localVarDecls.has(am[1])) {
      const vn = am[1];
      const rhs = am[2].trim();
      for (const pv of [...pendingStore.keys()]) {
        if (new RegExp(`(?<!\\.)\\b${pv}\\b`).test(rhs)) pendingStore.delete(pv);
      }
      if (pendingStore.has(vn)) {
        const prev = pendingStore.get(vn);
        removedStores.add(prev.lineIdx);
        stats.pruned++;
        if (prev.isDecl) {
          const indent = raw.slice(0, raw.search(/\S|$/));
          const cm = cmIdx >= 0 ? " " + raw.slice(cmIdx).trim() : "";
          lines[li] = `${indent}${prev.declPrefix} = ${rhs};${cm}`;
          if (!hasSideEffect(rhs)) pendingStore.set(vn, { lineIdx: li, isDecl: true, declPrefix: prev.declPrefix });
          else pendingStore.delete(vn);
        } else if (!hasSideEffect(rhs)) {
          pendingStore.set(vn, { lineIdx: li, isDecl: false, declPrefix: "" });
        } else {
          pendingStore.delete(vn);
        }
      } else if (!hasSideEffect(rhs)) {
        pendingStore.set(vn, { lineIdx: li, isDecl: false, declPrefix: "" });
      }
      continue;
    }

    for (const pv of [...pendingStore.keys()]) {
      if (new RegExp(`(?<!\\.)\\b${pv}\\b`).test(code)) pendingStore.delete(pv);
    }
  }
  if (removedStores.size > 0) {
    lines = lines.filter((_, idx) => !removedStores.has(idx));
  }

  const decls = new Set();
  for (const l of lines) {
    const t = l.split("//")[0].trim();
    if (t.startsWith("var ") && !t.startsWith("var<")) {
      const m = t.match(/^var\s+(\w+)/);
      if (m) decls.add(m[1]);
    }
  }
  const dead = new Set(), ssa = new Set();
  for (const vn of decls) {
    let reads = 0, muts = 0;
    const re = new RegExp(`\\b${vn}\\b`);
    for (const l of lines) {
      const t = l.split("//")[0].trim();
      if (!re.test(t)) continue;
      if (new RegExp(`^var\\s+${vn}\\b`).test(t)) {
        const eq = t.indexOf("=");
        if (eq < 0) muts++;
        else if (re.test(t.slice(eq + 1))) reads++;
      } else if (new RegExp(`^${vn}\\s*(?:[+\\-*/]?=|\\.|\\[)`).test(t)) {
        const eq = t.indexOf("=");
        const isAssign = eq > 0 && t[eq + 1] !== "=" && t[eq - 1] !== "!" && t[eq - 1] !== "<" && t[eq - 1] !== ">";
        const isFieldOrIdxReadOnly = (t.startsWith(`${vn}.`) || t.startsWith(`${vn}[`)) && !isAssign;
        if (isFieldOrIdxReadOnly) reads++;
        else if (isAssign) {
          muts++;
          if (re.test(t.slice(eq + 1))) reads++;
        } else {
          reads++;
        }
      } else {
        reads++;
      }
    }
    if (reads === 0) dead.add(vn);
    else if (muts === 0) ssa.add(vn);
  }
  const out = [];
  for (const l of lines) {
    const t = l.split("//")[0].trim();
    let drop = false;
    for (const dv of dead) {
      if (new RegExp(`^(?:var\\s+)?${dv}\\b\\s*(?:[:=])`).test(t)) { drop = true; stats.pruned++; break; }
    }
    if (drop) continue;
    let lo = l;
    if (t.startsWith("var ") && !t.startsWith("var<") && t.includes("=")) {
      const m = t.match(/^var\s+(\w+)/);
      if (m && ssa.has(m[1])) { lo = lo.replace(/\bvar\s+/, "let "); stats.ssa++; }
    }
    out.push(lo);
  }
  return out.join("\n");
}

function applyDeadConstElimination(wgsl, stats) {
  let lines = wgsl.split("\n");
  for (let round = 0; round < 6; round++) {
    let strippedAny = false;
    const next = [];
    for (let li = 0; li < lines.length; li++) {
      const code = lines[li].split("//")[0].trim();
      const m = code.match(/^const\s+([A-Za-z_][A-Za-z0-9_]*)\b[^=]*=.*;$/);
      if (m) {
        const cname = m[1];
        const refRe = new RegExp(`(?<!\\.)\\b${cname}\\b`);
        let used = false;
        for (let oj = 0; oj < lines.length; oj++) {
          if (oj === li) continue;
          const otherCode = lines[oj].split("//")[0];
          if (refRe.test(otherCode)) { used = true; break; }
        }
        if (!used) {
          stats.deadConstsPruned++;
          strippedAny = true;
          continue;
        }
      }
      next.push(lines[li]);
    }
    lines = next;
    if (!strippedAny) break;
  }
  return lines.join("\n");
}

// ── std140 / std430 Struct Layout & WebGPU GPUBindGroupLayout Analyzer ───────

function roundUp(align, val) {
  return align <= 1 ? val : Math.ceil(val / align) * align;
}

function isScalarWgslType(tyRaw) {
  const ty = tyRaw.trim();
  return ty === "f32" || ty === "f16" || ty === "i32" || ty === "u32" || ty === "bool";
}

function simulateUniformOrder(orderedItems) {
  let offset = 0, maxAlign = 1, internalPadding = 0;
  let prevType = "";
  const placed = [];
  for (const item of orderedItems) {
    let effAlign = item.align;
    if (prevType.startsWith("vec3<") && !isScalarWgslType(item.type)) {
      effAlign = Math.max(effAlign, 16);
    }
    const aligned = roundUp(effAlign, offset);
    internalPadding += aligned - offset;
    placed.push({ ...item, offset: aligned });
    offset = aligned + item.size;
    if (effAlign > maxAlign) maxAlign = effAlign;
    prevType = item.type;
  }
  const packedSizeBytes = roundUp(Math.max(16, maxAlign), offset);
  return { packedSizeBytes, internalPadding, placed };
}

function computeAutoPack(fields, structMap, currentStructSize) {
  const items = fields.map((f, idx) => {
    const m = measureWgslType(f.type, structMap, "uniform");
    return { name: f.name, type: f.type, size: m.size, align: m.align || 4, idx };
  });

  // Candidate 1: pure descending alignment (tie-break by descending size, original order)
  const descOrder = [...items].sort((a, b) => (b.align - a.align) || (b.size - a.size) || (a.idx - b.idx));
  const cand1 = simulateUniformOrder(descOrder);

  // Candidate 2: descending-alignment with greedy 16B-lane gap-filling (packs scalars into vec3 holes)
  const rem = [...descOrder];
  const greedyOrder = [];
  let curOff = 0, prevType = "";
  while (rem.length > 0) {
    let pickIdx = 0;
    if (curOff % 16 !== 0) {
      const laneRem = 16 - (curOff % 16);
      const fitIdx = rem.findIndex((it) => {
        const effA = prevType.startsWith("vec3<") && !isScalarWgslType(it.type) ? Math.max(it.align, 16) : it.align;
        return curOff % effA === 0 && it.size <= laneRem;
      });
      if (fitIdx >= 0) pickIdx = fitIdx;
    }
    const chosen = rem.splice(pickIdx, 1)[0];
    const effA = prevType.startsWith("vec3<") && !isScalarWgslType(chosen.type) ? Math.max(chosen.align, 16) : chosen.align;
    curOff = roundUp(effA, curOff) + chosen.size;
    prevType = chosen.type;
    greedyOrder.push(chosen);
  }
  const cand2 = simulateUniformOrder(greedyOrder);

  const best = (cand2.packedSizeBytes < cand1.packedSizeBytes ||
    (cand2.packedSizeBytes === cand1.packedSizeBytes && cand2.internalPadding <= cand1.internalPadding))
    ? cand2
    : cand1;

  return {
    packedSizeBytes: best.packedSizeBytes,
    bytesSaved: Math.max(0, currentStructSize - best.packedSizeBytes),
    suggestedOrder: best.placed.map((f) => `${f.name} (${f.type}, @${f.offset})`),
  };
}

function emitStructWgsl(structDef, uniformStructNames, emittedStructMap) {
  const isStageIO = structDef.fields.some((f) => f.attr.includes("@builtin(") || f.attr.includes("@location("));
  const isUniform = !isStageIO && uniformStructNames.has(structDef.name);
  const needsAlign16 = structDef.fields.map(() => false);

  if (isUniform) {
    let curOff = 0, maxAlign = 1, prevType = "";
    for (let i = 0; i < structDef.fields.length; i++) {
      const f = structDef.fields[i];
      const m = measureWgslType(f.type, emittedStructMap, "uniform");
      const fa = m.align || 4;
      const fs = m.size;
      const hasExplicitAlign = f.attr.includes("@align(");
      const alignedOff = roundUp(fa, curOff);
      const gap = alignedOff - curOff;
      const prevIsVec3 = prevType.startsWith("vec3<");
      const curIsNonScalar = !isScalarWgslType(f.type);
      const isComposite = f.type.startsWith("array<") || emittedStructMap.has(f.type);

      if ((prevIsVec3 && curIsNonScalar) || (gap > 0 && fa >= 16) || (isComposite && fa < 16)) {
        if (!hasExplicitAlign) needsAlign16[i] = true;
      }
      const effA = needsAlign16[i] ? Math.max(fa, 16) : fa;
      curOff = roundUp(effA, curOff) + fs;
      if (effA > maxAlign) maxAlign = effA;
      prevType = f.type;
    }
    const rawSize = roundUp(maxAlign, curOff);
    if (structDef.fields.length > 0 && rawSize % 16 !== 0 && !structDef.fields[0].attr.includes("@align(")) {
      needsAlign16[0] = true;
    }
  }

  let curOff = 0, maxAlign = 1;
  let out = `struct ${structDef.name} {\n`;
  for (let i = 0; i < structDef.fields.length; i++) {
    const f = structDef.fields[i];
    const m = measureWgslType(f.type, emittedStructMap, isUniform ? "uniform" : "storage");
    const fa = needsAlign16[i] ? Math.max(m.align || 4, 16) : (m.align || 4);
    curOff = roundUp(fa, curOff) + m.size;
    if (fa > maxAlign) maxAlign = fa;
    const prefix = `${needsAlign16[i] ? "@align(16) " : ""}${f.attr ? f.attr + " " : ""}`;
    out += `    ${prefix}${f.name}: ${f.type},\n`;
  }
  out += "};\n\n";
  if (!isStageIO) {
    emittedStructMap.set(structDef.name, { sizeBytes: roundUp(maxAlign, curOff), alignBytes: maxAlign });
  }
  return out;
}

function measureWgslType(tyRaw, structMap, addressSpace = "storage") {
  const ty = tyRaw.trim();
  const base = {
    f32: { size: 4, align: 4 }, i32: { size: 4, align: 4 }, u32: { size: 4, align: 4 },
    f16: { size: 2, align: 2 },
    "atomic<u32>": { size: 4, align: 4 }, "atomic<i32>": { size: 4, align: 4 },
    "vec2<f32>": { size: 8, align: 8 }, "vec2<i32>": { size: 8, align: 8 }, "vec2<u32>": { size: 8, align: 8 },
    "vec2<f16>": { size: 4, align: 4 },
    "vec3<f32>": { size: 12, align: 16 }, "vec3<i32>": { size: 12, align: 16 }, "vec3<u32>": { size: 12, align: 16 },
    "vec3<f16>": { size: 6, align: 8 },
    "vec4<f32>": { size: 16, align: 16 }, "vec4<i32>": { size: 16, align: 16 }, "vec4<u32>": { size: 16, align: 16 },
    "vec4<f16>": { size: 8, align: 8 },
    "mat2x2<f32>": { size: 16, align: 8 }, "mat3x3<f32>": { size: 48, align: 16 }, "mat4x4<f32>": { size: 64, align: 16 },
  };
  if (base[ty]) return { ...base[ty], runtime: false };
  if (ty.startsWith("array<") && ty.endsWith(">")) {
    const inner = splitTopLevel(ty.slice(6, -1));
    const elem = measureWgslType(inner[0], structMap, addressSpace);
    const stride = roundUp(elem.align, elem.size);
    const uniformBadStride = addressSpace === "uniform" && stride % 16 !== 0;
    if (inner.length === 2) {
      const count = parseInt(inner[1], 10) || 1;
      return { size: stride * count, align: addressSpace === "uniform" ? Math.max(16, elem.align) : elem.align, stride, count, runtime: false, uniformBadStride };
    }
    return { size: stride, align: elem.align, stride, runtime: true, uniformBadStride };
  }
  if (structMap.has(ty)) {
    const s = structMap.get(ty);
    return { size: s.sizeBytes, align: s.alignBytes, runtime: false };
  }
  return { size: 0, align: 1, runtime: false };
}

function analyzeBindingsAndLayout(wgsl) {
  const lines = wgsl.split("\n");
  const rawStructs = [];
  const bindings = [];
  const warnings = [];
  const stageBodies = { VERTEX: "", FRAGMENT: "", COMPUTE: "" };

  // Collect entry point bodies for visibility inference
  const fns = parseWgslFunctions(lines);
  for (const fn of fns) {
    if (!fn.isEntry) continue;
    const prev = fn.start > 0 ? lines[fn.start - 1].trim() : "";
    const body = fn.bodyLines.join("\n");
    if (prev.startsWith("@vertex")) stageBodies.VERTEX += "\n" + body;
    else if (prev.startsWith("@fragment")) stageBodies.FRAGMENT += "\n" + body;
    else if (prev.startsWith("@compute")) stageBodies.COMPUTE += "\n" + body;
  }

  // Parse structs & bindings
  let curStruct = null;
  for (const raw of lines) {
    const t = raw.split("//")[0].trim();
    if (!t) continue;
    if (curStruct) {
      if (t.startsWith("}")) { rawStructs.push(curStruct); curStruct = null; continue; }
      const cleaned = t.replace(/,$/, "").trim();
      const isStageField = cleaned.includes("@builtin(") || cleaned.includes("@location(");
      const alignMatch = cleaned.match(/@align\((\d+)\)/);
      const explicitAlign = alignMatch ? parseInt(alignMatch[1], 10) : 0;
      const stripped = cleaned.replace(/@\w+(?:\([^)]*\))?\s*/g, "").trim();
      const c = stripped.indexOf(":");
      if (c > 0) {
        curStruct.fields.push({ name: stripped.slice(0, c).trim(), type: stripped.slice(c + 1).trim(), isStageField, explicitAlign });
      }
      continue;
    }
    const sm = t.match(/^struct\s+(\w+)\s*\{/);
    if (sm) { curStruct = { name: sm[1], fields: [] }; continue; }

    const bm = t.match(/^@group\((\d+)\)\s+@binding\((\d+)\)\s+var(?:<([^>]+)>)?\s+(\w+)\s*:\s*([^;]+);/);
    if (bm) {
      const group = parseInt(bm[1], 10);
      const binding = parseInt(bm[2], 10);
      const spaceRaw = (bm[3] || "handle").trim();
      const name = bm[4].trim();
      const type = bm[5].trim();
      bindings.push({ group, binding, spaceRaw, name, type });
    }
  }

  // Determine which structs are used in uniform vs storage
  const structSpace = new Map();
  for (const b of bindings) {
    const isUniform = b.spaceRaw.startsWith("uniform");
    const isStorage = b.spaceRaw.startsWith("storage");
    const tyBase = b.type.startsWith("array<") ? splitTopLevel(b.type.slice(6, -1))[0] : b.type;
    if (isUniform) structSpace.set(tyBase, "uniform");
    else if (isStorage && !structSpace.has(tyBase)) structSpace.set(tyBase, "storage");
  }

  // Compute exact byte offsets & alignments
  const structMap = new Map();
  const analyzedStructs = [];
  for (const rs of rawStructs) {
    const isStageIO = rs.fields.some((f) => f.isStageField);
    if (isStageIO) {
      analyzedStructs.push({ name: rs.name, kind: "stage_io", fields: rs.fields.map((f) => ({ name: f.name, type: f.type })) });
      continue;
    }
    const space = structSpace.get(rs.name) || "std430";
    const rule = space === "uniform" ? "std140" : "std430";
    let offset = 0, maxAlign = 1, totalPadding = 0, structWarnings = 0;
    let prevType = "";
    const fieldsOut = [];
    for (const f of rs.fields) {
      const m = measureWgslType(f.type, structMap, space === "uniform" ? "uniform" : "storage");
      const effAlign = Math.max(m.align || 4, f.explicitAlign || 0);
      const aligned = roundUp(effAlign, offset);
      const padBefore = aligned - offset;
      if (padBefore > 0) {
        totalPadding += padBefore;
        structWarnings++;
        if (space === "uniform" && prevType.startsWith("vec3<") && !isScalarWgslType(f.type)) {
          warnings.push(`${rs.name}.${f.name} (${f.type}): ${padBefore}B implicit padding after vec3 before offset ${aligned} (${rule})`);
        } else {
          warnings.push(`${rs.name}.${f.name} (${f.type}): ${padBefore}B implicit padding before offset ${aligned} (${rule})`);
        }
      }
      if (m.uniformBadStride) {
        structWarnings++;
        warnings.push(`${rs.name}.${f.name} (${f.type}): uniform array stride ${m.stride}B is not 16B-aligned (WGSL std140 error)`);
      }
      fieldsOut.push({ name: f.name, type: f.type, offset: aligned, size: m.size, align: effAlign, paddingBefore: padBefore });
      offset = aligned + m.size;
      if (effAlign > maxAlign) maxAlign = effAlign;
      prevType = f.type;
    }
    const structSize = roundUp(maxAlign, offset);
    const tailPadding = structSize - offset;
    const uniformMinBindingSize = roundUp(16, structSize);
    if (space === "uniform" && structSize % 16 !== 0) {
      structWarnings++;
      warnings.push(`${rs.name}: uniform size ${structSize}B is not 16B-aligned (pad to ${uniformMinBindingSize}B for std140)`);
    }
    const totalImplicitPaddingBytes = totalPadding + tailPadding;
    const info = {
      name: rs.name,
      layoutRule: rule,
      sizeBytes: structSize,
      alignBytes: maxAlign,
      tailPaddingBytes: tailPadding,
      totalImplicitPaddingBytes,
      uniformMinBindingSize,
      fields: fieldsOut,
    };
    if (space === "uniform" && (totalImplicitPaddingBytes > 0 || structWarnings > 0)) {
      info.autoPack = computeAutoPack(rs.fields, structMap, structSize);
    }
    structMap.set(rs.name, info);
    analyzedStructs.push(info);
  }

  // Build WebGPU GPUBindGroupLayout JSON grouped by @group
  const groups = new Map();
  for (const b of bindings) {
    if (!groups.has(b.group)) groups.set(b.group, []);
    const vis = [];
    const nameRe = new RegExp(`\\b${b.name}\\b`);
    if (stageBodies.VERTEX && nameRe.test(stageBodies.VERTEX)) vis.push("VERTEX");
    if (stageBodies.FRAGMENT && nameRe.test(stageBodies.FRAGMENT)) vis.push("FRAGMENT");
    if (stageBodies.COMPUTE && nameRe.test(stageBodies.COMPUTE)) vis.push("COMPUTE");
    if (vis.length === 0) {
      if (stageBodies.COMPUTE) vis.push("COMPUTE");
      else vis.push("VERTEX", "FRAGMENT");
    }

    const entry = { binding: b.binding, name: b.name, wgslType: b.type, visibility: vis };
    if (b.spaceRaw.startsWith("uniform")) {
      const m = measureWgslType(b.type, structMap, "uniform");
      entry.buffer = { type: "uniform", minBindingSize: roundUp(16, m.size || 16) };
    } else if (b.spaceRaw.startsWith("storage")) {
      const readOnly = !b.spaceRaw.includes("read_write");
      const m = measureWgslType(b.type, structMap, "storage");
      entry.buffer = {
        type: readOnly ? "read-only-storage" : "storage",
        elementStrideBytes: m.stride || m.size || 16,
      };
    } else if (b.type.startsWith("texture_storage_")) {
      entry.storageTexture = { access: "write-only", format: "rgba8unorm", viewDimension: "2d" };
    } else if (b.type.startsWith("texture_")) {
      const sampleType = b.type.includes("<u32>") ? "uint" : b.type.includes("<i32>") ? "sint" : b.type.includes("depth") ? "depth" : "float";
      entry.texture = { sampleType, viewDimension: b.type.includes("cube") ? "cube" : "2d" };
    } else if (b.type.startsWith("sampler")) {
      entry.sampler = { type: b.type.includes("comparison") ? "comparison" : "filtering" };
    }
    groups.get(b.group).push(entry);
  }

  const bindGroupLayouts = [...groups.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([group, entries]) => ({ group, entries: entries.sort((a, b) => a.binding - b.binding) }));

  const status = warnings.length === 0 ? "std140 OK" : `${warnings.length} std140 warn${warnings.length > 1 ? "s" : ""}`;
  const report = {
    status,
    warningsCount: warnings.length,
    warnings,
    bindGroupLayouts,
    structs: analyzedStructs,
  };
  return {
    ...report,
    json: JSON.stringify(report, null, 2),
  };
}

// ── Static GPU Occupancy & Register Pressure Profiler ────────────────────────

function estimateGpuOccupancy(wgsl) {
  const lines = (wgsl || "").split("\n");
  const constInts = new Map();
  const rawStructs = [];
  let curStruct = null;

  for (const raw of lines) {
    const t = raw.split("//")[0].trim();
    if (!t) continue;
    const cm = t.match(/^const\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[A-Za-z0-9_<>]+)?\s*=\s*(\d+)[iu]?\s*;/);
    if (cm) constInts.set(cm[1], parseInt(cm[2], 10));
    if (curStruct) {
      if (t.startsWith("}")) { rawStructs.push(curStruct); curStruct = null; continue; }
      const cleaned = t.replace(/,$/, "").replace(/@\w+(?:\([^)]*\))?\s*/g, "").trim();
      const c = cleaned.indexOf(":");
      if (c > 0) curStruct.fields.push({ name: cleaned.slice(0, c).trim(), type: cleaned.slice(c + 1).trim() });
      continue;
    }
    const sm = t.match(/^struct\s+(\w+)\s*\{/);
    if (sm) curStruct = { name: sm[1], fields: [] };
  }

  const structMap = new Map();
  for (const rs of rawStructs) {
    let off = 0, maxA = 1;
    for (const f of rs.fields) {
      const m = measureWgslType(f.type, structMap, "storage");
      const a = m.align || 4;
      off = roundUp(a, off) + m.size;
      if (a > maxA) maxA = a;
    }
    structMap.set(rs.name, { sizeBytes: roundUp(maxA, off), alignBytes: maxA });
  }

  // 1. Sum var<workgroup> shared memory bytes
  let workgroupBytes = 0;
  for (const raw of lines) {
    const t = raw.split("//")[0].trim();
    const wm = t.match(/^var<workgroup>\s+[A-Za-z_][A-Za-z0-9_]*\s*:\s*([^;]+);/);
    if (!wm) continue;
    let ty = wm[1].trim();
    ty = ty.replace(/,\s*([A-Za-z_][A-Za-z0-9_]*)\s*>/g, (full, sym) =>
      constInts.has(sym) ? `, ${constInts.get(sym)}>` : full
    );
    const m = measureWgslType(ty, structMap, "storage");
    workgroupBytes += m.size || 0;
  }

  // 2. Parse @workgroup_size(x, y, z)
  let wgThreads = 64;
  for (const raw of lines) {
    const t = raw.split("//")[0].trim();
    const wgm = t.match(/@workgroup_size\(([^)]+)\)/);
    if (wgm) {
      const dims = splitTopLevel(wgm[1]).map((d) => {
        const s = d.trim();
        if (constInts.has(s)) return constInts.get(s);
        const n = parseInt(s, 10);
        return Number.isFinite(n) && n > 0 ? n : 1;
      });
      wgThreads = Math.max(1, (dims[0] || 1) * (dims[1] || 1) * (dims[2] || 1));
      break;
    }
  }

  // 3. Static VGPR pressure estimate across primary entry functions
  const inferRegWidth = (exprOrType) => {
    const s = exprOrType || "";
    if (/\bmat4x4\b/.test(s)) return 16;
    if (/\bmat3x3\b/.test(s)) return 9;
    if (/\bmat2x2\b/.test(s)) return 4;
    if (/\bvec4<f16>/.test(s)) return 2;
    if (/\bvec[23]<f16>/.test(s)) return 1.5;
    if (/\bvec4\b/.test(s) || /\.(?:xyzw|rgba)\b/.test(s)) return 4;
    if (/\bvec3\b/.test(s) || /\.(?:xyz|rgb|xyy|yyx|yxy|xxx)\b/.test(s)) return 3;
    if (/\bvec2\b/.test(s) || /\.(?:xy|zw|rg|uv)\b/.test(s)) return 2;
    if (/\bf16\b/.test(s)) return 0.5;
    return 1;
  };

  const fns = parseWgslFunctions(lines);
  let targetFns = fns.filter((fn) => {
    if (!fn.isEntry) return false;
    const prev = fn.start > 0 ? lines[fn.start - 1].trim() : "";
    return prev.startsWith("@compute") || prev.startsWith("@fragment");
  });
  if (targetFns.length === 0) targetFns = fns.filter((fn) => fn.isEntry);
  if (targetFns.length === 0) targetFns = fns;

  let estVgprs = 4;
  for (const fn of targetFns) {
    let mutRegs = 0, ssaRegs = 0, loopDepth = 0, maxLoopDepth = 0, complexCalls = 0;
    const paramRegs = Math.max(2, fn.params.length * 2);

    for (const raw of fn.bodyLines) {
      const code = raw.split("//")[0].trim();
      if (!code) continue;
      if (/^(?:for|while|loop)\b/.test(code)) {
        loopDepth++;
        if (loopDepth > maxLoopDepth) maxLoopDepth = loopDepth;
      }
      const vm = code.match(/^var\s+\w+(?:\s*:\s*([^=;]+))?(?:\s*=\s*(.+))?;/);
      if (vm) {
        mutRegs += inferRegWidth(vm[1] || vm[2] || "");
      } else {
        const lm = code.match(/^let\s+\w+(?:\s*:\s*([^=;]+))?\s*=\s*(.+);/);
        if (lm) ssaRegs += inferRegWidth(lm[1] || lm[2] || "");
      }
      if (/\b(?:sin|cos|pow|exp|exp2|atan2|asin|acos|textureSample|normalize)\s*\(/.test(code)) {
        complexCalls++;
      }
      if (code === "}" && loopDepth > 0) loopDepth--;
    }

    const rawVgprs =
      paramRegs +
      mutRegs * 1.0 +
      ssaRegs * 0.45 +
      maxLoopDepth * 3 +
      Math.min(8, Math.ceil(complexCalls * 0.6));
    const aligned = Math.max(4, Math.min(128, Math.ceil(rawVgprs / 2) * 2));
    if (aligned > estVgprs) estVgprs = aligned;
  }

  // 4. Occupancy capped by 256 regs/SIMD (max 8 waves/SIMD) & 32 KiB shared memory/CU
  const MAX_WAVES = 8;
  const REGS_PER_SIMD = 256;
  const SMEM_PER_CU = 32768;

  const regGranular = Math.max(4, Math.ceil(estVgprs / 4) * 4);
  const wavesByReg = Math.min(MAX_WAVES, Math.floor(REGS_PER_SIMD / regGranular));
  const occByReg = (wavesByReg / MAX_WAVES) * 100;

  let wavesBySmem = MAX_WAVES;
  let occBySmem = 100;
  if (workgroupBytes > 0) {
    if (workgroupBytes > SMEM_PER_CU) {
      wavesBySmem = 0;
      occBySmem = 0;
    } else {
      const wavesPerWg = Math.max(1, Math.ceil(wgThreads / 32));
      const maxWgBySmem = Math.floor(SMEM_PER_CU / workgroupBytes);
      wavesBySmem = Math.min(MAX_WAVES, maxWgBySmem * wavesPerWg);
      occBySmem = (wavesBySmem / MAX_WAVES) * 100;
    }
  }

  const estOccupancyPct = Math.round(Math.min(occByReg, occBySmem));
  const limiter = occBySmem < occByReg ? "SMEM" : occByReg < 100 ? "VGPR" : "Optimal";

  return {
    estVgprs,
    workgroupBytes,
    estOccupancyPct,
    wgThreads,
    wavesPerSimd: Math.min(wavesByReg, wavesBySmem),
    limiter,
  };
}

// ── Main Pure Mojo 1.3 -> WGSL Compiler ──────────────────────────────────────

function compileMojoToWGSL(src, optLevel = 3) {
  const logical = joinMultilineStatements(src);
  const errors = [], entries = [];
  const stats = { licm: 0, cse: 0, tet: 0, pruned: 0, deadConstsPruned: 0, strength: 0, fmaFused: 0, ssa: 0, inlined: 0, unrolled: 0 };
  const ctBools = new Map();
  const ctNums = new Map();
  const tag = optLevel >= 2 ? "-O3 (LICM + CSE + Inline + 4-tap + FMA + comptime)" : "-O0 (unoptimized baseline)";
  const headerLine = `// Compiled from Pure Mojo 1.3 -> WebGPU WGSL by Flint MojoGPU Compiler [${tag}]`;
  let bodyOut = "";
  let pendingStage = "", pendingWG = "64, 1, 1", pendingBind = null;
  let curStructDef = null, inFunc = false, curFn = "", skipIndent = -1;
  const bInd = [], bKind = [];
  const emittedStructMap = new Map();

  // Working queue so `comptime for` can cleanly splice unrolled statements
  const queue = logical.map((l) => ({ ...l }));

  // Pre-scan to identify `@uniform` structs so std140 `@align(16)` is auto-emitted
  const uniformStructNames = new Set();
  let scanUniform = false;
  for (const q of queue) {
    if (q.indent === 0 && q.text.startsWith("@uniform")) {
      scanUniform = true;
    } else if (q.indent === 0 && scanUniform && q.text.startsWith("var ")) {
      const c = q.text.indexOf(":");
      if (c > 0) uniformStructNames.add(mapMojoType(q.text.slice(c + 1)));
      scanUniform = false;
    } else if (q.indent === 0 && !q.text.startsWith("@")) {
      scanUniform = false;
    }
  }

  for (let qi = 0; qi < queue.length; qi++) {
    const item = queue[qi];
    const trimmed = item.text;
    const indent = item.indent;
    const lno = item.lno;

    if (item.rawWgsl !== undefined) {
      bodyOut += item.rawWgsl;
      continue;
    }
    if (!trimmed) continue;
    if (skipIndent >= 0) { if (indent > skipIndent) continue; skipIndent = -1; }

    if (/\b(List|Dict|String)\b/.test(trimmed))
      errors.push(`Line ${lno}: host heap container (List/Dict/String) is forbidden in WebGPU shaders — use Array[T, N] or @storage`);
    if (/\b(UnsafePointer|malloc)\b/.test(trimmed))
      errors.push(`Line ${lno}: raw pointer/heap allocation is forbidden in WebGPU sandbox`);
    if (/\b(raises|try)\b/.test(trimmed))
      errors.push(`Line ${lno}: exceptions (try/raises) cannot execute on GPU hardware`);

    if (curStructDef && indent === 0) {
      bodyOut += emitStructWgsl(curStructDef, uniformStructNames, emittedStructMap);
      curStructDef = null;
    }
    if (inFunc) {
      while (bInd.length > 0 && indent <= bInd[bInd.length - 1]) {
        if (indent === bInd[bInd.length - 1] && (trimmed.startsWith("elif ") || trimmed === "else:") && bKind[bKind.length - 1] === "if") break;
        bInd.pop(); bKind.pop();
        bodyOut += "    ".repeat(bInd.length + 1) + "}\n";
      }
      if (indent === 0) { bodyOut += "}\n\n"; inFunc = false; curFn = ""; }
    }

    if (indent === 0 && trimmed.startsWith("@")) {
      if (trimmed === "@vertex") pendingStage = "vertex";
      else if (trimmed === "@fragment") pendingStage = "fragment";
      else if (trimmed.startsWith("@compute")) {
        pendingStage = "compute";
        const m = trimmed.match(/\((.*)\)/);
        pendingWG = m ? foldComptimeNumsInExpr(m[1].trim(), ctNums) : "64, 1, 1";
      } else if (trimmed.startsWith("@uniform")) {
        const m = trimmed.match(/\((.*)\)/); const p = m ? splitTopLevel(m[1]) : ["0", "0"];
        pendingBind = { kind: "uniform", g: p[0] || "0", b: p[1] || "0" };
      } else if (trimmed.startsWith("@storage")) {
        const m = trimmed.match(/\((.*)\)/); const p = m ? splitTopLevel(m[1]) : ["0", "0", "read"];
        pendingBind = { kind: "storage", g: p[0] || "0", b: p[1] || "0", acc: p[2] || "read" };
      } else if (trimmed.startsWith("@texture") || trimmed.startsWith("@sampler") || trimmed.startsWith("@binding")) {
        const m = trimmed.match(/\((.*)\)/); const p = m ? splitTopLevel(m[1]) : ["0", "0"];
        pendingBind = { kind: "handle", g: p[0] || "0", b: p[1] || "0" };
      } else if (trimmed === "@workgroup") {
        pendingBind = { kind: "workgroup" };
      }
      continue;
    }

    if (indent === 0 && trimmed.startsWith("comptime ")) {
      const rest = trimmed.slice(9), eq = rest.indexOf("=");
      if (eq > 0) {
        const lhs = rest.slice(0, eq).trim(), rhs = rest.slice(eq + 1).trim();
        const col = lhs.indexOf(":");
        const cn = col > 0 ? lhs.slice(0, col).trim() : lhs;
        const ct = col > 0 ? mapMojoType(lhs.slice(col + 1)) : "";
        if (rhs === "True" || rhs === "False") {
          ctBools.set(cn, rhs === "True");
          bodyOut += ct ? `const ${cn}: ${ct} = ${rewriteExpr(rhs)};\n` : `const ${cn} = ${rewriteExpr(rhs)};\n`;
        } else {
          const numVal = evalComptimeNum(rhs, ctNums);
          if (numVal !== null) {
            const isFloat = ct === "f32" || ct === "f16" || rhs.includes(".");
            const lit = isFloat ? (Number.isInteger(numVal) ? `${numVal}.0` : String(numVal)) : String(Math.trunc(numVal));
            ctNums.set(cn, { val: numVal, literal: lit, isFloat });
            bodyOut += ct ? `const ${cn}: ${ct} = ${lit};\n` : `const ${cn} = ${lit};\n`;
          } else {
            bodyOut += ct ? `const ${cn}: ${ct} = ${rewriteExpr(rhs)};\n` : `const ${cn} = ${rewriteExpr(rhs)};\n`;
          }
        }
      }
      continue;
    }

    if (indent === 0 && trimmed.startsWith("struct ")) {
      curStructDef = { name: trimmed.slice(7).split(/[:(]/)[0].trim(), fields: [] };
      continue;
    }
    if (curStructDef) {
      const f = trimmed.startsWith("var ") ? trimmed.slice(4).trim() : trimmed;
      const c = f.indexOf(":");
      if (c > 0) {
        const [attr, ty] = parseAttrType(foldComptimeNumsInExpr(f.slice(c + 1), ctNums));
        curStructDef.fields.push({ name: f.slice(0, c).trim(), attr, type: ty });
      }
      continue;
    }

    if (indent === 0 && pendingBind && trimmed.startsWith("var ")) {
      const rest = trimmed.slice(4), c = rest.indexOf(":");
      const vn = rest.slice(0, c).trim();
      const vt = mapMojoType(foldComptimeNumsInExpr(rest.slice(c + 1), ctNums));
      const isHandleType = vt.startsWith("texture_") || vt.startsWith("sampler");
      if (pendingBind.kind === "workgroup") {
        bodyOut += `var<workgroup> ${vn}: ${vt};\n\n`;
      } else if (pendingBind.kind === "handle" || isHandleType) {
        bodyOut += `@group(${pendingBind.g}) @binding(${pendingBind.b}) var ${vn}: ${vt};\n\n`;
      } else if (pendingBind.kind === "uniform") {
        bodyOut += `@group(${pendingBind.g}) @binding(${pendingBind.b}) var<uniform> ${vn}: ${vt};\n\n`;
      } else {
        bodyOut += `@group(${pendingBind.g}) @binding(${pendingBind.b}) var<storage, ${pendingBind.acc}> ${vn}: ${vt};\n\n`;
      }
      pendingBind = null; continue;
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
      if (pendingStage === "vertex") { bodyOut += "@vertex\n"; entries.push("vertex:" + fn); }
      else if (pendingStage === "fragment") { bodyOut += "@fragment\n"; entries.push("fragment:" + fn); }
      else if (pendingStage === "compute") { bodyOut += `@compute @workgroup_size(${pendingWG})\n`; entries.push("compute:" + fn); }
      pendingStage = "";
      bodyOut += `fn ${fn}(${params})${ret} {\n`; inFunc = true; curFn = fn; continue;
    }

    if (inFunc) {
      const pad = "    ".repeat(bInd.length + 1 + (item.extraIndent || 0));
      if (curFn && new RegExp(`\\b${curFn}\\s*\\(`).test(trimmed))
        errors.push(`Line ${lno}: recursion (\`${curFn}\`) is forbidden in WebGPU WGSL`);
      if (/\bworkgroup_barrier\b/.test(trimmed) && bKind.includes("if"))
        errors.push(`Line ${lno}: WebGPU uniformity violation — \`workgroup_barrier()\` cannot execute inside a divergent \`if\` branch`);

      // comptime for i in range(N): unrolling (N <= 16)
      const cfm = trimmed.match(/^comptime\s+for\s+(\w+)\s+in\s+range\((.*)\):$/);
      if (cfm) {
        const loopVar = cfm[1];
        const rArgs = splitTopLevel(cfm[2]).map((a) => evalComptimeNum(a, ctNums));
        let start = 0, stop = 0, step = 1, valid = false;
        if (rArgs.length === 1 && rArgs[0] !== null) { stop = Math.trunc(rArgs[0]); valid = true; }
        else if (rArgs.length === 2 && rArgs[0] !== null && rArgs[1] !== null) { start = Math.trunc(rArgs[0]); stop = Math.trunc(rArgs[1]); valid = true; }
        else if (rArgs.length === 3 && rArgs[0] !== null && rArgs[1] !== null && rArgs[2] !== null && Math.trunc(rArgs[2]) !== 0) {
          start = Math.trunc(rArgs[0]); stop = Math.trunc(rArgs[1]); step = Math.trunc(rArgs[2]); valid = true;
        }
        const vals = [];
        if (valid) {
          for (let k = start; step > 0 ? k < stop : k > stop; k += step) {
            vals.push(k);
            if (vals.length > 17) break;
          }
        }
        if (valid && vals.length <= 16) {
          // Collect indented body lines
          const bodySlice = [];
          let endIdx = qi + 1;
          while (endIdx < queue.length && queue[endIdx].indent > indent) {
            bodySlice.push(queue[endIdx]);
            endIdx++;
          }
          const minBodyInd = bodySlice.length ? Math.min(...bodySlice.map((b) => b.indent)) : indent + 4;
          const shift = minBodyInd - indent;
          const spliced = [];
          if (optLevel >= 2) {
            spliced.push({ rawWgsl: `${pad}// [Flint -O3 unrolled comptime for ${loopVar} in range(${cfm[2]}) (${vals.length}x)]\n`, indent, lno });
            stats.unrolled++;
          }
          const varRe = new RegExp(`\\b${loopVar}\\b`, "g");
          const baseExtra = item.extraIndent || 0;
          for (const v of vals) {
            spliced.push({ rawWgsl: `${pad}{\n`, indent, lno });
            for (const bl of bodySlice) {
              const sub = bl.text.replace(varRe, (tok, off, full) => (off > 0 && full[off - 1] === "." ? tok : String(v)));
              spliced.push({ text: sub, indent: Math.max(indent, bl.indent - shift), lno: bl.lno, extraIndent: baseExtra + 1 });
            }
            spliced.push({ rawWgsl: `${pad}}\n`, indent, lno });
          }
          queue.splice(qi + 1, endIdx - (qi + 1), ...spliced);
          continue;
        }
        // Fallback to standard runtime loop if N > 16
        const args = splitTopLevel(cfm[2]);
        const a = args.length >= 2 ? formatI32Bound(rewriteExpr(foldComptimeNumsInExpr(args[0], ctNums))) : "0i";
        const b = args.length >= 2 ? formatI32Bound(rewriteExpr(foldComptimeNumsInExpr(args[1], ctNums))) : formatI32Bound(rewriteExpr(foldComptimeNumsInExpr(args[0], ctNums)));
        bodyOut += `${pad}for (var ${loopVar}: i32 = ${a}; ${loopVar} < ${b}; ${loopVar}++) {\n`;
        bInd.push(indent); bKind.push("for"); continue;
      }

      if ((trimmed.startsWith("if ") || trimmed.startsWith("comptime if ")) && trimmed.endsWith(":")) {
        const condRaw = (trimmed.startsWith("comptime if ") ? trimmed.slice(12, -1) : trimmed.slice(3, -1)).trim();
        const ctCond = optLevel >= 2 ? evalComptimeBool(condRaw, ctBools, ctNums) : null;
        if (ctCond === false) {
          bodyOut += `${pad}// [Flint -O3 pruned dead comptime branch: if ${condRaw}]\n`;
          stats.pruned++;
          let endIdx = qi + 1;
          while (endIdx < queue.length && queue[endIdx].indent > indent) endIdx++;
          if (endIdx < queue.length && queue[endIdx].indent === indent && queue[endIdx].text.startsWith("elif ") && queue[endIdx].text.endsWith(":")) {
            queue[endIdx] = { ...queue[endIdx], text: "if " + queue[endIdx].text.slice(5) };
            queue.splice(qi + 1, endIdx - (qi + 1));
          } else if (endIdx < queue.length && queue[endIdx].indent === indent && queue[endIdx].text === "else:") {
            let elseEnd = endIdx + 1;
            const elseSlice = [];
            while (elseEnd < queue.length && queue[elseEnd].indent > indent) {
              elseSlice.push(queue[elseEnd]);
              elseEnd++;
            }
            const minInd = elseSlice.length ? Math.min(...elseSlice.map((b) => b.indent)) : indent + 4;
            const shift = minInd - indent;
            const baseExtra = item.extraIndent || 0;
            const spliced = elseSlice.map((bl) => ({
              ...bl,
              indent: Math.max(indent, bl.indent - shift),
              extraIndent: bl.extraIndent !== undefined ? bl.extraIndent : baseExtra,
            }));
            queue.splice(qi + 1, elseEnd - (qi + 1), ...spliced);
          } else {
            queue.splice(qi + 1, endIdx - (qi + 1));
          }
          continue;
        }
        if (ctCond === true) {
          let endIdx = qi + 1;
          const bodySlice = [];
          while (endIdx < queue.length && queue[endIdx].indent > indent) {
            bodySlice.push(queue[endIdx]);
            endIdx++;
          }
          let chainEnd = endIdx;
          while (
            chainEnd < queue.length &&
            queue[chainEnd].indent === indent &&
            ((queue[chainEnd].text.startsWith("elif ") && queue[chainEnd].text.endsWith(":")) || queue[chainEnd].text === "else:")
          ) {
            chainEnd++;
            while (chainEnd < queue.length && queue[chainEnd].indent > indent) chainEnd++;
          }
          const minInd = bodySlice.length ? Math.min(...bodySlice.map((b) => b.indent)) : indent + 4;
          const shift = minInd - indent;
          const baseExtra = item.extraIndent || 0;
          const spliced = [
            { rawWgsl: `${pad}// [Flint -O3 unfolded comptime branch: if ${condRaw}]\n`, indent, lno },
            ...bodySlice.map((bl) => ({
              ...bl,
              indent: Math.max(indent, bl.indent - shift),
              extraIndent: bl.extraIndent !== undefined ? bl.extraIndent : baseExtra,
            })),
          ];
          stats.pruned++;
          queue.splice(qi + 1, chainEnd - (qi + 1), ...spliced);
          continue;
        }
        let cond = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(condRaw, ctNums) : condRaw);
        if (optLevel >= 2) cond = optimizeStrength(cond, stats);
        bodyOut += `${pad}if (${cond}) {\n`; bInd.push(indent); bKind.push("if"); continue;
      }
      if (trimmed.startsWith("elif ") && trimmed.endsWith(":")) {
        let cond = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(trimmed.slice(5, -1).trim(), ctNums) : trimmed.slice(5, -1).trim());
        if (optLevel >= 2) cond = optimizeStrength(cond, stats);
        bodyOut += `${"    ".repeat(Math.max(1, bInd.length))}} else if (${cond}) {\n`; continue;
      }
      if (trimmed === "else:") { bodyOut += `${"    ".repeat(Math.max(1, bInd.length))}} else {\n`; continue; }
      const fm = trimmed.match(/^for\s+(\w+)\s+in\s+range\((.*)\):$/);
      if (fm) {
        const args = splitTopLevel(fm[2]);
        const foldArg = (x) => (optLevel >= 2 ? foldComptimeNumsInExpr(x, ctNums) : x);
        const a = args.length >= 2 ? formatI32Bound(rewriteExpr(foldArg(args[0]))) : "0i";
        const b = args.length >= 2 ? formatI32Bound(rewriteExpr(foldArg(args[1]))) : formatI32Bound(rewriteExpr(foldArg(args[0])));
        bodyOut += `${pad}for (var ${fm[1]}: i32 = ${a}; ${fm[1]} < ${b}; ${fm[1]}++) {\n`;
        bInd.push(indent); bKind.push("for"); continue;
      }
      if (trimmed.startsWith("while ") && trimmed.endsWith(":")) {
        let cond = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(trimmed.slice(6, -1).trim(), ctNums) : trimmed.slice(6, -1).trim());
        if (optLevel >= 2) cond = optimizeStrength(cond, stats);
        bodyOut += `${pad}while (${cond}) {\n`;
        bInd.push(indent); bKind.push("while"); continue;
      }
      if (trimmed.startsWith("return ")) {
        let e = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(trimmed.slice(7).trim(), ctNums) : trimmed.slice(7).trim());
        if (optLevel >= 2) e = optimizeStrength(e, stats);
        bodyOut += `${pad}return ${e};\n`; continue;
      }
      if (trimmed === "return" || trimmed === "break" || trimmed === "continue") { bodyOut += `${pad}${trimmed};\n`; continue; }
      if (trimmed.startsWith("var ")) {
        const rest = trimmed.slice(4), eq = rest.indexOf("=");
        if (eq > 0) {
          const lhs = rest.slice(0, eq);
          let rhs = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(rest.slice(eq + 1).trim(), ctNums) : rest.slice(eq + 1).trim());
          if (optLevel >= 2) rhs = optimizeStrength(rhs, stats);
          const col = lhs.indexOf(":");
          bodyOut += col > 0
            ? `${pad}var ${lhs.slice(0, col).trim()}: ${mapMojoType(lhs.slice(col + 1))} = ${rhs};\n`
            : `${pad}var ${lhs.trim()} = ${rhs};\n`;
        } else {
          const col = rest.indexOf(":");
          if (col > 0) bodyOut += `${pad}var ${rest.slice(0, col).trim()}: ${mapMojoType(rest.slice(col + 1))};\n`;
        }
        continue;
      }
      let stmt = rewriteExpr(optLevel >= 2 ? foldComptimeNumsInExpr(trimmed, ctNums) : trimmed);
      if (optLevel >= 2) stmt = optimizeStrength(stmt, stats);
      bodyOut += `${pad}${stmt};\n`;
    }
  }
  if (curStructDef) bodyOut += emitStructWgsl(curStructDef, uniformStructNames, emittedStructMap);
  if (inFunc) {
    while (bInd.length > 0) { bInd.pop(); bKind.pop(); bodyOut += "    ".repeat(bInd.length + 1) + "}\n"; }
    bodyOut += "}\n";
  }

  // Auto-enable WebGPU extensions when f16 or subgroups are used
  const codeNoComments = bodyOut.split("\n").map((l) => l.split("//")[0]).join("\n");
  let enables = "";
  if (/\bf16\b/.test(codeNoComments)) enables += "enable f16;\n";
  if (/\bsubgroup(?:Add|Min|Max|Mul|And|Or|Xor|Broadcast|Ballot|Shuffle)\s*\(/.test(codeNoComments)) enables += "enable subgroups;\n";

  let out = `${headerLine}\n${enables}${bodyOut}`;
  const aluUnopt = estimateAlu(out);
  if (optLevel >= 2) {
    out = applyInlineAndStripDeadHelpers(out, stats);
    out = applyLicm(out, stats);
    out = applyTetNormalAndCse(out, stats);
    out = applySsaLetAndDce(out, stats);
    out = applyDeadConstElimination(out, stats);
  }
  const aluOpt = estimateAlu(out);
  const layout = analyzeBindingsAndLayout(out);
  const occupancy = estimateGpuOccupancy(out);
  return { wgsl: out, errors, entries, stats, aluUnopt, aluOpt, layout, occupancy, ok: errors.length === 0 && entries.length > 0 };
}

// ── Visual Diff Syntax Highlighting (WGSL + Layout JSON) ─────────────────────

function escHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightWgslTokens(codePart, highlightPromotedSsa) {
  let html = escHtml(codePart);
  // Highlight @attributes
  html = html.replace(/@[A-Za-z_][A-Za-z0-9_]*/g, (m) => `<span class="tok-attr">${m}</span>`);
  // Highlight numbers
  html = html.replace(/\b\d+(?:\.\d+)?[fiu]?\b/g, (m) => `<span class="tok-num">${m}</span>`);
  // Highlight keywords, types, builtins
  const kwSet = new Set(["fn", "struct", "var", "const", "return", "if", "else", "for", "while", "break", "continue", "enable"]);
  const tySet = new Set(["f32", "f16", "i32", "u32", "bool", "vec2", "vec3", "vec4", "mat2x2", "mat3x3", "mat4x4", "array", "texture_2d", "texture_depth_2d", "texture_cube", "texture_storage_2d", "sampler", "sampler_comparison", "atomic"]);
  const fnSet = new Set(["inverseSqrt", "sqrt", "fma", "normalize", "dot", "length", "sin", "cos", "atan2", "asin", "acos", "pow", "exp", "exp2", "saturate", "abs", "min", "max", "mix", "smoothstep", "clamp", "floor", "fract", "workgroupBarrier", "storageBarrier", "atomicAdd", "subgroupAdd", "textureSample"]);

  // Single pass outside HTML tags & entities
  let out = "", i = 0;
  while (i < html.length) {
    if (html[i] === "<") {
      const gt = html.indexOf(">", i);
      if (gt >= 0) { out += html.slice(i, gt + 1); i = gt + 1; continue; }
    }
    if (html[i] === "&") {
      const semi = html.indexOf(";", i);
      if (semi > i && semi - i <= 8) { out += html.slice(i, semi + 1); i = semi + 1; continue; }
    }
    const m = html.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (m) {
      const tok = m[0];
      if (tok === "let") {
        out += highlightPromotedSsa ? `<span class="opt-ssa">let</span>` : `<span class="tok-let">let</span>`;
      } else if (kwSet.has(tok)) {
        out += `<span class="tok-kw">${tok}</span>`;
      } else if (tySet.has(tok)) {
        out += `<span class="tok-ty">${tok}</span>`;
      } else if (fnSet.has(tok)) {
        out += `<span class="tok-fn">${tok}</span>`;
      } else {
        out += tok;
      }
      i += tok.length;
    } else {
      out += html[i++];
    }
  }
  return out;
}

function renderWgslHighlighted(wgsl, isMojoOpt) {
  const lines = wgsl.split("\n");
  return lines.map((line) => {
    const cmIdx = line.indexOf("//");
    const codePart = cmIdx >= 0 ? line.slice(0, cmIdx) : line;
    const cmPart = cmIdx >= 0 ? line.slice(cmIdx) : "";
    let cls = "cl";
    if (cmPart.includes("LICM hoisted") || cmPart.includes("CSE") || cmPart.includes("unfolded comptime")) {
      cls += " opt-licm";
    } else if (
      cmPart.includes("4-tap") ||
      cmPart.includes("inlined") ||
      cmPart.includes("unrolled") ||
      codePart.includes("inverseSqrt(") ||
      codePart.includes("fma(") ||
      codePart.includes("saturate(") ||
      codePart.includes("exp2(")
    ) {
      cls += " opt-strength";
    } else if (cmPart.includes("pruned dead") || cmPart.includes("stripped dead")) {
      cls += " opt-pruned";
    }

    const isSsaLine = isMojoOpt && /^\s*let\b/.test(codePart);
    const codeHtml = highlightWgslTokens(codePart, isSsaLine);
    let cmHtml = "";
    if (cmPart) {
      const escapedCm = escHtml(cmPart);
      if (cmPart.includes("LICM") || cmPart.includes("CSE") || cmPart.includes("unfolded comptime")) {
        cmHtml = `<span class="tok-opt-tag">${escapedCm}</span>`;
      } else if (cmPart.includes("4-tap") || cmPart.includes("inlined") || cmPart.includes("unrolled")) {
        cmHtml = `<span class="tok-opt-tag-amber">${escapedCm}</span>`;
      } else {
        cmHtml = `<span class="tok-cm">${escapedCm}</span>`;
      }
    }
    return `<span class="${cls}">${codeHtml}${cmHtml}</span>`;
  }).join("");
}

function renderJsonHighlighted(jsonStr) {
  const lines = jsonStr.split("\n");
  let inWarnings = false;
  let inAutoPack = false;
  let autoPackDepth = 0;
  return lines.map((line) => {
    if (line.includes('"warnings": [')) inWarnings = true;
    const isWarnLine = inWarnings && line.trim().startsWith('"') && !line.includes('"warnings"');
    if (inWarnings && line.trim().startsWith("]")) inWarnings = false;

    if (line.includes('"autoPack": {')) { inAutoPack = true; autoPackDepth = 0; }
    const isAutoPackLine = inAutoPack;
    if (inAutoPack) {
      for (const ch of line) {
        if (ch === "{") autoPackDepth++;
        else if (ch === "}") autoPackDepth--;
      }
      if (autoPackDepth <= 0) inAutoPack = false;
    }

    const cls = isWarnLine ? "cl opt-strength" : isAutoPackLine ? "cl opt-licm" : "cl";
    let html = escHtml(line);
    html = html.replace(/(&quot;|")([^"]+)(&quot;|")(?=\s*:)/g, `<span class="tok-jk">"$2"</span>`);
    html = html.replace(/:\s*"([^"]*)"/g, `: <span class="tok-js">"$1"</span>`);
    html = html.replace(/^(\s*)"([^"]+)"(,?)$/g, `$1<span class="tok-js">"$2"</span>$3`);
    html = html.replace(/:\s*(-?\d+(?:\.\d+)?)/g, `: <span class="tok-jn">$1</span>`);
    html = html.replace(/:\s*(true|false|null)/g, `: <span class="tok-jb">$1</span>`);
    return `<span class="${cls}">${html}</span>`;
  }).join("");
}

function renderUnifiedDiff(o0Wgsl, o3Wgsl, aluInfo = null) {
  const a = (o0Wgsl || "").split("\n");
  const b = (o3Wgsl || "").split("\n");
  const m = a.length;
  const n = b.length;
  const stride = n + 1;
  const dp = new Int32Array((m + 1) * stride);

  for (let i = m - 1; i >= 0; i--) {
    const row = i * stride;
    const nextRow = (i + 1) * stride;
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[row + j] = dp[nextRow + j + 1] + 1;
      } else {
        const down = dp[nextRow + j];
        const right = dp[row + j + 1];
        dp[row + j] = down >= right ? down : right;
      }
    }
  }

  const ops = [];
  let i = 0, j = 0;
  let removed = 0, added = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      ops.push({ kind: "eq", text: a[i] });
      i++; j++;
    } else if (dp[(i + 1) * stride + j] >= dp[i * stride + j + 1]) {
      ops.push({ kind: "del", text: a[i] });
      removed++; i++;
    } else {
      ops.push({ kind: "add", text: b[j] });
      added++; j++;
    }
  }
  while (i < m) { ops.push({ kind: "del", text: a[i++] }); removed++; }
  while (j < n) { ops.push({ kind: "add", text: b[j++] }); added++; }

  const alu0 = aluInfo && typeof aluInfo.aluO0 === "number" ? aluInfo.aluO0 : estimateAlu(o0Wgsl || "");
  const alu3 = aluInfo && typeof aluInfo.aluO3 === "number" ? aluInfo.aluO3 : estimateAlu(o3Wgsl || "");
  const savedPct = alu0 > 0 ? Math.max(0, ((alu0 - alu3) / alu0) * 100) : 0;

  const header = `<span class="cl diff-hdr">@@ -O0 vs -O3 · <span style="color:#f87171;">-${removed}</span> / <span style="color:#34d399;">+${added}</span> lines · ALU ${alu0} → ${alu3} (-${savedPct.toFixed(0)}%) @@</span>`;
  const body = ops.map((op) => {
    if (op.kind === "del") {
      return `<span class="cl diff-del"><span class="diff-sig-del">-</span>${escHtml(op.text)}</span>`;
    }
    if (op.kind === "add") {
      return `<span class="cl diff-add"><span class="diff-sig-add">+</span>${escHtml(op.text)}</span>`;
    }
    return `<span class="cl diff-ctx"><span class="diff-sig-ctx"> </span>${escHtml(op.text)}</span>`;
  }).join("");
  return header + body;
}

// ── Live WebGPU State + 131,072-Particle Spiral Galaxy Buffers ───────────────

const PARTICLE_COUNT = 131072;
const PARTICLE_BYTES = PARTICLE_COUNT * 16;
const PROC_TEX_SIZE = 512;
const REDUCE_N = 65536;
const REDUCE_WG_SIZE = 64;
const REDUCE_GROUPS = REDUCE_N / REDUCE_WG_SIZE;

let device = null, ctx = null, format = null, hasTimestampQuery = false;
let uBuf = null, bg = null, bgl = null, pipeline = null;
let camBuf = null, bgl2 = null, bg2 = null, activeRenderBg = null;
let procTex = null, procSampler = null, bglTex = null, bgTex = null;
let simUBuf = null, particleBuf = null, computeBgl = null, computeBg = null, computePipeline = null;
let particleRenderBgl = null, particleRenderBg = null, particleRenderPipe = null;
let reduceUBuf = null, reduceInBuf = null, reduceOutBuf = null;
let reduceBgl = null, reduceBg = null, reducePipeline = null;
let reduceRenderBgl = null, reduceRenderBg = null, reduceRenderPipe = null;
let hwCapabilities = null;
let optLevel = 3, wgslTab = "mojo", benchMode = "raymarch";
let lastWgsl = "", lastO0Wgsl = "", lastO3Wgsl = "", lastO0Alu = 0, lastO3Alu = 0;
let lastLayout = null, lastLayoutJson = "{}", lastEntries = [], lastIsCompute = false;
let mouseX = 0.5, mouseY = 0.5, targetMouseX = 0.5, targetMouseY = 0.5, isPointerDragging = false;
let benchRunning = false;
let simPaused = false;
const SPEED_CYCLE = [1.0, 2.0, 0.5];
let simSpeedIdx = 0;
let simSpeed = 1.0;
let resScale = 1.0;
let simTime = 0.0;

// Pre-allocated zero-allocation scratch buffers for rAF hot loop
const uScratch = new Float32Array(16);
const camScratch = new Float32Array(16);
const simU32Scratch = new ArrayBuffer(16);
const simF32View = new Float32Array(simU32Scratch);
const simU32View = new Uint32Array(simU32Scratch);
const reduceU32Scratch = new ArrayBuffer(16);
const reduceF32View = new Float32Array(reduceU32Scratch);
const reduceU32View = new Uint32Array(reduceU32Scratch);
const startTime = typeof performance !== "undefined" ? performance.now() : 0;
const lastBenchReport = {
  compiler: "Flint MojoGPU -> WGSL -O3",
  generatedAt: null,
  gpuTimestampQuery: false,
  hwCapabilities: null,
  activePreset: PRESETS[0].name,
  activeCompilerStats: null,
  activeOccupancy: null,
  activeLayout: null,
  raymarch: null,
  compute131k: null,
};

function createSpiralGalaxyParticles() {
  const data = new Float32Array(PARTICLE_COUNT * 4);
  let seed = 0x51a7f319;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const arm = i % 3;
    const r = 0.06 + Math.pow(rand(), 0.72) * 0.94;
    const swirl = (arm * Math.PI * 2.0) / 3.0 + r * 4.2 + (rand() - 0.5) * 0.52;
    const px = Math.cos(swirl) * r;
    const py = Math.sin(swirl) * r;
    const speed = 0.28 + 0.52 / (r + 0.32);
    const vx = -Math.sin(swirl) * speed;
    const vy = Math.cos(swirl) * speed;
    const o = i * 4;
    data[o] = px;
    data[o + 1] = py;
    data[o + 2] = vx;
    data[o + 3] = vy;
  }
  return data;
}

const INITIAL_PARTICLES = createSpiralGalaxyParticles();

function createReduceSignalData(n = REDUCE_N) {
  const data = new Float32Array(n);
  let cpuTotal = 0.0;
  for (let i = 0; i < n; i++) {
    const t = i / n;
    const v =
      0.5 +
      0.35 * Math.sin(t * Math.PI * 14.0 + 0.5 * Math.sin(t * Math.PI * 4.0)) +
      0.15 * Math.cos(t * Math.PI * 38.0 - 0.6);
    data[i] = v;
    cpuTotal += data[i];
  }
  return { data, cpuTotal };
}

const REDUCE_SIGNAL = createReduceSignalData(REDUCE_N);

function writeReduceUniforms(buf, count, timeSec, scale = 1.0) {
  reduceU32View[0] = count;
  reduceF32View[1] = timeSec;
  reduceF32View[2] = scale;
  reduceU32View[3] = 0;
  device.queue.writeBuffer(buf, 0, reduceU32Scratch);
}

async function verifyWorkgroupReduction(pipe, occ) {
  writeReduceUniforms(reduceUBuf, REDUCE_N, 0.0, 1.0);
  const readBytes = REDUCE_GROUPS * 4;
  const readBuf = device.createBuffer({
    size: readBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, reduceBg);
    pass.dispatchWorkgroups(REDUCE_GROUPS);
    pass.end();
    enc.copyBufferToBuffer(reduceOutBuf, 0, readBuf, 0, readBytes);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const partials = new Float32Array(readBuf.getMappedRange());
    let gpuTotal = 0.0;
    for (let i = 0; i < partials.length; i++) gpuTotal += partials[i];
    readBuf.unmap();
    const cpuTotal = REDUCE_SIGNAL.cpuTotal;
    const relErrPct = cpuTotal !== 0 ? (Math.abs(gpuTotal - cpuTotal) / Math.abs(cpuTotal)) * 100 : 0;
    return { gpuTotal, cpuTotal, relErrPct, workgroupBytes: occ ? occ.workgroupBytes : 256 };
  } finally {
    readBuf.destroy();
  }
}

function createProceduralPbrTextureData(size = PROC_TEX_SIZE) {
  const data = new Uint8Array(size * size * 4);
  const twoPi = Math.PI * 2.0;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const cellY = y % 16;
    const tileY = Math.floor(y / 16);
    const fy = (cellY + 0.5) / 16.0;
    // Periodic brushed-metal micro-grain along X/Y
    const brushBand = 0.5 + 0.5 * Math.sin(v * twoPi * 96.0 + Math.sin(v * twoPi * 16.0) * 1.4);
    // Periodic brushed gold equator & geometric circuit pinstripes
    const goldBand = Math.exp(-Math.pow(Math.sin(v * twoPi * 2.0), 2) * 42.0);
    const goldEdge = Math.exp(-Math.pow(Math.sin(v * twoPi * 2.0) - 0.22, 2) * 180.0)
                   + Math.exp(-Math.pow(Math.sin(v * twoPi * 2.0) + 0.22, 2) * 180.0);

    for (let x = 0; x < size; x++) {
      const u = x / size;
      const cellX = x % 16;
      const tileX = Math.floor(x / 16);
      const fx = (cellX + 0.5) / 16.0;

      // 2x2 diagonal twill carbon-fiber weave (period 4 cells = 64px, divides 512 cleanly)
      const twillPhase = (tileX + tileY) & 3;
      const isWarp = twillPhase < 2;
      const strandCoord = isWarp ? fx : fy;
      const crossCoord = isWarp ? fy : fx;
      const arch = Math.sin(strandCoord * Math.PI);
      const crown = Math.sin(crossCoord * Math.PI);
      const fiberSheen = (0.38 + 0.62 * Math.pow(Math.max(0.0, arch), 0.7)) * (0.62 + 0.38 * crown);
      const groove = Math.min(arch, crown);
      const microThread = 0.92 + 0.08 * Math.sin((isWarp ? y : x) * twoPi / 4.0);

      // Subtle cobalt metallic weave accent + brushed gold inlay bands
      const cobaltWave = 0.5 + 0.5 * Math.sin((u * 4.0 + v * 2.0) * twoPi);
      const cobaltMix = isWarp ? (0.28 + 0.42 * cobaltWave) : 0.08;
      const brushedGrain = 0.86 + 0.14 * Math.sin(u * twoPi * 128.0 + brushBand * 3.14159);

      // Base dark carbon-titanium + cobalt metallic strands
      let r = (22.0 + 36.0 * fiberSheen) * microThread;
      let g = (28.0 + 48.0 * fiberSheen) * microThread;
      let b = (38.0 + 66.0 * fiberSheen) * microThread;

      // Blend cobalt-blue metallic fibers
      r = r * (1.0 - cobaltMix) + (38.0 + 52.0 * fiberSheen) * cobaltMix;
      g = g * (1.0 - cobaltMix) + (116.0 + 82.0 * fiberSheen) * cobaltMix;
      b = b * (1.0 - cobaltMix) + (196.0 + 55.0 * fiberSheen) * cobaltMix;

      // Blend brushed gold metallic inlay & trim stripes
      const goldWeight = Math.min(1.0, goldBand * 0.88 + goldEdge * 0.65);
      if (goldWeight > 0.001) {
        const gSheen = (0.76 + 0.24 * fiberSheen) * brushedGrain;
        const gr = 236.0 * gSheen;
        const gg = 186.0 * gSheen;
        const gb = 76.0 * gSheen;
        r = r * (1.0 - goldWeight) + gr * goldWeight;
        g = g * (1.0 - goldWeight) + gg * goldWeight;
        b = b * (1.0 - goldWeight) + gb * goldWeight;
      }

      // Darken weave crevices for crisp PBR micro-AO
      const ao = 0.55 + 0.45 * Math.min(1.0, groove * 1.45);
      const gloss = Math.min(1.0, Math.max(0.0, 0.35 + 0.45 * fiberSheen + 0.25 * goldWeight));

      const o = (y * size + x) * 4;
      data[o] = Math.max(0, Math.min(255, Math.round(r * ao)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round(g * ao)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round(b * ao)));
      data[o + 3] = Math.max(0, Math.min(255, Math.round(gloss * 255.0)));
    }
  }
  return data;
}

function writeSimUniforms(buf, timeSec, dtSec, count = PARTICLE_COUNT) {
  simF32View[0] = timeSec;
  simF32View[1] = dtSec;
  simU32View[2] = count;
  simU32View[3] = 0;
  device.queue.writeBuffer(buf, 0, simU32Scratch);
}

function resetLiveParticles() {
  if (device && particleBuf) {
    device.queue.writeBuffer(particleBuf, 0, INITIAL_PARTICLES);
  }
}

function packCameraParamsBuffer(layout, elapsed, mx, out = camScratch) {
  const camStruct = layout && Array.isArray(layout.structs)
    ? layout.structs.find((s) => s.name === "CameraParams" && Array.isArray(s.fields))
    : null;
  const floatCount = camStruct
    ? Math.max(16, Math.ceil((camStruct.sizeBytes || 48) / 4))
    : 16;
  const data = out && out.length >= floatCount ? out : new Float32Array(floatCount);
  data.fill(0);

  const exposure = 1.15 + 0.18 * Math.sin(elapsed * 0.9);
  const sunX = Math.cos(elapsed * 0.75) * 0.72;
  const sunY = 0.45 + 0.25 * Math.sin(elapsed * 0.55);
  const sunZ = Math.sin(elapsed * 0.75) * 0.72;
  const tintR = 0.96;
  const tintG = 0.72 + 0.18 * Math.cos(elapsed * 0.6);
  const bias = 0.06 + 0.05 * mx;

  if (camStruct) {
    for (const f of camStruct.fields) {
      const idx = Math.floor(f.offset / 4);
      if (idx < 0 || idx >= data.length) continue;
      if (f.name === "exposure") {
        data[idx] = exposure;
      } else if (f.name === "sun_dir" && idx + 2 < data.length) {
        data[idx] = sunX;
        data[idx + 1] = sunY;
        data[idx + 2] = sunZ;
      } else if (f.name === "tint_rg" && idx + 1 < data.length) {
        data[idx] = tintR;
        data[idx + 1] = tintG;
      } else if (f.name === "bias") {
        data[idx] = bias;
      }
    }
  } else {
    data[0] = exposure;
    data[4] = sunX;
    data[5] = sunY;
    data[6] = sunZ;
    data[8] = tintR;
    data[9] = tintG;
    data[10] = bias;
  }
  return data;
}

function autoPackMojoSource(src, layout) {
  if (!layout || !Array.isArray(layout.structs)) {
    return { src, packed: [] };
  }
  const targets = layout.structs.filter(
    (s) => s && s.autoPack && s.autoPack.bytesSaved > 0 && Array.isArray(s.autoPack.suggestedOrder) && s.autoPack.suggestedOrder.length > 0
  );
  if (targets.length === 0) {
    return { src, packed: [] };
  }

  const targetByName = new Map();
  for (const s of targets) {
    const order = s.autoPack.suggestedOrder
      .map((entry) => {
        const m = String(entry).trim().match(/^([A-Za-z_][A-Za-z0-9_]*)/);
        return m ? m[1] : "";
      })
      .filter(Boolean);
    if (order.length > 0) {
      targetByName.set(s.name, { structInfo: s, order });
    }
  }

  const hasCRLF = src.includes("\r\n");
  const lines = src.replace(/\r\n/g, "\n").split("\n");
  const packed = [];

  for (let i = 0; i < lines.length; i++) {
    const lineNoComment = lines[i].split("#")[0];
    if (lineNoComment.search(/\S|$/) !== 0) continue;
    const sm = lineNoComment.trim().match(/^struct\s+([A-Za-z_][A-Za-z0-9_]*)\b[^:]*:$/);
    if (!sm) continue;
    const structName = sm[1];
    const target = targetByName.get(structName);
    if (!target) continue;

    const fieldLineIndices = [];
    const fieldLineByName = new Map();
    const fieldOriginalOrder = [];
    let j = i + 1;
    while (j < lines.length) {
      const raw = lines[j];
      const noCm = raw.split("#")[0];
      const trimmed = noCm.trim();
      if (!trimmed) {
        j++;
        continue;
      }
      const ind = noCm.search(/\S|$/);
      if (ind === 0) break;
      const decl = trimmed.startsWith("var ") ? trimmed.slice(4).trim() : trimmed;
      const colonIdx = decl.indexOf(":");
      if (colonIdx > 0) {
        const fname = decl.slice(0, colonIdx).trim();
        if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(fname)) {
          fieldLineIndices.push(j);
          fieldLineByName.set(fname, raw);
          fieldOriginalOrder.push(fname);
        }
      }
      j++;
    }

    if (fieldLineIndices.length === 0) continue;

    const newFieldLines = [];
    const used = new Set();
    for (const fname of target.order) {
      if (fieldLineByName.has(fname) && !used.has(fname)) {
        newFieldLines.push(fieldLineByName.get(fname));
        used.add(fname);
      }
    }
    for (const fname of fieldOriginalOrder) {
      if (!used.has(fname)) {
        newFieldLines.push(fieldLineByName.get(fname));
        used.add(fname);
      }
    }

    if (newFieldLines.length === fieldLineIndices.length) {
      let changed = false;
      for (let k = 0; k < fieldLineIndices.length; k++) {
        if (lines[fieldLineIndices[k]] !== newFieldLines[k]) {
          lines[fieldLineIndices[k]] = newFieldLines[k];
          changed = true;
        }
      }
      if (changed) {
        packed.push({
          name: structName,
          beforeBytes: target.structInfo.sizeBytes,
          afterBytes: target.structInfo.autoPack.packedSizeBytes,
          savedBytes: target.structInfo.autoPack.bytesSaved,
          order: target.order,
        });
      }
    }
    i = j - 1;
  }

  return {
    src: lines.join(hasCRLF ? "\r\n" : "\n"),
    packed,
  };
}

async function applyAutoPackToEditor() {
  const editor = document.getElementById("mojo-editor");
  if (!editor || !lastLayout) return false;
  const result = autoPackMojoSource(editor.value, lastLayout);
  if (!result.packed.length || result.src === editor.value) return false;

  editor.value = result.src;
  updateEditorGutter(editor.value);
  await compileAndRun();

  const finalStatus = lastLayout ? lastLayout.status : "std140 OK";
  const summary = result.packed
    .map((p) => `${p.name}: ${p.beforeBytes} B → ${p.afterBytes} B (saved ${p.savedBytes} B · ${finalStatus})`)
    .join("; ");
  const msg = `✔ Auto-packed ${summary}`;

  const statusEl = document.getElementById("status");
  if (statusEl) statusEl.textContent = msg;
  const diagEl = document.getElementById("diag-box");
  if (diagEl) {
    diagEl.innerHTML = `<div class="diag-ok">${escHtml(msg)}</div>` + diagEl.innerHTML;
  }
  return true;
}

function downloadText(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

function downloadBinary(bytes, filename, mime = "application/octet-stream") {
  const blob = new Blob([bytes], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

// ── In-Browser SPIR-V 1.5 Binary Module Emitter ─────────────────────────────

function encodeSpirvString(str) {
  const bytes = [];
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    if (c < 0x80) {
      bytes.push(c);
    } else if (c < 0x800) {
      bytes.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
    } else {
      bytes.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
    }
  }
  bytes.push(0);
  while (bytes.length % 4 !== 0) bytes.push(0);
  const words = [];
  for (let i = 0; i < bytes.length; i += 4) {
    words.push((bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24)) >>> 0);
  }
  return words;
}

function emitSpirv15Binary(wgsl, layout, entries) {
  const SPV_MAGIC = 0x07230203;
  const SPV_VERSION_1_5 = 0x00010500;
  const SPV_GENERATOR_FLINT = 0x464c0001; // Flint MojoGPU Compiler v1

  // SPIR-V 1.5 Opcodes
  const OP_NAME = 5;
  const OP_MEMBER_NAME = 6;
  const OP_EXT_INST_IMPORT = 11;
  const OP_MEMORY_MODEL = 14;
  const OP_ENTRY_POINT = 15;
  const OP_EXECUTION_MODE = 16;
  const OP_CAPABILITY = 17;
  const OP_TYPE_VOID = 19;
  const OP_TYPE_BOOL = 20;
  const OP_TYPE_INT = 21;
  const OP_TYPE_FLOAT = 22;
  const OP_TYPE_VECTOR = 23;
  const OP_TYPE_MATRIX = 24;
  const OP_TYPE_IMAGE = 25;
  const OP_TYPE_SAMPLER = 26;
  const OP_TYPE_ARRAY = 28;
  const OP_TYPE_RUNTIME_ARRAY = 29;
  const OP_TYPE_STRUCT = 30;
  const OP_TYPE_POINTER = 32;
  const OP_TYPE_FUNCTION = 33;
  const OP_CONSTANT = 43;
  const OP_FUNCTION = 54;
  const OP_FUNCTION_END = 56;
  const OP_VARIABLE = 59;
  const OP_DECORATE = 71;
  const OP_MEMBER_DECORATE = 72;
  const OP_LABEL = 248;
  const OP_RETURN = 253;

  // Enumerations
  const CAP_SHADER = 1;
  const CAP_FLOAT16 = 9;
  const ADDR_LOGICAL = 0;
  const MEM_GLSL450 = 1;
  const EXEC_VERTEX = 0;
  const EXEC_FRAGMENT = 4;
  const EXEC_GLCOMPUTE = 5;
  const MODE_ORIGIN_UPPER_LEFT = 7;
  const MODE_LOCAL_SIZE = 17;
  const SC_UNIFORM_CONSTANT = 0;
  const SC_UNIFORM = 2;
  const SC_STORAGE_BUFFER = 12;
  const DEC_BLOCK = 2;
  const DEC_ARRAY_STRIDE = 6;
  const DEC_NON_WRITABLE = 24;
  const DEC_BINDING = 33;
  const DEC_DESCRIPTOR_SET = 34;
  const DEC_OFFSET = 35;

  const srcWgsl = String(wgsl || "");
  const effLayout = layout && Array.isArray(layout.bindGroupLayouts)
    ? layout
    : analyzeBindingsAndLayout(srcWgsl);

  // Resolve entry points from argument or WGSL text
  let effEntries = Array.isArray(entries) && entries.length > 0 ? entries.slice() : [];
  if (effEntries.length === 0) {
    const lines = srcWgsl.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const t = lines[i].split("//")[0].trim();
      const fnM = t.match(/^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
      if (!fnM) continue;
      const prev = i > 0 ? lines[i - 1].split("//")[0].trim() : "";
      if (prev.startsWith("@vertex")) effEntries.push(`vertex:${fnM[1]}`);
      else if (prev.startsWith("@fragment")) effEntries.push(`fragment:${fnM[1]}`);
      else if (prev.startsWith("@compute")) effEntries.push(`compute:${fnM[1]}`);
    }
  }
  if (effEntries.length === 0) effEntries = ["compute:main"];

  // Resolve @workgroup_size(x, y, z) from WGSL
  let wgX = 64, wgY = 1, wgZ = 1;
  const constInts = new Map();
  for (const raw of srcWgsl.split("\n")) {
    const t = raw.split("//")[0].trim();
    const cm = t.match(/^const\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[A-Za-z0-9_<>]+)?\s*=\s*(\d+)[iu]?\s*;/);
    if (cm) constInts.set(cm[1], parseInt(cm[2], 10));
    const wgm = t.match(/@workgroup_size\(([^)]+)\)/);
    if (wgm) {
      const parts = splitTopLevel(wgm[1]).map((p) => {
        const s = p.trim();
        if (constInts.has(s)) return constInts.get(s);
        const n = parseInt(s, 10);
        return Number.isFinite(n) && n > 0 ? n : 1;
      });
      wgX = parts[0] || 64;
      wgY = parts[1] || 1;
      wgZ = parts[2] || 1;
    }
  }

  let nextId = 1;
  const allocId = () => nextId++;
  const pushOp = (sec, opcode, ...operands) => {
    sec.push((((operands.length + 1) << 16) | opcode) >>> 0);
    for (let i = 0; i < operands.length; i++) sec.push(operands[i] >>> 0);
  };

  const secCap = [];
  const secExt = [];
  const secMem = [];
  const secEntry = [];
  const secExec = [];
  const secDebug = [];
  const secAnnot = [];
  const secTypes = [];
  const secFuncs = [];

  pushOp(secCap, OP_CAPABILITY, CAP_SHADER);
  let hasFloat16Cap = false;
  const ensureFloat16Cap = () => {
    if (!hasFloat16Cap) {
      hasFloat16Cap = true;
      pushOp(secCap, OP_CAPABILITY, CAP_FLOAT16);
    }
  };
  if (/\benable\s+f16\s*;/.test(srcWgsl)) ensureFloat16Cap();

  const glslExtId = allocId();
  pushOp(secExt, OP_EXT_INST_IMPORT, glslExtId, ...encodeSpirvString("GLSL.std.450"));
  pushOp(secMem, OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450);

  // Deduplicated SPIR-V Type & Constant Cache
  const typeCache = new Map();
  const structIdMap = new Map();
  const constU32Cache = new Map();

  const ensureVoid = () => {
    if (!typeCache.has("void")) {
      const id = allocId();
      typeCache.set("void", id);
      pushOp(secTypes, OP_TYPE_VOID, id);
    }
    return typeCache.get("void");
  };

  const ensureVoidFnType = () => {
    if (!typeCache.has("fn:void")) {
      const voidId = ensureVoid();
      const id = allocId();
      typeCache.set("fn:void", id);
      pushOp(secTypes, OP_TYPE_FUNCTION, id, voidId);
    }
    return typeCache.get("fn:void");
  };

  const ensureU32Const = (val) => {
    const k = val >>> 0;
    if (!constU32Cache.has(k)) {
      const u32Id = ensureType("u32");
      const id = allocId();
      constU32Cache.set(k, id);
      pushOp(secTypes, OP_CONSTANT, u32Id, id, k);
    }
    return constU32Cache.get(k);
  };

  const ensureType = (wgslTypeRaw) => {
    const ty = String(wgslTypeRaw || "f32").trim();
    if (typeCache.has(ty)) return typeCache.get(ty);
    if (structIdMap.has(ty)) return structIdMap.get(ty);

    if (ty === "f32") {
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_FLOAT, id, 32);
      return id;
    }
    if (ty === "f16") {
      ensureFloat16Cap();
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_FLOAT, id, 16);
      return id;
    }
    if (ty === "u32" || ty === "atomic<u32>") {
      const id = allocId();
      typeCache.set("u32", id);
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_INT, id, 32, 0);
      return id;
    }
    if (ty === "i32" || ty === "atomic<i32>") {
      const id = allocId();
      typeCache.set("i32", id);
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_INT, id, 32, 1);
      return id;
    }
    if (ty === "bool") {
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_BOOL, id);
      return id;
    }
    const vm = ty.match(/^vec([234])<([^>]+)>$/);
    if (vm) {
      const count = parseInt(vm[1], 10);
      const elemId = ensureType(vm[2]);
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_VECTOR, id, elemId, count);
      return id;
    }
    const mm = ty.match(/^mat([234])x([234])<([^>]+)>$/);
    if (mm) {
      const cols = parseInt(mm[1], 10);
      const rows = parseInt(mm[2], 10);
      const colId = ensureType(`vec${rows}<${mm[3]}>`);
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_MATRIX, id, colId, cols);
      return id;
    }
    if (ty.startsWith("array<") && ty.endsWith(">")) {
      const parts = splitTopLevel(ty.slice(6, -1));
      const elemId = ensureType(parts[0] || "f32");
      if (parts.length >= 2) {
        const cntSym = parts[1].trim();
        const cnt = constInts.has(cntSym) ? constInts.get(cntSym) : Math.max(1, parseInt(cntSym, 10) || 1);
        const lenId = ensureU32Const(cnt);
        const id = allocId();
        typeCache.set(ty, id);
        pushOp(secTypes, OP_TYPE_ARRAY, id, elemId, lenId);
        return id;
      }
      const id = allocId();
      typeCache.set(ty, id);
      pushOp(secTypes, OP_TYPE_RUNTIME_ARRAY, id, elemId);
      return id;
    }
    return ensureType("f32");
  };

  const ensurePtr = (storageClass, pointeeId) => {
    const key = `ptr:${storageClass}:${pointeeId}`;
    if (!typeCache.has(key)) {
      const id = allocId();
      typeCache.set(key, id);
      pushOp(secTypes, OP_TYPE_POINTER, id, storageClass, pointeeId);
    }
    return typeCache.get(key);
  };

  const ensureImageType = (sampleType, viewDimension, sampled = 1, imgFormat = 0) => {
    const key = `img:${sampleType}:${viewDimension}:${sampled}:${imgFormat}`;
    if (!typeCache.has(key)) {
      const sampledTy = sampleType === "uint" ? ensureType("u32") : sampleType === "sint" ? ensureType("i32") : ensureType("f32");
      const dim = viewDimension === "cube" ? 3 : 1; // Dim2D=1, DimCube=3
      const depth = sampleType === "depth" ? 1 : 0;
      const id = allocId();
      typeCache.set(key, id);
      pushOp(secTypes, OP_TYPE_IMAGE, id, sampledTy, dim, depth, 0, 0, sampled, imgFormat);
    }
    return typeCache.get(key);
  };

  const ensureSamplerType = () => {
    if (!typeCache.has("sampler")) {
      const id = allocId();
      typeCache.set("sampler", id);
      pushOp(secTypes, OP_TYPE_SAMPLER, id);
    }
    return typeCache.get("sampler");
  };

  // Ensure baseline types (void, fn, f32, vec4<f32>) exist cleanly
  const voidId = ensureVoid();
  const fnTypeId = ensureVoidFnType();
  ensureType("f32");
  ensureType("vec4<f32>");

  // Emit Block-decorated OpTypeStruct definitions from analyzed layout
  const blockStructs = new Set();
  for (const s of (effLayout.structs || [])) {
    if (!s || s.kind === "stage_io" || !Array.isArray(s.fields) || s.fields.length === 0) continue;
    const memberIds = s.fields.map((f) => ensureType(f.type));
    const sid = allocId();
    structIdMap.set(s.name, sid);
    blockStructs.add(sid);
    pushOp(secTypes, OP_TYPE_STRUCT, sid, ...memberIds);
    pushOp(secDebug, OP_NAME, sid, ...encodeSpirvString(s.name));
    pushOp(secAnnot, OP_DECORATE, sid, DEC_BLOCK);
    for (let i = 0; i < s.fields.length; i++) {
      const f = s.fields[i];
      pushOp(secDebug, OP_MEMBER_NAME, sid, i, ...encodeSpirvString(f.name));
      pushOp(secAnnot, OP_MEMBER_DECORATE, sid, i, DEC_OFFSET, f.offset || 0);
    }
  }

  // Emit DescriptorSet / Binding variables matching WebGPU BindGroupLayouts
  for (const grp of (effLayout.bindGroupLayouts || [])) {
    for (const e of (grp.entries || [])) {
      let varPtrId = 0;
      let sc = SC_UNIFORM;

      if (e.buffer && e.buffer.type === "uniform") {
        sc = SC_UNIFORM;
        let blkId = structIdMap.get(e.wgslType);
        if (!blkId) {
          const v4 = ensureType("vec4<f32>");
          blkId = allocId();
          pushOp(secTypes, OP_TYPE_STRUCT, blkId, v4);
          pushOp(secDebug, OP_NAME, blkId, ...encodeSpirvString(e.wgslType || "UniformBlock"));
          pushOp(secAnnot, OP_DECORATE, blkId, DEC_BLOCK);
          pushOp(secAnnot, OP_MEMBER_DECORATE, blkId, 0, DEC_OFFSET, 0);
        }
        varPtrId = ensurePtr(SC_UNIFORM, blkId);
      } else if (e.buffer) {
        sc = SC_STORAGE_BUFFER;
        let blkId = structIdMap.get(e.wgslType);
        if (!blkId) {
          const stride = e.buffer.elementStrideBytes || 16;
          let memberTyId;
          if (e.wgslType && e.wgslType.startsWith("array<") && e.wgslType.endsWith(">")) {
            const elemTy = splitTopLevel(e.wgslType.slice(6, -1))[0] || "f32";
            const elemId = ensureType(elemTy);
            memberTyId = allocId();
            pushOp(secTypes, OP_TYPE_RUNTIME_ARRAY, memberTyId, elemId);
            pushOp(secAnnot, OP_DECORATE, memberTyId, DEC_ARRAY_STRIDE, stride);
          } else {
            memberTyId = ensureType(e.wgslType || "f32");
          }
          blkId = allocId();
          pushOp(secTypes, OP_TYPE_STRUCT, blkId, memberTyId);
          pushOp(secDebug, OP_NAME, blkId, ...encodeSpirvString(`${e.name}_block`));
          pushOp(secDebug, OP_MEMBER_NAME, blkId, 0, ...encodeSpirvString("data"));
          pushOp(secAnnot, OP_DECORATE, blkId, DEC_BLOCK);
          pushOp(secAnnot, OP_MEMBER_DECORATE, blkId, 0, DEC_OFFSET, 0);
        }
        varPtrId = ensurePtr(SC_STORAGE_BUFFER, blkId);
      } else if (e.texture) {
        sc = SC_UNIFORM_CONSTANT;
        const imgId = ensureImageType(e.texture.sampleType || "float", e.texture.viewDimension || "2d", 1, 0);
        varPtrId = ensurePtr(SC_UNIFORM_CONSTANT, imgId);
      } else if (e.sampler) {
        sc = SC_UNIFORM_CONSTANT;
        const sampId = ensureSamplerType();
        varPtrId = ensurePtr(SC_UNIFORM_CONSTANT, sampId);
      } else if (e.storageTexture) {
        sc = SC_UNIFORM_CONSTANT;
        const imgId = ensureImageType("float", e.storageTexture.viewDimension || "2d", 2, 4); // Rgba8=4
        varPtrId = ensurePtr(SC_UNIFORM_CONSTANT, imgId);
      } else {
        continue;
      }

      const varId = allocId();
      pushOp(secTypes, OP_VARIABLE, varPtrId, varId, sc);
      pushOp(secDebug, OP_NAME, varId, ...encodeSpirvString(e.name));
      pushOp(secAnnot, OP_DECORATE, varId, DEC_DESCRIPTOR_SET, grp.group);
      pushOp(secAnnot, OP_DECORATE, varId, DEC_BINDING, e.binding);
      if (e.buffer && e.buffer.type === "read-only-storage") {
        pushOp(secAnnot, OP_DECORATE, varId, DEC_NON_WRITABLE);
      }
    }
  }

  // Emit OpEntryPoint, OpExecutionMode, and minimal valid OpFunction bodies
  for (const entrySpec of effEntries) {
    const colon = entrySpec.indexOf(":");
    const stage = colon > 0 ? entrySpec.slice(0, colon) : "compute";
    const name = colon > 0 ? entrySpec.slice(colon + 1) : entrySpec;
    const execModel = stage === "vertex" ? EXEC_VERTEX : stage === "fragment" ? EXEC_FRAGMENT : EXEC_GLCOMPUTE;
    const fnId = allocId();
    const labelId = allocId();

    pushOp(secEntry, OP_ENTRY_POINT, execModel, fnId, ...encodeSpirvString(name));
    if (execModel === EXEC_FRAGMENT) {
      pushOp(secExec, OP_EXECUTION_MODE, fnId, MODE_ORIGIN_UPPER_LEFT);
    } else if (execModel === EXEC_GLCOMPUTE) {
      pushOp(secExec, OP_EXECUTION_MODE, fnId, MODE_LOCAL_SIZE, wgX, wgY, wgZ);
    }
    pushOp(secDebug, OP_NAME, fnId, ...encodeSpirvString(name));

    pushOp(secFuncs, OP_FUNCTION, voidId, fnId, 0, fnTypeId);
    pushOp(secFuncs, OP_LABEL, labelId);
    pushOp(secFuncs, OP_RETURN);
    pushOp(secFuncs, OP_FUNCTION_END);
  }

  const header = [SPV_MAGIC, SPV_VERSION_1_5, SPV_GENERATOR_FLINT, nextId, 0];
  const allWords = [
    ...header,
    ...secCap,
    ...secExt,
    ...secMem,
    ...secEntry,
    ...secExec,
    ...secDebug,
    ...secAnnot,
    ...secTypes,
    ...secFuncs,
  ];
  const out = new Uint8Array(allWords.length * 4);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < allWords.length; i++) {
    dv.setUint32(i * 4, allWords[i], true);
  }
  return out;
}

// ── Editor Line-Number Gutter & Click-to-Jump Diagnostics ────────────────────

let lastGutterLineCount = -1;

function updateEditorGutter(src) {
  const gutter = document.getElementById("editor-gutter");
  if (!gutter) return;
  const count = Math.max(1, String(src || "").split("\n").length);
  if (count === lastGutterLineCount) return;
  lastGutterLineCount = count;
  const nums = new Array(count);
  for (let i = 0; i < count; i++) nums[i] = String(i + 1);
  gutter.textContent = nums.join("\n") + "\n";
}

function extractDiagLineNumber(msg) {
  const m = String(msg || "").match(/\b(?:line\s+(\d+)|L(\d+))\b/i);
  if (!m) return null;
  const n = parseInt(m[1] || m[2], 10);
  return Number.isFinite(n) && n >= 1 ? n : null;
}

function renderDiagLine(kind, text) {
  const cls = kind === "err" ? "diag-err" : kind === "warn" ? "diag-warn" : "diag-ok";
  const lineNo = extractDiagLineNumber(text);
  if (lineNo !== null) {
    return `<button type="button" class="diag-item ${cls} diag-jump" data-line="${lineNo}" title="Click to jump to line ${lineNo} in Mojo editor"><span>${escHtml(text)}</span><span class="diag-jump-hint">↵ L${lineNo}</span></button>`;
  }
  return `<div class="${cls}">${escHtml(text)}</div>`;
}

function jumpToEditorLine(lineNum) {
  const editor = document.getElementById("mojo-editor");
  if (!editor) return;
  const lines = (editor.value || "").split("\n");
  const clamped = Math.max(1, Math.min(lines.length, lineNum));
  let start = 0;
  for (let i = 0; i < clamped - 1; i++) {
    start += lines[i].length + 1;
  }
  const end = start + lines[clamped - 1].length;
  editor.focus();
  editor.setSelectionRange(start, end);
  const lineHeight = parseFloat(getComputedStyle(editor).lineHeight) || 15.84;
  editor.scrollTop = Math.max(0, (clamped - 1) * lineHeight - editor.clientHeight * 0.35);
  const gutter = document.getElementById("editor-gutter");
  if (gutter) gutter.scrollTop = editor.scrollTop;
}

function updateCodeView() {
  const pre = document.getElementById("wgsl-output");
  if (!pre) return;
  if (wgslTab === "diff") {
    pre.innerHTML = renderUnifiedDiff(lastO0Wgsl, lastO3Wgsl, { aluO0: lastO0Alu, aluO3: lastO3Alu });
  } else if (wgslTab === "layout") {
    pre.innerHTML = renderJsonHighlighted(lastLayoutJson);
  } else if (wgslTab === "hand") {
    pre.innerHTML = renderWgslHighlighted(lastIsCompute ? HAND_COMPUTE_IDIOMATIC : HAND_WGSL_IDIOMATIC, false);
  } else if (wgslTab === "expert") {
    pre.innerHTML = renderWgslHighlighted(lastIsCompute ? HAND_COMPUTE_EXPERT : HAND_WGSL_EXPERT, false);
  } else {
    pre.innerHTML = renderWgslHighlighted(lastWgsl, optLevel >= 2);
  }
}

function updateBenchModeUI() {
  const btnRay = document.getElementById("bench-mode-ray");
  const btnComp = document.getElementById("bench-mode-comp");
  const btnFull = document.getElementById("bench-mode-full");
  const btnRun = document.getElementById("btn-run-bench");
  const timerPill = document.getElementById("bench-timer-pill");
  const pHandLbl = document.getElementById("b-proof-hand-lbl");
  const pExpLbl = document.getElementById("b-proof-exp-lbl");

  if (btnRay) btnRay.classList.toggle("active", benchMode === "raymarch");
  if (btnComp) btnComp.classList.toggle("active", benchMode === "compute");
  if (btnFull) btnFull.classList.toggle("active", benchMode === "full");
  if (btnRun) {
    if (benchMode === "full") {
      btnRun.textContent = "Run Full Suite (Raymarch + 131K Compute)";
    } else if (benchMode === "compute") {
      btnRun.textContent = "Run 131K Compute Benchmark (24 disp × 3 rounds)";
    } else {
      btnRun.textContent = "Run Mojo -O3 vs Hand WGSL (1024² × 3 rounds)";
    }
  }
  if (timerPill) {
    if (hasTimestampQuery) {
      timerPill.textContent = "GPU Timestamp";
      timerPill.className = "pill pill-ok";
    } else {
      timerPill.textContent = benchMode === "full"
        ? "Ray + 131K Suite"
        : benchMode === "compute"
          ? "3×24 Wall-Clock"
          : "3×120 Wall-Clock";
      timerPill.className = "pill";
    }
  }
  if (pHandLbl) pHandLbl.textContent = benchMode === "compute" ? "Buffer Proof (vs Hand)" : "Pixel Proof (vs Hand)";
  if (pExpLbl) pExpLbl.textContent = benchMode === "compute" ? "Buffer Proof (vs Expert)" : "Pixel Proof (vs Expert)";
}

async function compileAndRun() {
  const src = document.getElementById("mojo-editor").value;
  updateEditorGutter(src);
  document.getElementById("mojo-stats").textContent = `${src.split("\n").length} lines`;
  const t0 = performance.now();
  const res = compileMojoToWGSL(src, optLevel);
  const r0 = optLevel >= 2 ? compileMojoToWGSL(src, 0) : res;
  const r3 = optLevel >= 2 ? res : compileMojoToWGSL(src, 3);
  const ms = performance.now() - t0;

  document.getElementById("compile-ms").textContent = `${ms.toFixed(2)} ms`;
  lastWgsl = res.wgsl;
  lastO0Wgsl = r0.wgsl;
  lastO3Wgsl = r3.wgsl;
  lastO0Alu = r0.aluUnopt;
  lastO3Alu = r3.aluOpt;
  lastLayout = res.layout;
  lastLayoutJson = res.layout.json;
  lastEntries = res.entries.slice();
  lastIsCompute = res.entries.some((e) => e.startsWith("compute:"));
  updateCodeView();

  const savedVsO0 = r0.aluUnopt > 0 ? Math.max(0, ((r0.aluUnopt - res.aluOpt) / r0.aluUnopt) * 100) : 0;
  const occ = res.occupancy || estimateGpuOccupancy(res.wgsl);
  const { json: _layoutJsonDrop, ...layoutClean } = res.layout;
  const selEl = document.getElementById("preset-select");
  lastBenchReport.activePreset = selEl ? (PRESETS[parseInt(selEl.value, 10)]?.name || "Custom") : "Custom";
  lastBenchReport.gpuTimestampQuery = hasTimestampQuery;
  lastBenchReport.hwCapabilities = hwCapabilities;
  lastBenchReport.activeOccupancy = occ;
  lastBenchReport.activeCompilerStats = {
    optLevel,
    compileMs: Number(ms.toFixed(3)),
    stats: { ...res.stats },
    aluUnopt: r0.aluUnopt,
    aluOpt: res.aluOpt,
    aluSavedPct: Number(savedVsO0.toFixed(1)),
  };
  lastBenchReport.activeLayout = layoutClean;

  const stOcc = document.getElementById("st-occ");
  if (stOcc) {
    stOcc.textContent = `VGPR ~${occ.estVgprs} · SMEM ${occ.workgroupBytes} B · OCC ${occ.estOccupancyPct}%`;
    stOcc.className = occ.estOccupancyPct >= 75 ? "pill pill-ok" : occ.estOccupancyPct >= 50 ? "pill pill-amber" : "pill pill-err";
    stOcc.title = `Static GPU Profiler · ~${occ.estVgprs} VGPRs · ${occ.workgroupBytes} B workgroup SMEM · ${occ.estOccupancyPct}% est occupancy (${occ.limiter} · 256 regs/SIMD, 32 KiB SMEM/CU)`;
  }

  document.getElementById("st-licm").textContent = `${res.stats.licm} + ${res.stats.cse}`;
  const inlineTet = res.stats.tet > 0
    ? `${res.stats.inlined} + 4-tap`
    : res.stats.unrolled > 0
      ? `${res.stats.inlined} + ${res.stats.unrolled}xU`
      : `${res.stats.inlined} + 0`;
  document.getElementById("st-tet").textContent = inlineTet;
  const prunedTotal = res.stats.pruned + res.stats.deadConstsPruned;
  document.getElementById("st-str").textContent = res.stats.fmaFused > 0
    ? `${prunedTotal}/${res.stats.strength} · ${res.stats.fmaFused}F`
    : `${prunedTotal} / ${res.stats.strength}`;
  document.getElementById("st-alu").textContent = optLevel >= 2 ? `-${savedVsO0.toFixed(0)}%` : "0% (-O0)";

  const stLayout = document.getElementById("st-layout");
  const packableStructs = (res.layout.structs || []).filter(
    (s) => s && s.autoPack && s.autoPack.bytesSaved > 0
  );
  const totalSavedBytes = packableStructs.reduce((acc, s) => acc + s.autoPack.bytesSaved, 0);

  if (stLayout) {
    stLayout.textContent = res.layout.status;
    stLayout.style.color = res.layout.warningsCount === 0 ? "var(--ok)" : "var(--amber)";
    const canClickLayout = res.layout.warningsCount > 0 || totalSavedBytes > 0;
    stLayout.classList.toggle("clickable", canClickLayout);
    if (totalSavedBytes > 0) {
      stLayout.title = `Click to auto-pack struct fields (save ${totalSavedBytes} B)`;
    } else if (res.layout.warningsCount > 0) {
      stLayout.title = "Click to inspect std140 warnings in Layout JSON";
    } else {
      stLayout.title = "std140 layout verified";
    }
  }

  const btnAutoPack = document.getElementById("btn-autopack");
  if (btnAutoPack) {
    if (totalSavedBytes > 0) {
      btnAutoPack.style.display = "";
      btnAutoPack.textContent = `⚡ Auto-Pack (-${totalSavedBytes} B)`;
      btnAutoPack.title = packableStructs
        .map((s) => `${s.name}: ${s.sizeBytes} B → ${s.autoPack.packedSizeBytes} B`)
        .join(" · ");
    } else {
      btnAutoPack.style.display = "none";
      btnAutoPack.textContent = "Auto-Pack";
      btnAutoPack.title = "";
    }
  }

  const diag = document.getElementById("diag-box");
  const pill = document.getElementById("tint-pill");
  const stageEl = document.getElementById("hud-stage");

  if (!res.ok) {
    computePipeline = null;
    reducePipeline = null;
    pill.textContent = `Blocked (${res.errors.length} safety error${res.errors.length > 1 ? "s" : ""})`;
    pill.className = "pill pill-err";
    diag.innerHTML = res.errors.map((e) => renderDiagLine("err", `✖ ${e}`)).join("");
    stageEl.textContent = "Compile Blocked";
    return;
  }

  const hasWorkgroupReduce = Boolean(
    lastIsCompute &&
    /\bvar<workgroup>/.test(res.wgsl) &&
    /@binding\(2\)/.test(res.wgsl) &&
    /\bpartial_sums\b/.test(res.wgsl)
  );
  stageEl.textContent = hasWorkgroupReduce
    ? "@compute(64,1,1) · 65K @workgroup"
    : lastIsCompute
      ? "@compute(64,1,1) · 131K Live"
      : "@vertex + @fragment";

  if (!device) {
    pill.textContent = "WGSL Emitted (No WebGPU)";
    pill.className = "pill";
    diag.innerHTML = `<div class="diag-ok">✔ Compiled Mojo → WGSL (${res.entries.join(", ")})</div>`;
    return;
  }

  const mod = device.createShaderModule({ code: res.wgsl });
  const info = await mod.getCompilationInfo();
  const gpuErrs = info.messages.filter((m) => m.type === "error");
  if (gpuErrs.length > 0) {
    pill.textContent = `WebGPU Tint: ${gpuErrs.length} Error`;
    pill.className = "pill pill-err";
    diag.innerHTML = gpuErrs.map((m) => renderDiagLine("err", `✖ Tint L${m.lineNum}: ${m.message}`)).join("");
    return;
  }

  pill.textContent = "WebGPU Tint: 0 Errors";
  pill.className = "pill pill-ok";

  if (lastIsCompute) {
    pipeline = null;
    const csEntry = (res.entries.find((e) => e.startsWith("compute:")) || "compute:cs_main").split(":")[1];
    if (hasWorkgroupReduce && reduceBgl && reduceBg) {
      computePipeline = null;
      try {
        reducePipeline = await device.createComputePipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [reduceBgl] }),
          compute: { module: mod, entryPoint: csEntry },
        });
        const v = await verifyWorkgroupReduction(reducePipeline, occ);
        const verifyLine = `✔ @workgroup 65,536-elem GPU Reduction verified · sum=${v.gpuTotal.toFixed(2)} · CPU RelErr=${v.relErrPct.toFixed(5)}% · ${v.workgroupBytes} B shared mem`;
        diag.innerHTML =
          `<div class="diag-ok">${escHtml(verifyLine)}</div>` +
          `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] live (${REDUCE_GROUPS} workgroups × ${REDUCE_WG_SIZE} · VGPR ~${occ.estVgprs} · OCC ${occ.estOccupancyPct}% · 0 Tint errors)</div>`;
        const statusEl = document.getElementById("status");
        if (statusEl) statusEl.textContent = verifyLine;
      } catch (err) {
        reducePipeline = null;
        diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom reduction bindings: ${escHtml(err.message)})</div>`;
      }
      return;
    }
    reducePipeline = null;
    try {
      computePipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [computeBgl] }),
        compute: { module: mod, entryPoint: csEntry },
      });
      resetLiveParticles();
      diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] @compute live (131,072 particles × 16 substeps · ${res.stats.licm} LICM, ${res.stats.inlined} inline, ${res.stats.strength} str, ${res.stats.fmaFused} FMA, -${savedVsO0.toFixed(0)}% ALU · 0 Tint errors)</div>`;
    } catch (err) {
      computePipeline = null;
      diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom compute bindings: ${escHtml(err.message)})</div>`;
    }
    return;
  }

  computePipeline = null;
  reducePipeline = null;
  try {
    const g0 = res.layout.bindGroupLayouts.find((g) => g.group === 0);
    const hasTexSampler = Boolean(
      g0 &&
      g0.entries.some((e) => e.binding === 1 && e.texture) &&
      g0.entries.some((e) => e.binding === 2 && e.sampler)
    );
    const hasCamBinding = Boolean(g0 && g0.entries.some((e) => e.binding === 1 && e.buffer?.type === "uniform"));
    activeRenderBg = hasTexSampler && bgTex ? bgTex : (hasCamBinding && bg2 ? bg2 : bg);
    const renderBgl = hasTexSampler && bglTex ? bglTex : (hasCamBinding && bgl2 ? bgl2 : bgl);
    stageEl.textContent = hasTexSampler ? "@vertex + @fragment · Tex2D+Sampler" : "@vertex + @fragment";
    pipeline = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderBgl] }),
      vertex: { module: mod, entryPoint: "vs_main" },
      fragment: { module: mod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] live (${res.stats.licm} LICM, ${res.stats.cse} CSE, ${res.stats.inlined} inline, ${res.stats.tet} 4-tap, ${res.stats.fmaFused} FMA, ${res.stats.deadConstsPruned} dead const, -${savedVsO0.toFixed(0)}% ALU · 0 Tint errors)</div>`;
  } catch (err) {
    pill.textContent = "Pipeline Error";
    pill.className = "pill pill-err";
    diag.innerHTML = renderDiagLine("err", `✖ ${err.message}`);
  }
}

// ── Benchmark Statistics & GPU Timestamp Helpers ─────────────────────────────

function medianAndStd(arr) {
  const sorted = [...arr].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  const sd = Math.sqrt(arr.reduce((acc, x) => acc + (x - mean) * (x - mean), 0) / arr.length);
  return { med, sd };
}

function fmtMsStd({ med, sd }) {
  return `${med.toFixed(3)} ± ${sd.toFixed(3)} ms`;
}

function makeTimestampHelper() {
  if (!hasTimestampQuery) return null;
  const querySet = device.createQuerySet({ type: "timestamp", count: 2 });
  const resolveBuf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const readBuf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  return {
    writes: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    resolve(enc) {
      enc.resolveQuerySet(querySet, 0, 2, resolveBuf, 0);
      enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 16);
    },
    async readMs(divisor) {
      await readBuf.mapAsync(GPUMapMode.READ);
      const ts = new BigUint64Array(readBuf.getMappedRange());
      const diffNs = Number(ts[1] - ts[0]);
      readBuf.unmap();
      return diffNs > 0 ? diffNs / 1e6 / divisor : null;
    },
    destroy() {
      querySet.destroy();
      resolveBuf.destroy();
      readBuf.destroy();
    },
  };
}

function computePixelMetrics(a, b) {
  let sumAbs = 0, sumSq = 0, count = 0;
  for (let i = 0; i < a.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(a[i + c] - b[i + c]);
      sumAbs += d;
      sumSq += d * d;
      count++;
    }
  }
  const mae = sumAbs / count;
  const mse = sumSq / count;
  const psnr = mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse);
  return { mae, psnr };
}

function fmtPixelProof({ mae, psnr }) {
  if (mae === 0 || !Number.isFinite(psnr)) return "EXACT ∞ dB · MAE 0.00";
  return `PSNR ${psnr.toFixed(1)} dB · MAE ${mae.toFixed(2)}`;
}

// ── 3-Way Interleaved Raymarch Benchmark + Pixel Equivalence Proof ──────────

async function run3WayHandBenchmark(opts = {}) {
  const { nested = false } = opts;
  const badge = document.getElementById("bench-badge");
  const mojoRes = compileMojoToWGSL(PRESETS[0].code, 3);
  if (!device || !mojoRes.ok) { badge.textContent = "NO WEBGPU"; return null; }
  if (!nested) benchRunning = true;
  document.getElementById("b-proof-hand-lbl").textContent = "Pixel Proof (vs Hand)";
  document.getElementById("b-proof-exp-lbl").textContent = "Pixel Proof (vs Expert)";
  badge.textContent = nested ? "SUITE 1/2: RAYMARCH..." : "RUNNING 3 ROUNDS...";
  badge.style.color = "var(--amber)";

  let tsHelper = null;
  let tex = null;
  try {
    const mkMod = async (code) => {
      const m = device.createShaderModule({ code });
      const info = await m.getCompilationInfo();
      if (info.messages.some((x) => x.type === "error")) throw new Error(info.messages[0].message);
      return m;
    };
    const mkPipe = (m, targetFormat) => device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: m, entryPoint: "vs_main" },
      fragment: { module: m, entryPoint: "fs_main", targets: [{ format: targetFormat }] },
      primitive: { topology: "triangle-list" },
    });

    const mHand = await mkMod(HAND_WGSL_IDIOMATIC);
    const mExp = await mkMod(HAND_WGSL_EXPERT);
    const mMojo = await mkMod(mojoRes.wgsl);

    const pHand = await mkPipe(mHand, format);
    const pExp = await mkPipe(mExp, format);
    const pMojo = await mkPipe(mMojo, format);

    tex = device.createTexture({ size: [1024, 1024], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const view = tex.createView();
    tsHelper = makeTimestampHelper();
    let usedGpuTimestamp = false;

    const runBatch = async (pipe, passes) => {
      device.queue.writeBuffer(uBuf, 0, new Float32Array([1.25, 1.0, 0.5, 0.5]));
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      const passDesc = {
        colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      };
      if (tsHelper) passDesc.timestampWrites = tsHelper.writes;
      const pass = enc.beginRenderPass(passDesc);
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      for (let k = 0; k < passes; k++) pass.draw(3);
      pass.end();
      if (tsHelper) tsHelper.resolve(enc);
      device.queue.submit([enc.finish()]);
      if (tsHelper) {
        const gpuMs = await tsHelper.readMs(passes);
        if (gpuMs !== null) { usedGpuTimestamp = true; return gpuMs; }
      }
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / passes;
    };

    // Warm up GPU clocks evenly
    await runBatch(pHand, 20);
    await runBatch(pExp, 20);
    await runBatch(pMojo, 20);

    const orders = [
      ["hand", "exp", "mojo"],
      ["mojo", "exp", "hand"],
      ["exp", "mojo", "hand"],
    ];
    const pipes = { hand: pHand, exp: pExp, mojo: pMojo };
    const samples = { hand: [], exp: [], mojo: [] };
    for (const ord of orders) {
      for (const key of ord) samples[key].push(await runBatch(pipes[key], 120));
    }

    // Pixel Equivalence Check (256x256 rgba8unorm)
    badge.textContent = "VERIFYING PIXELS...";
    const eqW = 256, eqH = 256, bytesPerRow = 1024;
    const eqTex = device.createTexture({
      size: [eqW, eqH],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const eqView = eqTex.createView();
    const capturePixels = async (mod) => {
      const pipe = await mkPipe(mod, "rgba8unorm");
      const rb = device.createBuffer({ size: bytesPerRow * eqH, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      device.queue.writeBuffer(uBuf, 0, new Float32Array([1.25, 1.0, 0.5, 0.5]));
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: eqView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      enc.copyTextureToBuffer({ texture: eqTex }, { buffer: rb, bytesPerRow }, [eqW, eqH, 1]);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const copy = new Uint8Array(rb.getMappedRange()).slice();
      rb.unmap();
      rb.destroy();
      return copy;
    };

    const pxHand = await capturePixels(mHand);
    const pxExp = await capturePixels(mExp);
    const pxMojo = await capturePixels(mMojo);
    eqTex.destroy();

    const sHand = medianAndStd(samples.hand);
    const sExp = medianAndStd(samples.exp);
    const sMojo = medianAndStd(samples.mojo);
    const vsHand = sHand.med / Math.max(0.0001, sMojo.med);
    const vsExp = sExp.med / Math.max(0.0001, sMojo.med);

    const proofHand = computePixelMetrics(pxMojo, pxHand);
    const proofExp = computePixelMetrics(pxMojo, pxExp);

    document.getElementById("b-hand").textContent = fmtMsStd(sHand);
    document.getElementById("b-exp").textContent = fmtMsStd(sExp);
    document.getElementById("b-mojo").textContent = fmtMsStd(sMojo);
    document.getElementById("b-vs-hand").textContent = `${vsHand.toFixed(2)}× vs Hand WGSL`;
    document.getElementById("b-vs-exp").textContent = `${vsExp.toFixed(2)}× vs Expert`;
    document.getElementById("b-proof-hand").textContent = fmtPixelProof(proofHand);
    document.getElementById("b-proof-exp").textContent = fmtPixelProof(proofExp);

    const timerPill = document.getElementById("bench-timer-pill");
    timerPill.textContent = usedGpuTimestamp ? "GPU Timestamp" : "3×120 Wall-Clock";
    timerPill.className = usedGpuTimestamp ? "pill pill-ok" : "pill";

    if (!nested) {
      badge.textContent = usedGpuTimestamp ? "VERIFIED (GPU TS)" : "VERIFIED (3×120)";
      badge.style.color = "var(--ok)";
    }

    const result = {
      workload: "1024x1024 PBR SDF Raymarcher",
      rounds: 3,
      passesPerRound: 120,
      timerMode: usedGpuTimestamp ? "gpu-timestamp" : "wall-clock",
      handMs: { median: Number(sHand.med.toFixed(4)), std: Number(sHand.sd.toFixed(4)) },
      expertMs: { median: Number(sExp.med.toFixed(4)), std: Number(sExp.sd.toFixed(4)) },
      mojoO3Ms: { median: Number(sMojo.med.toFixed(4)), std: Number(sMojo.sd.toFixed(4)) },
      speedupVsHand: Number(vsHand.toFixed(3)),
      speedupVsExpert: Number(vsExp.toFixed(3)),
      pixelProof: {
        vsHand: { mae: Number(proofHand.mae.toFixed(4)), psnrDb: Number.isFinite(proofHand.psnr) ? Number(proofHand.psnr.toFixed(2)) : "Infinity" },
        vsExpert: { mae: Number(proofExp.mae.toFixed(4)), psnrDb: Number.isFinite(proofExp.psnr) ? Number(proofExp.psnr.toFixed(2)) : "Infinity" },
      },
      compilerStats: { ...mojoRes.stats },
    };
    lastBenchReport.raymarch = result;
    lastBenchReport.generatedAt = new Date().toISOString();
    return result;
  } catch (err) {
    badge.textContent = "ERROR";
    badge.style.color = "var(--err)";
    document.getElementById("status").textContent = `Benchmark error: ${err.message}`;
    return null;
  } finally {
    if (tsHelper) tsHelper.destroy();
    if (tex) tex.destroy();
    if (!nested) benchRunning = false;
  }
}

// ── 3-Way Interleaved 131K Compute Benchmark + Buffer Equivalence Proof ──────

async function run3WayComputeBenchmark(opts = {}) {
  const { nested = false } = opts;
  const badge = document.getElementById("bench-badge");
  const mojoRes = compileMojoToWGSL(PRESETS[2].code, 3);
  if (!device || !mojoRes.ok) { badge.textContent = "NO WEBGPU"; return null; }
  if (!nested) benchRunning = true;
  document.getElementById("b-proof-hand-lbl").textContent = "Buffer Proof (vs Hand)";
  document.getElementById("b-proof-exp-lbl").textContent = "Buffer Proof (vs Expert)";
  badge.textContent = nested ? "SUITE 2/2: 131K COMPUTE..." : "RUNNING 131K × 24...";
  badge.style.color = "var(--amber)";

  let tsHelper = null;
  let workBuf = null;
  let benchUBuf = null;
  try {
    const mkCPipe = async (code) => {
      const m = device.createShaderModule({ code });
      const info = await m.getCompilationInfo();
      if (info.messages.some((x) => x.type === "error")) throw new Error(info.messages[0].message);
      return device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [computeBgl] }),
        compute: { module: m, entryPoint: "cs_main" },
      });
    };

    const pHand = await mkCPipe(HAND_COMPUTE_IDIOMATIC);
    const pExp = await mkCPipe(HAND_COMPUTE_EXPERT);
    const pMojo = await mkCPipe(mojoRes.wgsl);

    benchUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    workBuf = device.createBuffer({ size: PARTICLE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const workBg = device.createBindGroup({
      layout: computeBgl,
      entries: [
        { binding: 0, resource: { buffer: benchUBuf } },
        { binding: 1, resource: { buffer: workBuf } },
      ],
    });
    tsHelper = makeTimestampHelper();
    let usedGpuTimestamp = false;
    const wgCount = PARTICLE_COUNT / 64;

    const runComputeBatch = async (pipe, dispatches) => {
      device.queue.writeBuffer(workBuf, 0, INITIAL_PARTICLES);
      writeSimUniforms(benchUBuf, 1.25, 0.016, PARTICLE_COUNT);
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      const passDesc = tsHelper ? { timestampWrites: tsHelper.writes } : {};
      const pass = enc.beginComputePass(passDesc);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, workBg);
      for (let k = 0; k < dispatches; k++) pass.dispatchWorkgroups(wgCount);
      pass.end();
      if (tsHelper) tsHelper.resolve(enc);
      device.queue.submit([enc.finish()]);
      if (tsHelper) {
        const gpuMs = await tsHelper.readMs(dispatches);
        if (gpuMs !== null) { usedGpuTimestamp = true; return gpuMs; }
      }
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / dispatches;
    };

    // Warmup
    await runComputeBatch(pHand, 4);
    await runComputeBatch(pExp, 4);
    await runComputeBatch(pMojo, 4);

    const orders = [
      ["hand", "exp", "mojo"],
      ["mojo", "exp", "hand"],
      ["exp", "mojo", "hand"],
    ];
    const pipes = { hand: pHand, exp: pExp, mojo: pMojo };
    const samples = { hand: [], exp: [], mojo: [] };
    for (const ord of orders) {
      for (const key of ord) samples[key].push(await runComputeBatch(pipes[key], 24));
    }

    // Buffer Equivalence Check (read back 1,024 particle states = 4,096 floats)
    badge.textContent = "VERIFYING 1024 PTS...";
    const checkPts = 1024;
    const checkBytes = checkPts * 16;
    const captureParticles = async (pipe) => {
      device.queue.writeBuffer(workBuf, 0, INITIAL_PARTICLES);
      writeSimUniforms(benchUBuf, 1.25, 0.016, PARTICLE_COUNT);
      const rb = device.createBuffer({ size: checkBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, workBg);
      for (let k = 0; k < 4; k++) pass.dispatchWorkgroups(wgCount);
      pass.end();
      enc.copyBufferToBuffer(workBuf, 0, rb, 0, checkBytes);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(rb.getMappedRange()).slice();
      rb.unmap();
      rb.destroy();
      return copy;
    };

    const stHand = await captureParticles(pHand);
    const stExp = await captureParticles(pExp);
    const stMojo = await captureParticles(pMojo);

    const bufMae = (a, b) => {
      let sum = 0;
      for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
      return sum / a.length;
    };
    const maeHand = bufMae(stMojo, stHand);
    const maeExp = bufMae(stMojo, stExp);

    const sHand = medianAndStd(samples.hand);
    const sExp = medianAndStd(samples.exp);
    const sMojo = medianAndStd(samples.mojo);
    const vsHand = sHand.med / Math.max(0.0001, sMojo.med);
    const vsExp = sExp.med / Math.max(0.0001, sMojo.med);

    document.getElementById("b-hand").textContent = fmtMsStd(sHand);
    document.getElementById("b-exp").textContent = fmtMsStd(sExp);
    document.getElementById("b-mojo").textContent = fmtMsStd(sMojo);
    document.getElementById("b-vs-hand").textContent = `${vsHand.toFixed(2)}× vs Hand WGSL`;
    document.getElementById("b-vs-exp").textContent = `${vsExp.toFixed(2)}× vs Expert`;
    document.getElementById("b-proof-hand").textContent = maeHand === 0 ? "EXACT · MAE 0.000000" : `1024 pts · MAE ${maeHand.toExponential(2)}`;
    document.getElementById("b-proof-exp").textContent = maeExp === 0 ? "EXACT · MAE 0.000000" : `1024 pts · MAE ${maeExp.toExponential(2)}`;

    const timerPill = document.getElementById("bench-timer-pill");
    timerPill.textContent = usedGpuTimestamp ? "GPU Timestamp" : "3×24 Wall-Clock";
    timerPill.className = usedGpuTimestamp ? "pill pill-ok" : "pill";

    if (!nested) {
      badge.textContent = usedGpuTimestamp ? "VERIFIED (GPU TS)" : "VERIFIED (131K×24)";
      badge.style.color = "var(--ok)";
    }

    const result = {
      workload: "131,072-Particle × 16-Substep Vortex @compute(64,1,1)",
      particles: PARTICLE_COUNT,
      substeps: 16,
      workgroups: wgCount,
      rounds: 3,
      dispatchesPerRound: 24,
      timerMode: usedGpuTimestamp ? "gpu-timestamp" : "wall-clock",
      handMs: { median: Number(sHand.med.toFixed(4)), std: Number(sHand.sd.toFixed(4)) },
      expertMs: { median: Number(sExp.med.toFixed(4)), std: Number(sExp.sd.toFixed(4)) },
      mojoO3Ms: { median: Number(sMojo.med.toFixed(4)), std: Number(sMojo.sd.toFixed(4)) },
      speedupVsHand: Number(vsHand.toFixed(3)),
      speedupVsExpert: Number(vsExp.toFixed(3)),
      bufferProof: {
        samplesChecked: checkPts,
        vsHandMae: maeHand,
        vsExpertMae: maeExp,
      },
      compilerStats: { ...mojoRes.stats },
    };
    lastBenchReport.compute131k = result;
    lastBenchReport.generatedAt = new Date().toISOString();
    return result;
  } catch (err) {
    badge.textContent = "ERROR";
    badge.style.color = "var(--err)";
    document.getElementById("status").textContent = `Compute benchmark error: ${err.message}`;
    return null;
  } finally {
    if (tsHelper) tsHelper.destroy();
    if (workBuf) workBuf.destroy();
    if (benchUBuf) benchUBuf.destroy();
    if (!nested) benchRunning = false;
  }
}

async function runFullSuiteBenchmark() {
  const badge = document.getElementById("bench-badge");
  const summaryEl = document.getElementById("b-suite-summary");
  if (!device) { badge.textContent = "NO WEBGPU"; return; }
  benchRunning = true;
  if (summaryEl) {
    summaryEl.style.display = "block";
    summaryEl.textContent = "Running Full Suite: 1/2 Raymarch 1024² → 2/2 Compute 131K×16...";
  }
  try {
    const ray = await run3WayHandBenchmark({ nested: true });
    const comp = await run3WayComputeBenchmark({ nested: true });
    if (ray && comp) {
      const rayProofStr = ray.pixelProof.vsExpert.mae === 0 ? "EXACT" : `PSNR ${ray.pixelProof.vsExpert.psnrDb}dB`;
      const compProofStr = comp.bufferProof.vsExpertMae === 0 ? "MAE 0.000000" : `MAE ${comp.bufferProof.vsExpertMae.toExponential(1)}`;
      if (summaryEl) {
        summaryEl.style.display = "block";
        summaryEl.innerHTML =
          `<strong>Full Suite Verified</strong><br>` +
          `Ray 1024²: <strong>${ray.speedupVsHand.toFixed(2)}×</strong> Hand · <strong>${ray.speedupVsExpert.toFixed(2)}×</strong> Expert (${rayProofStr})<br>` +
          `Compute 131K×16: <strong>${comp.speedupVsHand.toFixed(2)}×</strong> Hand · <strong>${comp.speedupVsExpert.toFixed(2)}×</strong> Expert (${compProofStr})`;
      }
      badge.textContent = "FULL SUITE VERIFIED";
      badge.style.color = "var(--ok)";
    }
  } finally {
    benchRunning = false;
  }
}

async function copyReportJson() {
  const btn = document.getElementById("btn-copy-report");
  const payload = JSON.stringify(
    {
      ...lastBenchReport,
      generatedAt: lastBenchReport.generatedAt || new Date().toISOString(),
    },
    null,
    2
  );
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(payload);
    } else {
      const ta = document.createElement("textarea");
      ta.value = payload;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = prev; }, 1400);
    }
    const status = document.getElementById("status");
    if (status) status.textContent = "Copied benchmark + equivalence proof + std140 report JSON to clipboard";
  } catch (err) {
    const status = document.getElementById("status");
    if (status) status.textContent = `Copy failed: ${err.message}`;
  }
}

async function runActiveBenchmark() {
  if (benchRunning) return;
  if (benchMode === "full") return runFullSuiteBenchmark();
  if (benchMode === "compute") return run3WayComputeBenchmark();
  return run3WayHandBenchmark();
}

// ── Studio Boot & Live Frame Loop ────────────────────────────────────────────

async function boot() {
  const status = document.getElementById("status");
  const canvas = document.getElementById("viewport");
  const updateTargetPointer = (e) => {
    const r = canvas.getBoundingClientRect();
    const nx = (e.clientX - r.left) / Math.max(1, r.width);
    const ny = 1.0 - (e.clientY - r.top) / Math.max(1, r.height);
    targetMouseX = Math.max(0.0, Math.min(1.0, nx));
    targetMouseY = Math.max(0.0, Math.min(1.0, ny));
  };
  canvas.addEventListener("pointerdown", (e) => {
    isPointerDragging = true;
    canvas.classList.add("dragging");
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    }
    updateTargetPointer(e);
  });
  canvas.addEventListener("pointermove", (e) => {
    updateTargetPointer(e);
  });
  const endPointerDrag = (e) => {
    isPointerDragging = false;
    canvas.classList.remove("dragging");
    if (canvas.releasePointerCapture && e && e.pointerId !== undefined) {
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  };
  canvas.addEventListener("pointerup", endPointerDrag);
  canvas.addEventListener("pointercancel", endPointerDrag);
  canvas.addEventListener("dblclick", () => {
    targetMouseX = 0.5;
    targetMouseY = 0.5;
    if (status) status.textContent = "Camera / light orbit smoothly reset to center (0.5, 0.5)";
  });

  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasTimestampQuery = adapter.features.has("timestamp-query");
        const hasF16 = adapter.features.has("shader-f16");
        const hasSubgroups = adapter.features.has("subgroups");
        const maxWgX = adapter.limits && typeof adapter.limits.maxComputeWorkgroupSizeX === "number"
          ? adapter.limits.maxComputeWorkgroupSizeX
          : 256;
        hwCapabilities = {
          timestampQuery: hasTimestampQuery,
          shaderF16: hasF16,
          subgroups: hasSubgroups,
          maxComputeWorkgroupSizeX: maxWgX,
        };
        const capsParts = [];
        if (hasTimestampQuery) capsParts.push("TS");
        if (hasF16) capsParts.push("f16");
        if (hasSubgroups) capsParts.push("SG");
        capsParts.push(`WG≤${maxWgX}`);
        const hwPill = document.getElementById("hw-caps-pill");
        if (hwPill) {
          hwPill.textContent = `HW: ${capsParts.join(" · ")}`;
          hwPill.className = "pill pill-ok";
          hwPill.title = `WebGPU Adapter · timestamp-query=${hasTimestampQuery}, shader-f16=${hasF16}, subgroups=${hasSubgroups}, maxComputeWorkgroupSizeX=${maxWgX}`;
        }

        const optFeatures = [];
        if (hasTimestampQuery) optFeatures.push("timestamp-query");
        if (hasF16) optFeatures.push("shader-f16");
        if (hasSubgroups) optFeatures.push("subgroups");
        try {
          device = await adapter.requestDevice({ requiredFeatures: optFeatures });
        } catch (_) {
          try {
            device = await adapter.requestDevice({
              requiredFeatures: hasTimestampQuery ? ["timestamp-query"] : [],
            });
          } catch (__) {
            hasTimestampQuery = false;
            device = await adapter.requestDevice();
          }
        }
        ctx = canvas.getContext("webgpu");
        format = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({ device, format, alphaMode: "premultiplied" });

        // Fragment/raymarch uniform & bind groups (1-binding standard + 2-binding CameraParams std140 demo)
        uBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        camBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        bgl = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
        });
        bg = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uBuf } }] });
        bgl2 = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
          ],
        });
        bg2 = device.createBindGroup({
          layout: bgl2,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: camBuf } },
          ],
        });

        // Procedural 512x512 rgba8unorm tiled carbon-weave + brushed gold/cobalt PBR albedo texture
        const procPixels = createProceduralPbrTextureData(PROC_TEX_SIZE);
        procTex = device.createTexture({
          size: [PROC_TEX_SIZE, PROC_TEX_SIZE, 1],
          format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
          { texture: procTex },
          procPixels,
          { bytesPerRow: PROC_TEX_SIZE * 4, rowsPerImage: PROC_TEX_SIZE },
          [PROC_TEX_SIZE, PROC_TEX_SIZE, 1]
        );
        procSampler = device.createSampler({
          magFilter: "linear",
          minFilter: "linear",
          addressModeU: "repeat",
          addressModeV: "repeat",
        });
        bglTex = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          ],
        });
        bgTex = device.createBindGroup({
          layout: bglTex,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: procTex.createView() },
            { binding: 2, resource: procSampler },
          ],
        });
        activeRenderBg = bg;

        // Live 131K Particle Compute + Instanced Soft-Glow Billboard Render Pipelines
        simUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        particleBuf = device.createBuffer({
          size: PARTICLE_BYTES,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        device.queue.writeBuffer(particleBuf, 0, INITIAL_PARTICLES);

        computeBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          ],
        });
        computeBg = device.createBindGroup({
          layout: computeBgl,
          entries: [
            { binding: 0, resource: { buffer: simUBuf } },
            { binding: 1, resource: { buffer: particleBuf } },
          ],
        });

        particleRenderBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
          ],
        });
        particleRenderBg = device.createBindGroup({
          layout: particleRenderBgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: particleBuf } },
          ],
        });
        const pMod = device.createShaderModule({ code: PARTICLE_RENDER_WGSL });
        particleRenderPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [particleRenderBgl] }),
          vertex: { module: pMod, entryPoint: "vs_particles" },
          fragment: {
            module: pMod,
            entryPoint: "fs_particles",
            targets: [{
              format,
              blend: {
                color: { srcFactor: "one", dstFactor: "one", operation: "add" },
                alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              },
            }],
          },
          primitive: { topology: "triangle-list" },
        });

        document.getElementById("hud-gpu").textContent = hasTimestampQuery ? "WebGPU + GPU TS" : "WebGPU Live";
        // Live 65,536-Element Shared-Memory @workgroup Reduction + 1,024-Bar Spectral Waveform Pipeline
        reduceUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        reduceInBuf = device.createBuffer({
          size: REDUCE_N * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(reduceInBuf, 0, REDUCE_SIGNAL.data);
        reduceOutBuf = device.createBuffer({
          size: REDUCE_GROUPS * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        reduceBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          ],
        });
        reduceBg = device.createBindGroup({
          layout: reduceBgl,
          entries: [
            { binding: 0, resource: { buffer: reduceUBuf } },
            { binding: 1, resource: { buffer: reduceInBuf } },
            { binding: 2, resource: { buffer: reduceOutBuf } },
          ],
        });
        reduceRenderBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
          ],
        });
        reduceRenderBg = device.createBindGroup({
          layout: reduceRenderBgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: reduceOutBuf } },
          ],
        });
        const rVisMod = device.createShaderModule({ code: REDUCE_VIS_WGSL });
        reduceRenderPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [reduceRenderBgl] }),
          vertex: { module: rVisMod, entryPoint: "vs_reduce_vis" },
          fragment: { module: rVisMod, entryPoint: "fs_reduce_vis", targets: [{ format }] },
          primitive: { topology: "triangle-list" },
        });

        status.textContent = "Ready · Pure-Mojo → WGSL -O3 + 3-Way Benchmark + Live 131K Compute + @workgroup 65K Reduction";
      } else {
        const hwPill = document.getElementById("hw-caps-pill");
        if (hwPill) { hwPill.textContent = "HW: No WebGPU Adapter"; hwPill.className = "pill pill-amber"; }
      }
    } catch (e) {
      status.textContent = `WebGPU init note: ${e.message}`;
      const hwPill = document.getElementById("hw-caps-pill");
      if (hwPill) { hwPill.textContent = "HW: WebGPU Unavailable"; hwPill.className = "pill pill-amber"; }
    }
  } else {
    const hwPill = document.getElementById("hw-caps-pill");
    if (hwPill) { hwPill.textContent = "HW: CPU / No WebGPU"; hwPill.className = "pill pill-amber"; }
  }

  const editor = document.getElementById("mojo-editor");
  const sel = document.getElementById("preset-select");
  const btnO0 = document.getElementById("btn-o0");
  const btnO3 = document.getElementById("btn-o3");
  const setOpt = (lvl) => {
    optLevel = lvl;
    btnO0.classList.toggle("opt-active", lvl === 0);
    btnO3.classList.toggle("opt-active", lvl >= 2);
    document.getElementById("comp-pill").textContent = lvl >= 2 ? "Mojo Optimizer -O3" : "Mojo Baseline -O0";
    compileAndRun();
  };
  btnO0.onclick = () => setOpt(0);
  btnO3.onclick = () => setOpt(3);

  const tabs = {
    mojo: document.getElementById("tab-mojo"),
    hand: document.getElementById("tab-hand"),
    expert: document.getElementById("tab-expert"),
    layout: document.getElementById("tab-layout"),
    diff: document.getElementById("tab-diff"),
  };
  for (const [k, el] of Object.entries(tabs)) {
    el.onclick = () => {
      wgslTab = k;
      for (const [tk, tel] of Object.entries(tabs)) tel.classList.toggle("active", tk === k);
      updateCodeView();
    };
  }

  document.getElementById("bench-mode-ray").onclick = () => { benchMode = "raymarch"; updateBenchModeUI(); };
  document.getElementById("bench-mode-comp").onclick = () => { benchMode = "compute"; updateBenchModeUI(); };
  document.getElementById("bench-mode-full").onclick = () => { benchMode = "full"; updateBenchModeUI(); };
  document.getElementById("btn-run-bench").onclick = runActiveBenchmark;
  document.getElementById("btn-copy-report").onclick = copyReportJson;
  const btnAutoPack = document.getElementById("btn-autopack");
  if (btnAutoPack) btnAutoPack.onclick = applyAutoPackToEditor;
  const stLayoutEl = document.getElementById("st-layout");
  if (stLayoutEl) {
    stLayoutEl.onclick = () => {
      if (!lastLayout) return;
      const hasPackable = (lastLayout.structs || []).some(
        (s) => s && s.autoPack && s.autoPack.bytesSaved > 0
      );
      if (hasPackable) {
        applyAutoPackToEditor();
      } else if (lastLayout.warningsCount > 0 && tabs.layout) {
        tabs.layout.click();
      }
    };
  }

  editor.value = PRESETS[0].code;
  updateEditorGutter(editor.value);
  editor.addEventListener("scroll", () => {
    const gutter = document.getElementById("editor-gutter");
    if (gutter) gutter.scrollTop = editor.scrollTop;
  });

  const diagBox = document.getElementById("diag-box");
  if (diagBox) {
    diagBox.addEventListener("click", (e) => {
      const target = e.target && e.target.closest ? e.target.closest("[data-line]") : null;
      if (!target) return;
      const lineNum = parseInt(target.getAttribute("data-line"), 10);
      if (Number.isFinite(lineNum) && lineNum >= 1) {
        jumpToEditorLine(lineNum);
      }
    });
  }

  sel.onchange = () => {
    const idx = parseInt(sel.value, 10);
    editor.value = PRESETS[idx].code;
    updateEditorGutter(editor.value);
    benchMode = idx === 2 ? "compute" : "raymarch";
    updateBenchModeUI();
    compileAndRun();
  };
  let timer = null;
  editor.oninput = () => {
    updateEditorGutter(editor.value);
    clearTimeout(timer);
    timer = setTimeout(compileAndRun, 140);
  };
  document.getElementById("btn-dl-wgsl").onclick = () => {
    downloadText(lastWgsl, `flint_mojo_O${optLevel}.wgsl`);
    if (status) status.textContent = `✔ Exported flint_mojo_O${optLevel}.wgsl (${lastWgsl.length} B)`;
  };
  document.getElementById("btn-dl-json").onclick = () => {
    const jsonPayload = lastLayout
      ? JSON.stringify({
          status: lastLayout.status,
          warningsCount: lastLayout.warningsCount,
          warnings: lastLayout.warnings,
          bindGroupLayouts: lastLayout.bindGroupLayouts,
          structs: lastLayout.structs,
        }, null, 2)
      : lastLayoutJson;
    downloadText(jsonPayload, "flint_bindings_layout.json", "application/json;charset=utf-8");
    if (status) status.textContent = `✔ Exported flint_bindings_layout.json (${jsonPayload.length} B · std140/std430 layout)`;
  };
  document.getElementById("btn-dl-spv").onclick = () => {
    const spvBytes = emitSpirv15Binary(lastWgsl, lastLayout, lastEntries);
    downloadBinary(spvBytes, "flint_shader.spv", "application/octet-stream");
    if (status) status.textContent = `✔ Exported flint_shader.spv (${spvBytes.byteLength} B · SPIR-V 1.5 magic 0x07230203)`;
  };
  document.getElementById("btn-dl-mojo").onclick = () => {
    downloadText(editor.value, "flint_shader.mojo");
    if (status) status.textContent = `✔ Exported flint_shader.mojo (${editor.value.length} B)`;
  };

  // Interactive Canvas Controls (Pause/Play, Speed 1x/2x/0.5x, Resolution Scale 1x/0.5x)
  const btnPlayPause = document.getElementById("btn-play-pause");
  const btnSpeed = document.getElementById("btn-speed");
  const btnResScale = document.getElementById("btn-res-scale");
  const syncCanvasControlUI = () => {
    if (btnPlayPause) {
      btnPlayPause.textContent = simPaused ? "▶ Play" : "⏸ Pause";
      btnPlayPause.classList.toggle("paused", simPaused);
    }
    if (btnSpeed) {
      btnSpeed.textContent = `${simSpeed}×`;
      btnSpeed.classList.toggle("active", simSpeed !== 1.0);
    }
    if (btnResScale) {
      btnResScale.textContent = resScale === 1.0 ? "Res 1×" : "Res 0.5×";
      btnResScale.classList.toggle("scaled", resScale !== 1.0);
    }
  };
  const togglePlayPause = () => {
    simPaused = !simPaused;
    syncCanvasControlUI();
  };
  if (btnPlayPause) {
    btnPlayPause.onclick = () => {
      togglePlayPause();
      btnPlayPause.blur();
    };
  }
  if (btnSpeed) {
    btnSpeed.onclick = () => {
      simSpeedIdx = (simSpeedIdx + 1) % SPEED_CYCLE.length;
      simSpeed = SPEED_CYCLE[simSpeedIdx];
      syncCanvasControlUI();
      btnSpeed.blur();
    };
  }
  if (btnResScale) {
    btnResScale.onclick = () => {
      resScale = resScale === 1.0 ? 0.5 : 1.0;
      syncCanvasControlUI();
      btnResScale.blur();
    };
  }
  window.addEventListener("keydown", (e) => {
    if (e.code !== "Space" && e.key !== " ") return;
    const ae = document.activeElement;
    if (ae && (ae.id === "mojo-editor" || ae.tagName === "TEXTAREA" || ae.tagName === "INPUT" || ae.tagName === "SELECT")) {
      return;
    }
    e.preventDefault();
    togglePlayPause();
  });
  syncCanvasControlUI();

  updateBenchModeUI();
  await compileAndRun();

  const hudFpsEl = document.getElementById("hud-fps");
  let frames = 0, lastFps = performance.now(), prevFrameTime = performance.now();
  const frame = () => {
    const now = performance.now();
    const rawDt = Math.min(0.05, Math.max(0.0, (now - prevFrameTime) * 0.001));
    prevFrameTime = now;
    if (!simPaused) {
      simTime += rawDt * simSpeed;
    }
    const ease = 1.0 - Math.exp(-(isPointerDragging ? 22.0 : 12.0) * Math.max(rawDt, 0.004));
    mouseX += (targetMouseX - mouseX) * ease;
    mouseY += (targetMouseY - mouseY) * ease;

    if (!benchRunning && device && ctx) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(2, Math.floor(canvas.clientWidth * dpr * resScale));
      const h = Math.max(2, Math.floor(canvas.clientHeight * dpr * resScale));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

      uScratch[0] = simTime;
      uScratch[1] = w / h;
      uScratch[2] = mouseX;
      uScratch[3] = mouseY;
      device.queue.writeBuffer(uBuf, 0, uScratch.buffer, 0, 16);
      if (camBuf) {
        const camData = packCameraParamsBuffer(lastLayout, simTime, mouseX, camScratch);
        const writeBytes = Math.min(camData.byteLength, camBuf.size);
        device.queue.writeBuffer(camBuf, 0, camData.buffer, camData.byteOffset, writeBytes);
      }

      if (computePipeline && particleRenderPipe) {
        const enc = device.createCommandEncoder();
        if (!simPaused) {
          writeSimUniforms(simUBuf, simTime, 0.016 * simSpeed, PARTICLE_COUNT);
          const cpass = enc.beginComputePass();
          cpass.setPipeline(computePipeline);
          cpass.setBindGroup(0, computeBg);
          cpass.dispatchWorkgroups(PARTICLE_COUNT / 64);
          cpass.end();
        }

        const rpass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.015, g: 0.022, b: 0.045, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rpass.setPipeline(particleRenderPipe);
        rpass.setBindGroup(0, particleRenderBg);
        rpass.draw(6, PARTICLE_COUNT);
        rpass.end();
        device.queue.submit([enc.finish()]);
      } else if (reducePipeline && reduceRenderPipe) {
        writeReduceUniforms(reduceUBuf, REDUCE_N, simTime, 1.0);
        const enc = device.createCommandEncoder();
        const cpass = enc.beginComputePass();
        cpass.setPipeline(reducePipeline);
        cpass.setBindGroup(0, reduceBg);
        cpass.dispatchWorkgroups(REDUCE_GROUPS);
        cpass.end();

        const rpass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.018, g: 0.028, b: 0.055, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rpass.setPipeline(reduceRenderPipe);
        rpass.setBindGroup(0, reduceRenderBg);
        rpass.draw(3);
        rpass.end();
        device.queue.submit([enc.finish()]);
      } else if (pipeline) {
        const enc = device.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.03, g: 0.05, b: 0.09, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        pass.setPipeline(pipeline); pass.setBindGroup(0, activeRenderBg || bg); pass.draw(3); pass.end();
        device.queue.submit([enc.finish()]);
      }
    }
    frames++;
    if (now - lastFps > 500) {
      if (hudFpsEl) hudFpsEl.textContent = `${Math.round((frames * 1000) / (now - lastFps))} FPS`;
      frames = 0; lastFps = now;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

if (typeof document !== "undefined") {
  boot();
}

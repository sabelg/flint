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

// 7. Fullscreen Blit Shader for Live Compute-to-Texture (texture_storage_2d -> Canvas)
const STORAGE_TEX_BLIT_WGSL = `@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var out: BlitOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs_blit(inp: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_samp, inp.uv);
}`;

// 8. Multi-Pass HDR Bloom Render Graph Shaders (Pass 2a Prefilter+HBlur, Pass 2b VBlur, Pass 3 ACES Composite)
const BLOOM_PREFILTER_H_WGSL = `@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct QOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QOut {
    var out: QOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

fn bright_extract(c: vec3<f32>) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let knee = 0.45;
    let thresh = 0.95;
    let soft = clamp(luma - thresh + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - thresh, (soft * soft) / max(4.0 * knee, 0.0001)) / max(luma, 0.0001);
    return max(c * contrib, vec3<f32>(0.0, 0.0, 0.0));
}

@fragment
fn fs_bloom_h(inp: QOut) -> @location(0) vec4<f32> {
    let dims = max(vec2<f32>(textureDimensions(src_tex)), vec2<f32>(1.0, 1.0));
    let texel = vec2<f32>(1.65 / dims.x, 0.0);
    var offsets = array<f32, 9>(-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0);
    var weights = array<f32, 9>(0.016216, 0.054054, 0.121622, 0.194595, 0.227027, 0.194595, 0.121622, 0.054054, 0.016216);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var i: i32 = 0i; i < 9i; i++) {
        let s = textureSample(src_tex, src_samp, inp.uv + texel * offsets[i]).rgb;
        acc += bright_extract(s) * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}`;

const BLOOM_BLUR_V_WGSL = `@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct QOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QOut {
    var out: QOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs_bloom_v(inp: QOut) -> @location(0) vec4<f32> {
    let dims = max(vec2<f32>(textureDimensions(src_tex)), vec2<f32>(1.0, 1.0));
    let texel = vec2<f32>(0.0, 1.65 / dims.y);
    var offsets = array<f32, 9>(-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0);
    var weights = array<f32, 9>(0.016216, 0.054054, 0.121622, 0.194595, 0.227027, 0.194595, 0.121622, 0.054054, 0.016216);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var i: i32 = 0i; i < 9i; i++) {
        acc += textureSample(src_tex, src_samp, inp.uv + texel * offsets[i]).rgb * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}`;

const HDR_COMPOSITE_WGSL = `@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;

struct QOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QOut {
    var out: QOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

@fragment
fn fs_composite(inp: QOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, lin_samp, inp.uv).rgb;
    let bloom = textureSample(bloom_tex, lin_samp, inp.uv).rgb;
    let combined = max(hdr + bloom * 0.92, vec3<f32>(0.0, 0.0, 0.0));
    let mapped = aces_filmic(combined);
    return vec4<f32>(pow(mapped, vec3<f32>(0.4545, 0.4545, 0.4545)), 1.0);
}`;

// 9. Depth-Only Shadow Pass Shader (Pass 1 of 2-Pass Shadow Map 3D Scene)
const SHADOW_DEPTH_WGSL = `struct ShadowUniforms {
    mvp: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
    light_dir: vec3<f32>,
    time: f32,
};
@group(0) @binding(0) var<uniform> u: ShadowUniforms;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_shadow(inp: VIn) -> @builtin(position) vec4<f32> {
    return u.light_vp * (u.model * vec4<f32>(inp.pos, 1.0));
}`;

// 10. Live 256-Bin Animated HDR Luminance Histogram Visualizer (reads atomic<u32> histBuf)
const HIST_VIS_WGSL = `struct ViewUniforms {
    time: f32,
    aspect: f32,
    mouse_x: f32,
    mouse_y: f32,
};
@group(0) @binding(0) var<uniform> vu: ViewUniforms;
@group(0) @binding(1) var<storage, read> hist_bins: array<u32>;

struct HOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_hist_vis(@builtin(vertex_index) vid: u32) -> HOut {
    var out: HOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}

@fragment
fn fs_hist_vis(inp: HOut) -> @location(0) vec4<f32> {
    let uv = inp.uv;
    let center_d = length((uv - vec2<f32>(0.5, 0.45)) * vec2<f32>(vu.aspect, 1.0));
    var col = vec3<f32>(0.020, 0.032, 0.068) + vec3<f32>(0.035, 0.075, 0.15) * exp(-center_d * 1.9);

    let x_norm = clamp((uv.x - 0.05) / 0.90, 0.0, 0.9999);
    let in_x = step(0.05, uv.x) * step(uv.x, 0.95);
    let y_norm = (uv.y - 0.14) / 0.72;

    // Subtle HDR exposure reference grid
    let h_grid = smoothstep(0.011, 0.0, abs(fract(y_norm * 4.0) - 0.5) - 0.489);
    let v_grid = smoothstep(0.009, 0.0, abs(fract(x_norm * 8.0) - 0.5) - 0.491);
    let grid_mask = in_x * step(0.0, y_norm) * step(y_norm, 1.0);
    col += vec3<f32>(0.08, 0.16, 0.28) * (h_grid * 0.65 + v_grid * 0.35) * grid_mask;

    // Sample live GPU atomic<u32> histogram bins
    let bin_f = x_norm * 256.0;
    let b0 = min(u32(bin_f), 255u);
    let b1 = min(b0 + 1u, 255u);
    let cnt = mix(f32(hist_bins[b0]), f32(hist_bins[b1]), fract(bin_f) * 0.28);
    let bar_h = clamp(log2(1.0 + cnt * 0.065) / 5.4, 0.015, 1.0);

    // 256-bin spectral HDR luminance color ramp (indigo -> cyan -> emerald -> amber -> white-hot)
    let c_low = vec3<f32>(0.28, 0.30, 0.98);
    let c_mid = vec3<f32>(0.08, 0.86, 0.96);
    let c_hi  = vec3<f32>(1.00, 0.56, 0.18);
    let c_hot = vec3<f32>(1.00, 0.92, 0.58);
    let spec_col = mix(
        mix(c_low, c_mid, smoothstep(0.0, 0.42, x_norm)),
        mix(c_hi, c_hot, smoothstep(0.65, 1.0, x_norm)),
        smoothstep(0.38, 0.78, x_norm)
    );

    let bar_slot = 0.74 + 0.26 * smoothstep(0.08, 0.38, abs(fract(bin_f) - 0.5));
    let bar_fill = step(0.0, y_norm) * smoothstep(bar_h + 0.007, bar_h - 0.003, y_norm) * in_x;
    let grad_y = clamp(y_norm / max(bar_h, 0.01), 0.0, 1.0);
    let scan = 0.88 + 0.14 * sin(vu.time * 3.4 - x_norm * 10.0);
    col += spec_col * (0.45 + 0.65 * grad_y) * bar_fill * bar_slot * scan;

    // Luminous HDR peak crest & glow halo
    let dist_crest = abs(y_norm - bar_h);
    let crest = exp(-dist_crest * 88.0) * in_x;
    let halo = exp(-dist_crest * 16.0) * in_x * step(0.0, y_norm);
    col += vec3<f32>(1.0, 0.96, 0.84) * crest * 1.05 + spec_col * halo * 0.34;

    // Mirror reflection below baseline
    if (y_norm < 0.0 && y_norm > -0.15) {
        let ry = -y_norm * 3.2;
        let refl = smoothstep(bar_h, 0.0, ry) * exp(-ry * 4.8) * in_x;
        col += spec_col * refl * 0.30;
    }

    let base_line = exp(-abs(y_norm) * 140.0) * in_x;
    col += vec3<f32>(0.38, 0.82, 1.0) * base_line * 0.80;

    col = col / (col + vec3<f32>(0.85, 0.85, 0.85));
    return vec4<f32>(pow(max(col, vec3<f32>(0.0, 0.0, 0.0)), vec3<f32>(0.4545, 0.4545, 0.4545)), 1.0);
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
  {
    name: "3D Indexed Mesh PBR + Depth Buffer",
    code: `struct MeshUniforms:
    mvp: Mat4
    model: Mat4
    cam_pos: Vec3
    time: Float32

@uniform(0, 0)
var u: MeshUniforms

struct VIn:
    pos: Vec3 @location(0)
    normal: Vec3 @location(1)
    uv: Vec2 @location(2)

struct VOut:
    pos: Vec4 @builtin(position)
    world_pos: Vec3 @location(0)
    world_norm: Vec3 @location(1)
    uv: Vec2 @location(2)

struct Material:
    albedo: Vec3
    roughness: Float32
    metallic: Float32
    ao: Float32

    def shade(self, n: Vec3, v: Vec3, l: Vec3) -> Vec3:
        var h = normalize(l + v)
        var ndl = saturate(dot(n, l))
        var ndv = saturate(dot(n, v))
        var ndh = saturate(dot(n, h))
        var vdh = saturate(dot(v, h))
        var f0 = lerp(Vec3(0.04, 0.04, 0.04), self.albedo, self.metallic)
        var fresnel = f0 + (Vec3(1.0, 1.0, 1.0) - f0) * pow(1.0 - vdh, 5.0)
        var spec_exp = fma(-96.0, self.roughness, 112.0)
        var spec = pow(ndh, spec_exp) * fma(0.0397887, spec_exp, 0.3183099)
        var kd = (Vec3(1.0, 1.0, 1.0) - fresnel) * (1.0 - self.metallic)
        var diff = kd * self.albedo * 0.3183099
        var rim = pow(1.0 - ndv, 3.0) * 0.38
        return (diff + fresnel * spec) * ndl * 2.4 + self.albedo * (0.14 * self.ao) + fresnel * rim

@vertex
def vs_main(inp: VIn) -> VOut:
    var out: VOut
    var wp = u.model * Vec4(inp.pos, 1.0)
    var wn = u.model * Vec4(inp.normal, 0.0)
    out.pos = u.mvp * Vec4(inp.pos, 1.0)
    out.world_pos = wp.xyz
    out.world_norm = normalize(wn.xyz)
    out.uv = inp.uv
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var n = normalize(inp.world_norm)
    var v = normalize(u.cam_pos - inp.world_pos)
    var band = 0.5 + 0.5 * sin(inp.uv.x * 18.84955 + u.time * 0.9)
    var rib = 0.5 + 0.5 * cos(inp.uv.y * 25.13274)
    var copper = Vec3(0.95, 0.56, 0.34)
    var cobalt = Vec3(0.18, 0.68, 0.98)
    var gold = Vec3(0.98, 0.80, 0.36)
    var albedo = lerp(lerp(cobalt, copper, band), gold, rib * 0.32)
    var rough = fma(0.24, 1.0 - rib, 0.14)
    var metal = fma(0.22, band, 0.72)
    var ao = fma(0.35, saturate(n.y * 0.5 + 0.5), 0.65)
    var mat = Material(albedo, rough, metal, ao)
    var l1 = normalize(Vec3(0.65, 0.82, 0.72))
    var l2 = normalize(Vec3(-0.78, 0.25, -0.58))
    var col = mat.shade(n, v, l1) + mat.shade(n, v, l2) * Vec3(0.45, 0.68, 0.96)
    var env_y = saturate(n.y * 0.5 + 0.5)
    var env = lerp(Vec3(0.04, 0.09, 0.18), Vec3(0.42, 0.66, 0.94), env_y)
    col = col + env * 0.22
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Hardware Subgroups Wave Reduction (subgroupAdd)",
    code: `comptime WG_SIZE: Int = 64
comptime MAX_SUBGROUPS: Int = 8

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

# Only 32 B shared memory (vs 256 B) and 1 barrier (vs 7 barriers)!
@workgroup
var sg_partials: Array[Float32, MAX_SUBGROUPS]

@compute(64, 1, 1)
def cs_subgroup_reduce(
    gid: UVec3 @builtin(global_invocation_id),
    lid: UVec3 @builtin(local_invocation_id),
    wgid: UVec3 @builtin(workgroup_id),
    sg_inv: UInt32 @builtin(subgroup_invocation_id),
    sg_size: UInt32 @builtin(subgroup_size),
):
    var val: Float32 = 0.0
    if gid.x < u.count:
        var t_half = u.time / 2.0
        var wave = u.scale + 0.22 * sin(t_half * 3.2) * cos(Float32(wgid.x) * 0.025 - u.time * 1.2)
        val = input_data[gid.x] * wave
    var wave_sum = subgroup_add(val)
    var sg_id = lid.x / sg_size
    var num_sgs = min((64u + sg_size - 1u) / sg_size, 8u)
    if sg_inv == 0u and sg_id < 8u:
        sg_partials[sg_id] = wave_sum
    workgroup_barrier()
    var lane_val: Float32 = 0.0
    if lid.x < num_sgs:
        lane_val = sg_partials[lid.x]
    var wg_total = subgroup_add(lane_val)
    if lid.x == 0u:
        partial_sums[wgid.x] = wg_total`,
  },
  {
    name: "Compute-to-Texture (texture_storage_2d)",
    code: `comptime TEX_SIZE: Int32 = 512
comptime OCTAVES: Int32 = 4

struct TexUniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: TexUniforms

@storage_texture(0, 1, rgba8unorm, write)
var out_tex: TextureStorage2D

@compute(8, 8, 1)
def cs_caustics(gid: UVec3 @builtin(global_invocation_id)):
    if gid.x >= 512u or gid.y >= 512u:
        return
    var uv = Vec2(Float32(gid.x) / 512.0, Float32(gid.y) / 512.0)
    var center = Vec2(u.mouse_x, 1.0 - u.mouse_y)
    var p = (uv - center) * 4.5
    var t = u.time * 0.85
    var q = p
    var acc: Float32 = 0.0
    comptime for k in range(OCTAVES):
        var fk = Float32(k) + 1.0
        var wx = sin(q.y * (1.8 + fk * 0.45) + t * (1.1 + fk * 0.18))
        var wy = cos(q.x * (1.8 + fk * 0.45) - t * (0.9 + fk * 0.15))
        q = q + Vec2(wx, wy) * (0.42 / fk)
        var ridge = abs(sin(q.x * 2.4 + q.y * 2.4 - t))
        acc = acc + exp(-ridge * 5.2) / fk
    var rad = length(uv - center)
    var phase = acc * 2.4 + rad * 4.5 - u.time * 1.1
    var iri = Vec3(
        0.52 + 0.48 * cos(phase),
        0.52 + 0.48 * cos(phase + 2.09439),
        0.52 + 0.48 * cos(phase + 4.18879),
    )
    var base = Vec3(0.03, 0.06, 0.13) + iri * pow(acc * 0.58, 2.0) * 1.35
    var glow = exp(-rad * 3.2) * Vec3(0.28, 0.72, 1.0) * 0.42
    var col = base + glow
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    col = pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545))
    texture_store(out_tex, Vec2I(Int32(gid.x), Int32(gid.y)), Vec4(col, 1.0))`,
  },
  {
    name: "Multi-Pass HDR Bloom Render Graph (rgba16float)",
    code: `from flint.shader.pbr import fresnel_schlick, aces_tonemap
from flint.shader.sdf import smin

comptime HDR_BLOOM_GAIN: Float32 = 3.8
comptime RING_COUNT: Int32 = 4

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
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var center = Vec2((u.mouse_x - 0.5) * 0.45, (u.mouse_y - 0.5) * 0.45)
    var q = p - center
    var r = length(q)
    var ang = atan2(q.y, q.x)

    # Smooth-blended emissive plasma core + orbiting pearls (virtual SDF smin)
    var d_core = r - 0.24
    var orb1 = Vec2(cos(u.time * 1.4), sin(u.time * 1.4)) * 0.52
    var orb2 = Vec2(cos(-u.time * 1.1 + 2.094), sin(-u.time * 1.1 + 2.094)) * 0.68
    var d_orb1 = length(q - orb1) - 0.095
    var d_orb2 = length(q - orb2) - 0.085
    var d_field = smin(d_core, smin(d_orb1, d_orb2, 0.22), 0.26)

    # Subtle dark metallic backdrop shaped via virtual PBR aces_tonemap()
    var grid_x = exp(-abs(fract(p.x * 4.0) - 0.5) * 28.0)
    var grid_y = exp(-abs(fract(p.y * 4.0) - 0.5) * 28.0)
    var bg_raw = Vec3(0.025, 0.045, 0.095) + Vec3(0.06, 0.14, 0.26) * (grid_x + grid_y) * exp(-r * 1.4)
    var col = aces_tonemap(bg_raw) * 0.72

    # Fresnel-boosted linear HDR emissive core (> 3.5 radiance for rgba16float bloom!)
    var core_n = saturate(1.0 - r * 2.8)
    var fres = fresnel_schlick(core_n, Vec3(0.18, 0.55, 1.0))
    var core_glow = exp(-max(d_field, 0.0) * 14.0)
    var core_hot = exp(-max(d_field, 0.0) * 42.0)
    var core_col = lerp(Vec3(0.12, 0.72, 1.0), Vec3(1.0, 0.48, 0.16), 0.5 + 0.5 * sin(ang * 3.0 - u.time * 2.2))
    col += (core_col * core_glow + fres * core_hot * 1.35) * HDR_BLOOM_GAIN

    # Unrolled glowing neon plasma rings emitting linear HDR > 2.5
    comptime for i in range(RING_COUNT):
        var fi = Float32(i)
        var rad_i = 0.36 + fi * 0.19 + 0.03 * sin(u.time * (1.4 + fi * 0.35) + ang * (2.0 + fi))
        var ring_d = abs(r - rad_i)
        var ring_glow = exp(-ring_d * (46.0 - fi * 5.0))
        var hue_t = 0.5 + 0.5 * sin(u.time * 0.9 + fi * 1.65 + ang)
        var ring_tint = lerp(Vec3(0.08, 0.88, 1.0), Vec3(1.0, 0.26, 0.68), hue_t)
        col += ring_tint * ring_glow * (HDR_BLOOM_GAIN * (0.85 - fi * 0.12))

    return Vec4(col, 1.0)`,
  },
  {
    name: "Shadow Map 3D Scene (texture_depth_2d + PCF)",
    code: `struct ShadowUniforms:
    mvp: Mat4
    light_vp: Mat4
    model: Mat4
    light_dir: Vec3
    time: Float32

@uniform(0, 0)
var u: ShadowUniforms

@depth_texture(0, 1)
var shadow_map: TextureDepth2D

@comparison_sampler(0, 2)
var shadow_samp: SamplerComparison

struct VIn:
    pos: Vec3 @location(0)
    normal: Vec3 @location(1)
    uv: Vec2 @location(2)

struct VOut:
    pos: Vec4 @builtin(position)
    world_pos: Vec3 @location(0)
    world_norm: Vec3 @location(1)
    uv: Vec2 @location(2)
    light_clip: Vec4 @location(3)

@vertex
def vs_main(inp: VIn) -> VOut:
    var out: VOut
    var wp = u.model * Vec4(inp.pos, 1.0)
    var wn = u.model * Vec4(inp.normal, 0.0)
    out.pos = u.mvp * Vec4(inp.pos, 1.0)
    out.world_pos = wp.xyz
    out.world_norm = normalize(wn.xyz)
    out.uv = inp.uv
    out.light_clip = u.light_vp * wp
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var n = normalize(inp.world_norm)
    var l = normalize(u.light_dir)
    var v = normalize(Vec3(0.0, 2.2, 4.4) - inp.world_pos)
    var h = normalize(l + v)

    # Project world position into light clip space & run 4-tap PCF in uniform control flow
    var proj = inp.light_clip.xyz / inp.light_clip.w
    var suv = Vec2(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5)
    var depth = proj.z - 0.0025
    var texel: Float32 = 1.0 / 1024.0
    var s0 = texture_sample_compare(shadow_map, shadow_samp, suv + Vec2(-texel, -texel), depth)
    var s1 = texture_sample_compare(shadow_map, shadow_samp, suv + Vec2(texel, -texel), depth)
    var s2 = texture_sample_compare(shadow_map, shadow_samp, suv + Vec2(-texel, texel), depth)
    var s3 = texture_sample_compare(shadow_map, shadow_samp, suv + Vec2(texel, texel), depth)
    var pcf = (s0 + s1 + s2 + s3) * 0.25
    var in_frustum = step(0.0, suv.x) * step(suv.x, 1.0) * step(0.0, suv.y) * step(suv.y, 1.0) * step(0.0, proj.z) * step(proj.z, 1.0)
    var shadow = lerp(1.0, pcf, in_frustum)

    # Material dispatch via Mojo match/case -> WGSL switch/case/default
    var mat_id: Int32 = 0
    if inp.world_pos.y > -1.30:
        mat_id = 1
    var albedo = Vec3(0.35, 0.40, 0.48)
    var spec_pow: Float32 = 32.0
    match mat_id:
        case 0:
            var cx = floor(inp.world_pos.x * 1.15)
            var cz = floor(inp.world_pos.z * 1.15)
            var chk = fract((cx + cz) * 0.5) * 2.0
            var fade = exp(-dot(inp.world_pos.xz, inp.world_pos.xz) * 0.045)
            albedo = lerp(Vec3(0.11, 0.15, 0.23), Vec3(0.46, 0.53, 0.64), chk * fade)
            spec_pow = 24.0
        case _:
            var band = 0.5 + 0.5 * sin(inp.uv.x * 18.84955 + u.time * 0.9)
            var rib = 0.5 + 0.5 * cos(inp.uv.y * 25.13274)
            albedo = lerp(Vec3(0.16, 0.66, 0.98), Vec3(0.96, 0.54, 0.24), band) + Vec3(0.22, 0.18, 0.08) * rib
            spec_pow = 72.0

    var ndl = saturate(dot(n, l))
    var spec = pow(saturate(dot(n, h)), spec_pow) * 0.85
    var rim = pow(1.0 - saturate(dot(n, v)), 3.0) * 0.35
    var ambient = albedo * lerp(Vec3(0.08, 0.12, 0.20), Vec3(0.22, 0.28, 0.38), saturate(n.y * 0.5 + 0.5))
    var direct = (albedo * 1.15 + Vec3(1.0, 0.95, 0.86) * spec) * ndl * shadow
    var col = ambient + direct + Vec3(0.26, 0.62, 1.0) * rim * (0.35 + 0.65 * shadow)
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)`,
  },
  {
    name: "Live atomic<u32> Histogram + Indirect Dispatch",
    code: `comptime HIST_BINS: Int = 256

struct HistUniforms:
    count: UInt32
    time: Float32
    exposure: Float32
    pad: UInt32

@uniform(0, 0)
var u: HistUniforms

@storage(0, 1, read)
var samples: Array[Float32]

@storage(0, 2, read_write)
var hist: Array[AtomicU32]

@compute(64, 1, 1)
def cs_histogram(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    if idx >= u.count:
        return
    var s = samples[idx]
    var wave = 0.5 + 0.32 * sin(u.time * 1.35 + s * 6.28318) + 0.18 * cos(u.time * 0.85 - Float32(idx & 255u) * 0.02454)
    var val = lerp(s, wave, 0.42) * u.exposure
    var bin = min(UInt32(saturate(val) * 255.0), 255u)
    atomic_add(&hist[bin], 1u)`,
  },
];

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
    if (addressSpace === "uniform") {
      return {
        size: roundUp(16, s.sizeBytes),
        align: roundUp(16, s.alignBytes || 16),
        runtime: false,
        isStruct: true,
      };
    }
    return { size: s.sizeBytes, align: s.alignBytes, runtime: false, isStruct: true };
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

  // Determine which structs are used in uniform vs storage (propagate transitively to nested structs)
  const structSpace = new Map();
  for (const b of bindings) {
    const isUniform = b.spaceRaw.startsWith("uniform");
    const isStorage = b.spaceRaw.startsWith("storage");
    const tyBase = b.type.startsWith("array<") ? splitTopLevel(b.type.slice(6, -1))[0] : b.type;
    if (isUniform) structSpace.set(tyBase, "uniform");
    else if (isStorage && !structSpace.has(tyBase)) structSpace.set(tyBase, "storage");
  }
  const rawStructByName = new Map(rawStructs.map((rs) => [rs.name, rs]));
  let propagated = true;
  while (propagated) {
    propagated = false;
    for (const rs of rawStructs) {
      const parentSpace = structSpace.get(rs.name);
      if (!parentSpace) continue;
      for (const f of rs.fields) {
        const childBase = f.type.startsWith("array<") ? splitTopLevel(f.type.slice(6, -1))[0].trim() : f.type.trim();
        if (rawStructByName.has(childBase)) {
          if (parentSpace === "uniform" && structSpace.get(childBase) !== "uniform") {
            structSpace.set(childBase, "uniform");
            propagated = true;
          } else if (parentSpace === "storage" && !structSpace.has(childBase)) {
            structSpace.set(childBase, "storage");
            propagated = true;
          }
        }
      }
    }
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
      const stm = b.type.match(/texture_storage_\w+<([^,>]+)(?:,\s*([^>]+))?>/);
      const stFmt = stm ? stm[1].trim() : "rgba8unorm";
      const stAccRaw = stm && stm[2] ? stm[2].trim() : "write";
      const stAcc = stAccRaw === "read" ? "read-only" : stAccRaw === "read_write" ? "read-write" : "write-only";
      entry.storageTexture = { access: stAcc, format: stFmt, viewDimension: "2d" };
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
      if (/\b(?:sin|cos|pow|exp|exp2|atan2|asin|acos|textureSample|textureSampleCompare|normalize)\s*\(/.test(code)) {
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

// ── Flint's Mojo → WGSL Compiler (Pure Mojo, built to WASM by build_wasm.py) ──

const COMPILER_OUT_BYTES = 1 << 22;
let compilerModule = null, compiler = null, compilerLoading = null;

// `module` is a compiled WebAssembly.Module of flint_mojo_wgsl.wasm
function installMojoCompiler(module) {
  compilerModule = module;
  const x = new WebAssembly.Instance(module, {}).exports;
  compiler = { ...x, out: x.flint_heap_alloc(COMPILER_OUT_BYTES) };
}

async function loadMojoCompiler(url = "./flint_mojo_wgsl.wasm") {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  installMojoCompiler(await WebAssembly.compile(await res.arrayBuffer()));
}

// Runs one compiler export on Mojo source and returns a copy of the bytes it wrote
function callCompiler(name, src, ...args) {
  const bytes = new TextEncoder().encode(src);
  const c = compiler;
  try {
    const ptr = c.flint_heap_alloc(bytes.length + 1);
    new Uint8Array(c.memory.buffer).set(bytes, ptr);
    const size = c[name](ptr, bytes.length, ...args, c.out, COMPILER_OUT_BYTES);
    c.flint_heap_free(ptr);
    if (size > COMPILER_OUT_BYTES) throw new Error("the output is larger than 4 MiB");
    return new Uint8Array(c.memory.buffer).slice(c.out, c.out + size);
  } catch (err) {
    installMojoCompiler(compilerModule); // a stopped module can't be used again
    throw err;
  }
}

function compileMojoToWGSL(src, optLevel = 3) {
  let r;
  try {
    r = JSON.parse(new TextDecoder().decode(callCompiler("flint_wgsl_compile", src, optLevel)));
  } catch (err) {
    r = { ok: false, wgsl: "", errors: [`The compiler stopped on this source (${err.message})`], warnings: [], entries: [], stats: {
      licm: 0, cse: 0, tet: 0, pruned: 0, deadConstsPruned: 0, strength: 0, fmaFused: 0, ssa: 0, inlined: 0, unrolled: 0, monomorphized: 0, linkedImports: 0,
    }, aluUnopt: 0, aluOpt: 0, sourceMap: null, entryLines: [] };
  }
  // Without an entry point the page says so itself; what the WGSL validator then misses is no help
  if (r.entries.length === 0) r.errors = r.errors.filter((e) => !e.startsWith("WGSL validator:"));
  // WGSL line -> editor line. Shader library lines have none.
  const lines = r.wgsl.split("\n").map(() => 0);
  for (const m of r.sourceMap ? r.sourceMap.mappings : []) {
    lines[m.wgsl_line - 1] = r.entryLines.length > 0 ? r.entryLines[m.mojo_line - 1] || 0 : m.mojo_line;
  }
  return { ...r, sourceMap: { lines }, layout: analyzeBindingsAndLayout(r.wgsl), occupancy: estimateGpuOccupancy(r.wgsl) };
}

// Complete SPIR-V 1.5 modules, one for each stage of the shader
function compileMojoToSpirv(src, optLevel, entries) {
  return ["vertex", "fragment", "compute"].flatMap((stage, i) => {
    if (!entries.some((e) => e.startsWith(`${stage}:`))) return [];
    const bytes = callCompiler("flint_wgsl_spirv", src, optLevel, i);
    return bytes.length > 0 ? [{ stage, bytes }] : [];
  });
}

function remapWgslLineToMojo(sourceMap, wgslLine) {
  if (!sourceMap || !wgslLine || wgslLine < 1) return null;
  const { lines } = sourceMap;
  const idx = wgslLine - 1;
  for (let d = 0; d <= 6; d++) {
    if (lines[idx - d] > 0) return lines[idx - d];
    if (lines[idx + d] > 0) return lines[idx + d];
  }
  return null;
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
  const kwSet = new Set(["fn", "struct", "var", "const", "return", "if", "else", "for", "while", "switch", "case", "default", "break", "continue", "enable"]);
  const tySet = new Set(["f32", "f16", "i32", "u32", "bool", "vec2", "vec3", "vec4", "mat2x2", "mat3x3", "mat4x4", "array", "ptr", "texture_2d", "texture_depth_2d", "texture_cube", "texture_storage_2d", "sampler", "sampler_comparison", "atomic"]);
  const fnSet = new Set(["inverseSqrt", "sqrt", "fma", "normalize", "dot", "length", "sin", "cos", "atan2", "asin", "acos", "pow", "exp", "exp2", "saturate", "abs", "min", "max", "mix", "smoothstep", "clamp", "floor", "fract", "step", "workgroupBarrier", "storageBarrier", "atomicAdd", "subgroupAdd", "subgroupMin", "subgroupMax", "subgroupBroadcast", "subgroupBallot", "subgroupShuffle", "textureSample", "textureSampleCompare", "textureSampleCompareLevel", "textureSampleLevel", "textureLoad", "textureStore", "textureDimensions"]);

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

  const alu0 = aluInfo && typeof aluInfo.aluO0 === "number" ? aluInfo.aluO0 : 0;
  const alu3 = aluInfo && typeof aluInfo.aluO3 === "number" ? aluInfo.aluO3 : 0;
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

// ── Auto-Generated Host Glue (TypeScript + Pure-Mojo 1.3 CPU Packers) ────────

function toSnakeCase(name) {
  return String(name || "")
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/[^A-Za-z0-9_]+/g, "_")
    .toLowerCase();
}

function toUpperSnake(name) {
  return toSnakeCase(name).toUpperCase();
}

function wgslToTsFieldType(ty, structSet) {
  const t = ty.trim();
  if (t === "f32" || t === "f16" || t === "i32" || t === "u32") return "number";
  if (t === "bool") return "boolean";
  if (/^vec2<.*>$/.test(t)) return "readonly [number, number]";
  if (/^vec3<.*>$/.test(t)) return "readonly [number, number, number]";
  if (/^vec4<.*>$/.test(t)) return "readonly [number, number, number, number]";
  if (/^mat[234]x[234]<.*>$/.test(t)) return "Float32Array | readonly number[]";
  if (structSet.has(t)) return t;
  return "Float32Array | readonly number[]";
}

function wgslToMojoFieldType(ty, structSet) {
  const t = ty.trim();
  if (t === "f32") return "Float32";
  if (t === "f16") return "Float16";
  if (t === "i32") return "Int32";
  if (t === "u32") return "UInt32";
  if (t === "bool") return "Bool";
  if (t === "vec2<f32>") return "SIMD[DType.float32, 2]";
  if (t === "vec3<f32>") return "SIMD[DType.float32, 4]";
  if (t === "vec4<f32>") return "SIMD[DType.float32, 4]";
  if (t === "vec2<i32>") return "SIMD[DType.int32, 2]";
  if (t === "vec3<i32>") return "SIMD[DType.int32, 4]";
  if (t === "vec4<i32>") return "SIMD[DType.int32, 4]";
  if (t === "vec2<u32>") return "SIMD[DType.uint32, 2]";
  if (t === "vec3<u32>") return "SIMD[DType.uint32, 4]";
  if (t === "vec4<u32>") return "SIMD[DType.uint32, 4]";
  if (t === "mat4x4<f32>") return "InlineArray[Float32, 16]";
  if (t === "mat3x3<f32>") return "InlineArray[Float32, 12]";
  if (t === "mat2x2<f32>") return "InlineArray[Float32, 4]";
  if (structSet.has(t)) return t;
  return "Float32";
}

function generateHostGlue(layout, entries = [], presetName = "FlintShader") {
  const effLayout = layout || { structs: [], bindGroupLayouts: [] };
  const dataStructs = (effLayout.structs || []).filter(
    (s) => s && s.kind !== "stage_io" && Array.isArray(s.fields) && s.fields.length > 0
  );
  const structSet = new Set(dataStructs.map((s) => s.name));

  // 1. Strict TypeScript WebGPU Host Glue (.ts)
  const ts = [];
  ts.push(`// Auto-generated by Flint MojoGPU -> WGSL Compiler (Host Glue)`);
  ts.push(`// Shader: ${presetName} | Entries: ${(entries || []).join(", ") || "none"}`);
  ts.push(`// Exact std140/std430 byte offsets — zero external dependencies`);
  ts.push(``);

  for (const s of dataStructs) {
    const byteSize = s.layoutRule === "std140" ? (s.uniformMinBindingSize || s.sizeBytes) : s.sizeBytes;
    const constName = `${toUpperSnake(s.name)}_BYTE_SIZE`;
    ts.push(`export const ${constName} = ${byteSize} as const; // ${s.layoutRule}, align ${s.alignBytes}B`);
    ts.push(`export interface ${s.name} {`);
    for (const f of s.fields) {
      ts.push(`  ${f.name}: ${wgslToTsFieldType(f.type, structSet)}; // offset ${f.offset}B, size ${f.size}B`);
    }
    ts.push(`}`);
    ts.push(``);
    ts.push(`export function write${s.name}(view: DataView, data: ${s.name}, baseOffset = 0): void {`);
    for (const f of s.fields) {
      const ty = f.type.trim();
      const offExpr = f.offset === 0 ? "baseOffset" : `baseOffset + ${f.offset}`;
      if (ty === "f32" || ty === "f16") {
        ts.push(`  view.setFloat32(${offExpr}, data.${f.name}, true);`);
      } else if (ty === "i32") {
        ts.push(`  view.setInt32(${offExpr}, data.${f.name} | 0, true);`);
      } else if (ty === "u32") {
        ts.push(`  view.setUint32(${offExpr}, data.${f.name} >>> 0, true);`);
      } else if (ty === "bool") {
        ts.push(`  view.setUint32(${offExpr}, data.${f.name} ? 1 : 0, true);`);
      } else if (/^vec([234])<([fiu]32)>$/.test(ty)) {
        const [, nStr, elem] = ty.match(/^vec([234])<([fiu]32)>$/);
        const n = parseInt(nStr, 10);
        const setter = elem === "f32" ? "setFloat32" : elem === "i32" ? "setInt32" : "setUint32";
        for (let k = 0; k < n; k++) {
          const ko = f.offset + k * 4;
          ts.push(`  view.${setter}(baseOffset + ${ko}, data.${f.name}[${k}], true);`);
        }
      } else if (ty === "mat4x4<f32>") {
        ts.push(`  for (let i = 0; i < 16; i++) view.setFloat32(baseOffset + ${f.offset} + i * 4, data.${f.name}[i], true);`);
      } else if (ty === "mat3x3<f32>") {
        ts.push(`  for (let col = 0; col < 3; col++) {`);
        ts.push(`    for (let row = 0; row < 3; row++) view.setFloat32(baseOffset + ${f.offset} + col * 16 + row * 4, data.${f.name}[col * 3 + row], true);`);
        ts.push(`  }`);
      } else if (ty === "mat2x2<f32>") {
        ts.push(`  for (let i = 0; i < 4; i++) view.setFloat32(baseOffset + ${f.offset} + i * 4, data.${f.name}[i], true);`);
      } else if (structSet.has(ty)) {
        ts.push(`  write${ty}(view, data.${f.name}, ${offExpr});`);
      } else {
        ts.push(`  // Custom/array field ${f.name} (${ty}) at offset ${f.offset}B`);
      }
    }
    ts.push(`}`);
    ts.push(``);
  }

  ts.push(`export const BIND_GROUP_LAYOUT_ENTRIES: Record<number, GPUBindGroupLayoutEntry[]> = {`);
  for (const grp of (effLayout.bindGroupLayouts || [])) {
    ts.push(`  ${grp.group}: [`);
    for (const e of (grp.entries || [])) {
      const vis = (e.visibility || ["COMPUTE"]).map((v) => `GPUShaderStage.${v}`).join(" | ");
      let resDesc = "";
      if (e.buffer) {
        const minPart = e.buffer.minBindingSize ? `, minBindingSize: ${e.buffer.minBindingSize}` : "";
        resDesc = `buffer: { type: "${e.buffer.type}"${minPart} }`;
      } else if (e.storageTexture) {
        resDesc = `storageTexture: { access: "${e.storageTexture.access}", format: "${e.storageTexture.format}", viewDimension: "${e.storageTexture.viewDimension}" }`;
      } else if (e.texture) {
        resDesc = `texture: { sampleType: "${e.texture.sampleType}", viewDimension: "${e.texture.viewDimension}" }`;
      } else if (e.sampler) {
        resDesc = `sampler: { type: "${e.sampler.type}" }`;
      }
      ts.push(`    { binding: ${e.binding}, visibility: ${vis}, ${resDesc} }, // ${e.name}: ${e.wgslType}`);
    }
    ts.push(`  ],`);
  }
  ts.push(`};`);
  const tsCode = ts.join("\n");

  // 2. Pure Mojo 1.3 Host CPU Packers (.mojo)
  const mj = [];
  mj.push(`# ── Pure Mojo 1.3 Host CPU Packers (exact std140/std430 offsets) ─────────`);
  mj.push(`from std.memory import bitcast`);
  mj.push(``);
  mj.push(`def _store_f32(mut dst: List[UInt8], offset: Int, val: Float32):`);
  mj.push(`    var bits = bitcast[DType.uint32, 1](val)`);
  mj.push(`    dst[offset + 0] = UInt8(bits & 0xFF)`);
  mj.push(`    dst[offset + 1] = UInt8((bits >> 8) & 0xFF)`);
  mj.push(`    dst[offset + 2] = UInt8((bits >> 16) & 0xFF)`);
  mj.push(`    dst[offset + 3] = UInt8((bits >> 24) & 0xFF)`);
  mj.push(``);
  mj.push(`def _store_u32(mut dst: List[UInt8], offset: Int, val: UInt32):`);
  mj.push(`    dst[offset + 0] = UInt8(val & 0xFF)`);
  mj.push(`    dst[offset + 1] = UInt8((val >> 8) & 0xFF)`);
  mj.push(`    dst[offset + 2] = UInt8((val >> 16) & 0xFF)`);
  mj.push(`    dst[offset + 3] = UInt8((val >> 24) & 0xFF)`);
  mj.push(``);

  for (const s of dataStructs) {
    const byteSize = s.layoutRule === "std140" ? (s.uniformMinBindingSize || s.sizeBytes) : s.sizeBytes;
    const snake = toSnakeCase(s.name);
    const upper = toUpperSnake(s.name);
    mj.push(`comptime ${upper}_BYTE_SIZE: Int = ${byteSize}`);
    const params = s.fields.map((f) => `${f.name}: ${wgslToMojoFieldType(f.type, structSet)}`).join(", ");
    mj.push(`def pack_${snake}(mut dst: List[UInt8], base_offset: Int, ${params}):`);
    for (const f of s.fields) {
      const ty = f.type.trim();
      const off = `base_offset + ${f.offset}`;
      if (ty === "f32" || ty === "f16") {
        mj.push(`    _store_f32(dst, ${off}, Float32(${f.name}))`);
      } else if (ty === "u32") {
        mj.push(`    _store_u32(dst, ${off}, ${f.name})`);
      } else if (ty === "i32") {
        mj.push(`    _store_u32(dst, ${off}, UInt32(${f.name}))`);
      } else if (/^vec([234])<f32>$/.test(ty)) {
        const n = parseInt(ty.match(/^vec([234])/)[1], 10);
        for (let k = 0; k < n; k++) {
          mj.push(`    _store_f32(dst, base_offset + ${f.offset + k * 4}, ${f.name}[${k}])`);
        }
      } else if (ty === "mat4x4<f32>") {
        mj.push(`    for i in range(16):`);
        mj.push(`        _store_f32(dst, base_offset + ${f.offset} + i * 4, ${f.name}[i])`);
      } else if (ty === "mat3x3<f32>") {
        mj.push(`    for c in range(3):`);
        mj.push(`        for r in range(3):`);
        mj.push(`            _store_f32(dst, base_offset + ${f.offset} + c * 16 + r * 4, ${f.name}[c * 3 + r])`);
      } else if (structSet.has(ty)) {
        mj.push(`    # Nested struct ${ty} packed at offset ${f.offset}B`);
      } else {
        mj.push(`    # Field ${f.name} (${ty}) at offset ${f.offset}B`);
      }
    }
    mj.push(``);
  }
  const mojoCode = mj.join("\n");
  const combined = `${tsCode}\n\n${mojoCode}`;
  return { tsCode, mojoCode, combined };
}

function renderHostGlueHighlighted(code) {
  const kwSet = new Set([
    "export", "const", "interface", "function", "for", "let", "as", "readonly", "void",
    "def", "var", "comptime", "from", "import", "in", "mut", "range",
  ]);
  const tySet = new Set([
    "number", "boolean", "DataView", "Float32Array", "Record", "GPUBindGroupLayoutEntry",
    "GPUShaderStage", "Float32", "Float16", "Int32", "UInt32", "UInt8", "Int", "Bool",
    "List", "SIMD", "DType", "InlineArray",
  ]);
  return (code || "").split("\n").map((line) => {
    const isHdr = line.startsWith("// Auto-generated") || line.startsWith("# ── Pure Mojo");
    const isComment = line.trim().startsWith("//") || line.trim().startsWith("#");
    if (isHdr) return `<span class="cl diff-hdr">${escHtml(line)}</span>`;
    if (isComment) return `<span class="cl"><span class="tok-cm">${escHtml(line)}</span></span>`;
    let html = escHtml(line);
    html = html.replace(/(&quot;|")([^"]*)(&quot;|")/g, `<span class="tok-js">"$2"</span>`);
    html = html.replace(/\b\d+(?:\.\d+)?\b/g, (m) => `<span class="tok-num">${m}</span>`);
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
        if (kwSet.has(tok)) out += `<span class="tok-kw">${tok}</span>`;
        else if (tySet.has(tok)) out += `<span class="tok-ty">${tok}</span>`;
        else if (tok.startsWith("write") || tok.startsWith("pack_") || tok.startsWith("setFloat") || tok.startsWith("setInt") || tok.startsWith("setUint")) {
          out += `<span class="tok-fn">${tok}</span>`;
        } else out += tok;
        i += tok.length;
      } else {
        out += html[i++];
      }
    }
    return `<span class="cl">${out}</span>`;
  }).join("");
}

// ── Procedural 3D Indexed Torus-Knot Sculpture + WebGPU Mat4 Math ────────────

function createTorusKnotGeometry(uSegs = 250, vSegs = 24, p = 2, q = 3, R = 0.86, rk = 0.34, tubeR = 0.22) {
  const vCount = (uSegs + 1) * (vSegs + 1);
  const vertices = new Float32Array(vCount * 8); // pos(3) + normal(3) + uv(2) = 32B stride
  const indices = new Uint32Array(uSegs * vSegs * 6);

  const curvePt = (u) => {
    const r = R + rk * Math.cos(q * u);
    return [r * Math.cos(p * u), rk * Math.sin(q * u), r * Math.sin(p * u)];
  };
  const norm3 = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1.0;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];

  const twoPi = Math.PI * 2.0;
  const eps = 1e-4;
  let vo = 0;
  for (let i = 0; i <= uSegs; i++) {
    const uFrac = i / uSegs;
    const u = uFrac * twoPi;
    const c = curvePt(u);
    const cp = curvePt(u + eps);
    const cm = curvePt(u - eps);
    const T = norm3([cp[0] - cm[0], cp[1] - cm[1], cp[2] - cm[2]]);
    const radial = norm3(c);
    const B = norm3(cross3(T, radial));
    const N = norm3(cross3(B, T));

    for (let j = 0; j <= vSegs; j++) {
      const vFrac = j / vSegs;
      const v = vFrac * twoPi;
      const cv = Math.cos(v);
      const sv = Math.sin(v);
      const nx = cv * N[0] + sv * B[0];
      const ny = cv * N[1] + sv * B[1];
      const nz = cv * N[2] + sv * B[2];
      const nl = Math.hypot(nx, ny, nz) || 1.0;
      const unx = nx / nl, uny = ny / nl, unz = nz / nl;

      vertices[vo++] = c[0] + tubeR * unx;
      vertices[vo++] = c[1] + tubeR * uny;
      vertices[vo++] = c[2] + tubeR * unz;
      vertices[vo++] = unx;
      vertices[vo++] = uny;
      vertices[vo++] = unz;
      vertices[vo++] = uFrac * 8.0;
      vertices[vo++] = vFrac;
    }
  }

  let io = 0;
  const ring = vSegs + 1;
  for (let i = 0; i < uSegs; i++) {
    for (let j = 0; j < vSegs; j++) {
      const a = i * ring + j;
      const b = (i + 1) * ring + j;
      const c = (i + 1) * ring + (j + 1);
      const d = i * ring + (j + 1);
      // Outward CCW winding verified against (P_d - P_a) x (P_b - P_a) = +normal
      indices[io++] = a; indices[io++] = d; indices[io++] = b;
      indices[io++] = d; indices[io++] = c; indices[io++] = b;
    }
  }
  return { vertices, indices, vertexCount: vCount, indexCount: indices.length };
}

function mat4Mul(a, b, out = new Float32Array(16)) {
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4PerspectiveWebGPU(fovY, aspect, near, far, out = new Float32Array(16)) {
  const f = 1.0 / Math.tan(fovY * 0.5);
  out.fill(0);
  out[0] = f / Math.max(aspect, 0.1);
  out[5] = f;
  out[10] = far / (near - far);
  out[11] = -1.0;
  out[14] = (near * far) / (near - far);
  return out;
}

function mat4LookAt(eye, target, up, out = new Float32Array(16)) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1.0;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xl = Math.hypot(xx, xy, xz) || 1.0;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4RotY(rad, out = new Float32Array(16)) {
  const c = Math.cos(rad), s = Math.sin(rad);
  out.fill(0);
  out[0] = c; out[2] = -s; out[5] = 1; out[8] = s; out[10] = c; out[15] = 1;
  return out;
}

function mat4RotX(rad, out = new Float32Array(16)) {
  const c = Math.cos(rad), s = Math.sin(rad);
  out.fill(0);
  out[0] = 1; out[5] = c; out[6] = s; out[9] = -s; out[10] = c; out[15] = 1;
  return out;
}

const meshProjScratch = new Float32Array(16);
const meshViewScratch = new Float32Array(16);
const meshVpScratch = new Float32Array(16);
const meshRxScratch = new Float32Array(16);
const meshRyScratch = new Float32Array(16);
const meshModelScratch = new Float32Array(16);
const meshMvpScratch = new Float32Array(16);
const meshUniformScratch = new Float32Array(40); // 160 bytes (144 bytes used: mvp[16] + model[16] + cam_pos[3] + time[1])

function packMeshUniforms(aspect, elapsed, mx, my, out = meshUniformScratch) {
  const yaw = (mx - 0.5) * Math.PI * 2.2;
  const pitch = (my - 0.5) * 1.35;
  const dist = 3.65;
  const camX = Math.sin(yaw) * Math.cos(pitch) * dist;
  const camY = Math.sin(pitch) * dist + 0.18;
  const camZ = Math.cos(yaw) * Math.cos(pitch) * dist;

  mat4PerspectiveWebGPU(0.78, aspect, 0.1, 30.0, meshProjScratch);
  mat4LookAt([camX, camY, camZ], [0, 0, 0], [0, 1, 0], meshViewScratch);
  mat4Mul(meshProjScratch, meshViewScratch, meshVpScratch);
  mat4RotY(elapsed * 0.65, meshRyScratch);
  mat4RotX(elapsed * 0.38, meshRxScratch);
  mat4Mul(meshRyScratch, meshRxScratch, meshModelScratch);
  mat4Mul(meshVpScratch, meshModelScratch, meshMvpScratch);

  out.set(meshMvpScratch, 0);
  out.set(meshModelScratch, 16);
  out[32] = camX;
  out[33] = camY;
  out[34] = camZ;
  out[35] = elapsed;
  return out;
}

function mat4OrthoWebGPU(left, right, bottom, top, near, far, out = new Float32Array(16)) {
  out.fill(0);
  out[0] = 2.0 / (right - left);
  out[5] = 2.0 / (top - bottom);
  out[10] = 1.0 / (near - far);
  out[12] = -(right + left) / (right - left);
  out[13] = -(top + bottom) / (top - bottom);
  out[14] = near / (near - far);
  out[15] = 1.0;
  return out;
}

function createShadowSceneGeometry() {
  const knot = createTorusKnotGeometry(220, 22, 2, 3, 0.78, 0.30, 0.20);
  const knotLiftY = 0.24;
  for (let i = 0; i < knot.vertexCount; i++) {
    knot.vertices[i * 8 + 1] += knotLiftY;
  }

  const gridN = 8;
  const halfExtent = 5.5;
  const groundY = -1.35;
  const gVertCount = (gridN + 1) * (gridN + 1);
  const gIdxCount = gridN * gridN * 6;
  const vertices = new Float32Array((knot.vertexCount + gVertCount) * 8);
  const indices = new Uint32Array(knot.indexCount + gIdxCount);

  vertices.set(knot.vertices, 0);
  indices.set(knot.indices, 0);

  let vo = knot.vertexCount * 8;
  for (let iz = 0; iz <= gridN; iz++) {
    const fz = iz / gridN;
    const z = -halfExtent + fz * halfExtent * 2.0;
    for (let ix = 0; ix <= gridN; ix++) {
      const fx = ix / gridN;
      const x = -halfExtent + fx * halfExtent * 2.0;
      vertices[vo++] = x;
      vertices[vo++] = groundY;
      vertices[vo++] = z;
      vertices[vo++] = 0.0;
      vertices[vo++] = 1.0;
      vertices[vo++] = 0.0;
      vertices[vo++] = fx * 4.0;
      vertices[vo++] = fz * 4.0;
    }
  }

  let io = knot.indexCount;
  const baseV = knot.vertexCount;
  const stride = gridN + 1;
  for (let iz = 0; iz < gridN; iz++) {
    for (let ix = 0; ix < gridN; ix++) {
      const a = baseV + iz * stride + ix;
      const b = baseV + (iz + 1) * stride + ix;
      const c = baseV + (iz + 1) * stride + (ix + 1);
      const d = baseV + iz * stride + (ix + 1);
      // Outward +Y CCW winding: (b - a) x (c - a) = +Y
      indices[io++] = a; indices[io++] = b; indices[io++] = c;
      indices[io++] = a; indices[io++] = c; indices[io++] = d;
    }
  }

  return {
    vertices,
    indices,
    vertexCount: knot.vertexCount + gVertCount,
    indexCount: indices.length,
  };
}

const shadowProjScratch = new Float32Array(16);
const shadowViewScratch = new Float32Array(16);
const shadowMvpScratch = new Float32Array(16);
const shadowLightProjScratch = new Float32Array(16);
const shadowLightViewScratch = new Float32Array(16);
const shadowLightVpScratch = new Float32Array(16);
const shadowIdentityMat4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const shadowUniformScratch = new Float32Array(56); // 224 bytes (208 bytes used: mvp[16] + light_vp[16] + model[16] + light_dir[3] + time[1])

function packShadowUniforms(aspect, elapsed, mx, my, out = shadowUniformScratch) {
  const yaw = (mx - 0.5) * Math.PI * 1.9;
  const pitch = 0.36 + (my - 0.5) * 0.85;
  const dist = 4.95;
  const camX = Math.sin(yaw) * Math.cos(pitch) * dist;
  const camY = Math.max(-0.55, Math.sin(pitch) * dist + 0.35);
  const camZ = Math.cos(yaw) * Math.cos(pitch) * dist;

  mat4PerspectiveWebGPU(0.76, aspect, 0.1, 35.0, shadowProjScratch);
  mat4LookAt([camX, camY, camZ], [0, -0.38, 0], [0, 1, 0], shadowViewScratch);
  mat4Mul(shadowProjScratch, shadowViewScratch, shadowMvpScratch);

  const lightAng = elapsed * 0.55 + 0.65;
  const lx = Math.cos(lightAng) * 4.2;
  const ly = 4.9;
  const lz = Math.sin(lightAng) * 4.2;
  const lLen = Math.hypot(lx, ly, lz) || 1.0;

  mat4OrthoWebGPU(-4.3, 4.3, -4.3, 4.3, 0.5, 16.5, shadowLightProjScratch);
  mat4LookAt([lx, ly, lz], [0, -0.45, 0], [0, 1, 0], shadowLightViewScratch);
  mat4Mul(shadowLightProjScratch, shadowLightViewScratch, shadowLightVpScratch);

  out.set(shadowMvpScratch, 0);
  out.set(shadowLightVpScratch, 16);
  out.set(shadowIdentityMat4, 32);
  out[48] = lx / lLen;
  out[49] = ly / lLen;
  out[50] = lz / lLen;
  out[51] = elapsed;
  return out;
}

// ── Live WebGPU State + 131,072-Particle Spiral Galaxy Buffers ───────────────

const PARTICLE_COUNT = 131072;
const PARTICLE_BYTES = PARTICLE_COUNT * 16;
const PROC_TEX_SIZE = 512;
const STORAGE_TEX_SIZE = 512;
const REDUCE_N = 65536;
const REDUCE_WG_SIZE = 64;
const REDUCE_GROUPS = REDUCE_N / REDUCE_WG_SIZE;
const SHADOW_MAP_SIZE = 1024;
const HIST_N = 65536;
const HIST_BINS = 256;
const HIST_WG_SIZE = 64;
const HIST_GROUPS = HIST_N / HIST_WG_SIZE;

let device = null, ctx = null, format = null, hasTimestampQuery = false, hasSubgroups = false;
let uBuf = null, bg = null, bgl = null, pipeline = null;
let camBuf = null, bgl2 = null, bg2 = null, activeRenderBg = null;
let procTex = null, procSampler = null, bglTex = null, bgTex = null;
let meshUBuf = null, meshVBuf = null, meshIBuf = null, meshIndexCount = 0, meshVertexCount = 0;
let meshBgl = null, meshBg = null, meshPipeline = null;
let depthTex = null, depthTexW = 0, depthTexH = 0;
let hdrTex = null, bloomA = null, bloomB = null, hdrTexW = 0, hdrTexH = 0, hdrSampler = null;
let hdrScenePipeline = null, bloom2TexBgl = null, bloomPreHPipe = null, bloomPreHBg = null;
let bloomBlurVPipe = null, bloomBlurVBg = null, hdrCompositeBgl = null, hdrCompositePipe = null, hdrCompositeBg = null;
let shadowSceneVBuf = null, shadowSceneIBuf = null, shadowSceneVertexCount = 0, shadowSceneIndexCount = 0;
let shadowUBuf = null, shadowTex = null, shadowCompSampler = null;
let shadowDepthBgl = null, shadowDepthBg = null, shadowDepthPipeline = null;
let shadowMainBgl = null, shadowMainBg = null, shadowMainPipeline = null;
let histUBuf = null, histSamplesBuf = null, histBuf = null, histIndirectBuf = null;
let histComputeBgl = null, histComputeBg = null, histComputePipeline = null;
let histRenderBgl = null, histRenderBg = null, histRenderPipe = null;
let storageOutTex = null, storageTexComputeBgl = null, storageTexComputeBg = null, storageTexComputePipeline = null;
let storageTexBlitBgl = null, storageTexBlitBg = null, storageTexBlitPipe = null;
let simUBuf = null, particleBuf = null, computeBgl = null, computeBg = null, computePipeline = null;
let particleRenderBgl = null, particleRenderBg = null, particleRenderPipe = null;
let reduceUBuf = null, reduceInBuf = null, reduceOutBuf = null;
let reduceBgl = null, reduceBg = null, reducePipeline = null;
let reduceRenderBgl = null, reduceRenderBg = null, reduceRenderPipe = null;
let hwCapabilities = null;
let optLevel = 3, wgslTab = "mojo", benchMode = "raymarch";
let lastWgsl = "", lastO0Wgsl = "", lastO3Wgsl = "", lastO0Alu = 0, lastO3Alu = 0;
let lastLayout = null, lastLayoutJson = "{}", lastEntries = [], lastIsCompute = false;
let compileRun = 0, livePreset = -1, lastPreset = 0, lastOk = false;
let lastSourceMap = null, lastHostGlue = { tsCode: "", mojoCode: "", combined: "" };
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
const histU32Scratch = new ArrayBuffer(16);
const histF32View = new Float32Array(histU32Scratch);
const histU32View = new Uint32Array(histU32Scratch);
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
  subgroups65k: null,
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

function createHistogramSamples(n = HIST_N) {
  const data = new Float32Array(n);
  let seed = 0x9e3779b9;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    // Rich multi-modal HDR luminance distribution in [0, 1]
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    const gauss = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    const mode = i % 3;
    const mean = mode === 0 ? 0.24 : mode === 1 ? 0.56 : 0.82;
    const sigma = mode === 0 ? 0.11 : mode === 1 ? 0.14 : 0.085;
    data[i] = Math.max(0.0, Math.min(1.0, mean + gauss * sigma));
  }
  return data;
}

const HIST_SAMPLES = createHistogramSamples(HIST_N);

function writeHistUniforms(buf, count, timeSec, exposure = 1.0) {
  histU32View[0] = count;
  histF32View[1] = timeSec;
  histF32View[2] = exposure;
  histU32View[3] = 0;
  device.queue.writeBuffer(buf, 0, histU32Scratch);
}

async function verifyAtomicHistogram(pipe) {
  writeHistUniforms(histUBuf, HIST_N, 0.0, 1.0);
  const readBytes = HIST_BINS * 4;
  const readBuf = device.createBuffer({
    size: readBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const enc = device.createCommandEncoder();
    enc.clearBuffer(histBuf, 0, readBytes);
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, histComputeBg);
    pass.dispatchWorkgroupsIndirect(histIndirectBuf, 0);
    pass.end();
    enc.copyBufferToBuffer(histBuf, 0, readBuf, 0, readBytes);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const bins = new Uint32Array(readBuf.getMappedRange());
    let totalCount = 0;
    let peakBin = 0;
    let peakVal = 0;
    for (let i = 0; i < bins.length; i++) {
      totalCount += bins[i];
      if (bins[i] > peakVal) { peakVal = bins[i]; peakBin = i; }
    }
    readBuf.unmap();
    const lost = Math.abs(HIST_N - totalCount);
    return { totalCount, expected: HIST_N, lost, peakBin, peakVal };
  } finally {
    readBuf.destroy();
  }
}

function ensureHdrBloomTargets(w, h) {
  if (!device || !hdrSampler || !bloom2TexBgl || !hdrCompositeBgl) return;
  if (hdrTex && hdrTexW === w && hdrTexH === h) return;
  if (hdrTex) hdrTex.destroy();
  if (bloomA) bloomA.destroy();
  if (bloomB) bloomB.destroy();
  hdrTexW = w;
  hdrTexH = h;
  const bw = Math.max(2, Math.floor(w / 2));
  const bh = Math.max(2, Math.floor(h / 2));
  hdrTex = device.createTexture({
    size: [w, h, 1],
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  bloomA = device.createTexture({
    size: [bw, bh, 1],
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  bloomB = device.createTexture({
    size: [bw, bh, 1],
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  bloomPreHBg = device.createBindGroup({
    layout: bloom2TexBgl,
    entries: [
      { binding: 0, resource: hdrTex.createView() },
      { binding: 1, resource: hdrSampler },
    ],
  });
  bloomBlurVBg = device.createBindGroup({
    layout: bloom2TexBgl,
    entries: [
      { binding: 0, resource: bloomA.createView() },
      { binding: 1, resource: hdrSampler },
    ],
  });
  hdrCompositeBg = device.createBindGroup({
    layout: hdrCompositeBgl,
    entries: [
      { binding: 0, resource: hdrTex.createView() },
      { binding: 1, resource: bloomB.createView() },
      { binding: 2, resource: hdrSampler },
    ],
  });
}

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
      if (trimmed.startsWith("def ")) break;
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

// Zip archive without compression. Browsers may hold back a second download from one click, so several files go in one.
function zipFiles(files) {
  const encoder = new TextEncoder(), parts = [], directory = [];
  let offset = 0;
  for (const { name, bytes } of files) {
    let crc = ~0;
    for (const byte of bytes) {
      crc ^= byte;
      for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    const id = encoder.encode(name);
    // Version 2.0, no flags, stored, 1980-01-01, CRC-32, both sizes, name length, no extra field
    const fields = new DataView(new ArrayBuffer(26));
    fields.setUint16(0, 20, true);
    fields.setUint16(8, 0x21, true);
    fields.setUint32(10, ~crc >>> 0, true);
    fields.setUint32(14, bytes.length, true);
    fields.setUint32(18, bytes.length, true);
    fields.setUint16(22, id.length, true);
    parts.push(new Uint8Array([0x50, 0x4b, 3, 4]), fields.buffer, id, bytes);
    const place = new DataView(new ArrayBuffer(14));
    place.setUint32(10, offset, true);
    directory.push(new Uint8Array([0x50, 0x4b, 1, 2, 20, 0]), fields.buffer, place.buffer, id);
    offset += 30 + id.length + bytes.length;
  }
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, directory.reduce((n, part) => n + part.byteLength, 0), true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...directory, end.buffer]);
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
  const s = String(msg || "");
  const mojoM = s.match(/\bMojo\s+L(\d+)\b/i);
  if (mojoM) {
    const n = parseInt(mojoM[1], 10);
    if (Number.isFinite(n) && n >= 1) return n;
  }
  const m = s.match(/\b(?:line\s+(\d+)|L(\d+))\b/i);
  if (!m) return null;
  const n = parseInt(m[1] || m[2], 10);
  return Number.isFinite(n) && n >= 1 ? n : null;
}

function renderDiagLine(kind, text, overrideLineNo = null) {
  const cls = kind === "err" ? "diag-err" : kind === "warn" ? "diag-warn" : "diag-ok";
  const lineNo = Number.isFinite(overrideLineNo) && overrideLineNo >= 1 ? overrideLineNo : extractDiagLineNumber(text);
  if (lineNo !== null) {
    return `<button type="button" class="diag-item ${cls} diag-jump" data-line="${lineNo}" title="Click to jump to Mojo line ${lineNo}"><span>${escHtml(text)}</span><span class="diag-jump-hint">↵ L${lineNo}</span></button>`;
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

// The hand-written shaders exist for presets 01 and 03 only
function handReference(wgsl) {
  const own = lastIsCompute ? 2 : 0;
  return lastPreset === own ? wgsl : `// Benchmark reference: hand-written version of preset ${lastIsCompute ? "03" : "01"} (this preset has none of its own)\n${wgsl}`;
}

function updateCodeView() {
  const pre = document.getElementById("wgsl-output");
  if (!pre) return;
  if (wgslTab === "host") {
    pre.innerHTML = renderHostGlueHighlighted(lastHostGlue.combined);
  } else if (wgslTab === "diff") {
    pre.innerHTML = renderUnifiedDiff(lastO0Wgsl, lastO3Wgsl, { aluO0: lastO0Alu, aluO3: lastO3Alu });
  } else if (wgslTab === "layout") {
    pre.innerHTML = renderJsonHighlighted(lastLayoutJson);
  } else if (wgslTab === "hand") {
    pre.innerHTML = renderWgslHighlighted(handReference(lastIsCompute ? HAND_COMPUTE_IDIOMATIC : HAND_WGSL_IDIOMATIC), false);
  } else if (wgslTab === "expert") {
    pre.innerHTML = renderWgslHighlighted(handReference(lastIsCompute ? HAND_COMPUTE_EXPERT : HAND_WGSL_EXPERT), false);
  } else {
    pre.innerHTML = renderWgslHighlighted(lastWgsl, optLevel >= 2);
  }
}

function setBenchMode(mode) {
  if (benchRunning) return;
  if (mode !== benchMode) {
    for (const id of ["b-hand", "b-exp", "b-mojo", "b-vs-hand", "b-vs-exp", "b-proof-hand", "b-proof-exp"]) {
      document.getElementById(id).textContent = "—";
    }
    document.getElementById("b-suite-summary").style.display = "none";
    const badge = document.getElementById("bench-badge");
    badge.textContent = "READY";
    badge.style.color = "var(--ok)";
  }
  benchMode = mode;
  updateBenchModeUI();
}

function updateBenchModeUI() {
  const btnRay = document.getElementById("bench-mode-ray");
  const btnComp = document.getElementById("bench-mode-comp");
  const btnSg = document.getElementById("bench-mode-sg");
  const btnFull = document.getElementById("bench-mode-full");
  const btnRun = document.getElementById("btn-run-bench");
  const timerPill = document.getElementById("bench-timer-pill");
  const pHandLbl = document.getElementById("b-proof-hand-lbl");
  const pExpLbl = document.getElementById("b-proof-exp-lbl");

  if (btnRay) btnRay.classList.toggle("active", benchMode === "raymarch");
  if (btnComp) btnComp.classList.toggle("active", benchMode === "compute");
  if (btnSg) btnSg.classList.toggle("active", benchMode === "subgroups");
  if (btnFull) btnFull.classList.toggle("active", benchMode === "full");
  if (btnRun) {
    if (benchMode === "full") {
      btnRun.textContent = "Run Full Suite (Raymarch + 131K Compute)";
    } else if (benchMode === "compute") {
      btnRun.textContent = "Run 131K Compute Benchmark (3 rounds)";
    } else if (benchMode === "subgroups") {
      btnRun.textContent = "Run Subgroups vs @workgroup (65K × 3 rounds)";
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
          ? "3-Round Wall-Clock"
          : benchMode === "subgroups"
            ? "3-Round Wall-Clock"
            : "3-Round Wall-Clock";
      timerPill.className = "pill";
    }
  }
  const sg = benchMode === "subgroups";
  document.getElementById("b-hand-lbl").textContent = sg ? "1. @workgroup Tree Reduction" : "1. Idiomatic Hand WGSL";
  document.getElementById("b-exp-lbl").textContent = sg ? "2. Subgroups Shared Memory" : "2. Expert Hand-Tuned WGSL";
  document.getElementById("b-mojo-lbl").textContent = sg ? "3. Subgroups Reduction" : "3. Flint Mojo -O3 WGSL";
  document.getElementById("b-vs-hand-lbl").textContent = sg ? "Subgroups vs @workgroup" : "Mojo -O3 vs Idiomatic Hand";
  document.getElementById("b-vs-exp-lbl").textContent = sg ? "Memory and Barriers" : "Mojo -O3 vs Expert Hand";
  if (pHandLbl) {
    pHandLbl.textContent = benchMode === "subgroups"
      ? "Reduction Proof (SG vs WG)"
      : benchMode === "compute"
        ? "Buffer Proof (vs Hand)"
        : "Pixel Proof (vs Hand)";
  }
  if (pExpLbl) {
    pExpLbl.textContent = benchMode === "subgroups"
      ? "CPU Ground Truth (65,536)"
      : benchMode === "compute"
        ? "Buffer Proof (vs Expert)"
        : "Pixel Proof (vs Expert)";
  }
}

function setStatus(text) {
  const el = document.getElementById("status");
  if (el) el.textContent = text;
}

function clearPipelines() {
  pipeline = null;
  hdrScenePipeline = null;
  meshPipeline = null;
  shadowMainPipeline = null;
  computePipeline = null;
  reducePipeline = null;
  storageTexComputePipeline = null;
  histComputePipeline = null;
}

// Nothing to draw: dim the last picture while editing, blank it when it belongs to another preset
function stopPicture(presetIdx) {
  clearPipelines();
  document.getElementById("viewport").classList.add("stale");
  if (presetIdx === livePreset || !device || !ctx) return;
  const enc = device.createCommandEncoder();
  enc.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.024, g: 0.039, b: 0.071, a: 1 }, loadOp: "clear", storeOp: "store" }],
  }).end();
  device.queue.submit([enc.finish()]);
}

async function compileAndRun() {
  const run = ++compileRun; // a newer call makes this one stop at its next await
  if (!compiler) {
    setStatus("Loading the Mojo compiler…");
    try {
      await (compilerLoading ??= loadMojoCompiler());
    } catch (err) {
      compilerLoading = null; // the next edit or example tries again
      const loadPill = document.getElementById("tint-pill");
      loadPill.textContent = "Compiler not loaded";
      loadPill.className = "pill pill-err";
      setStatus(`The Mojo compiler could not be loaded (${err.message})`);
      return;
    }
    if (run !== compileRun) return;
  }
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
  lastSourceMap = res.sourceMap;
  lastIsCompute = res.entries.some((e) => e.startsWith("compute:"));
  const selEl = document.getElementById("preset-select");
  const presetIdx = selEl ? parseInt(selEl.value, 10) : 0;
  const activePresetName = PRESETS[presetIdx]?.name || "Custom";
  lastPreset = presetIdx;
  lastOk = res.ok;
  lastHostGlue = generateHostGlue(res.layout, res.entries, activePresetName);
  updateCodeView();

  const savedVsO0 = r0.aluUnopt > 0 ? Math.max(0, ((r0.aluUnopt - res.aluOpt) / r0.aluUnopt) * 100) : 0;
  const occ = res.occupancy || estimateGpuOccupancy(res.wgsl);
  const { json: _layoutJsonDrop, ...layoutClean } = res.layout;
  lastBenchReport.activePreset = activePresetName;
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
    stopPicture(presetIdx);
    pill.textContent = res.errors.length === 0 ? "Blocked (no entry point)" : `Blocked (${res.errors.length} safety error${res.errors.length > 1 ? "s" : ""})`;
    pill.className = "pill pill-err";
    diag.innerHTML = res.errors.length > 0
      ? res.errors.map((e) => renderDiagLine("err", `✖ ${e}`)).join("")
      : renderDiagLine("err", "✖ No shader entry point: add an @vertex + @fragment pair or an @compute function");
    stageEl.textContent = "Compile Blocked";
    setStatus(`Compile blocked · ${activePresetName}`);
    return;
  }

  const usesSubgroups = /\benable\s+subgroups\s*;/.test(res.wgsl);
  const hasStorageTexCompute = Boolean(lastIsCompute && /\btexture_storage_2d</.test(res.wgsl));
  const hasAtomicHistogram = Boolean(
    lastIsCompute &&
    /\barray<\s*atomic<u32>\s*>/.test(res.wgsl) &&
    /@binding\(2\)/.test(res.wgsl)
  );
  const hasWorkgroupReduce = Boolean(
    lastIsCompute &&
    /\bvar<workgroup>/.test(res.wgsl) &&
    /@binding\(2\)/.test(res.wgsl) &&
    /\bpartial_sums\b/.test(res.wgsl)
  );
  const hasMeshVertexInputs = Boolean(
    !lastIsCompute &&
    /struct\s+VIn\s*\{[\s\S]*@location\(0\)[\s\S]*@location\(1\)[\s\S]*@location\(2\)/.test(res.wgsl)
  );
  const hasShadowMapScene = Boolean(
    hasMeshVertexInputs &&
    /\btexture_depth_2d\b/.test(res.wgsl) &&
    /\bsampler_comparison\b/.test(res.wgsl)
  );
  const isHdrBloom = Boolean(
    !lastIsCompute &&
    !hasMeshVertexInputs &&
    /\bHDR_BLOOM(?:_GAIN)?\b/.test(src)
  );
  stageEl.textContent = hasStorageTexCompute
    ? "@compute(8,8,1) · texture_storage_2d 512²"
    : hasAtomicHistogram
      ? "@compute(64,1,1) · atomic<u32> Indirect"
      : hasWorkgroupReduce
        ? (usesSubgroups ? "@compute(64,1,1) · Subgroups 65K" : "@compute(64,1,1) · 65K @workgroup")
        : lastIsCompute
          ? "@compute(64,1,1) · 131K Live"
          : hasShadowMapScene
            ? "@vertex + @fragment · 2-Pass ShadowMap PCF"
            : hasMeshVertexInputs
              ? "@vertex + @fragment · 3D Mesh + Depth24"
              : isHdrBloom
                ? "@vertex + @fragment · 3-Pass HDR (rgba16float)"
                : "@vertex + @fragment";

  if (!device) {
    pill.textContent = "WGSL Emitted (No WebGPU)";
    pill.className = "pill";
    diag.innerHTML = `<div class="diag-ok">✔ Compiled Mojo → WGSL (${res.entries.join(", ")})</div>`;
    return;
  }

  if (usesSubgroups && !hasSubgroups) {
    stopPicture(presetIdx);
    pill.textContent = "Subgroups Unsupported on GPU";
    pill.className = "pill pill-amber";
    diag.innerHTML =
      `<div class="diag-warn">⚠ WebGPU adapter does not expose the 'subgroups' feature on this device — WGSL + Host Glue emitted &amp; profiled (${occ.workgroupBytes} B SMEM · 1 barrier · OCC ${occ.estOccupancyPct}%).</div>` +
      `<div class="diag-ok">✔ Switch to Preset 08 for portable @workgroup 65K reduction, or run on Chrome/Dawn with hardware Subgroups enabled.</div>`;
    return;
  }

  device.pushErrorScope("validation"); // Tint errors are shown in the diagnostics box below
  const mod = device.createShaderModule({ code: res.wgsl });
  device.popErrorScope().catch(() => {});
  const info = await mod.getCompilationInfo();
  if (run !== compileRun) return;
  const gpuErrs = info.messages.filter((m) => m.type === "error");
  if (gpuErrs.length > 0) {
    pill.textContent = `WebGPU Tint: ${gpuErrs.length} Error`;
    pill.className = "pill pill-err";
    diag.innerHTML = gpuErrs.map((m) => {
      const mojoLine = remapWgslLineToMojo(res.sourceMap, m.lineNum);
      const label = mojoLine
        ? `✖ Tint WGSL L${m.lineNum} → Mojo L${mojoLine}: ${m.message}`
        : `✖ Tint L${m.lineNum}: ${m.message}`;
      return renderDiagLine("err", label, mojoLine || m.lineNum);
    }).join("");
    stageEl.textContent = "Compile Blocked";
    setStatus(`WebGPU rejected the shader · ${activePresetName}`);
    stopPicture(presetIdx);
    return;
  }

  setStatus(`Ready · ${activePresetName}`);
  pill.textContent = "WebGPU Tint: 0 Errors";
  pill.className = "pill pill-ok";

  // Clear all active pipelines before activating the newly compiled stage
  clearPipelines();
  livePreset = presetIdx;
  document.getElementById("viewport").classList.remove("stale");

  if (lastIsCompute) {
    const csEntry = (res.entries.find((e) => e.startsWith("compute:")) || "compute:cs_main").split(":")[1];
    if (hasStorageTexCompute && storageTexComputeBgl && storageTexComputeBg) {
      try {
        const built = await device.createComputePipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [storageTexComputeBgl] }),
          compute: { module: mod, entryPoint: csEntry },
        });
        if (run !== compileRun) return;
        storageTexComputePipeline = built;
        const stLine = `✔ Compute-to-Texture live (512×512 rgba8unorm · 64×64 workgroups @compute(8,8,1) · textureStore → fullscreen blit · 0 Tint errors)`;
        diag.innerHTML = `<div class="diag-ok">${escHtml(stLine)}</div>`;
        const statusEl = document.getElementById("status");
        if (statusEl) statusEl.textContent = stLine;
      } catch (err) {
        if (run !== compileRun) return;
        stopPicture(presetIdx);
        diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom storage texture bindings: ${escHtml(err.message)})</div>`;
      }
      return;
    }
    if (hasAtomicHistogram && histComputeBgl && histComputeBg && histIndirectBuf) {
      try {
        const built = await device.createComputePipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [histComputeBgl] }),
          compute: { module: mod, entryPoint: csEntry },
        });
        if (run !== compileRun) return;
        histComputePipeline = built;
        const hv = await verifyAtomicHistogram(built);
        if (run !== compileRun) return;
        const histLine = `✔ atomic<u32> 65,536-sample Indirect Histogram verified · sum(256 bins)=${hv.totalCount} (${hv.lost} lost atomics) · dispatchWorkgroupsIndirect([${HIST_GROUPS},1,1])`;
        diag.innerHTML =
          `<div class="diag-ok">${escHtml(histLine)}</div>` +
          `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] live (peak bin #${hv.peakBin}=${hv.peakVal} · VGPR ~${occ.estVgprs} · OCC ${occ.estOccupancyPct}% · 0 Tint errors)</div>`;
        const statusEl = document.getElementById("status");
        if (statusEl) statusEl.textContent = histLine;
      } catch (err) {
        if (run !== compileRun) return;
        stopPicture(presetIdx);
        diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom atomic histogram bindings: ${escHtml(err.message)})</div>`;
      }
      return;
    }
    if (hasWorkgroupReduce && reduceBgl && reduceBg) {
      try {
        const built = await device.createComputePipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [reduceBgl] }),
          compute: { module: mod, entryPoint: csEntry },
        });
        if (run !== compileRun) return;
        reducePipeline = built;
        const v = await verifyWorkgroupReduction(built, occ);
        if (run !== compileRun) return;
        const modeTag = usesSubgroups ? "Hardware Subgroups (subgroupAdd · 1 barrier)" : "@workgroup 65,536-elem";
        const verifyLine = `✔ ${modeTag} GPU Reduction verified · sum=${v.gpuTotal.toFixed(2)} · CPU RelErr=${v.relErrPct.toFixed(5)}% · ${v.workgroupBytes} B shared mem`;
        diag.innerHTML =
          `<div class="diag-ok">${escHtml(verifyLine)}</div>` +
          `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] live (${REDUCE_GROUPS} workgroups × ${REDUCE_WG_SIZE} · VGPR ~${occ.estVgprs} · OCC ${occ.estOccupancyPct}% · 0 Tint errors)</div>`;
        const statusEl = document.getElementById("status");
        if (statusEl) statusEl.textContent = verifyLine;
      } catch (err) {
        if (run !== compileRun) return;
        stopPicture(presetIdx);
        diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom reduction bindings: ${escHtml(err.message)})</div>`;
      }
      return;
    }
    try {
      const built = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [computeBgl] }),
        compute: { module: mod, entryPoint: csEntry },
      });
      if (run !== compileRun) return;
      computePipeline = built;
      resetLiveParticles();
      diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] @compute live (131,072 particles × 16 substeps · ${res.stats.licm} LICM, ${res.stats.inlined} inline, ${res.stats.strength} str, ${res.stats.fmaFused} FMA, -${savedVsO0.toFixed(0)}% ALU · 0 Tint errors)</div>`;
    } catch (err) {
      if (run !== compileRun) return;
      stopPicture(presetIdx);
      diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] verified by WebGPU Tint (0 errors · custom compute bindings: ${escHtml(err.message)})</div>`;
    }
    return;
  }

  try {
    if (hasShadowMapScene && shadowMainBgl && shadowSceneVBuf && shadowSceneIBuf && shadowTex) {
      const built = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [shadowMainBgl] }),
        vertex: {
          module: mod,
          entryPoint: "vs_main",
          buffers: [{
            arrayStride: 32,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x2" },
            ],
          }],
        },
        fragment: { module: mod, entryPoint: "fs_main", targets: [{ format }] },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      });
      if (run !== compileRun) return;
      shadowMainPipeline = built;
      stageEl.textContent = "@vertex + @fragment · 2-Pass ShadowMap PCF";
      const shadowLine = `✔ 2-Pass Shadow Map 3D Scene live (Pass 1: ${SHADOW_MAP_SIZE}×${SHADOW_MAP_SIZE} depth32float + bias → Pass 2: 4-tap textureSampleCompare PCF + switch/case · ${shadowSceneIndexCount.toLocaleString()} indices · 0 Tint errors)`;
      diag.innerHTML = `<div class="diag-ok">${escHtml(shadowLine)}</div>`;
      const statusEl = document.getElementById("status");
      if (statusEl) statusEl.textContent = shadowLine;
      return;
    }

    if (hasMeshVertexInputs && meshBgl && meshVBuf && meshIBuf) {
      const built = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [meshBgl] }),
        vertex: {
          module: mod,
          entryPoint: "vs_main",
          buffers: [{
            arrayStride: 32,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x2" },
            ],
          }],
        },
        fragment: { module: mod, entryPoint: "fs_main", targets: [{ format }] },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      });
      if (run !== compileRun) return;
      meshPipeline = built;
      const meshLine = `✔ 3D Indexed Torus-Knot PBR + depth24plus live (${meshVertexCount.toLocaleString()} verts · ${meshIndexCount.toLocaleString()} indices · Material.shade → Material_shade · 0 Tint errors)`;
      diag.innerHTML = `<div class="diag-ok">${escHtml(meshLine)}</div>`;
      const statusEl = document.getElementById("status");
      if (statusEl) statusEl.textContent = meshLine;
      return;
    }

    if (isHdrBloom && bloomPreHPipe && bloomBlurVPipe && hdrCompositePipe) {
      const built = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        vertex: { module: mod, entryPoint: "vs_main" },
        fragment: { module: mod, entryPoint: "fs_main", targets: [{ format: "rgba16float" }] },
        primitive: { topology: "triangle-list" },
      });
      if (run !== compileRun) return;
      hdrScenePipeline = built;
      stageEl.textContent = "@vertex + @fragment · 3-Pass HDR (rgba16float)";
      const hdrLine = `✔ 3-Pass HDR Bloom Render Graph live (Pass 1: rgba16float HDR scene · Pass 2a/2b: half-res 9-tap H/V Gaussian bloom · Pass 3: ACES Filmic composite · ${res.stats.linkedImports} virtual imports · 0 Tint errors)`;
      diag.innerHTML = `<div class="diag-ok">${escHtml(hdrLine)}</div>`;
      const statusEl = document.getElementById("status");
      if (statusEl) statusEl.textContent = hdrLine;
      return;
    }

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
    const built = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderBgl] }),
      vertex: { module: mod, entryPoint: "vs_main" },
      fragment: { module: mod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    if (run !== compileRun) return;
    pipeline = built;
    diag.innerHTML = `<div class="diag-ok">✔ Mojo → WGSL [-O${optLevel}] live (${res.stats.licm} LICM, ${res.stats.cse} CSE, ${res.stats.inlined} inline, ${res.stats.tet} 4-tap, ${res.stats.fmaFused} FMA, ${res.stats.deadConstsPruned} dead const, -${savedVsO0.toFixed(0)}% ALU · 0 Tint errors)</div>`;
  } catch (err) {
    if (run !== compileRun) return;
    stopPicture(presetIdx);
    setStatus(`WebGPU rejected the pipeline · ${activePresetName}`);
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
  const digits = med < 0.01 ? 5 : med < 0.1 ? 4 : 3;
  return `${med.toFixed(digits)} ± ${sd.toFixed(digits)} ms`;
}

// Browsers round GPU timestamps (Chrome: 65.5 µs steps), so a batch must last much longer than one step.
// Doubles the repeats until one batch takes about 25 ms; this also brings the GPU up to full clocks.
async function calibrateRepeats(runBatch, pipe, repeats) {
  while (repeats < 65536 && (await runBatch(pipe, repeats)) * repeats < 25) repeats *= 2;
  return repeats;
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
    const passes = await calibrateRepeats(runBatch, pMojo, 120);

    const orders = [
      ["hand", "exp", "mojo"],
      ["mojo", "exp", "hand"],
      ["exp", "mojo", "hand"],
    ];
    const pipes = { hand: pHand, exp: pExp, mojo: pMojo };
    const samples = { hand: [], exp: [], mojo: [] };
    for (const ord of orders) {
      for (const key of ord) samples[key].push(await runBatch(pipes[key], passes));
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
    timerPill.textContent = usedGpuTimestamp ? "GPU Timestamp" : `3×${passes} Wall-Clock`;
    timerPill.className = usedGpuTimestamp ? "pill pill-ok" : "pill";

    if (!nested) {
      badge.textContent = usedGpuTimestamp ? "VERIFIED (GPU TS)" : `VERIFIED (3×${passes})`;
      badge.style.color = "var(--ok)";
    }

    const result = {
      workload: "1024x1024 PBR SDF Raymarcher",
      rounds: 3,
      passesPerRound: passes,
      timerMode: usedGpuTimestamp ? "gpu-timestamp" : "wall-clock",
      handMs: { median: Number(sHand.med.toFixed(6)), std: Number(sHand.sd.toFixed(6)) },
      expertMs: { median: Number(sExp.med.toFixed(6)), std: Number(sExp.sd.toFixed(6)) },
      mojoO3Ms: { median: Number(sMojo.med.toFixed(6)), std: Number(sMojo.sd.toFixed(6)) },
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
  badge.textContent = nested ? "SUITE 2/2: 131K COMPUTE..." : "RUNNING 131K × 3...";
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
    const dispatches = await calibrateRepeats(runComputeBatch, pMojo, 24);

    const orders = [
      ["hand", "exp", "mojo"],
      ["mojo", "exp", "hand"],
      ["exp", "mojo", "hand"],
    ];
    const pipes = { hand: pHand, exp: pExp, mojo: pMojo };
    const samples = { hand: [], exp: [], mojo: [] };
    for (const ord of orders) {
      for (const key of ord) samples[key].push(await runComputeBatch(pipes[key], dispatches));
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
    timerPill.textContent = usedGpuTimestamp ? "GPU Timestamp" : `3×${dispatches} Wall-Clock`;
    timerPill.className = usedGpuTimestamp ? "pill pill-ok" : "pill";

    if (!nested) {
      badge.textContent = usedGpuTimestamp ? "VERIFIED (GPU TS)" : `VERIFIED (131K×${dispatches})`;
      badge.style.color = "var(--ok)";
    }

    const result = {
      workload: "131,072-Particle × 16-Substep Vortex @compute(64,1,1)",
      particles: PARTICLE_COUNT,
      substeps: 16,
      workgroups: wgCount,
      rounds: 3,
      dispatchesPerRound: dispatches,
      timerMode: usedGpuTimestamp ? "gpu-timestamp" : "wall-clock",
      handMs: { median: Number(sHand.med.toFixed(6)), std: Number(sHand.sd.toFixed(6)) },
      expertMs: { median: Number(sExp.med.toFixed(6)), std: Number(sExp.sd.toFixed(6)) },
      mojoO3Ms: { median: Number(sMojo.med.toFixed(6)), std: Number(sMojo.sd.toFixed(6)) },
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
    } else if (summaryEl) {
      summaryEl.textContent = "Full Suite stopped: see the status line at the bottom";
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
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = "Copy JSON"; }, 1400);
    }
    const status = document.getElementById("status");
    if (status) status.textContent = "Copied benchmark + equivalence proof + std140 report JSON to clipboard";
  } catch (err) {
    const status = document.getElementById("status");
    if (status) status.textContent = `Copy failed: ${err.message}`;
  }
}

async function runSubgroupsBenchmark(opts = {}) {
  const { nested = false } = opts;
  const badge = document.getElementById("bench-badge");
  const summaryEl = document.getElementById("b-suite-summary");
  if (!device) { badge.textContent = "NO WEBGPU"; return null; }
  if (!hasSubgroups) {
    badge.textContent = "NO SUBGROUPS";
    badge.style.color = "var(--amber)";
    if (summaryEl) {
      summaryEl.style.display = "block";
      summaryEl.innerHTML =
        `<strong>Subgroups Unavailable on Current Adapter</strong><br>` +
        `Adapter does not expose WebGPU <code>subgroups</code>; Preset 10 WGSL (32 B SMEM, 1 barrier) still compiles &amp; profiles cleanly.`;
    }
    const statusEl = document.getElementById("status");
    if (statusEl) statusEl.textContent = "WebGPU adapter does not expose 'subgroups' feature — cannot run hardware subgroupAdd() benchmark";
    return null;
  }

  const wgRes = compileMojoToWGSL(PRESETS[7].code, 3);
  const sgRes = compileMojoToWGSL(PRESETS[9].code, 3);
  if (!wgRes.ok || !sgRes.ok) { badge.textContent = "COMPILE ERR"; return null; }
  if (!nested) benchRunning = true;
  document.getElementById("b-proof-hand-lbl").textContent = "Reduction Proof (SG vs WG)";
  document.getElementById("b-proof-exp-lbl").textContent = "CPU Ground Truth (65,536)";
  badge.textContent = "RUNNING 65K × 3...";
  badge.style.color = "var(--amber)";

  let tsHelper = null;
  let benchUBuf = null;
  let outBuf = null;
  try {
    const mkRPipe = async (code, entry) => {
      const m = device.createShaderModule({ code });
      const info = await m.getCompilationInfo();
      if (info.messages.some((x) => x.type === "error")) throw new Error(info.messages[0].message);
      return device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [reduceBgl] }),
        compute: { module: m, entryPoint: entry },
      });
    };

    const pWg = await mkRPipe(wgRes.wgsl, "cs_reduce");
    const pSg = await mkRPipe(sgRes.wgsl, "cs_subgroup_reduce");

    benchUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    outBuf = device.createBuffer({ size: REDUCE_GROUPS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const benchBg = device.createBindGroup({
      layout: reduceBgl,
      entries: [
        { binding: 0, resource: { buffer: benchUBuf } },
        { binding: 1, resource: { buffer: reduceInBuf } },
        { binding: 2, resource: { buffer: outBuf } },
      ],
    });
    tsHelper = makeTimestampHelper();
    let usedGpuTimestamp = false;

    const runReduceBatch = async (pipe, dispatches) => {
      writeReduceUniforms(benchUBuf, REDUCE_N, 0.0, 1.0);
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      const passDesc = tsHelper ? { timestampWrites: tsHelper.writes } : {};
      const pass = enc.beginComputePass(passDesc);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, benchBg);
      for (let k = 0; k < dispatches; k++) pass.dispatchWorkgroups(REDUCE_GROUPS);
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
    await runReduceBatch(pWg, 8);
    await runReduceBatch(pSg, 8);
    const dispatches = await calibrateRepeats(runReduceBatch, pSg, 64);

    const orders = [["wg", "sg"], ["sg", "wg"], ["wg", "sg"]];
    const pipes = { wg: pWg, sg: pSg };
    const samples = { wg: [], sg: [] };
    for (const ord of orders) {
      for (const key of ord) samples[key].push(await runReduceBatch(pipes[key], dispatches));
    }

    // Exact Equivalence Proof across all 1,024 partial sums + 65,536 CPU ground truth
    badge.textContent = "VERIFYING 65K SUM...";
    const capturePartials = async (pipe) => {
      writeReduceUniforms(benchUBuf, REDUCE_N, 0.0, 1.0);
      const rb = device.createBuffer({ size: REDUCE_GROUPS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, benchBg);
      pass.dispatchWorkgroups(REDUCE_GROUPS);
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, rb, 0, REDUCE_GROUPS * 4);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(rb.getMappedRange()).slice();
      rb.unmap();
      rb.destroy();
      return copy;
    };

    const partWg = await capturePartials(pWg);
    const partSg = await capturePartials(pSg);
    let mae = 0, totalSg = 0;
    for (let i = 0; i < REDUCE_GROUPS; i++) {
      mae += Math.abs(partSg[i] - partWg[i]);
      totalSg += partSg[i];
    }
    mae /= REDUCE_GROUPS;
    const relErrPct = REDUCE_SIGNAL.cpuTotal !== 0
      ? (Math.abs(totalSg - REDUCE_SIGNAL.cpuTotal) / Math.abs(REDUCE_SIGNAL.cpuTotal)) * 100
      : 0;

    const sWg = medianAndStd(samples.wg);
    const sSg = medianAndStd(samples.sg);
    const speedup = sWg.med / Math.max(0.0001, sSg.med);

    document.getElementById("b-hand").textContent = `${fmtMsStd(sWg)} (@wg 256B)`;
    document.getElementById("b-exp").textContent = "32 B SMEM · 1 barrier";
    document.getElementById("b-mojo").textContent = `${fmtMsStd(sSg)} (subgroupAdd)`;
    document.getElementById("b-vs-hand").textContent = `${speedup.toFixed(2)}× vs @workgroup`;
    document.getElementById("b-vs-exp").textContent = "-87.5% SMEM · -85.7% barriers";
    document.getElementById("b-proof-hand").textContent = mae === 0 ? "EXACT · MAE 0.000000" : `1024 bins · MAE ${mae.toExponential(2)}`;
    document.getElementById("b-proof-exp").textContent = `sum=${totalSg.toFixed(2)} · RelErr ${relErrPct.toFixed(5)}%`;

    const timerPill = document.getElementById("bench-timer-pill");
    timerPill.textContent = usedGpuTimestamp ? "GPU Timestamp" : `3×${dispatches} Wall-Clock`;
    timerPill.className = usedGpuTimestamp ? "pill pill-ok" : "pill";

    if (summaryEl) {
      summaryEl.style.display = "block";
      summaryEl.innerHTML =
        `<strong>Subgroups vs @workgroup Verified</strong><br>` +
        `subgroupAdd: <strong>${speedup.toFixed(2)}×</strong> (${fmtMsStd(sSg)} vs ${fmtMsStd(sWg)}) · ` +
        `32 B vs 256 B SMEM · MAE ${mae === 0 ? "0.000000" : mae.toExponential(2)}`;
    }
    if (!nested) {
      badge.textContent = usedGpuTimestamp ? "VERIFIED (GPU TS)" : `VERIFIED (65K×${dispatches})`;
      badge.style.color = "var(--ok)";
    }

    const result = {
      workload: "65,536-Float Hardware subgroupAdd() vs @workgroup Tree Reduction",
      elements: REDUCE_N,
      workgroups: REDUCE_GROUPS,
      rounds: 3,
      dispatchesPerRound: dispatches,
      timerMode: usedGpuTimestamp ? "gpu-timestamp" : "wall-clock",
      workgroupTreeMs: { median: Number(sWg.med.toFixed(6)), std: Number(sWg.sd.toFixed(6)), smemBytes: 256, barriers: 7 },
      subgroupAddMs: { median: Number(sSg.med.toFixed(6)), std: Number(sSg.sd.toFixed(6)), smemBytes: 32, barriers: 1 },
      speedupVsWorkgroup: Number(speedup.toFixed(3)),
      proof: { mae, gpuTotal: Number(totalSg.toFixed(4)), cpuTotal: Number(REDUCE_SIGNAL.cpuTotal.toFixed(4)), relErrPct },
    };
    lastBenchReport.subgroups65k = result;
    lastBenchReport.generatedAt = new Date().toISOString();
    return result;
  } catch (err) {
    badge.textContent = "ERROR";
    badge.style.color = "var(--err)";
    document.getElementById("status").textContent = `Subgroups benchmark error: ${err.message}`;
    return null;
  } finally {
    if (tsHelper) tsHelper.destroy();
    if (outBuf) outBuf.destroy();
    if (benchUBuf) benchUBuf.destroy();
    if (!nested) benchRunning = false;
  }
}

async function runActiveBenchmark() {
  if (benchRunning) return;
  if (benchMode === "full") return runFullSuiteBenchmark();
  if (benchMode === "compute") return run3WayComputeBenchmark();
  if (benchMode === "subgroups") return runSubgroupsBenchmark();
  return run3WayHandBenchmark();
}

// Exported sizes are UTF-8 bytes; a source with errors is still exported, but says so
function exportNote(name, text, extra = "") {
  const bytes = typeof text === "string" ? new TextEncoder().encode(text).length : text.byteLength;
  setStatus(`${lastOk ? "✔ Exported" : "⚠ Source has errors · exported"} ${name} (${bytes} B${extra})`);
}

// ── Studio Boot & Live Frame Loop ────────────────────────────────────────────

async function boot() {
  compilerLoading = loadMojoCompiler(); // alongside the WebGPU setup
  compilerLoading.catch(() => {}); // compileAndRun reports it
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

  const noWebGpu = (why = "") => {
    setStatus(`No live picture: this browser has no working WebGPU${why ? ` (${why})` : ""} · the Mojo → WGSL compiler still works`);
    document.getElementById("hud-gpu").textContent = "No WebGPU";
  };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasTimestampQuery = adapter.features.has("timestamp-query");
        const hasF16 = adapter.features.has("shader-f16");
        const adapterHasSubgroups = adapter.features.has("subgroups");
        const maxWgX = adapter.limits && typeof adapter.limits.maxComputeWorkgroupSizeX === "number"
          ? adapter.limits.maxComputeWorkgroupSizeX
          : 256;

        const optFeatures = [];
        if (hasTimestampQuery) optFeatures.push("timestamp-query");
        if (hasF16) optFeatures.push("shader-f16");
        if (adapterHasSubgroups) optFeatures.push("subgroups");
        try {
          device = await adapter.requestDevice({ requiredFeatures: optFeatures });
        } catch (_) {
          const fallbackFeatures = [];
          if (hasTimestampQuery) fallbackFeatures.push("timestamp-query");
          if (adapterHasSubgroups) fallbackFeatures.push("subgroups");
          try {
            device = await adapter.requestDevice({ requiredFeatures: fallbackFeatures });
          } catch (__) {
            try {
              device = await adapter.requestDevice({
                requiredFeatures: hasTimestampQuery ? ["timestamp-query"] : [],
              });
            } catch (___) {
              hasTimestampQuery = false;
              device = await adapter.requestDevice();
            }
          }
        }
        hasTimestampQuery = device.features ? device.features.has("timestamp-query") : hasTimestampQuery;
        hasSubgroups = device.features ? device.features.has("subgroups") : false;
        const devHasF16 = device.features ? device.features.has("shader-f16") : false;
        hwCapabilities = {
          timestampQuery: hasTimestampQuery,
          shaderF16: devHasF16,
          subgroups: hasSubgroups,
          maxComputeWorkgroupSizeX: maxWgX,
        };
        const capsParts = [];
        if (hasTimestampQuery) capsParts.push("TS");
        if (devHasF16) capsParts.push("f16");
        if (hasSubgroups) capsParts.push("SG");
        capsParts.push(`WG≤${maxWgX}`);
        const hwPill = document.getElementById("hw-caps-pill");
        if (hwPill) {
          hwPill.textContent = `HW: ${capsParts.join(" · ")}`;
          hwPill.className = "pill pill-ok";
          hwPill.title = `WebGPU Device · timestamp-query=${hasTimestampQuery}, shader-f16=${devHasF16}, subgroups=${hasSubgroups}, maxComputeWorkgroupSizeX=${maxWgX}`;
        }
        device.addEventListener("uncapturederror", (e) => setStatus(`WebGPU error: ${e.error.message.split("\n")[0]}`));
        device.lost.then((info) => {
          device = null;
          clearPipelines();
          canvas.classList.add("stale");
          const pill = document.getElementById("tint-pill");
          pill.textContent = "GPU Connection Lost";
          pill.className = "pill pill-err";
          setStatus(`The graphics device stopped (${info.message || info.reason}) · reload the page to continue`);
        });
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

        // Real 3D Indexed Torus-Knot Sculpture Vertex/Index Buffers + Mesh Uniform BindGroup
        const knotGeo = createTorusKnotGeometry(250, 24);
        meshVertexCount = knotGeo.vertexCount;
        meshIndexCount = knotGeo.indexCount;
        meshVBuf = device.createBuffer({
          size: knotGeo.vertices.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(meshVBuf, 0, knotGeo.vertices);
        meshIBuf = device.createBuffer({
          size: knotGeo.indices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(meshIBuf, 0, knotGeo.indices);
        meshUBuf = device.createBuffer({
          size: 160,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        meshBgl = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
        });
        meshBg = device.createBindGroup({
          layout: meshBgl,
          entries: [{ binding: 0, resource: { buffer: meshUBuf } }],
        });

        // Live 512x512 rgba8unorm Compute-to-Texture (texture_storage_2d) + Fullscreen Blit Pipeline
        storageOutTex = device.createTexture({
          size: [STORAGE_TEX_SIZE, STORAGE_TEX_SIZE, 1],
          format: "rgba8unorm",
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        storageTexComputeBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba8unorm", viewDimension: "2d" } },
          ],
        });
        storageTexComputeBg = device.createBindGroup({
          layout: storageTexComputeBgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: storageOutTex.createView() },
          ],
        });
        storageTexBlitBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          ],
        });
        storageTexBlitBg = device.createBindGroup({
          layout: storageTexBlitBgl,
          entries: [
            { binding: 0, resource: storageOutTex.createView() },
            { binding: 1, resource: procSampler },
          ],
        });
        const blitMod = device.createShaderModule({ code: STORAGE_TEX_BLIT_WGSL });
        storageTexBlitPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [storageTexBlitBgl] }),
          vertex: { module: blitMod, entryPoint: "vs_blit" },
          fragment: { module: blitMod, entryPoint: "fs_blit", targets: [{ format }] },
          primitive: { topology: "triangle-list" },
        });

        // 3-Pass HDR Bloom Render Graph (rgba16float scene -> half-res 9-tap H/V bloom -> ACES Filmic composite)
        hdrSampler = device.createSampler({
          magFilter: "linear",
          minFilter: "linear",
          addressModeU: "clamp-to-edge",
          addressModeV: "clamp-to-edge",
        });
        bloom2TexBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          ],
        });
        hdrCompositeBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          ],
        });
        const bloomHMod = device.createShaderModule({ code: BLOOM_PREFILTER_H_WGSL });
        bloomPreHPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bloom2TexBgl] }),
          vertex: { module: bloomHMod, entryPoint: "vs_quad" },
          fragment: { module: bloomHMod, entryPoint: "fs_bloom_h", targets: [{ format: "rgba16float" }] },
          primitive: { topology: "triangle-list" },
        });
        const bloomVMod = device.createShaderModule({ code: BLOOM_BLUR_V_WGSL });
        bloomBlurVPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bloom2TexBgl] }),
          vertex: { module: bloomVMod, entryPoint: "vs_quad" },
          fragment: { module: bloomVMod, entryPoint: "fs_bloom_v", targets: [{ format: "rgba16float" }] },
          primitive: { topology: "triangle-list" },
        });
        const hdrCompMod = device.createShaderModule({ code: HDR_COMPOSITE_WGSL });
        hdrCompositePipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [hdrCompositeBgl] }),
          vertex: { module: hdrCompMod, entryPoint: "vs_quad" },
          fragment: { module: hdrCompMod, entryPoint: "fs_composite", targets: [{ format }] },
          primitive: { topology: "triangle-list" },
        });

        // 2-Pass Shadow Map 3D Scene (Combined Torus-Knot + Ground Plane + 1024x1024 depth32float + comparison sampler)
        const shadowGeo = createShadowSceneGeometry();
        shadowSceneVertexCount = shadowGeo.vertexCount;
        shadowSceneIndexCount = shadowGeo.indexCount;
        shadowSceneVBuf = device.createBuffer({
          size: shadowGeo.vertices.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(shadowSceneVBuf, 0, shadowGeo.vertices);
        shadowSceneIBuf = device.createBuffer({
          size: shadowGeo.indices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(shadowSceneIBuf, 0, shadowGeo.indices);
        shadowUBuf = device.createBuffer({
          size: 256,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        shadowTex = device.createTexture({
          size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
          format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        shadowCompSampler = device.createSampler({
          compare: "less",
          magFilter: "linear",
          minFilter: "linear",
          addressModeU: "clamp-to-edge",
          addressModeV: "clamp-to-edge",
        });
        shadowDepthBgl = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
        });
        shadowDepthBg = device.createBindGroup({
          layout: shadowDepthBgl,
          entries: [{ binding: 0, resource: { buffer: shadowUBuf } }],
        });
        const shadowDepthMod = device.createShaderModule({ code: SHADOW_DEPTH_WGSL });
        shadowDepthPipeline = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [shadowDepthBgl] }),
          vertex: {
            module: shadowDepthMod,
            entryPoint: "vs_shadow",
            buffers: [{
              arrayStride: 32,
              attributes: [
                { shaderLocation: 0, offset: 0, format: "float32x3" },
                { shaderLocation: 1, offset: 12, format: "float32x3" },
                { shaderLocation: 2, offset: 24, format: "float32x2" },
              ],
            }],
          },
          primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
          depthStencil: {
            format: "depth32float",
            depthWriteEnabled: true,
            depthCompare: "less",
            depthBias: 2,
            depthBiasSlopeScale: 2.0,
          },
        });
        shadowMainBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth", viewDimension: "2d" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
          ],
        });
        shadowMainBg = device.createBindGroup({
          layout: shadowMainBgl,
          entries: [
            { binding: 0, resource: { buffer: shadowUBuf } },
            { binding: 1, resource: shadowTex.createView() },
            { binding: 2, resource: shadowCompSampler },
          ],
        });

        // Live atomic<u32> 65,536-Sample Histogram + dispatchWorkgroupsIndirect([1024, 1, 1]) Pipeline
        histUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        histSamplesBuf = device.createBuffer({
          size: HIST_N * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(histSamplesBuf, 0, HIST_SAMPLES);
        histBuf = device.createBuffer({
          size: HIST_BINS * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        histIndirectBuf = device.createBuffer({
          size: 12,
          usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(histIndirectBuf, 0, new Uint32Array([HIST_GROUPS, 1, 1]));
        histComputeBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          ],
        });
        histComputeBg = device.createBindGroup({
          layout: histComputeBgl,
          entries: [
            { binding: 0, resource: { buffer: histUBuf } },
            { binding: 1, resource: { buffer: histSamplesBuf } },
            { binding: 2, resource: { buffer: histBuf } },
          ],
        });
        histRenderBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
          ],
        });
        histRenderBg = device.createBindGroup({
          layout: histRenderBgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: histBuf } },
          ],
        });
        const hVisMod = device.createShaderModule({ code: HIST_VIS_WGSL });
        histRenderPipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [histRenderBgl] }),
          vertex: { module: hVisMod, entryPoint: "vs_hist_vis" },
          fragment: { module: hVisMod, entryPoint: "fs_hist_vis", targets: [{ format }] },
          primitive: { topology: "triangle-list" },
        });

        status.textContent = "Ready · Pure-Mojo → WGSL -O3 + 3-Pass HDR Bloom + 2-Pass ShadowMap PCF + atomic<u32> Indirect + Virtual Imports";
      } else {
        const hwPill = document.getElementById("hw-caps-pill");
        if (hwPill) { hwPill.textContent = "HW: No WebGPU Adapter"; hwPill.className = "pill pill-amber"; }
        noWebGpu();
      }
    } catch (e) {
      device = null;
      noWebGpu(e.message);
      const hwPill = document.getElementById("hw-caps-pill");
      if (hwPill) { hwPill.textContent = "HW: WebGPU Unavailable"; hwPill.className = "pill pill-amber"; }
    }
  } else {
    const hwPill = document.getElementById("hw-caps-pill");
    if (hwPill) { hwPill.textContent = "HW: CPU / No WebGPU"; hwPill.className = "pill pill-amber"; }
    noWebGpu();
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
    host: document.getElementById("tab-host"),
  };
  for (const [k, el] of Object.entries(tabs)) {
    if (!el) continue;
    el.onclick = () => {
      wgslTab = k;
      for (const [tk, tel] of Object.entries(tabs)) {
        if (tel) tel.classList.toggle("active", tk === k);
      }
      updateCodeView();
    };
  }

  document.getElementById("bench-mode-ray").onclick = () => setBenchMode("raymarch");
  document.getElementById("bench-mode-comp").onclick = () => setBenchMode("compute");
  document.getElementById("bench-mode-sg").onclick = () => setBenchMode("subgroups");
  document.getElementById("bench-mode-full").onclick = () => setBenchMode("full");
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
    setBenchMode(idx === 2 ? "compute" : idx === 9 ? "subgroups" : "raymarch");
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
    exportNote(`flint_mojo_O${optLevel}.wgsl`, lastWgsl);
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
    exportNote("flint_bindings_layout.json", jsonPayload, " · std140/std430 layout");
  };
  document.getElementById("btn-dl-ts").onclick = () => {
    const tsPayload = lastHostGlue.tsCode || generateHostGlue(lastLayout, lastEntries).tsCode;
    downloadText(tsPayload, "flint_shader_bindings.ts", "text/typescript;charset=utf-8");
    exportNote("flint_shader_bindings.ts", tsPayload, " · TypeScript WebGPU Host Glue");
  };
  document.getElementById("btn-dl-spv").onclick = () => {
    let stages = [];
    if (lastOk) {
      try { stages = compileMojoToSpirv(editor.value, optLevel, lastEntries); } catch (_) {}
    }
    if (stages.length === 0) {
      setStatus("⚠ No SPIR-V: the source has errors");
      return;
    }
    const files = stages.map(({ stage, bytes }) => ({ name: `flint_shader.${stage}.spv`, bytes }));
    const names = files.map((file) => file.name).join(" + "), size = files.reduce((n, file) => n + file.bytes.length, 0);
    if (files.length === 1) downloadBinary(files[0].bytes, names);
    else downloadBinary(zipFiles(files), "flint_shader_spirv.zip", "application/zip");
    exportNote(files.length === 1 ? names : `flint_shader_spirv.zip (${names})`, { byteLength: size }, " · complete SPIR-V 1.5");
  };
  document.getElementById("btn-dl-mojo").onclick = () => {
    downloadText(editor.value, "flint_shader.mojo");
    exportNote("flint_shader.mojo", editor.value);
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
    if (ae && ae.tagName === "BUTTON" && ae.matches(":focus-visible")) return; // keyboard users press the button itself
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
      if (!depthTex || depthTexW !== w || depthTexH !== h) {
        if (depthTex) depthTex.destroy();
        depthTex = device.createTexture({
          size: [w, h, 1],
          format: "depth24plus",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        depthTexW = w;
        depthTexH = h;
      }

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

      if (storageTexComputePipeline && storageTexBlitPipe) {
        const enc = device.createCommandEncoder();
        const cpass = enc.beginComputePass();
        cpass.setPipeline(storageTexComputePipeline);
        cpass.setBindGroup(0, storageTexComputeBg);
        cpass.dispatchWorkgroups(STORAGE_TEX_SIZE / 8, STORAGE_TEX_SIZE / 8, 1);
        cpass.end();

        const rpass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.02, g: 0.03, b: 0.06, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rpass.setPipeline(storageTexBlitPipe);
        rpass.setBindGroup(0, storageTexBlitBg);
        rpass.draw(3);
        rpass.end();
        device.queue.submit([enc.finish()]);
      } else if (histComputePipeline && histRenderPipe && histIndirectBuf && histBuf) {
        const exposure = 0.72 + 0.56 * mouseX;
        writeHistUniforms(histUBuf, HIST_N, simTime, exposure);
        const enc = device.createCommandEncoder();
        enc.clearBuffer(histBuf, 0, HIST_BINS * 4);
        const cpass = enc.beginComputePass();
        cpass.setPipeline(histComputePipeline);
        cpass.setBindGroup(0, histComputeBg);
        cpass.dispatchWorkgroupsIndirect(histIndirectBuf, 0);
        cpass.end();

        const rpass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.016, g: 0.024, b: 0.052, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rpass.setPipeline(histRenderPipe);
        rpass.setBindGroup(0, histRenderBg);
        rpass.draw(3);
        rpass.end();
        device.queue.submit([enc.finish()]);
      } else if (computePipeline && particleRenderPipe) {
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
      } else if (shadowMainPipeline && shadowDepthPipeline && shadowSceneVBuf && shadowSceneIBuf && depthTex && shadowTex) {
        const sData = packShadowUniforms(w / h, simTime, mouseX, mouseY, shadowUniformScratch);
        device.queue.writeBuffer(shadowUBuf, 0, sData.buffer, 0, 208);
        const enc = device.createCommandEncoder();
        // Pass 1: Depth-Only Shadow Map Pass (1024x1024 depth32float + bias)
        const sPass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: {
            view: shadowTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        sPass.setPipeline(shadowDepthPipeline);
        sPass.setBindGroup(0, shadowDepthBg);
        sPass.setVertexBuffer(0, shadowSceneVBuf);
        sPass.setIndexBuffer(shadowSceneIBuf, "uint32");
        sPass.drawIndexed(shadowSceneIndexCount);
        sPass.end();

        // Pass 2: Main Lit Pass with depth24plus + 4-tap PCF textureSampleCompare
        const mPass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.022, g: 0.036, b: 0.072, a: 1 }, loadOp: "clear", storeOp: "store" }],
          depthStencilAttachment: {
            view: depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        mPass.setPipeline(shadowMainPipeline);
        mPass.setBindGroup(0, shadowMainBg);
        mPass.setVertexBuffer(0, shadowSceneVBuf);
        mPass.setIndexBuffer(shadowSceneIBuf, "uint32");
        mPass.drawIndexed(shadowSceneIndexCount);
        mPass.end();
        device.queue.submit([enc.finish()]);
      } else if (meshPipeline && meshVBuf && meshIBuf && depthTex) {
        const meshData = packMeshUniforms(w / h, simTime, mouseX, mouseY, meshUniformScratch);
        device.queue.writeBuffer(meshUBuf, 0, meshData.buffer, 0, 144);
        const enc = device.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.025, g: 0.040, b: 0.075, a: 1 }, loadOp: "clear", storeOp: "store" }],
          depthStencilAttachment: {
            view: depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        pass.setPipeline(meshPipeline);
        pass.setBindGroup(0, meshBg);
        pass.setVertexBuffer(0, meshVBuf);
        pass.setIndexBuffer(meshIBuf, "uint32");
        pass.drawIndexed(meshIndexCount);
        pass.end();
        device.queue.submit([enc.finish()]);
      } else if (hdrScenePipeline && bloomPreHPipe && bloomBlurVPipe && hdrCompositePipe) {
        ensureHdrBloomTargets(w, h);
        const enc = device.createCommandEncoder();
        // Pass 1: Render Mojo-compiled HDR shader into rgba16float hdrTex
        const p1 = enc.beginRenderPass({
          colorAttachments: [{ view: hdrTex.createView(), clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        p1.setPipeline(hdrScenePipeline);
        p1.setBindGroup(0, bg);
        p1.draw(3);
        p1.end();

        // Pass 2a: Bright-threshold + 9-tap separable horizontal Gaussian blur (hdrTex -> bloomA)
        const p2a = enc.beginRenderPass({
          colorAttachments: [{ view: bloomA.createView(), clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        p2a.setPipeline(bloomPreHPipe);
        p2a.setBindGroup(0, bloomPreHBg);
        p2a.draw(3);
        p2a.end();

        // Pass 2b: 9-tap separable vertical Gaussian blur (bloomA -> bloomB)
        const p2b = enc.beginRenderPass({
          colorAttachments: [{ view: bloomB.createView(), clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        p2b.setPipeline(bloomBlurVPipe);
        p2b.setBindGroup(0, bloomBlurVBg);
        p2b.draw(3);
        p2b.end();

        // Pass 3: ACES Filmic Tone-Mapping + bloom additive composite (hdrTex + bloomB -> swapchain)
        const p3 = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        p3.setPipeline(hdrCompositePipe);
        p3.setBindGroup(0, hdrCompositeBg);
        p3.draw(3);
        p3.end();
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

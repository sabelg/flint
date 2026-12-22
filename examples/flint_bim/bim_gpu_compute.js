// Flint BIM Studio v5.0 — R9 WebGPU Compute LBVH / Spatial-Grid Broad-Phase Clash Engine
// + R6 GIS Urban Context & Topographic Contour Mesh Generator (`examples/flint_bim/bim_gpu_compute.js`).
// Zero external dependencies; shares the active `GPUDevice` from `tools/sketch_webgpu.js` (`renderer.getDevice()`).

(function (root) {
  "use strict";

  const DISCIPLINE_NAMES = ["Architectural", "Structural", "MEP HVAC", "MEP Plumbing", "MEP Electrical"];
  const GRID_NX = 32;
  const GRID_NY = 16;
  const GRID_NZ = 32;
  const GRID_CELLS = GRID_NX * GRID_NY * GRID_NZ; // 16,384 cells
  const MAX_ELEMS = 100000;
  const MAX_LARGE = 4096;
  const MAX_HITS = 65536;
  const MAX_CELL_WALK = 256;

  // Default 5x5 BIM Clash Rule Matrix (row = discA, col = discB):
  //   0 = ignore, 1 = hard clash (actual AABB overlap), 2 = clearance check (expanded by clearanceMm)
  // Disciplines: 0=Arch, 1=Struct, 2=HVAC, 3=Plumbing, 4=Electrical
  const DEFAULT_CLASH_RULE_MATRIX = new Uint32Array([
    //  A  S  H  P  E
        0, 0, 2, 2, 2, // 0: Architectural
        0, 0, 1, 1, 2, // 1: Structural
        2, 1, 0, 1, 2, // 2: MEP HVAC
        2, 1, 1, 0, 2, // 3: MEP Plumbing
        2, 2, 2, 2, 0, // 4: MEP Electrical
  ]);

  const FLINT_BIM_CLASH_WGSL = /* wgsl */ `
struct ClashUniforms {
  scene_min: vec4<f32>,   // (minX, minY, minZ, clearance_m)
  inv_extent: vec4<f32>,  // (1/ex, 1/ey, 1/ez, 0)
  grid_dims: vec4<u32>,   // (nx=32, ny=16, nz=32, elem_count)
  limits: vec4<u32>,      // (max_nodes, max_large, max_hits, max_walk)
  rule_bits: vec4<u32>,   // (rule_lo_32, rule_hi_32, 0, 0) -- 2 bits per (discA*5+discB)
};

struct ElemAabb {
  min_disc: vec4<f32>,    // (minX, minY, minZ, disc)
  max_storey: vec4<f32>,  // (maxX, maxY, maxZ, storey)
};

struct MortonRecord {
  code: u32,              // 30-bit Z-order Morton code of centroid
  elem_idx: u32,          // element index
  cell_min: u32,          // packed (cx | (cy << 10) | (cz << 20)) | (is_large << 30)
  cell_max: u32,          // packed (cx | (cy << 10) | (cz << 20))
};

struct GridNode {
  elem_idx: u32,
  next: u32,
};

struct ClashHit {
  elem_a: u32,
  elem_b: u32,
  overlap_vol: f32,
  gap_mm: f32,            // negative = hard penetration depth (mm); positive = clearance violation gap (mm)
};

@group(0) @binding(0) var<uniform> params: ClashUniforms;
@group(0) @binding(1) var<storage, read> elem_aabbs: array<ElemAabb>;
@group(0) @binding(2) var<storage, read_write> morton_out: array<MortonRecord>;
@group(0) @binding(3) var<storage, read_write> cell_head: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> node_pool: array<GridNode>;
@group(0) @binding(5) var<storage, read_write> large_elems: array<u32>;
@group(0) @binding(6) var<storage, read_write> hits_out: array<ClashHit>;
// counters: [0]=hit_count, [1]=pairs_tested, [2]=node_count, [3]=large_count, [4]=morton_min, [5]=morton_max
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

const EMPTY_NODE: u32 = 0xFFFFFFFFu;

fn expand_bits_10(v_in: u32) -> u32 {
  var v = v_in & 0x3FFu;
  v = (v | (v << 16u)) & 0x030000FFu;
  v = (v | (v << 8u))  & 0x0300F00Fu;
  v = (v | (v << 4u))  & 0x030C30C3u;
  v = (v | (v << 2u))  & 0x09249249u;
  return v;
}

fn morton3d_30(nx: f32, ny: f32, nz: f32) -> u32 {
  let ix = u32(clamp(nx * 1023.0, 0.0, 1023.0));
  let iy = u32(clamp(ny * 1023.0, 0.0, 1023.0));
  let iz = u32(clamp(nz * 1023.0, 0.0, 1023.0));
  return (expand_bits_10(ix) << 2u) | (expand_bits_10(iy) << 1u) | expand_bits_10(iz);
}

fn pack_cell(cx: u32, cy: u32, cz: u32) -> u32 {
  return (cx & 0x3FFu) | ((cy & 0x3FFu) << 10u) | ((cz & 0x3FFu) << 20u);
}

fn unpack_cell(packed: u32) -> vec3<u32> {
  return vec3<u32>(packed & 0x3FFu, (packed >> 10u) & 0x3FFu, (packed >> 20u) & 0x3FFu);
}

fn get_clash_rule(disc_a: u32, disc_b: u32) -> u32 {
  if (disc_a >= 5u || disc_b >= 5u) {
    return 0u;
  }
  let idx = disc_a * 5u + disc_b;
  if (idx < 16u) {
    return (params.rule_bits.x >> (idx * 2u)) & 3u;
  }
  return (params.rule_bits.y >> ((idx - 16u) * 2u)) & 3u;
}

// Pass 0: Clear spatial cell heads and atomic counters on GPU
@compute @workgroup_size(64)
fn cs_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total_cells = params.grid_dims.x * params.grid_dims.y * params.grid_dims.z;
  let i = gid.x;
  if (i < total_cells) {
    atomicStore(&cell_head[i], EMPTY_NODE);
  }
  if (i < 8u) {
    let init_val = select(0u, 0x3FFFFFFFu, i == 4u);
    atomicStore(&counters[i], init_val);
  }
}

// Pass 1: Compute 30-bit Morton codes + spatial cell bounds + lock-free GPU spatial grid insertion
@compute @workgroup_size(64)
fn cs_morton_aabb(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let elem_count = params.grid_dims.w;
  if (i >= elem_count) {
    return;
  }
  let aabb = elem_aabbs[i];
  let bmin = aabb.min_disc.xyz;
  let bmax = aabb.max_storey.xyz;
  let pad = max(0.0, params.scene_min.w) * 0.5;
  let centroid = (bmin + bmax) * 0.5;
  let norm_c = clamp((centroid - params.scene_min.xyz) * params.inv_extent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let mcode = morton3d_30(norm_c.x, norm_c.y, norm_c.z);
  atomicMin(&counters[4], mcode);
  atomicMax(&counters[5], mcode);

  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let nz = params.grid_dims.z;
  let gmax = vec3<f32>(f32(nx - 1u), f32(ny - 1u), f32(nz - 1u));
  let n_min = clamp((bmin - vec3<f32>(pad) - params.scene_min.xyz) * params.inv_extent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let n_max = clamp((bmax + vec3<f32>(pad) - params.scene_min.xyz) * params.inv_extent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let cmin = vec3<u32>(floor(n_min * gmax));
  let cmax = vec3<u32>(floor(n_max * gmax));
  let span = (cmax.x - cmin.x + 1u) * (cmax.y - cmin.y + 1u) * (cmax.z - cmin.z + 1u);
  let is_large = span > 8u;

  var rec: MortonRecord;
  rec.code = mcode;
  rec.elem_idx = i;
  rec.cell_min = pack_cell(cmin.x, cmin.y, cmin.z) | select(0u, 0x40000000u, is_large);
  rec.cell_max = pack_cell(cmax.x, cmax.y, cmax.z);
  morton_out[i] = rec;

  if (is_large) {
    let lidx = atomicAdd(&counters[3], 1u);
    if (lidx < params.limits.y) {
      large_elems[lidx] = i;
    }
    return;
  }

  let max_nodes = params.limits.x;
  for (var cz = cmin.z; cz <= cmax.z; cz = cz + 1u) {
    for (var cy = cmin.y; cy <= cmax.y; cy = cy + 1u) {
      for (var cx = cmin.x; cx <= cmax.x; cx = cx + 1u) {
        let cell_id = cx + cy * nx + cz * nx * ny;
        let node_idx = atomicAdd(&counters[2], 1u);
        if (node_idx < max_nodes) {
          let prev = atomicExchange(&cell_head[cell_id], node_idx);
          node_pool[node_idx] = GridNode(i, prev);
        }
      }
    }
  }
}

fn test_and_emit_pair(i: u32, j: u32, a: ElemAabb, b: ElemAabb, disc_a: u32, clr_m: f32) -> u32 {
  let disc_b = u32(max(0.0, round(b.min_disc.w)));
  let rule = get_clash_rule(disc_a, disc_b);
  if (rule == 0u) {
    return 0u;
  }
  let eff_clr = select(0.0, clr_m, rule >= 2u);
  let ov_x = min(a.max_storey.x, b.max_storey.x) - max(a.min_disc.x, b.min_disc.x);
  let ov_y = min(a.max_storey.y, b.max_storey.y) - max(a.min_disc.y, b.min_disc.y);
  let ov_z = min(a.max_storey.z, b.max_storey.z) - max(a.min_disc.z, b.min_disc.z);

  if (ov_x > -eff_clr && ov_y > -eff_clr && ov_z > -eff_clr) {
    let is_hard = (ov_x > 0.001 && ov_y > 0.001 && ov_z > 0.001);
    if (!is_hard && rule == 1u) {
      return 1u;
    }
    let overlap_vol = max(0.0, ov_x) * max(0.0, ov_y) * max(0.0, ov_z);
    // Negative gap_mm = hard penetration depth in mm; positive = clearance shortfall distance in mm
    var gap_mm = 0.0;
    if (is_hard) {
      gap_mm = -min(min(ov_x, ov_y), ov_z) * 1000.0;
    } else {
      let sep_x = max(0.0, -ov_x);
      let sep_y = max(0.0, -ov_y);
      let sep_z = max(0.0, -ov_z);
      gap_mm = sqrt(sep_x * sep_x + sep_y * sep_y + sep_z * sep_z) * 1000.0;
      if (gap_mm > eff_clr * 1000.0) {
        return 1u;
      }
    }
    let slot = atomicAdd(&counters[0], 1u);
    if (slot < params.limits.z) {
      hits_out[slot] = ClashHit(i, j, overlap_vol, gap_mm);
    }
  }
  return 1u;
}

// Pass 2: Parallel Broad-Phase Clash Testing with Canonical Cell Deduplication + Clash Rule Matrix
@compute @workgroup_size(64)
fn cs_broadphase_clash(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let elem_count = params.grid_dims.w;
  if (i >= elem_count) {
    return;
  }
  let rec_a = morton_out[i];
  let a = elem_aabbs[i];
  let disc_a = u32(max(0.0, round(a.min_disc.w)));
  let clr_m = max(0.0, params.scene_min.w);
  let is_large_a = (rec_a.cell_min & 0x40000000u) != 0u;
  let cmin_a = unpack_cell(rec_a.cell_min);
  let cmax_a = unpack_cell(rec_a.cell_max);
  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let max_walk = params.limits.w;
  var local_pairs = 0u;

  if (!is_large_a) {
    for (var cz = cmin_a.z; cz <= cmax_a.z; cz = cz + 1u) {
      for (var cy = cmin_a.y; cy <= cmax_a.y; cy = cy + 1u) {
        for (var cx = cmin_a.x; cx <= cmax_a.x; cx = cx + 1u) {
          let cell_id = cx + cy * nx + cz * nx * ny;
          var cur = atomicLoad(&cell_head[cell_id]);
          var steps = 0u;
          while (cur != EMPTY_NODE && steps < max_walk) {
            let node = node_pool[cur];
            let j = node.elem_idx;
            if (j > i) {
              let rec_b = morton_out[j];
              let cmin_b = unpack_cell(rec_b.cell_min);
              // Canonical minimum intersection cell guarantees each overlapping (i, j) is tested ONCE
              let ix_min = max(cmin_a.x, cmin_b.x);
              let iy_min = max(cmin_a.y, cmin_b.y);
              let iz_min = max(cmin_a.z, cmin_b.z);
              if (cx == ix_min && cy == iy_min && cz == iz_min) {
                local_pairs = local_pairs + test_and_emit_pair(i, j, a, elem_aabbs[j], disc_a, clr_m);
              }
            }
            cur = node.next;
            steps = steps + 1u;
          }
        }
      }
    }
  }

  // Test against wide/large elements (e.g. floor slabs spanning >8 spatial cells)
  let large_count = min(atomicLoad(&counters[3]), params.limits.y);
  for (var li = 0u; li < large_count; li = li + 1u) {
    let j = large_elems[li];
    if (is_large_a && j <= i) {
      continue;
    }
    if (j == i) {
      continue;
    }
    let rec_b = morton_out[j];
    let cmin_b = unpack_cell(rec_b.cell_min);
    let cmax_b = unpack_cell(rec_b.cell_max);
    if (cmax_a.x < cmin_b.x || cmin_a.x > cmax_b.x ||
        cmax_a.y < cmin_b.y || cmin_a.y > cmax_b.y ||
        cmax_a.z < cmin_b.z || cmin_a.z > cmax_b.z) {
      continue;
    }
    local_pairs = local_pairs + test_and_emit_pair(i, j, a, elem_aabbs[j], disc_a, clr_m);
  }

  if (local_pairs > 0u) {
    atomicAdd(&counters[1], local_pairs);
  }
}
`;

  function _packRuleMatrixBits(ruleMatrix) {
    const src = (ruleMatrix && ruleMatrix.length >= 25) ? ruleMatrix : DEFAULT_CLASH_RULE_MATRIX;
    let lo = 0 >>> 0;
    let hi = 0 >>> 0;
    for (let idx = 0; idx < 25; idx++) {
      const val = (Number(src[idx]) | 0) & 3;
      if (idx < 16) {
        lo = (lo | (val << (idx * 2))) >>> 0;
      } else {
        hi = (hi | (val << ((idx - 16) * 2))) >>> 0;
      }
    }
    return { lo, hi, matrix: src };
  }

  function _resolveRuleConfig(ruleMatrix) {
    if (ruleMatrix && !Array.isArray(ruleMatrix) && !ArrayBuffer.isView(ruleMatrix) && typeof ruleMatrix === "object") {
      const mat = ruleMatrix.matrix || ruleMatrix.ruleMask || DEFAULT_CLASH_RULE_MATRIX;
      const clr = Number.isFinite(Number(ruleMatrix.clearanceMm)) ? Math.max(0, Number(ruleMatrix.clearanceMm)) : 50.0;
      return { ..._packRuleMatrixBits(mat), clearanceMm: clr };
    }
    return { ..._packRuleMatrixBits(ruleMatrix), clearanceMm: 50.0 };
  }

  function packElementsToAabbs(elems) {
    if (elems instanceof Float32Array) {
      return { aabbs: elems, count: Math.floor(elems.length / 8) };
    }
    if (!Array.isArray(elems)) {
      return { aabbs: new Float32Array(0), count: 0 };
    }
    const n = Math.min(MAX_ELEMS, elems.length);
    const out = new Float32Array(n * 8);
    for (let i = 0; i < n; i++) {
      const e = elems[i];
      if (!e) continue;
      const o = i * 8;
      const x0 = Number(e.x0 ?? e.minX ?? 0);
      const y0 = Number(e.y0 ?? e.minY ?? 0);
      const z0 = Number(e.z0 ?? e.minZ ?? 0);
      const x1 = Number(e.x1 ?? e.maxX ?? x0 + 0.2);
      const y1 = Number(e.y1 ?? e.maxY ?? y0 + 0.2);
      const z1 = Number(e.z1 ?? e.maxZ ?? z0 + 0.2);
      out[o + 0] = Math.min(x0, x1);
      out[o + 1] = Math.min(y0, y1);
      out[o + 2] = Math.min(z0, z1);
      out[o + 3] = Math.max(0, Math.min(4, Number(e.disc ?? 0) | 0));
      out[o + 4] = Math.max(x0, x1);
      out[o + 5] = Math.max(y0, y1);
      out[o + 6] = Math.max(z0, z1);
      out[o + 7] = Math.max(0, Number(e.storey ?? 0) | 0);
    }
    return { aabbs: out, count: n };
  }

  // Deterministic synthetic high-rise BIM generator for 10K / 50K / 100K GPU clash stress benchmarks
  function buildSyntheticAabbs(elemCount = 10000) {
    const n = Math.max(1, Math.min(MAX_ELEMS, elemCount | 0));
    const aabbs = new Float32Array(n * 8);
    const storeys = Math.max(4, Math.min(24, Math.ceil(n / 2500)));
    const perStorey = Math.max(1, Math.ceil(n / storeys));
    const baysPerRow = Math.max(4, Math.ceil(Math.sqrt(Math.ceil(perStorey / 5))));
    const bay = 4.2;
    const halfSpan = (baysPerRow * bay) * 0.5;
    let seed = 0x9E3779B9 >>> 0;
    function nextRand() {
      seed = (seed + 0x6D2B79F5) >>> 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    for (let i = 0; i < n; i++) {
      const storey = Math.floor(i / perStorey);
      const localIdx = i - storey * perStorey;
      const bayIdx = Math.floor(localIdx / 5);
      const kind = localIdx % 5; // 0=Arch, 1=Struct, 2=HVAC, 3=Plumbing, 4=Electrical in the SAME structural bay!
      const gx = bayIdx % baysPerRow;
      const gz = Math.floor(bayIdx / baysPerRow);
      const baseX = gx * bay - halfSpan;
      const baseY = storey * 3.8;
      const baseZ = gz * bay - halfSpan;
      let x0, y0, z0, x1, y1, z1;
      if (kind === 1) {
        // Structural steel girder beam spanning the bay at ceiling soffit (y = +3.15..+3.65m)
        x0 = baseX - 0.25; y0 = baseY + 3.15; z0 = baseZ - 0.22;
        x1 = baseX + bay * 0.92; y1 = baseY + 3.65; z1 = baseZ + 0.22;
      } else if (kind === 2) {
        // MEP HVAC duct crossing the bay (sparse ~2.2% hard/clearance clashes with girder beam)
        const clash = nextRand() < 0.022;
        const yOff = clash ? 3.24 : 2.62 + nextRand() * 0.22;
        x0 = baseX + 0.6; y0 = baseY + yOff; z0 = baseZ - 1.4;
        x1 = baseX + 1.35; y1 = baseY + yOff + 0.36; z1 = baseZ + 1.4;
      } else if (kind === 3) {
        // MEP Plumbing branch pipe crossing bay (sparse ~1.6% clashes with girder/HVAC)
        const clash = nextRand() < 0.016;
        const yOff = clash ? 3.28 : 2.34 + nextRand() * 0.16;
        x0 = baseX + 0.85; y0 = baseY + yOff; z0 = baseZ - 1.6;
        x1 = baseX + 1.05; y1 = baseY + yOff + 0.18; z1 = baseZ + 1.6;
      } else if (kind === 4) {
        // MEP Electrical cable tray running below plenum (sparse ~1.2% clearance clashes)
        const clash = nextRand() < 0.012;
        const yOff = clash ? 3.09 : 2.12 + nextRand() * 0.12;
        x0 = baseX + 0.3; y0 = baseY + yOff; z0 = baseZ - 0.18;
        x1 = baseX + bay * 0.72; y1 = baseY + yOff + 0.10; z1 = baseZ + 0.18;
      } else {
        // Architectural partition wall in the bay
        const jz = (nextRand() - 0.5) * 0.6;
        x0 = baseX + 0.2; y0 = baseY; z0 = baseZ + 1.65 + jz;
        x1 = baseX + bay * 0.85; y1 = baseY + 2.85; z1 = baseZ + 1.82 + jz;
      }
      const o = i * 8;
      aabbs[o + 0] = x0; aabbs[o + 1] = y0; aabbs[o + 2] = z0; aabbs[o + 3] = kind;
      aabbs[o + 4] = x1; aabbs[o + 5] = y1; aabbs[o + 6] = z1; aabbs[o + 7] = storey;
    }
    return aabbs;
  }

  function _computeSceneBounds(aabbs, count) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
      const o = i * 8;
      if (aabbs[o + 0] < minX) minX = aabbs[o + 0];
      if (aabbs[o + 1] < minY) minY = aabbs[o + 1];
      if (aabbs[o + 2] < minZ) minZ = aabbs[o + 2];
      if (aabbs[o + 4] > maxX) maxX = aabbs[o + 4];
      if (aabbs[o + 5] > maxY) maxY = aabbs[o + 5];
      if (aabbs[o + 6] > maxZ) maxZ = aabbs[o + 6];
    }
    if (!Number.isFinite(minX)) {
      return { minX: -10, minY: -10, minZ: -10, ex: 20, ey: 20, ez: 20 };
    }
    const ex = Math.max(0.5, maxX - minX);
    const ey = Math.max(0.5, maxY - minY);
    const ez = Math.max(0.5, maxZ - minZ);
    return { minX: minX - 0.1, minY: minY - 0.1, minZ: minZ - 0.1, ex: ex + 0.2, ey: ey + 0.2, ez: ez + 0.2 };
  }

  function _clusterClashHits(rawHits, aabbs) {
    const map = new Map();
    const clusters = [];
    for (let i = 0; i < rawHits.length; i++) {
      const h = rawHits[i];
      const oA = h.elemA * 8;
      const oB = h.elemB * 8;
      const discA = Math.round(aabbs[oA + 3]) | 0;
      const discB = Math.round(aabbs[oB + 3]) | 0;
      const storey = Math.round(aabbs[oA + 7]) | 0;
      h.discA = discA;
      h.discB = discB;
      h.storey = storey;
      // Pick Structural (1) or Architectural (0) as hostElem when present, otherwise lower index
      let hostElem = h.elemA;
      if (discB === 1 && discA !== 1) hostElem = h.elemB;
      else if (discB === 0 && discA > 1) hostElem = h.elemB;
      else if (discA === discB) hostElem = Math.min(h.elemA, h.elemB);

      const dLo = Math.min(discA, discB);
      const dHi = Math.max(discA, discB);
      const discPair = `${DISCIPLINE_NAMES[dLo] || `D${dLo}`} vs ${DISCIPLINE_NAMES[dHi] || `D${dHi}`}`;
      const key = `${hostElem}:${dLo}-${dHi}`;
      let c = map.get(key);
      if (!c) {
        c = {
          id: clusters.length + 1,
          hostElem,
          discPair,
          discA: dLo,
          discB: dHi,
          storey,
          count: 0,
          maxSeverity: 0,
          minGapMm: Infinity,
          totalOverlapVol: 0,
          hits: [],
        };
        map.set(key, c);
        clusters.push(c);
      }
      c.count += 1;
      if (h.severity > c.maxSeverity) c.maxSeverity = h.severity;
      if (h.gapMm < c.minGapMm) c.minGapMm = h.gapMm;
      c.totalOverlapVol += h.overlapVol;
      if (c.hits.length < 32) c.hits.push(h);
    }
    clusters.sort((a, b) => (b.maxSeverity - a.maxSeverity) || (b.count - a.count) || (a.minGapMm - b.minGapMm));
    return clusters;
  }

  // CPU spatial-grid fallback with identical semantics if WebGPU device is unavailable
  function _runCpuSpatialGridFallback(aabbs, count, ruleCfg) {
    const t0 = performance.now();
    const bounds = _computeSceneBounds(aabbs, count);
    const clrM = ruleCfg.clearanceMm * 0.001;
    const pad = clrM * 0.5;
    const invX = 1.0 / bounds.ex, invY = 1.0 / bounds.ey, invZ = 1.0 / bounds.ez;
    const cellLists = new Map();
    const large = [];
    const cmins = new Int32Array(count * 3);
    const cmaxs = new Int32Array(count * 3);
    const isLargeArr = new Uint8Array(count);

    for (let i = 0; i < count; i++) {
      const o = i * 8;
      const x0 = Math.max(0, Math.min(GRID_NX - 1, Math.floor(((aabbs[o + 0] - pad - bounds.minX) * invX) * (GRID_NX - 1))));
      const y0 = Math.max(0, Math.min(GRID_NY - 1, Math.floor(((aabbs[o + 1] - pad - bounds.minY) * invY) * (GRID_NY - 1))));
      const z0 = Math.max(0, Math.min(GRID_NZ - 1, Math.floor(((aabbs[o + 2] - pad - bounds.minZ) * invZ) * (GRID_NZ - 1))));
      const x1 = Math.max(0, Math.min(GRID_NX - 1, Math.floor(((aabbs[o + 4] + pad - bounds.minX) * invX) * (GRID_NX - 1))));
      const y1 = Math.max(0, Math.min(GRID_NY - 1, Math.floor(((aabbs[o + 5] + pad - bounds.minY) * invY) * (GRID_NY - 1))));
      const z1 = Math.max(0, Math.min(GRID_NZ - 1, Math.floor(((aabbs[o + 6] + pad - bounds.minZ) * invZ) * (GRID_NZ - 1))));
      cmins[i * 3] = x0; cmins[i * 3 + 1] = y0; cmins[i * 3 + 2] = z0;
      cmaxs[i * 3] = x1; cmaxs[i * 3 + 1] = y1; cmaxs[i * 3 + 2] = z1;
      const span = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
      if (span > 8) {
        isLargeArr[i] = 1;
        if (large.length < MAX_LARGE) large.push(i);
      } else {
        for (let cz = z0; cz <= z1; cz++) {
          for (let cy = y0; cy <= y1; cy++) {
            for (let cx = x0; cx <= x1; cx++) {
              const cid = cx + cy * GRID_NX + cz * GRID_NX * GRID_NY;
              let bucket = cellLists.get(cid);
              if (!bucket) { bucket = []; cellLists.set(cid, bucket); }
              bucket.push(i);
            }
          }
        }
      }
    }

    let pairsTested = 0;
    const rawHits = [];
    const testPair = (i, j) => {
      const oA = i * 8, oB = j * 8;
      const dA = Math.round(aabbs[oA + 3]) | 0;
      const dB = Math.round(aabbs[oB + 3]) | 0;
      if (dA < 0 || dA >= 5 || dB < 0 || dB >= 5) return;
      const rule = (Number(ruleCfg.matrix[dA * 5 + dB]) | 0) & 3;
      if (rule === 0) return;
      pairsTested++;
      const effClr = rule >= 2 ? clrM : 0.0;
      const ovX = Math.min(aabbs[oA + 4], aabbs[oB + 4]) - Math.max(aabbs[oA + 0], aabbs[oB + 0]);
      const ovY = Math.min(aabbs[oA + 5], aabbs[oB + 5]) - Math.max(aabbs[oA + 1], aabbs[oB + 1]);
      const ovZ = Math.min(aabbs[oA + 6], aabbs[oB + 6]) - Math.max(aabbs[oA + 2], aabbs[oB + 2]);
      if (ovX > -effClr && ovY > -effClr && ovZ > -effClr) {
        const isHard = ovX > 0.001 && ovY > 0.001 && ovZ > 0.001;
        if (!isHard && rule === 1) return;
        const overlapVol = Math.max(0, ovX) * Math.max(0, ovY) * Math.max(0, ovZ);
        let gapMm;
        if (isHard) {
          gapMm = -Math.min(ovX, ovY, ovZ) * 1000.0;
        } else {
          gapMm = Math.hypot(Math.max(0, -ovX), Math.max(0, -ovY), Math.max(0, -ovZ)) * 1000.0;
          if (gapMm > effClr * 1000.0) return;
        }
        if (rawHits.length < MAX_HITS) {
          rawHits.push({ elemA: i, elemB: j, overlapVol, gapMm, severity: gapMm < 0 ? 2 : 1 });
        }
      }
    };

    for (let i = 0; i < count; i++) {
      const x0 = cmins[i * 3], y0 = cmins[i * 3 + 1], z0 = cmins[i * 3 + 2];
      const x1 = cmaxs[i * 3], y1 = cmaxs[i * 3 + 1], z1 = cmaxs[i * 3 + 2];
      if (!isLargeArr[i]) {
        for (let cz = z0; cz <= z1; cz++) {
          for (let cy = y0; cy <= y1; cy++) {
            for (let cx = x0; cx <= x1; cx++) {
              const bucket = cellLists.get(cx + cy * GRID_NX + cz * GRID_NX * GRID_NY);
              if (!bucket) continue;
              const lim = Math.min(bucket.length, MAX_CELL_WALK);
              for (let k = 0; k < lim; k++) {
                const j = bucket[k];
                if (j <= i) continue;
                const ix = Math.max(x0, cmins[j * 3]);
                const iy = Math.max(y0, cmins[j * 3 + 1]);
                const iz = Math.max(z0, cmins[j * 3 + 2]);
                if (cx === ix && cy === iy && cz === iz) testPair(i, j);
              }
            }
          }
        }
      }
      for (let li = 0; li < large.length; li++) {
        const j = large[li];
        if (j === i || (isLargeArr[i] && j <= i)) continue;
        if (x1 < cmins[j * 3] || x0 > cmaxs[j * 3] ||
            y1 < cmins[j * 3 + 1] || y0 > cmaxs[j * 3 + 1] ||
            z1 < cmins[j * 3 + 2] || z0 > cmaxs[j * 3 + 2]) continue;
        testPair(i, j);
      }
    }

    const clusters = _clusterClashHits(rawHits, aabbs);
    const elapsedMs = Math.max(0.01, performance.now() - t0);
    return {
      elemCount: count,
      pairsTested,
      rawHits,
      rawHitCount: rawHits.length,
      clusters,
      gpuMs: elapsedMs,
      totalMs: elapsedMs,
      throughputMElemsPerSec: (count / 1e6) / (elapsedMs / 1000.0),
      mortonStats: { bits: 30, gridDims: [GRID_NX, GRID_NY, GRID_NZ], nodesUsed: 0, largeElems: large.length },
      backend: "CPU Spatial-Grid Fallback",
    };
  }

  // GPU Compute Engine state (shared GPUDevice from sketch_webgpu.js)
  let _device = null;
  let _bindGroupLayout = null;
  let _clearPipeline = null;
  let _mortonPipeline = null;
  let _clashPipeline = null;
  let _uniformBuf = null;
  let _elemBuf = null;
  let _mortonBuf = null;
  let _cellHeadBuf = null;
  let _nodePoolBuf = null;
  let _largeElemsBuf = null;
  let _hitsBuf = null;
  let _countersBuf = null;
  let _countersReadBuf = null;
  let _hitsReadBuf = null;
  let _bindGroup = null;
  let _allocatedElems = 0;
  let _allocatedNodes = 0;
  let _runChain = Promise.resolve();

  const _uniformScratch = new ArrayBuffer(80);
  const _uniformF32 = new Float32Array(_uniformScratch);
  const _uniformU32 = new Uint32Array(_uniformScratch);

  function _destroyDynamicBuffers() {
    _elemBuf?.destroy?.(); _elemBuf = null;
    _mortonBuf?.destroy?.(); _mortonBuf = null;
    _nodePoolBuf?.destroy?.(); _nodePoolBuf = null;
    _bindGroup = null;
    _allocatedElems = 0;
    _allocatedNodes = 0;
  }

  function dispose() {
    _destroyDynamicBuffers();
    _uniformBuf?.destroy?.(); _uniformBuf = null;
    _cellHeadBuf?.destroy?.(); _cellHeadBuf = null;
    _largeElemsBuf?.destroy?.(); _largeElemsBuf = null;
    _hitsBuf?.destroy?.(); _hitsBuf = null;
    _countersBuf?.destroy?.(); _countersBuf = null;
    _countersReadBuf?.destroy?.(); _countersReadBuf = null;
    _hitsReadBuf?.destroy?.(); _hitsReadBuf = null;
    _clearPipeline = null;
    _mortonPipeline = null;
    _clashPipeline = null;
    _bindGroupLayout = null;
    _device = null;
  }

  async function init(gpuDevice) {
    const dev = gpuDevice || (typeof globalThis !== "undefined" ? globalThis.flintWebGPUDevice : null);
    if (!dev || typeof dev.createShaderModule !== "function") {
      return { ok: false, reason: "no-gpu-device" };
    }
    if (_device === dev && _clearPipeline && _mortonPipeline && _clashPipeline) {
      return { ok: true, backend: "WebGPU Compute LBVH", maxElems: MAX_ELEMS, gridCells: GRID_CELLS };
    }
    if (_device && _device !== dev) {
      dispose();
    }
    _device = dev;

    const BUF_UNIFORM = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.UNIFORM : 0x0040;
    const BUF_STORAGE = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.STORAGE : 0x0080;
    const BUF_COPY_SRC = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.COPY_SRC : 0x0004;
    const BUF_COPY_DST = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.COPY_DST : 0x0008;
    const BUF_MAP_READ = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.MAP_READ : 0x0001;
    const STAGE_COMPUTE = typeof GPUShaderStage !== "undefined" ? GPUShaderStage.COMPUTE : 4;

    const hasScope = typeof dev.pushErrorScope === "function" && typeof dev.popErrorScope === "function";
    if (hasScope) dev.pushErrorScope("validation");
    const mod = dev.createShaderModule({ label: "flint-bim-clash-lbvh", code: FLINT_BIM_CLASH_WGSL });
    const scopeErr = hasScope ? await dev.popErrorScope() : null;
    if (mod && typeof mod.getCompilationInfo === "function") {
      const info = await mod.getCompilationInfo();
      const errs = (info.messages || []).filter((m) => m && m.type === "error");
      if (errs.length > 0) {
        const msg = errs.map((m) => `line ${m.lineNum}:${m.linePos}: ${m.message}`).join("; ");
        throw new Error(`[FlintBimGpuCompute] WGSL error: ${msg}`);
      }
    }
    if (scopeErr) {
      throw new Error(`[FlintBimGpuCompute] Shader validation error: ${scopeErr.message || scopeErr}`);
    }

    _bindGroupLayout = dev.createBindGroupLayout({
      label: "flint-bim-clash-bgl",
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
        { binding: 3, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
        { binding: 5, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
        { binding: 6, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
        { binding: 7, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
      ],
    });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [_bindGroupLayout] });
    [_clearPipeline, _mortonPipeline, _clashPipeline] = await Promise.all([
      dev.createComputePipelineAsync({ label: "cs_clear_grid", layout, compute: { module: mod, entryPoint: "cs_clear_grid" } }),
      dev.createComputePipelineAsync({ label: "cs_morton_aabb", layout, compute: { module: mod, entryPoint: "cs_morton_aabb" } }),
      dev.createComputePipelineAsync({ label: "cs_broadphase_clash", layout, compute: { module: mod, entryPoint: "cs_broadphase_clash" } }),
    ]);

    _uniformBuf = dev.createBuffer({ size: 80, usage: BUF_UNIFORM | BUF_COPY_DST });
    _cellHeadBuf = dev.createBuffer({ size: GRID_CELLS * 4, usage: BUF_STORAGE });
    _largeElemsBuf = dev.createBuffer({ size: MAX_LARGE * 4, usage: BUF_STORAGE });
    _hitsBuf = dev.createBuffer({ size: MAX_HITS * 16, usage: BUF_STORAGE | BUF_COPY_SRC });
    _countersBuf = dev.createBuffer({ size: 32, usage: BUF_STORAGE | BUF_COPY_SRC });
    _countersReadBuf = dev.createBuffer({ size: 32, usage: BUF_COPY_DST | BUF_MAP_READ });
    _hitsReadBuf = dev.createBuffer({ size: MAX_HITS * 16, usage: BUF_COPY_DST | BUF_MAP_READ });

    return { ok: true, backend: "WebGPU Compute LBVH", maxElems: MAX_ELEMS, gridCells: GRID_CELLS };
  }

  function _ensureCapacity(elemCount) {
    const dev = _device;
    const BUF_STORAGE = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.STORAGE : 0x0080;
    const BUF_COPY_DST = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.COPY_DST : 0x0008;
    const neededElems = Math.max(1024, Math.min(MAX_ELEMS, elemCount));
    if (_elemBuf && _allocatedElems >= neededElems && _bindGroup) return;
    _destroyDynamicBuffers();
    let cap = 4096;
    while (cap < neededElems && cap < MAX_ELEMS) cap = Math.min(MAX_ELEMS, cap * 2);
    const maxNodes = cap * 8;
    _elemBuf = dev.createBuffer({ size: cap * 32, usage: BUF_STORAGE | BUF_COPY_DST });
    _mortonBuf = dev.createBuffer({ size: cap * 16, usage: BUF_STORAGE });
    _nodePoolBuf = dev.createBuffer({ size: maxNodes * 8, usage: BUF_STORAGE });
    _allocatedElems = cap;
    _allocatedNodes = maxNodes;
    _bindGroup = dev.createBindGroup({
      layout: _bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: _uniformBuf } },
        { binding: 1, resource: { buffer: _elemBuf } },
        { binding: 2, resource: { buffer: _mortonBuf } },
        { binding: 3, resource: { buffer: _cellHeadBuf } },
        { binding: 4, resource: { buffer: _nodePoolBuf } },
        { binding: 5, resource: { buffer: _largeElemsBuf } },
        { binding: 6, resource: { buffer: _hitsBuf } },
        { binding: 7, resource: { buffer: _countersBuf } },
      ],
    });
  }

  function runGpuClashBench(elemCount, elemsOrSynthetic = null, ruleMatrix = null) {
    const exec = async () => {
      const wallStart = performance.now();
      let aabbs;
      let count;
      if (elemsOrSynthetic && elemsOrSynthetic !== "synthetic" &&
          (Array.isArray(elemsOrSynthetic) || elemsOrSynthetic instanceof Float32Array)) {
        const packed = packElementsToAabbs(elemsOrSynthetic);
        aabbs = packed.aabbs;
        count = Number.isFinite(Number(elemCount)) && Number(elemCount) > 0
          ? Math.min(packed.count, Number(elemCount) | 0)
          : packed.count;
      } else {
        count = Math.max(1, Math.min(MAX_ELEMS, (Number(elemCount) | 0) || 10000));
        aabbs = buildSyntheticAabbs(count);
      }

      const ruleCfg = _resolveRuleConfig(ruleMatrix);
      if (count <= 0) {
        return {
          elemCount: 0,
          pairsTested: 0,
          rawHits: [],
          rawHitCount: 0,
          clusters: [],
          gpuMs: 0,
          totalMs: performance.now() - wallStart,
          throughputMElemsPerSec: 0,
          mortonStats: { bits: 30, gridDims: [GRID_NX, GRID_NY, GRID_NZ], nodesUsed: 0, largeElems: 0 },
          backend: _device ? "WebGPU Compute LBVH" : "CPU Spatial-Grid Fallback",
        };
      }

      if (!_device && typeof globalThis !== "undefined" && globalThis.flintWebGPUDevice) {
        await init(globalThis.flintWebGPUDevice);
      }
      if (!_device || !_clearPipeline || !_mortonPipeline || !_clashPipeline) {
        return _runCpuSpatialGridFallback(aabbs, count, ruleCfg);
      }

      _ensureCapacity(count);
      const bounds = _computeSceneBounds(aabbs, count);
      const clrM = ruleCfg.clearanceMm * 0.001;

      _uniformF32[0] = bounds.minX;
      _uniformF32[1] = bounds.minY;
      _uniformF32[2] = bounds.minZ;
      _uniformF32[3] = clrM;
      _uniformF32[4] = 1.0 / bounds.ex;
      _uniformF32[5] = 1.0 / bounds.ey;
      _uniformF32[6] = 1.0 / bounds.ez;
      _uniformF32[7] = 0.0;
      _uniformU32[8] = GRID_NX;
      _uniformU32[9] = GRID_NY;
      _uniformU32[10] = GRID_NZ;
      _uniformU32[11] = count >>> 0;
      _uniformU32[12] = _allocatedNodes >>> 0;
      _uniformU32[13] = MAX_LARGE >>> 0;
      _uniformU32[14] = MAX_HITS >>> 0;
      _uniformU32[15] = MAX_CELL_WALK >>> 0;
      _uniformU32[16] = ruleCfg.lo >>> 0;
      _uniformU32[17] = ruleCfg.hi >>> 0;
      _uniformU32[18] = 0;
      _uniformU32[19] = 0;

      const gpuStart = performance.now();
      _device.queue.writeBuffer(_uniformBuf, 0, _uniformScratch);
      _device.queue.writeBuffer(_elemBuf, 0, aabbs.buffer, aabbs.byteOffset, count * 32);

      const encoder = _device.createCommandEncoder({ label: "flint-bim-lbvh-clash" });

      // Pass 0: Clear spatial cell heads & atomic counters
      const p0 = encoder.beginComputePass({ label: "cs_clear_grid" });
      p0.setPipeline(_clearPipeline);
      p0.setBindGroup(0, _bindGroup);
      p0.dispatchWorkgroups(Math.ceil(GRID_CELLS / 64), 1, 1);
      p0.end();

      // Pass 1: 30-bit Morton code + spatial AABB grid insertion
      const wgElems = Math.ceil(count / 64);
      const p1 = encoder.beginComputePass({ label: "cs_morton_aabb" });
      p1.setPipeline(_mortonPipeline);
      p1.setBindGroup(0, _bindGroup);
      p1.dispatchWorkgroups(wgElems, 1, 1);
      p1.end();

      // Pass 2: Parallel broad-phase clash detection with rule matrix & atomic hit output
      const p2 = encoder.beginComputePass({ label: "cs_broadphase_clash" });
      p2.setPipeline(_clashPipeline);
      p2.setBindGroup(0, _bindGroup);
      p2.dispatchWorkgroups(wgElems, 1, 1);
      p2.end();

      encoder.copyBufferToBuffer(_countersBuf, 0, _countersReadBuf, 0, 32);
      _device.queue.submit([encoder.finish()]);

      const mapRead = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
      await _countersReadBuf.mapAsync(mapRead, 0, 32);
      const cView = new Uint32Array(_countersReadBuf.getMappedRange(0, 32));
      const rawHitTotal = cView[0] >>> 0;
      const pairsTested = cView[1] >>> 0;
      const nodesUsed = cView[2] >>> 0;
      const largeElems = cView[3] >>> 0;
      const mortonMin = cView[4] >>> 0;
      const mortonMax = cView[5] >>> 0;
      _countersReadBuf.unmap();

      const readHitCount = Math.min(rawHitTotal, MAX_HITS);
      const rawHits = new Array(readHitCount);
      if (readHitCount > 0) {
        const readBytes = readHitCount * 16;
        const copyEnc = _device.createCommandEncoder({ label: "flint-bim-clash-readback" });
        copyEnc.copyBufferToBuffer(_hitsBuf, 0, _hitsReadBuf, 0, readBytes);
        _device.queue.submit([copyEnc.finish()]);
        await _hitsReadBuf.mapAsync(mapRead, 0, readBytes);
        const mapped = _hitsReadBuf.getMappedRange(0, readBytes);
        const u32 = new Uint32Array(mapped);
        const f32 = new Float32Array(mapped);
        for (let i = 0; i < readHitCount; i++) {
          const base = i * 4;
          const gapMm = f32[base + 3];
          rawHits[i] = {
            elemA: u32[base + 0] >>> 0,
            elemB: u32[base + 1] >>> 0,
            overlapVol: f32[base + 2],
            gapMm,
            severity: gapMm < 0 ? 2 : 1,
          };
        }
        _hitsReadBuf.unmap();
      }
      const gpuMs = Math.max(0.01, performance.now() - gpuStart);
      const clusters = _clusterClashHits(rawHits, aabbs);
      const totalMs = Math.max(0.01, performance.now() - wallStart);
      return {
        elemCount: count,
        pairsTested,
        rawHits,
        rawHitCount: rawHitTotal,
        clusters,
        gpuMs,
        totalMs,
        throughputMElemsPerSec: (count / 1e6) / (gpuMs / 1000.0),
        mortonStats: {
          bits: 30,
          gridDims: [GRID_NX, GRID_NY, GRID_NZ],
          nodesUsed,
          largeElems,
          mortonMin,
          mortonMax,
        },
        backend: "WebGPU Compute LBVH",
      };
    };

    const next = _runChain.then(exec, exec);
    _runChain = next.catch(() => {});
    return next;
  }

  // R6: Procedural GIS City-Block Context Footprints + Elevation Contour Ribbons around the BIM Site
  function createGisSiteContextMesh(originEastings = 542100.0, originNorthings = 4182400.0) {
    const e0 = Number(originEastings) || 542100.0;
    const n0 = Number(originNorthings) || 4182400.0;

    function hash2(ix, iz) {
      const h1 = Math.sin(ix * 127.1 + iz * 311.7 + e0 * 0.0013 + n0 * 0.0007) * 43758.5453;
      return h1 - Math.floor(h1);
    }

    function createMeshBuilder() {
      const pos = [];
      const nrm = [];
      const uv = [];
      const col = [];
      const idx = [];
      function pushQuad(a, b, c, d, n, rgba) {
        const base = pos.length / 3;
        pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2]);
        nrm.push(n[0], n[1], n[2], n[0], n[1], n[2], n[0], n[1], n[2], n[0], n[1], n[2]);
        uv.push(0, 0, 1, 0, 1, 1, 0, 1);
        for (let k = 0; k < 4; k++) col.push(rgba[0], rgba[1], rgba[2], rgba[3]);
        idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
      }
      function pushBox(x0, y0, z0, x1, y1, z1, wallRgba, roofRgba) {
        // +Y roof
        pushQuad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [0, 1, 0], roofRgba);
        // +Z front
        pushQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], wallRgba);
        // -Z back
        pushQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], wallRgba);
        // +X right
        pushQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], wallRgba);
        // -X left
        pushQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], wallRgba);
      }
      function finalize() {
        return {
          source: {
            positions: new Float32Array(pos),
            normals: new Float32Array(nrm),
            uvs: new Float32Array(uv),
            colors: new Float32Array(col),
            indices: new Uint32Array(idx),
          },
          topologyRevision: 1,
          uploadRevision: 1,
        };
      }
      return { pos, nrm, uv, col, idx, pushQuad, pushBox, finalize };
    }

    const bld = createMeshBuilder();
    const cnt = createMeshBuilder();
    const combined = createMeshBuilder();

    function addBoxBoth(x0, y0, z0, x1, y1, z1, wallRgba, roofRgba) {
      bld.pushBox(x0, y0, z0, x1, y1, z1, wallRgba, roofRgba);
      combined.pushBox(x0, y0, z0, x1, y1, z1, wallRgba, roofRgba);
    }
    function addQuadContour(a, b, c, d, n, rgba) {
      cnt.pushQuad(a, b, c, d, n, rgba);
      combined.pushQuad(a, b, c, d, n, rgba);
    }

    // 1. Surrounding urban GIS city-block massing footprints (leaving central [-24..24] x [-20..20] BIM site clear)
    let blockCount = 0;
    const gridRange = 3;
    const cellStep = 28.0;
    for (let gx = -gridRange; gx <= gridRange; gx++) {
      for (let gz = -gridRange; gz <= gridRange; gz++) {
        if (Math.abs(gx) <= 0 && Math.abs(gz) <= 0) continue; // central BIM parcel
        const cx = gx * cellStep;
        const cz = gz * cellStep;
        // Skip parcels overlapping the immediate BIM building pad
        if (Math.abs(cx) < 25.0 && Math.abs(cz) < 22.0) continue;
        const r1 = hash2(gx, gz);
        const r2 = hash2(gx + 17, gz - 11);
        const r3 = hash2(gx - 23, gz + 31);
        if (r1 < 0.14) continue; // urban park / plaza gap

        const halfW = 5.5 + r2 * 5.2;
        const halfD = 5.2 + r3 * 4.8;
        const dist = Math.hypot(cx, cz);
        const height = Math.max(4.5, (6.0 + r1 * 18.0) * (1.15 - Math.min(0.45, dist / 220.0)));
        const baseY = -0.05;
        const shade = 0.24 + r2 * 0.10;
        const wallCol = [shade, shade + 0.03, shade + 0.07, 1.0];
        const roofCol = [shade + 0.06, shade + 0.09, shade + 0.13, 1.0];

        addBoxBoth(cx - halfW, baseY, cz - halfD, cx + halfW, height, cz + halfD, wallCol, roofCol);
        // Architectural penthouse setback on taller urban blocks
        if (height > 12.5 && r3 > 0.42) {
          const pw = halfW * 0.58;
          const pd = halfD * 0.58;
          addBoxBoth(cx - pw, height, cz - pd, cx + pw, height + 3.2 + r1 * 2.4, cz + pd,
            [shade + 0.03, shade + 0.06, shade + 0.10, 1.0],
            [shade + 0.09, shade + 0.12, shade + 0.16, 1.0]);
        }
        blockCount++;
      }
    }

    // 2. Topographic GIS Elevation Contour Ribbons around the BIM site perimeter
    const contourLevels = 6;
    const segments = 72;
    const ribbonHalfW = 0.26;
    for (let lv = 0; lv < contourLevels; lv++) {
      const baseR = 26.0 + lv * 14.5;
      const elevY = 0.03 + lv * 0.22;
      const isMajor = (lv % 2) === 0;
      const cCol = isMajor
        ? [0.22, 0.72, 0.86, 1.0]
        : [0.16, 0.46, 0.58, 1.0];
      const halfW = isMajor ? ribbonHalfW * 1.35 : ribbonHalfW;
      const phaseA = (e0 % 360) * 0.017453 + lv * 0.65;
      const phaseB = (n0 % 360) * 0.017453 - lv * 0.42;

      const ringPoint = (s) => {
        const ang = (s / segments) * Math.PI * 2.0;
        const undulation = Math.sin(ang * 3.0 + phaseA) * (2.6 + lv * 0.5)
                         + Math.cos(ang * 5.0 + phaseB) * 1.4;
        const r = baseR + undulation;
        return [Math.cos(ang) * r, Math.sin(ang) * r];
      };

      for (let s = 0; s < segments; s++) {
        const p0 = ringPoint(s);
        const p1 = ringPoint(s + 1);
        const dx = p1[0] - p0[0];
        const dz = p1[1] - p0[1];
        const len = Math.hypot(dx, dz) || 1.0;
        const nx = -dz / len;
        const nz = dx / len;
        addQuadContour(
          [p0[0] - nx * halfW, elevY, p0[1] - nz * halfW],
          [p0[0] + nx * halfW, elevY, p0[1] + nz * halfW],
          [p1[0] + nx * halfW, elevY, p1[1] + nz * halfW],
          [p1[0] - nx * halfW, elevY, p1[1] - nz * halfW],
          [0, 1, 0],
          cCol,
        );
      }
    }

    const combinedMesh = combined.finalize();
    const buildingsMesh = bld.finalize();
    const contoursMesh = cnt.finalize();
    return {
      ...combinedMesh,
      buildingsMesh,
      contoursMesh,
      meta: {
        originEastings: e0,
        originNorthings: n0,
        blockCount,
        contourLevels,
        vertexCount: combinedMesh.source.positions.length / 3,
        triangleCount: combinedMesh.source.indices.length / 3,
      },
    };
  }

  const api = {
    init,
    runGpuClashBench,
    createGisSiteContextMesh,
    buildSyntheticAabbs,
    packElementsToAabbs,
    dispose,
    DEFAULT_CLASH_RULE_MATRIX,
    DISCIPLINE_NAMES,
    WGSL_SOURCE: FLINT_BIM_CLASH_WGSL,
    isInitialized: () => Boolean(_device && _clearPipeline && _mortonPipeline && _clashPipeline),
  };

  if (typeof window !== "undefined") {
    window.FlintBimGpuCompute = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimGpuCompute = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);

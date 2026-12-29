/**
 * Flint Progressive WebGPU Path Tracer — Showcase Scenes & GPU Primitive Packer
 *
 * Zero external dependencies. Exposes `window.FlintPTScenes` in browsers and
 * `module.exports` in Node.js.
 *
 * Exact GPU storage buffer layout (`array<Prim>` — 80 bytes = 20 f32 = 5 x vec4<f32>):
 *   vec4 #0 (type_mat)     : [prim_type, mat_type, flag, ior]
 *   vec4 #1 (p0)           : Sphere -> [cx, cy, cz, radius]
 *                            Box/Prism/Cyl -> [cx, cy, cz, yaw_radians]
 *   vec4 #2 (p1)           : Sphere -> [abs_r, abs_g, abs_b, 0.0]
 *                            Box/Prism -> [hx, hy, hz, 0.0]
 *                            Cylinder -> [radius, half_height, 0.0, 0.0]
 *   vec4 #3 (albedo_rough) : [albedo_r, albedo_g, albedo_b, roughness]
 *   vec4 #4 (emissive_disp): [emissive_r, emissive_g, emissive_b, dispersion]
 */
(function (root) {
  'use strict';

  var FLOATS_PER_PRIM = 20;
  var BYTES_PER_PRIM = 80;

  var PRIM_TYPE = Object.freeze({
    SPHERE: 0.0,
    BOX: 1.0,
    PRISM: 2.0,
    CYLINDER: 3.0,
  });

  var MAT_TYPE = Object.freeze({
    DIFFUSE: 0.0,
    METAL: 1.0,
    GLASS: 2.0,
    CLEARCOAT: 3.0,
    EMISSIVE: 4.0,
  });

  // ---------------------------------------------------------------------------
  // Vector & Math Utilities
  // ---------------------------------------------------------------------------

  function normalize3(v) {
    var x = Number(v[0]) || 0.0;
    var y = Number(v[1]) || 0.0;
    var z = Number(v[2]) || 0.0;
    var len = Math.hypot(x, y, z);
    if (len < 1e-8) {
      return [0.0, -1.0, 0.0];
    }
    return [x / len, y / len, z / len];
  }

  function dirFromTo(from, to) {
    return normalize3([
      to[0] - from[0],
      to[1] - from[1],
      to[2] - from[2],
    ]);
  }

  function dist3(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  function cosDeg(deg) {
    return Math.cos((deg * Math.PI) / 180.0);
  }

  function clamp01(x) {
    return x < 0.0 ? 0.0 : x > 1.0 ? 1.0 : x;
  }

  // ---------------------------------------------------------------------------
  // Primitive Constructors
  // ---------------------------------------------------------------------------

  function makeSphere(opts) {
    return {
      name: opts.name || 'sphere',
      primType: PRIM_TYPE.SPHERE,
      matType: opts.matType !== undefined ? opts.matType : MAT_TYPE.DIFFUSE,
      flag: opts.flag || 0.0,
      ior: opts.ior !== undefined ? opts.ior : (opts.matType === MAT_TYPE.GLASS ? 1.52 : 1.5),
      center: [opts.center[0], opts.center[1], opts.center[2]],
      radius: opts.radius,
      absorption: opts.absorption
        ? [opts.absorption[0], opts.absorption[1], opts.absorption[2]]
        : [0.0, 0.0, 0.0],
      albedo: opts.albedo ? [opts.albedo[0], opts.albedo[1], opts.albedo[2]] : [0.8, 0.8, 0.8],
      roughness: opts.roughness !== undefined ? opts.roughness : 0.5,
      emissive: opts.emissive ? [opts.emissive[0], opts.emissive[1], opts.emissive[2]] : [0.0, 0.0, 0.0],
      dispersion: opts.dispersion || 0.0,
    };
  }

  function makeBox(opts) {
    return {
      name: opts.name || 'box',
      primType: PRIM_TYPE.BOX,
      matType: opts.matType !== undefined ? opts.matType : MAT_TYPE.DIFFUSE,
      flag: opts.flag || 0.0,
      ior: opts.ior !== undefined ? opts.ior : (opts.matType === MAT_TYPE.GLASS ? 1.52 : 1.5),
      center: [opts.center[0], opts.center[1], opts.center[2]],
      yaw: opts.yaw || 0.0,
      halfExtents: [opts.halfExtents[0], opts.halfExtents[1], opts.halfExtents[2]],
      albedo: opts.albedo ? [opts.albedo[0], opts.albedo[1], opts.albedo[2]] : [0.8, 0.8, 0.8],
      roughness: opts.roughness !== undefined ? opts.roughness : 0.7,
      emissive: opts.emissive ? [opts.emissive[0], opts.emissive[1], opts.emissive[2]] : [0.0, 0.0, 0.0],
      dispersion: opts.dispersion || 0.0,
    };
  }

  function makePrism(opts) {
    return {
      name: opts.name || 'prism',
      primType: PRIM_TYPE.PRISM,
      matType: opts.matType !== undefined ? opts.matType : MAT_TYPE.GLASS,
      flag: opts.flag || 0.0,
      ior: opts.ior !== undefined ? opts.ior : 1.58,
      center: [opts.center[0], opts.center[1], opts.center[2]],
      yaw: opts.yaw || 0.0,
      halfExtents: [opts.halfExtents[0], opts.halfExtents[1], opts.halfExtents[2]],
      albedo: opts.albedo ? [opts.albedo[0], opts.albedo[1], opts.albedo[2]] : [0.99, 0.995, 1.0],
      roughness: opts.roughness !== undefined ? opts.roughness : 0.005,
      emissive: opts.emissive ? [opts.emissive[0], opts.emissive[1], opts.emissive[2]] : [0.0, 0.0, 0.0],
      dispersion: opts.dispersion !== undefined ? opts.dispersion : 0.85,
    };
  }

  function makeCylinder(opts) {
    return {
      name: opts.name || 'cylinder',
      primType: PRIM_TYPE.CYLINDER,
      matType: opts.matType !== undefined ? opts.matType : MAT_TYPE.METAL,
      flag: opts.flag || 0.0,
      ior: opts.ior !== undefined ? opts.ior : 1.5,
      center: [opts.center[0], opts.center[1], opts.center[2]],
      yaw: opts.yaw || 0.0,
      radius: opts.radius,
      halfHeight: opts.halfHeight,
      albedo: opts.albedo ? [opts.albedo[0], opts.albedo[1], opts.albedo[2]] : [0.85, 0.85, 0.85],
      roughness: opts.roughness !== undefined ? opts.roughness : 0.2,
      emissive: opts.emissive ? [opts.emissive[0], opts.emissive[1], opts.emissive[2]] : [0.0, 0.0, 0.0],
      dispersion: opts.dispersion || 0.0,
    };
  }

  // ---------------------------------------------------------------------------
  // GPU Packing Helper (80 B / 20 f32 per primitive, >= 80 B guaranteed)
  // ---------------------------------------------------------------------------

  function packScenePrimitives(prims) {
    var list = Array.isArray(prims) ? prims : [];
    var primCount = list.length;
    var allocCount = Math.max(1, primCount);
    var primFloatArray = new Float32Array(allocCount * FLOATS_PER_PRIM);

    if (primCount === 0) {
      // Degenerate dummy primitive so WebGPU storage buffer size >= 80 B.
      primFloatArray[5] = -1e6;
      return {
        primFloatArray: primFloatArray,
        primCount: 0,
      };
    }

    for (var i = 0; i < primCount; i++) {
      var p = list[i];
      var o = i * FLOATS_PER_PRIM;

      var primType = p.primType !== undefined ? p.primType : (p.typeMat ? p.typeMat[0] : 0.0);
      var matType = p.matType !== undefined ? p.matType : (p.typeMat ? p.typeMat[1] : 0.0);
      var flag = p.flag !== undefined ? p.flag : (p.typeMat ? p.typeMat[2] : 0.0);
      var ior = p.ior !== undefined ? p.ior : (p.typeMat ? p.typeMat[3] : 1.5);

      // vec4 #0: type_mat
      primFloatArray[o + 0] = primType;
      primFloatArray[o + 1] = matType;
      primFloatArray[o + 2] = flag;
      primFloatArray[o + 3] = ior;

      // vec4 #1 (p0) & vec4 #2 (p1)
      if (p.p0 && p.p1) {
        primFloatArray[o + 4] = p.p0[0];
        primFloatArray[o + 5] = p.p0[1];
        primFloatArray[o + 6] = p.p0[2];
        primFloatArray[o + 7] = p.p0[3];
        primFloatArray[o + 8] = p.p1[0];
        primFloatArray[o + 9] = p.p1[1];
        primFloatArray[o + 10] = p.p1[2];
        primFloatArray[o + 11] = p.p1[3];
      } else {
        var c = p.center || [0.0, 0.0, 0.0];
        primFloatArray[o + 4] = c[0];
        primFloatArray[o + 5] = c[1];
        primFloatArray[o + 6] = c[2];

        if (primType === PRIM_TYPE.SPHERE) {
          var abs = p.absorption || [0.0, 0.0, 0.0];
          primFloatArray[o + 7] = p.radius !== undefined ? p.radius : 0.5;
          primFloatArray[o + 8] = abs[0];
          primFloatArray[o + 9] = abs[1];
          primFloatArray[o + 10] = abs[2];
          primFloatArray[o + 11] = 0.0;
        } else if (primType === PRIM_TYPE.CYLINDER) {
          primFloatArray[o + 7] = p.yaw || 0.0;
          primFloatArray[o + 8] = p.radius !== undefined ? p.radius : 0.3;
          primFloatArray[o + 9] = p.halfHeight !== undefined ? p.halfHeight : 1.0;
          primFloatArray[o + 10] = 0.0;
          primFloatArray[o + 11] = 0.0;
        } else {
          // Box (1.0) or Prism (2.0)
          var he = p.halfExtents || [0.5, 0.5, 0.5];
          primFloatArray[o + 7] = p.yaw || 0.0;
          primFloatArray[o + 8] = he[0];
          primFloatArray[o + 9] = he[1];
          primFloatArray[o + 10] = he[2];
          primFloatArray[o + 11] = 0.0;
        }
      }

      // vec4 #3: albedo_rough
      var albedo = p.albedo || (p.albedoRough ? p.albedoRough : [0.8, 0.8, 0.8]);
      var roughness = p.roughness !== undefined ? p.roughness : (p.albedoRough ? p.albedoRough[3] : 0.5);
      primFloatArray[o + 12] = albedo[0];
      primFloatArray[o + 13] = albedo[1];
      primFloatArray[o + 14] = albedo[2];
      primFloatArray[o + 15] = clamp01(roughness);

      // vec4 #4: emissive_disp
      var emissive = p.emissive || (p.emissiveDisp ? p.emissiveDisp : [0.0, 0.0, 0.0]);
      var dispersion = p.dispersion !== undefined ? p.dispersion : (p.emissiveDisp ? p.emissiveDisp[3] : 0.0);
      primFloatArray[o + 16] = emissive[0];
      primFloatArray[o + 17] = emissive[1];
      primFloatArray[o + 18] = emissive[2];
      primFloatArray[o + 19] = clamp01(dispersion);
    }

    return {
      primFloatArray: primFloatArray,
      primCount: primCount,
    };
  }

  // ---------------------------------------------------------------------------
  // 5 Showcase Scene Builders
  // ---------------------------------------------------------------------------

  function buildVolumetricCausticsScene() {
    var spotPos = [-4.45, 2.45, -0.30];
    var heroCenter = [-1.20, 1.15, 0.0];
    var spotDir = dirFromTo(spotPos, heroCenter);

    var camPos = [0.15, 1.60, 4.75];
    var camTarget = [-0.08, 0.92, -0.10];
    var focusDist = dist3(camPos, [-0.65, 1.00, 0.0]);

    var prims = [
      // Dark matte studio chamber
      makeBox({
        name: 'studio_floor',
        center: [0.0, -0.25, 0.0],
        halfExtents: [8.0, 0.25, 8.0],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.16, 0.17, 0.20],
        roughness: 0.72,
      }),
      makeBox({
        name: 'studio_back_wall',
        center: [0.0, 3.2, -4.75],
        halfExtents: [8.0, 3.5, 0.25],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.06, 0.07, 0.09],
        roughness: 0.90,
      }),
      makeBox({
        name: 'studio_left_wall',
        center: [-5.75, 3.2, 0.0],
        halfExtents: [0.25, 3.5, 6.0],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.05, 0.06, 0.08],
        roughness: 0.92,
      }),
      makeBox({
        name: 'studio_right_wall',
        center: [5.75, 3.2, 0.0],
        halfExtents: [0.25, 3.5, 6.0],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.05, 0.06, 0.08],
        roughness: 0.92,
      }),
      makeBox({
        name: 'studio_ceiling',
        center: [0.0, 5.25, 0.0],
        halfExtents: [8.0, 0.25, 8.0],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.04, 0.045, 0.06],
        roughness: 0.95,
      }),

      // Minimal dark plinth directly beneath hero glass sphere (tangent at y = 0.23)
      makeCylinder({
        name: 'hero_glass_plinth',
        center: [-1.20, 0.115, 0.0],
        radius: 0.42,
        halfHeight: 0.115,
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.09, 0.10, 0.13],
        roughness: 0.22,
        ior: 1.5,
      }),

      // Left Hero: Crystal-Clear Glass Sphere (primary caustic refractor!)
      makeSphere({
        name: 'hero_glass_sphere',
        center: heroCenter,
        radius: 0.92,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.52,
        dispersion: 0.45,
        albedo: [0.99, 0.995, 1.0],
        roughness: 0.005,
        absorption: [0.008, 0.004, 0.002],
      }),

      // Center/Right Accent: Polished 18k Gold Sphere
      makeSphere({
        name: 'gold_sphere',
        center: [1.25, 0.65, -0.35],
        radius: 0.65,
        matType: MAT_TYPE.METAL,
        albedo: [0.98, 0.78, 0.32],
        roughness: 0.08,
      }),

      // Foreground Accent: Emerald-Tinted Crystal Glass Sphere (secondary caustic refractor!)
      makeSphere({
        name: 'emerald_glass_sphere',
        center: [0.25, 0.42, 1.05],
        radius: 0.42,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.65,
        dispersion: 0.6,
        albedo: [0.94, 1.0, 0.96],
        roughness: 0.008,
        absorption: [0.42, 0.05, 0.24],
      }),

      // Warm matte architectural pedestal box + glossy terracotta orb accent
      makeBox({
        name: 'warm_pedestal_box',
        center: [1.75, 0.45, -1.85],
        halfExtents: [0.72, 0.45, 0.55],
        yaw: -0.28,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.62, 0.52, 0.44],
        roughness: 0.82,
      }),
      makeSphere({
        name: 'pedestal_clearcoat_orb',
        center: [1.75, 1.18, -1.85],
        radius: 0.28,
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.72, 0.24, 0.10],
        roughness: 0.12,
        ior: 1.5,
      }),

      // Architectural background framing column + subtle cool studio rim strip
      makeCylinder({
        name: 'studio_rear_column',
        center: [-2.85, 1.80, -3.25],
        radius: 0.34,
        halfHeight: 1.80,
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.09, 0.10, 0.13],
        roughness: 0.32,
        ior: 1.48,
      }),
      makeBox({
        name: 'cool_rim_fill_strip',
        center: [4.65, 2.75, -3.85],
        halfExtents: [0.08, 0.95, 0.26],
        yaw: -0.48,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [0.72, 0.86, 1.0],
        roughness: 0.2,
        emissive: [2.2, 3.0, 4.4],
      }),
    ];

    var packed = packScenePrimitives(prims);

    return {
      id: 'volumetric_caustics',
      title: '01 · Glass-Sphere Fog Caustics',
      subtitle: 'Focused spotlight refracting through crystal glass into Henyey-Greenstein fog caustics & 18k gold reflections',
      camera: {
        pos: camPos,
        target: camTarget,
        fovDeg: 42.0,
        aperture: 0.012,
        focusDist: focusDist,
      },
      env: {
        skyMode: 0,
        sunDir: normalize3([-spotDir[0], -spotDir[1], -spotDir[2]]),
        sunColor: [1.0, 0.95, 0.88],
        sunIntensity: 0.0,
        skyZenith: [0.02, 0.028, 0.045],
        skyHorizon: [0.035, 0.045, 0.065],
        fogDensity: 0.18,
        fogG: 0.70,
        fogColor: [0.88, 0.93, 1.0],
        fogBoundsMin: [-5.4, 0.0, -4.5],
        fogBoundsMax: [5.4, 4.8, 4.5],
        causticBoost: 2.4,
        exposure: 1.45,
      },
      light: {
        pos: spotPos,
        dir: spotDir,
        radius: 0.14,
        cosOuter: cosDeg(28.0),
        cosInner: cosDeg(17.0),
        color: [1.0, 0.96, 0.90],
        intensity: 95.0,
      },
      prims: prims,
      primFloatArray: packed.primFloatArray,
      primCount: packed.primCount,
    };
  }

  function buildCornellGiScene() {
    var camPos = [0.0, 2.05, 5.45];
    var camTarget = [0.0, 1.80, -0.50];
    var focusDist = dist3(camPos, [-0.25, 0.90, 0.35]);

    var prims = [
      // Enclosed Cornell Box: x in [-2.5, 2.5], y in [0, 4.2], z in [-2.5, 2.5]
      makeBox({
        name: 'cornell_floor',
        center: [0.0, -0.15, 0.0],
        halfExtents: [2.65, 0.15, 2.65],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.76, 0.73, 0.68],
        roughness: 0.88,
      }),
      makeBox({
        name: 'cornell_ceiling',
        center: [0.0, 4.35, 0.0],
        halfExtents: [2.65, 0.15, 2.65],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.76, 0.73, 0.68],
        roughness: 0.90,
      }),
      makeBox({
        name: 'cornell_back_wall',
        center: [0.0, 2.10, -2.65],
        halfExtents: [2.65, 2.25, 0.15],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.76, 0.73, 0.68],
        roughness: 0.88,
      }),
      makeBox({
        name: 'cornell_left_crimson_wall',
        center: [-2.65, 2.10, 0.0],
        halfExtents: [0.15, 2.25, 2.65],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.72, 0.08, 0.07],
        roughness: 0.86,
      }),
      makeBox({
        name: 'cornell_right_emerald_wall',
        center: [2.65, 2.10, 0.0],
        halfExtents: [0.15, 2.25, 2.65],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.09, 0.62, 0.14],
        roughness: 0.86,
      }),
      makeBox({
        name: 'cornell_ceiling_area_light',
        center: [0.0, 4.16, -0.10],
        halfExtents: [0.85, 0.04, 0.85],
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.95, 0.88],
        roughness: 0.2,
        emissive: [14.0, 12.5, 10.5],
      }),

      // Tall rotated matte ivory box (left-back)
      makeBox({
        name: 'tall_ivory_box',
        center: [-1.05, 1.15, -1.05],
        halfExtents: [0.58, 1.15, 0.58],
        yaw: 0.34,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.78, 0.75, 0.70],
        roughness: 0.82,
      }),

      // Tall mirror-chrome cylinder monolith (right-back)
      makeCylinder({
        name: 'mirror_chrome_monolith',
        center: [1.18, 1.35, -1.05],
        radius: 0.42,
        halfHeight: 1.35,
        matType: MAT_TYPE.METAL,
        albedo: [0.96, 0.97, 0.99],
        roughness: 0.02,
      }),

      // Large crystal glass sphere casting a bright floor caustic
      makeSphere({
        name: 'cornell_glass_sphere',
        center: [-0.62, 0.72, 0.48],
        radius: 0.72,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.52,
        dispersion: 0.25,
        albedo: [0.99, 0.995, 1.0],
        roughness: 0.005,
        absorption: [0.005, 0.003, 0.002],
      }),

      // Brushed gold sphere
      makeSphere({
        name: 'cornell_gold_sphere',
        center: [0.85, 0.52, 0.58],
        radius: 0.52,
        matType: MAT_TYPE.METAL,
        albedo: [0.96, 0.76, 0.30],
        roughness: 0.16,
      }),

      // Crimson clearcoat glossy sphere (front-center)
      makeSphere({
        name: 'cornell_crimson_clearcoat_sphere',
        center: [0.12, 0.34, 1.30],
        radius: 0.34,
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.78, 0.09, 0.12],
        roughness: 0.08,
        ior: 1.52,
      }),
    ];

    var packed = packScenePrimitives(prims);

    return {
      id: 'cornell_gi',
      title: '02 · Cornell Box GI + Glass & Mirror',
      subtitle: 'Enclosed multi-bounce color bleeding with mirror chrome monolith, brushed gold, clearcoat & glass floor caustics',
      camera: {
        pos: camPos,
        target: camTarget,
        fovDeg: 42.0,
        aperture: 0.0,
        focusDist: focusDist,
      },
      env: {
        skyMode: 0,
        sunDir: [0.0, 1.0, 0.0],
        sunColor: [1.0, 0.94, 0.85],
        sunIntensity: 0.0,
        skyZenith: [0.0, 0.0, 0.0],
        skyHorizon: [0.0, 0.0, 0.0],
        fogDensity: 0.0,
        fogG: 0.0,
        fogColor: [1.0, 1.0, 1.0],
        fogBoundsMin: [-2.5, 0.0, -2.5],
        fogBoundsMax: [2.5, 4.2, 2.5],
        causticBoost: 1.35,
        exposure: 1.05,
      },
      light: {
        pos: [0.0, 4.10, -0.10],
        dir: [0.0, -1.0, 0.0],
        radius: 0.65,
        cosOuter: cosDeg(78.0),
        cosInner: cosDeg(45.0),
        color: [1.0, 0.90, 0.78],
        intensity: 24.0,
      },
      prims: prims,
      primFloatArray: packed.primFloatArray,
      primCount: packed.primCount,
    };
  }

  function buildDispersionPrismScene() {
    var beamPos = [-3.55, 1.05, 0.34];
    var prismCenter = [-0.95, 0.88, 0.0];
    var beamDir = dirFromTo(beamPos, prismCenter);

    var camPos = [-0.15, 1.85, 4.35];
    var camTarget = [0.15, 0.78, -0.15];
    var focusDist = dist3(camPos, [-0.15, 0.82, 0.15]);

    var prims = [
      // Glossy black obsidian optical lab bench (top at y = 0)
      makeBox({
        name: 'obsidian_optical_bench',
        center: [0.0, -0.20, 0.0],
        halfExtents: [6.5, 0.20, 4.5],
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.03, 0.032, 0.04],
        roughness: 0.06,
        ior: 1.54,
      }),

      // Matte white target screen angled to display the spectral rainbow fan
      makeBox({
        name: 'spectral_target_wall',
        center: [2.65, 1.55, -1.35],
        halfExtents: [1.95, 1.55, 0.12],
        yaw: -0.52,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.88, 0.88, 0.87],
        roughness: 0.92,
      }),

      // Dark matte optical lab backdrop
      makeBox({
        name: 'lab_backdrop_wall',
        center: [0.0, 2.50, -4.20],
        halfExtents: [7.5, 3.0, 0.20],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.025, 0.028, 0.035],
        roughness: 0.95,
      }),

      // Optical collimator stand & emitter housing (left, behind beam origin)
      makeCylinder({
        name: 'collimator_stand',
        center: [-3.95, 0.44, 0.40],
        radius: 0.08,
        halfHeight: 0.44,
        matType: MAT_TYPE.METAL,
        albedo: [0.22, 0.24, 0.28],
        roughness: 0.30,
      }),
      makeCylinder({
        name: 'collimator_housing',
        center: [-3.95, 1.05, 0.40],
        radius: 0.24,
        halfHeight: 0.18,
        matType: MAT_TYPE.METAL,
        albedo: [0.26, 0.28, 0.32],
        roughness: 0.24,
      }),
      makeSphere({
        name: 'collimator_emitter_lens',
        center: [-3.74, 1.05, 0.37],
        radius: 0.085,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 1.0, 1.0],
        roughness: 0.05,
        emissive: [26.0, 26.0, 27.0],
      }),

      // Hero 1: Dispersive Glass Triangular Prism (prim_type = 2, dispersion = 1.0)
      makePrism({
        name: 'dispersive_glass_prism',
        center: prismCenter,
        halfExtents: [0.78, 0.88, 0.72],
        yaw: 0.42,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.58,
        dispersion: 1.0,
        albedo: [0.995, 0.995, 1.0],
        roughness: 0.002,
      }),

      // Hero 2: Crystal Focusing Sphere Lens + precision ring mount
      makeCylinder({
        name: 'lens_ring_mount',
        center: [0.68, 0.05, 0.42],
        radius: 0.30,
        halfHeight: 0.05,
        matType: MAT_TYPE.METAL,
        albedo: [0.18, 0.20, 0.24],
        roughness: 0.25,
      }),
      makeSphere({
        name: 'focusing_sphere_lens',
        center: [0.68, 0.72, 0.42],
        radius: 0.62,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.62,
        dispersion: 0.95,
        albedo: [0.995, 0.998, 1.0],
        roughness: 0.002,
        absorption: [0.004, 0.002, 0.002],
      }),

      // Precision calibration references catching rainbow reflections on obsidian bench
      makeCylinder({
        name: 'titanium_calibration_cylinder',
        center: [-1.85, 0.28, 1.25],
        radius: 0.22,
        halfHeight: 0.28,
        matType: MAT_TYPE.METAL,
        albedo: [0.78, 0.80, 0.84],
        roughness: 0.14,
      }),
      makeSphere({
        name: 'gold_reference_sphere',
        center: [1.55, 0.28, 1.18],
        radius: 0.28,
        matType: MAT_TYPE.METAL,
        albedo: [0.96, 0.78, 0.35],
        roughness: 0.07,
      }),
    ];

    var packed = packScenePrimitives(prims);

    return {
      id: 'dispersion_prism',
      title: '03 · Spectral Dispersion Prism & Optical Lens',
      subtitle: 'Collimated white beam splitting through Cauchy-dispersive glass prism & focusing lens into RGB rainbow caustics',
      camera: {
        pos: camPos,
        target: camTarget,
        fovDeg: 40.0,
        aperture: 0.012,
        focusDist: focusDist,
      },
      env: {
        skyMode: 0,
        sunDir: normalize3([-beamDir[0], -beamDir[1], -beamDir[2]]),
        sunColor: [1.0, 1.0, 1.0],
        sunIntensity: 0.0,
        skyZenith: [0.01, 0.012, 0.018],
        skyHorizon: [0.015, 0.018, 0.025],
        fogDensity: 0.08,
        fogG: 0.65,
        fogColor: [0.90, 0.93, 1.0],
        fogBoundsMin: [-4.5, 0.0, -3.8],
        fogBoundsMax: [4.5, 3.6, 3.2],
        causticBoost: 1.8,
        exposure: 1.15,
      },
      light: {
        pos: beamPos,
        dir: beamDir,
        radius: 0.06,
        cosOuter: cosDeg(12.0),
        cosInner: cosDeg(7.0),
        color: [1.0, 1.0, 1.0],
        intensity: 38.0,
      },
      prims: prims,
      primFloatArray: packed.primFloatArray,
      primCount: packed.primCount,
    };
  }

  function buildSunsetPavilionScene() {
    var camPos = [0.35, 1.55, 5.15];
    var camTarget = [0.0, 1.35, -0.45];
    var sunDir = normalize3([-0.55, 0.16, -0.82]);
    var keyPos = [-6.5, 2.6, -7.2];
    var keyDir = dirFromTo(keyPos, [0.0, 1.35, -0.24]);

    var prims = [
      // Polished dark marble floor (y = 0)
      makeBox({
        name: 'polished_dark_marble_floor',
        center: [0.0, -0.20, 0.0],
        halfExtents: [9.0, 0.20, 9.0],
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.06, 0.07, 0.09],
        roughness: 0.09,
        ior: 1.55,
      }),

      // Raised travertine-stone inner dais (top at y = 0.16)
      makeBox({
        name: 'pavilion_inner_dais',
        center: [0.0, 0.08, -0.60],
        halfExtents: [3.60, 0.08, 2.80],
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.22, 0.19, 0.17],
        roughness: 0.26,
        ior: 1.48,
      }),

      // Open pavilion canopy roof (bottom at y = 3.80)
      makeBox({
        name: 'pavilion_canopy_roof',
        center: [0.0, 3.94, -0.60],
        halfExtents: [4.10, 0.14, 3.20],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.46, 0.40, 0.35],
        roughness: 0.80,
      }),

      // 6 Brushed Brass Columns (prim_type = 3) supporting the canopy
      makeCylinder({
        name: 'brass_column_fl',
        center: [-3.15, 1.98, 1.55],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),
      makeCylinder({
        name: 'brass_column_ml',
        center: [-3.15, 1.98, -0.60],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),
      makeCylinder({
        name: 'brass_column_bl',
        center: [-3.15, 1.98, -2.75],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),
      makeCylinder({
        name: 'brass_column_fr',
        center: [3.15, 1.98, 1.55],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),
      makeCylinder({
        name: 'brass_column_mr',
        center: [3.15, 1.98, -0.60],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),
      makeCylinder({
        name: 'brass_column_br',
        center: [3.15, 1.98, -2.75],
        radius: 0.20,
        halfHeight: 1.82,
        matType: MAT_TYPE.METAL,
        albedo: [0.88, 0.69, 0.34],
        roughness: 0.19,
      }),

      // Center Hero Floating Crystal Glass Sphere (positioned at focusDist = 5.4!)
      makeSphere({
        name: 'floating_crystal_hero',
        center: [0.0, 1.45, -0.24],
        radius: 0.78,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.54,
        dispersion: 0.55,
        albedo: [0.99, 0.995, 1.0],
        roughness: 0.004,
        absorption: [0.008, 0.005, 0.002],
      }),

      // Sculptural gold orb resting on dais directly beneath the floating crystal
      makeSphere({
        name: 'dais_gold_orb',
        center: [0.0, 0.40, -0.24],
        radius: 0.24,
        matType: MAT_TYPE.METAL,
        albedo: [0.95, 0.74, 0.36],
        roughness: 0.09,
      }),

      // Companion floating crystal glass spheres
      makeSphere({
        name: 'floating_crystal_left',
        center: [-1.62, 1.92, -1.10],
        radius: 0.48,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.52,
        dispersion: 0.40,
        albedo: [0.98, 0.99, 1.0],
        roughness: 0.006,
        absorption: [0.015, 0.010, 0.005],
      }),
      makeSphere({
        name: 'floating_crystal_right_rose',
        center: [1.55, 1.15, 0.52],
        radius: 0.44,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 1.56,
        dispersion: 0.45,
        albedo: [1.0, 0.96, 0.94],
        roughness: 0.006,
        absorption: [0.02, 0.14, 0.18],
      }),

      // Warm glowing amber lantern spheres (foreground & background bokeh orbs!)
      makeSphere({
        name: 'amber_lantern_foreground',
        center: [-1.45, 0.85, 2.25],
        radius: 0.16,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.78, 0.42],
        roughness: 0.15,
        emissive: [14.0, 6.2, 1.4],
      }),
      makeSphere({
        name: 'amber_lantern_mid_right',
        center: [1.85, 2.35, -1.55],
        radius: 0.22,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.80, 0.48],
        roughness: 0.15,
        emissive: [16.0, 7.5, 1.8],
      }),
      makeSphere({
        name: 'amber_lantern_distant',
        center: [-0.85, 1.20, -3.40],
        radius: 0.20,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.74, 0.36],
        roughness: 0.15,
        emissive: [13.0, 5.4, 1.1],
      }),
    ];

    var packed = packScenePrimitives(prims);

    return {
      id: 'sunset_pavilion',
      title: '04 · Sunset Glass Pavilion (Sun/Sky GI + DOF)',
      subtitle: 'Golden Rayleigh/Mie sunset sky, brushed brass colonnade, floating crystal spheres, amber lanterns & shallow thin-lens DOF',
      camera: {
        pos: camPos,
        target: camTarget,
        fovDeg: 44.0,
        aperture: 0.055,
        focusDist: 5.4,
      },
      env: {
        skyMode: 1,
        sunDir: sunDir,
        sunColor: [1.0, 0.64, 0.28],
        sunIntensity: 18.0,
        skyZenith: [0.07, 0.11, 0.34],
        skyHorizon: [1.0, 0.52, 0.22],
        fogDensity: 0.015,
        fogG: 0.76,
        fogColor: [1.0, 0.68, 0.42],
        fogBoundsMin: [-10.0, 0.0, -10.0],
        fogBoundsMax: [10.0, 6.0, 10.0],
        causticBoost: 1.45,
        exposure: 1.0,
      },
      light: {
        pos: keyPos,
        dir: keyDir,
        radius: 0.45,
        cosOuter: cosDeg(42.0),
        cosInner: cosDeg(22.0),
        color: [1.0, 0.68, 0.34],
        intensity: 34.0,
      },
      prims: prims,
      primFloatArray: packed.primFloatArray,
      primCount: packed.primCount,
    };
  }

  function buildCrystalCavernScene() {
    var shaftPos = [-1.45, 4.55, 0.15];
    var diamondCenter = [0.0, 1.18, -0.20];
    var shaftDir = dirFromTo(shaftPos, diamondCenter);

    var camPos = [0.0, 1.62, 4.75];
    var camTarget = [0.0, 1.05, -0.35];
    var focusDist = dist3(camPos, diamondCenter);

    var prims = [
      // Dark wet basalt cavern floor (clearcoat mineral sheen)
      makeBox({
        name: 'basalt_wet_floor',
        center: [0.0, -0.25, 0.0],
        halfExtents: [8.0, 0.25, 8.0],
        matType: MAT_TYPE.CLEARCOAT,
        albedo: [0.04, 0.05, 0.06],
        roughness: 0.14,
        ior: 1.52,
      }),

      // Basalt cavern shell walls & ceiling
      makeBox({
        name: 'cavern_back_wall',
        center: [0.0, 3.00, -4.85],
        halfExtents: [8.0, 3.50, 0.25],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.035, 0.042, 0.052],
        roughness: 0.92,
      }),
      makeBox({
        name: 'cavern_left_wall',
        center: [-4.60, 2.60, -0.80],
        halfExtents: [0.65, 3.00, 4.80],
        yaw: 0.18,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.04, 0.045, 0.055],
        roughness: 0.90,
      }),
      makeBox({
        name: 'cavern_right_wall',
        center: [4.60, 2.60, -0.80],
        halfExtents: [0.65, 3.00, 4.80],
        yaw: -0.18,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.04, 0.045, 0.055],
        roughness: 0.90,
      }),
      makeBox({
        name: 'cavern_ceiling',
        center: [0.0, 5.10, -0.60],
        halfExtents: [8.0, 0.35, 7.0],
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.03, 0.035, 0.045],
        roughness: 0.95,
      }),

      // Stepped basalt altar pedestal beneath the central diamond sphere (top at y = 0.32)
      makeBox({
        name: 'basalt_altar_pedestal',
        center: [0.0, 0.16, -0.20],
        halfExtents: [0.95, 0.16, 0.95],
        yaw: 0.7854,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.06, 0.07, 0.085],
        roughness: 0.72,
      }),

      // Central Hero: High-IOR Refractive Diamond Sphere (ior = 2.42, dispersion = 0.85)
      makeSphere({
        name: 'central_diamond_sphere',
        center: diamondCenter,
        radius: 0.86,
        matType: MAT_TYPE.GLASS,
        flag: 1.0,
        ior: 2.42,
        dispersion: 0.85,
        albedo: [0.99, 1.0, 1.0],
        roughness: 0.002,
        absorption: [0.005, 0.003, 0.001],
      }),

      // Bioluminescent Cyan Crystal Pillars
      makePrism({
        name: 'cyan_crystal_pillar_main',
        center: [-2.25, 1.45, -1.45],
        halfExtents: [0.34, 1.45, 0.34],
        yaw: 0.45,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [0.35, 0.95, 1.0],
        roughness: 0.12,
        emissive: [0.4, 8.5, 11.0],
        dispersion: 0.0,
      }),
      makePrism({
        name: 'cyan_crystal_shard_front',
        center: [-2.65, 0.68, 0.45],
        halfExtents: [0.22, 0.68, 0.22],
        yaw: -0.35,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [0.35, 0.95, 1.0],
        roughness: 0.12,
        emissive: [0.35, 7.2, 9.6],
        dispersion: 0.0,
      }),
      makeCylinder({
        name: 'teal_crystal_spire_rear',
        center: [-0.45, 1.60, -3.55],
        radius: 0.20,
        halfHeight: 1.60,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [0.30, 0.92, 0.96],
        roughness: 0.14,
        emissive: [0.4, 6.5, 8.5],
      }),

      // Bioluminescent Warm Coral-Amber Crystal Pillars
      makePrism({
        name: 'coral_crystal_pillar_main',
        center: [2.25, 1.35, -1.35],
        halfExtents: [0.34, 1.35, 0.34],
        yaw: -0.52,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.58, 0.30],
        roughness: 0.12,
        emissive: [12.0, 4.2, 1.0],
        dispersion: 0.0,
      }),
      makePrism({
        name: 'coral_crystal_shard_front',
        center: [2.70, 0.72, 0.55],
        halfExtents: [0.22, 0.72, 0.22],
        yaw: 0.60,
        matType: MAT_TYPE.EMISSIVE,
        albedo: [1.0, 0.58, 0.30],
        roughness: 0.12,
        emissive: [10.0, 3.5, 0.9],
        dispersion: 0.0,
      }),

      // Brushed Chrome Spheres reflecting the glowing cyan/coral mist
      makeSphere({
        name: 'brushed_chrome_sphere_left',
        center: [-1.42, 0.48, 0.95],
        radius: 0.48,
        matType: MAT_TYPE.METAL,
        albedo: [0.92, 0.95, 0.98],
        roughness: 0.10,
      }),
      makeSphere({
        name: 'brushed_chrome_sphere_right',
        center: [1.48, 0.54, 0.85],
        radius: 0.54,
        matType: MAT_TYPE.METAL,
        albedo: [0.94, 0.93, 0.95],
        roughness: 0.08,
      }),

      // Dark basalt framing stalagmite columns
      makeCylinder({
        name: 'basalt_column_left_back',
        center: [-3.30, 1.90, -2.90],
        radius: 0.42,
        halfHeight: 1.90,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.05, 0.06, 0.075],
        roughness: 0.86,
      }),
      makeCylinder({
        name: 'basalt_column_right_back',
        center: [3.30, 2.00, -2.80],
        radius: 0.45,
        halfHeight: 2.00,
        matType: MAT_TYPE.DIFFUSE,
        albedo: [0.05, 0.06, 0.075],
        roughness: 0.86,
      }),
    ];

    var packed = packScenePrimitives(prims);

    return {
      id: 'crystal_cavern',
      title: '05 · Bioluminescent Crystal Mist Cavern',
      subtitle: 'Dark basalt cavern, teal volumetric mist, cyan & coral emissive crystals, high-IOR diamond sphere & brushed chrome',
      camera: {
        pos: camPos,
        target: camTarget,
        fovDeg: 44.0,
        aperture: 0.022,
        focusDist: focusDist,
      },
      env: {
        skyMode: 0,
        sunDir: normalize3([-shaftDir[0], -shaftDir[1], -shaftDir[2]]),
        sunColor: [0.55, 0.94, 1.0],
        sunIntensity: 0.0,
        skyZenith: [0.01, 0.03, 0.04],
        skyHorizon: [0.02, 0.05, 0.07],
        fogDensity: 0.11,
        fogG: 0.62,
        fogColor: [0.24, 0.78, 0.86],
        fogBoundsMin: [-4.8, 0.0, -4.6],
        fogBoundsMax: [4.8, 4.8, 4.2],
        causticBoost: 1.75,
        exposure: 1.12,
      },
      light: {
        pos: shaftPos,
        dir: shaftDir,
        radius: 0.22,
        cosOuter: cosDeg(30.0),
        cosInner: cosDeg(16.0),
        color: [0.55, 0.94, 1.0],
        intensity: 32.0,
      },
      prims: prims,
      primFloatArray: packed.primFloatArray,
      primCount: packed.primCount,
    };
  }

  // ---------------------------------------------------------------------------
  // Registry & Public API
  // ---------------------------------------------------------------------------

  var SCENE_BUILDERS = [
    { id: 'volumetric_caustics', build: buildVolumetricCausticsScene },
    { id: 'cornell_gi', build: buildCornellGiScene },
    { id: 'dispersion_prism', build: buildDispersionPrismScene },
    { id: 'sunset_pavilion', build: buildSunsetPavilionScene },
    { id: 'crystal_cavern', build: buildCrystalCavernScene },
  ];

  function buildScene(idOrIndex) {
    if (typeof idOrIndex === 'number' && isFinite(idOrIndex)) {
      var idx = Math.floor(idOrIndex);
      if (idx < 0 || idx >= SCENE_BUILDERS.length) {
        idx = 0;
      }
      return SCENE_BUILDERS[idx].build();
    }
    if (typeof idOrIndex === 'string') {
      for (var i = 0; i < SCENE_BUILDERS.length; i++) {
        if (SCENE_BUILDERS[i].id === idOrIndex) {
          return SCENE_BUILDERS[i].build();
        }
      }
      var parsed = Number(idOrIndex);
      if (isFinite(parsed) && parsed >= 0 && parsed < SCENE_BUILDERS.length) {
        return SCENE_BUILDERS[Math.floor(parsed)].build();
      }
    }
    return SCENE_BUILDERS[0].build();
  }

  var SCENES = SCENE_BUILDERS.map(function (entry) {
    return entry.build();
  });

  var api = {
    FLOATS_PER_PRIM: FLOATS_PER_PRIM,
    BYTES_PER_PRIM: BYTES_PER_PRIM,
    PRIM_TYPE: PRIM_TYPE,
    MAT_TYPE: MAT_TYPE,
    SCENES: SCENES,
    buildScene: buildScene,
    packScenePrimitives: packScenePrimitives,
  };

  if (typeof window !== 'undefined') {
    window.FlintPTScenes = api;
  }
  if (typeof globalThis !== 'undefined') {
    globalThis.FlintPTScenes = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof window !== 'undefined' ? window : this);

// ES-module scoped web runtime bundler & namespace facade for Flint Sketch Web exports.
// Leaves individual `tools/sketch_*.js` files untouched so existing unit tests keep passing.

export const CORE_RUNTIME_FILES = Object.freeze([
  "sketch_geometry.js",
  "sketch_textures.js",
  "sketch_webgpu_assets.js",
  "vendor/meshopt_reference.js",
  "sketch_glb.js",
  "sketch_models.js",
  "sketch_groups.js",
  "sketch_shadows.js",
  "sketch_camera.js",
  "sketch_pick.js",
  "sketch_ray_queries.js",
  "sketch_draws.js",
  "sketch_walk.js",
  "sketch_edits.js",
  "sketch_embed_bridge.js",
  "sketch_contacts.js",
]);

export const WASM_RUNTIME_FILES = Object.freeze([
  "sketch_lights.js",
  "sketch_runtime.js",
]);

export const PUBLIC_RUNTIME_SYMBOLS = Object.freeze([
  "createFlintScene",
  "makeFlintGeometry",
  "createFlintCamera",
  "createFlintPicker",
  "createFlintTextures",
  "createFlintWebGPUTextures",
  "createFlintModels",
  "createFlintShadows",
  "createFlintRayQueries",
  "createFlintDrawPlanner",
  "flintSceneryDetail",
  "flintAdaptiveResolution",
  "flintClipPlanes",
  "attachFlintViewer",
  "mountFlintContactReview",
  "createFlintWalkControls",
  "createFlintSpatialAudio",
  "flintAudioCamera",
  "createFlintLights",
  "loadFlintRuntime",
  "createFlintClips",
  "FlintSceneEdits",
]);

// Symbols referenced directly on `window` by existing custom `.web.html` fragments and tests.
export const COMPAT_WINDOW_SYMBOLS = Object.freeze([
  "createFlintSpatialAudio",
  "createFlintWalkControls",
  "flintAudioCamera",
  "FlintSceneEdits",
]);

/**
 * Wraps one or more concatenated `tools/sketch_*.js` script bodies inside a strict IIFE
 * that publishes only `window.FlintWebRuntime` (plus compatibility aliases).
 */
export function wrapRuntimeBundle(sources, { includeCompatAliases = true } = {}) {
  const body = Array.isArray(sources) ? sources.join("\n") : String(sources || "");
  const exportsList = PUBLIC_RUNTIME_SYMBOLS.map(
    (name) => `  if (typeof ${name} === "function") exported.${name} = ${name};`
  ).join("\n");
  const compatList = includeCompatAliases
    ? COMPAT_WINDOW_SYMBOLS.map(
        (name) => `  if (typeof ${name} === "function") globalThis.${name} = ${name};`
      ).join("\n")
    : "";
  return [
    '"use strict";',
    "(() => {",
    body,
    "  const exported = Object.assign({}, globalThis.FlintWebRuntime || {});",
    exportsList,
    "  globalThis.FlintWebRuntime = Object.freeze(exported);",
    compatList,
    "})();",
  ]
    .filter(Boolean)
    .join("\n");
}

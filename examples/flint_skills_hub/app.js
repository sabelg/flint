// Flint Skills & Live WebGPU Showcase Hub — Zero External Dependencies

const LIVE_APPS = [
  {
    name: "Flint Pascal Scan-to-BIM",
    url: "https://flint-pascal-bim.netlify.app",
    tag: "BIM & Architecture",
    wasm: "24.8 KiB",
    bundle: "179.7 KiB",
    gpu: "Scan-to-BIM RANSAC + 2K PCF",
    desc: "Interactive 2D/3D split-blueprint architectural editor with Lakeside Timber Villa, Cinema Walkthrough, Microstructure PBR, and procedural WebAudio nature soundscape.",
    skill: "flint-scan-to-bim",
  },
  {
    name: "Flint Watery",
    url: "https://flint-watery.netlify.app",
    tag: "Ocean & Fluids",
    wasm: "12.6 KiB",
    bundle: "67.4 KiB",
    gpu: "256×256 SWE · 0.00246 ms/step",
    desc: "6-scene WebGPU ocean studio featuring calm swells, storm surf, glacier calving, whirlpool vortex, Snell's window underwater optics, and 3-tier GPU scaling.",
    skill: "flint-cloth-water-sim",
  },
  {
    name: "Flint Studies Live",
    url: "https://flint-studies.netlify.app",
    tag: "SDF & PBR Shaders",
    wasm: "3.5 KiB",
    bundle: "44.7 KiB",
    gpu: "24-Mat 1024² Baker · 16.39 ms",
    desc: "16-study real-time WebGPU raymarched SDF & optical shader gallery paired with a 24-material MAX 26.8 GPU 1024×1024 8-channel PBR texture baker.",
    skill: "flint-textures-pbr",
  },
  {
    name: "Flint WebSfM",
    url: "https://flint-websfm.netlify.app",
    tag: "Photogrammetry & GIS",
    wasm: "24.4 KiB",
    bundle: "116.2 KiB",
    gpu: "Sim(3) Chk 0.0004 mm · 0.000 mm Rep · 32k Mesh",
    desc: "100% client-side browser SfM (arXiv:2612.31255 parity+): Harris/RANSAC matching, LM Bundle Adjustment, 32,258-tri Textured 3D Mesh, 7-DOF Sim(3) RTK/GCP georeferencing, 0.000 mm 2-run repeatability, DEM/Orthophoto & GLB/OBJ/PLY.",
    skill: "flint-photogrammetry",
  },
  {
    name: "Flint ThreadFit",
    url: "https://flint-threadfit.netlify.app",
    tag: "Cloth & Garments",
    wasm: "23.3 KiB",
    bundle: "82.3 KiB",
    gpu: "Local Sleep 0.0 m · 79.45% skip",
    desc: "Freehand blade cloth cutting with glowing gold seams, 9 calibrated fabrics, slow-mo cut replay, and ordered 3-layer garments (Skirt → Coat → Sash) with 0 clipping.",
    skill: "flint-cloth-water-sim",
  },
  {
    name: "Flint SAM-3D",
    url: "https://flint-sam3d.netlify.app",
    tag: "Single-Image 3D",
    wasm: "37.3 KiB",
    bundle: "86.2 KiB",
    gpu: "MHR LBS 0.0 m · FlexiCubes 1.0 IoU",
    desc: "SAM 3D Body (BBox + 24-frame video tracking → 22-joint MHR mesh & skeleton) + SAM 3D Objects (interactive brush mask → watertight FlexiCubes GLB/OBJ).",
    skill: "flint-scene-stability",
  },
  {
    name: "Flint Iris-360",
    url: "https://flint-iris360.netlify.app",
    tag: "360° Panoramas & IBL",
    wasm: "12.9 KiB",
    bundle: "56.8 KiB",
    gpu: "Int8 rel_L2 0.00025 · 0.0 seam",
    desc: "6-direction 360° world generator with 1–4 spherical photo projections, Little Planet view, live PBR Chrome/Gold/Glass IBL reflection orbs, and 6-face cubemap export.",
    skill: "flint-360-skyboxes",
  },
  {
    name: "Flint Walk-In",
    url: "https://flint-walkin.netlify.app",
    tag: "3D Walk-In Sites",
    wasm: "20.7 KiB",
    bundle: "56.5 KiB",
    gpu: "Zero MP4 Video · 60+ FPS WebGPU",
    desc: "Scroll-driven real-time 3D Walk-In venues (Barbershop swinging doors, Parisian Bakery with live oven/light switches & minimap, 36-floor Alpine Tower glass elevator).",
    skill: "flint-walk-in",
  },
  {
    name: "Flint REST3D",
    url: "https://flint-rest3d.netlify.app",
    tag: "Physics Stability",
    wasm: "21.0 KiB",
    bundle: "59.2 KiB",
    gpu: "5,120 GPU CEM · 0.0 m pen/gap",
    desc: "Scene-Tree CEM physical stabilization + A/B live gravity drop test proving 117 cm raw collapse vs 0.00 cm stabilized equilibrium (8/8 STABLE), plus URDF & GLB export.",
    skill: "flint-scene-stability",
  },
  {
    name: "Flint Humanoit",
    url: "https://flint-humanoit.netlify.app",
    tag: "Characters & Groom",
    wasm: "13.9 KiB",
    bundle: "63.7 KiB",
    gpu: "24,576 Hair Nodes · 0.0 m morph · 0 clips",
    desc: "4-in-1 parametric character studio with live eye-tracking, 128-strand hair grooming & dual-tone streaks, live 2D sewing patterns auto-refitting 3D pleated garments, and GLB/OBJ/CSV export.",
    skill: "flint-3d-modeling",
  },
  {
    name: "Flint MeshOpt",
    url: "https://flint-meshopt.netlify.app",
    tag: "Meshlets & Codecs",
    wasm: "28.8 KiB",
    bundle: "70.1 KiB",
    gpu: "ACMR 3.0→0.76 · 4.02× Codec · 0 mismatch",
    desc: "Browser gltfpack & Meshlet Inspector: Tipsify cache/fetch/overdraw optimizers, LOD simplifier, live virtual-camera normal-cone culling, .OBJ/.GLB drop-in, and KHR_quantization/MeshOpt codecs.",
    skill: "flint-3d-modeling",
  },
  {
    name: "Flint Earcut",
    url: "https://flint-earcut.netlify.app",
    tag: "2D→3D Triangulation",
    wasm: "21.6 KiB",
    bundle: "61.6 KiB",
    gpu: "dev 3.45e-16 · 1,024 Footprints · 0 err",
    desc: "Z-order Morton-indexed Mapbox Earcut with Eberly multi-hole bridging, live click-to-punch holes, GeoJSON import, ear-clip step scrubber, and 3D WebGPU extrusion.",
    skill: "flint-visualize",
  },
  {
    name: "Flint Fflate",
    url: "https://flint-fflate.netlify.app",
    tag: "DEFLATE / GZIP / ZIP",
    wasm: "22.8 KiB",
    bundle: "49.2 KiB",
    gpu: "14.89× Deflate · 64-Chunk CRC/Entropy · 0 err",
    desc: "Pure-Mojo 1.3 RFC-1951 DEFLATE, RFC-1950 ZLIB, RFC-1952 GZIP, and standard PKZIP multi-file archive builder with LZ77 match-map, 256-bin entropy histogram, and bit-exact roundtrip verification.",
    skill: "flint-webgpu-deploy",
  },
  {
    name: "Flint Physika",
    url: "https://flint-physika.netlify.app",
    tag: "Agent Multi-Physics",
    wasm: "34.7 KiB",
    bundle: "71.7 KiB",
    gpu: "4 Domains · 3,840 Bodies · 0 pen/esc/mis",
    desc: "AI-agent-driven 4-domain multi-physics studio uniting Voronoi fracture wall shattering, PBF dam-break liquid, XPBD cloth drops, natural-language agent commands, and deterministic 120-frame baking.",
    skill: "flint-cloth-water-sim",
  },
  {
    name: "Flint FLiTo",
    url: "https://flint-flito.netlify.app",
    tag: "1-Step Image-to-3D",
    wasm: "24.2 KiB",
    bundle: "69.1 KiB",
    gpu: "2,048×16 Flow 0.0 err · 8,192 3DGS · 32³ SDF",
    desc: "Apple FLiTo-inspired 1-step & 4-step Surface Light Field Image-to-3D studio with dual WebGPU decoders (Split A/B View-Dependent 3D Gaussians | Watertight SDF PBR Mesh), photo upload, and GLB/PLY export.",
    skill: "flint-3d-modeling",
  },
  {
    name: "Flint Scene-Anything",
    url: "https://flint-scene-anything.netlify.app",
    tag: "True-Scale Video→3D",
    wasm: "24.9 KiB",
    bundle: "66.0 KiB",
    gpu: "0.008 cm Scale · 0 Cls Mis · 0.0 EV Err",
    desc: "Measure-first phone video/photo to editable true-scale 3D rooms with explicit MEASURED vs ESTIMATED provenance audit, solved 24-frame camera trajectory ribbon, live object editing, and GLB/Manifest export.",
    skill: "flint-scene-anything",
  },
  {
    name: "Flint Forma123",
    url: "https://flint-forma123.netlify.app",
    tag: "B-Rep · NURBS · GCS · MCP",
    wasm: "48.4 KiB",
    bundle: "212.3 KiB",
    gpu: "100% OCCT + 120% Platform · 1,100-Part Car · .ttf/.otf Curved",
    desc: "100% Pure-Mojo OpenCASCADE-parity CAD studio v6 (120% platform): 10 presets, 7-cell CellsBuilder, curved multi-station variable fillets, arbitrary .ttf/.otf curved-surface B-Rep lettering, 1,100-part Ferrari assembly (0.393 ms GPU LBVH), 677 ms zero-Blender studio ray-traced PNGs, IGES 5.3 + AP242 GD&T PMI + Bezier HLR & 20-cmd native MCP.",
    skill: "flint-3d-modeling",
  },
  {
    name: "Flint CADFit",
    url: "https://flint-cadfit.netlify.app",
    tag: "Mesh→CAD · MIT ICML 2026",
    wasm: "19.4 KiB",
    bundle: "62.5 KiB",
    gpu: "256×32³ GPU IoU 0.501 ms (173×) · 98–100% IoU",
    desc: "Pure-Mojo 1.3 + MAX 26.8 GPU MIT CADFit hybrid optimizer: drops any .STL/.OBJ/Image-to-3D scan and recovers watertight editable Forma-Pipe, build123d & CadQuery programs (extrude, revolve, cut, fillet, chamfer) with live volumetric IoU convergence & AP242 STEP/GLB export.",
    skill: "flint-3d-modeling",
  },
];

const SKILLS = [
  { name: "flint-studio-director", cat: "Director & Deploy", desc: "Lead router and quality-gate orchestrator for all local Pure-Mojo 1.3 + MAX 26.8 GPU creative, 3D, physics, vision, audio, and WebGPU workflows at $0 cloud cost.", modules: "tools/flint.sh, tools/flint_cli.py, tools/validate_skills.py", demo: null },
  { name: "flint-webgpu-deploy", cat: "Director & Deploy", desc: "Compile freestanding Pure-Mojo 1.3 WASM32 SIMD128 binaries, write strict zero-framework WebGPU 4× MSAA frontends, deploy to Netlify, and run live browser checks.", modules: "tools/sketch_wasm.py, examples/flint_*/package_web.py", demo: "https://flint-skills.netlify.app" },
  { name: "flint-walk-in", cat: "Director & Deploy", desc: "Build scroll-driven true-3D Walk-In websites (<100 KiB, zero MP4 videos) across 6 archetypes with single-time-value splines, live room switches, and minimaps.", modules: "examples/flint_walkin/flint_walkin_wasm.mojo", demo: "https://flint-walkin.netlify.app" },
  { name: "flint-3d-modeling", cat: "3D & CAD", desc: "Phased, verification-driven 3D asset modeling in Pure Mojo (model_recipe, SDF, SubD, ArchKit, part_mating, retopo/bake, QA scoring).", modules: "src/flint/procedural/{sdf,subd,arch_kit,part_mating,mesh_quality}.mojo", demo: null },
  { name: "flint-3d-reel", cat: "3D & CAD", desc: "Build 3D product render reels, staged exploded-view mechanical explainers, chroma-plate cutouts, and seamless motion loops.", modules: "flint video, render_reel, exploded_view", demo: null },
  { name: "flint-visualize", cat: "3D & CAD", desc: "Interactive 3D mechanical CAD cutaways, exact B-Rep CSG + STEP AP214/DXF export, and Braun/Rams 2D tactile offline HTML5 explainers.", modules: "src/flint/procedural/{brep,dxf}.mojo, flint visualize/cad/dxf", demo: null },
  { name: "flint-scan-to-bim", cat: "3D & CAD", desc: "Ingest metric point clouds into RANSAC parametric BIM walls/slabs/roofs with 2D/3D split blueprint authoring and IFC/GLB export.", modules: "src/flint/bim/, examples/flint_pascal_editor/", demo: "https://flint-pascal-bim.netlify.app" },
  { name: "flint-360-skyboxes", cat: "Skyboxes & PBR", desc: "Generate seamless 360° equirectangular panoramas, 6-direction prompts, multi-photo spherical projections, Int8 GPU linear layers, and 6-face cubemap/IBL probes.", modules: "src/flint/ml/iris360_gpu.mojo, examples/flint_iris360/", demo: "https://flint-iris360.netlify.app" },
  { name: "flint-textures-pbr", cat: "Skyboxes & PBR", desc: "Synthesize 50-material exact-periodic PBR atlases, 24 GPU 1024×1024 microstructure bakes, patina weathering blends, and procedural GLSL/WGSL studies.", modules: "src/flint/procedural/{pbr_atlas,micro_materials_gpu}.mojo, flint pbr/studies", demo: "https://flint-studies.netlify.app" },
  { name: "flint-scene-stability", cat: "Physics & Stability", desc: "Single-image 3D Body (MHR) & Objects (FlexiCubes) + Scene-Tree Parallel GPU CEM stabilization driving penetrations and gravity-drop drift to 0.0 m.", modules: "src/flint/physics/rest3d_gpu.mojo, src/flint/ml/sam3d_gpu.mojo", demo: "https://flint-rest3d.netlify.app" },
  { name: "flint-cloth-water-sim", cat: "Physics & Stability", desc: "Freehand cuttable cloth with 1-ring active-mask GPU local sleep (0.0 m diff, 79.45% skipped), ordered multi-layer garments, and 256×256 GPU SWE oceans.", modules: "src/flint/physics/{cloth_gpu,xpbd_tear,watery_gpu}.mojo", demo: "https://flint-threadfit.netlify.app" },
  { name: "flint-photogrammetry", cat: "Vision & SfM", desc: "GPU descriptor matching, exact 2-ray triangulation, PatchMatch MVS, damped LM Bundle Adjustment, 128×128 DEM hillshade & true orthophotos.", modules: "src/flint/vision/sfm_gpu.mojo, examples/flint_websfm/", demo: "https://flint-websfm.netlify.app" },
  { name: "flint-unrender", cat: "Vision & SfM", desc: "Layered S0–S5 photo/video-to-code inverse-rendering pipeline (Stage3D, unrender_fit, part_mating, qa_score, Vulkan & WebGL2).", modules: "Stage3D, unrender_fit, qa_score", demo: null },
  { name: "flint-scene-anything", cat: "Vision & SfM", desc: "Measure-first true-scale phone video/photo reconstruction into editable 3D scenes with MEASURED vs ESTIMATED provenance audit, solved camera trajectories, and matched exposure/lighting.", modules: "src/flint/vision/scene_anything_gpu.mojo, examples/flint_scene_anything/", demo: "https://flint-scene-anything.netlify.app" },
  { name: "flint-audio-music", cat: "Audio & Games", desc: "Pure-Mojo QOA 5:1 codec, BVH8 raycast acoustics & Woodworth HRTF, live pattern synth, local Kokoro TTS & Magenta-RT music, and WebAudio soundscapes.", modules: "src/flint/audio/, src/flint/cycles/, src/flint/ml/{kokoro,magenta_rt}.mojo", demo: "https://flint-pascal-bim.netlify.app" },
  { name: "flint-game-anything", cat: "Audio & Games", desc: "Turn any game concept or learning domain into a verified dual Human + RL AgentEnv with deterministic Arena verification.", modules: "src/flint/ai/, flint game verify/arena", demo: null },
];

const BENCHMARKS = [
  { sys: "Flint Watery SWE", kernel: "watery_gpu.mojo (256×256 SWE)", metric: "0.00246 ms / step", parity: "max|CPU-GPU| = 9.54e-7", wasm: "12.6 KiB", url: "https://flint-watery.netlify.app" },
  { sys: "Flint Studies PBR", kernel: "micro_materials_gpu.mojo (24×1024²)", metric: "16.39 ms (8-ch bake)", parity: "max diff < 3.5e-5", wasm: "3.5 KiB", url: "https://flint-studies.netlify.app" },
  { sys: "Flint SfM GPU", kernel: "sfm_gpu.mojo (Match + Tri + MVS + Sim(3) + Mesh)", metric: "32,258-tri bake · Chk 0.0004 mm", parity: "0.000 mm rep · GPU Sim(3) 0.0 m", wasm: "24.4 KiB", url: "https://flint-websfm.netlify.app" },
  { sys: "Flint ThreadFit", kernel: "cloth_gpu.mojo (Local Sleep + Layers)", metric: "79.45% passes skipped", parity: "Bit-exact 0.0 m · 0 clips", wasm: "23.3 KiB", url: "https://flint-threadfit.netlify.app" },
  { sys: "Flint SAM-3D", kernel: "sam3d_gpu.mojo (DINOv3 + MHR + FlexiCubes)", metric: "4096×24 LBS + 32³ SDF", parity: "MHR 0.0 m · IoU 1.000", wasm: "37.3 KiB", url: "https://flint-sam3d.netlify.app" },
  { sys: "Flint Iris-360", kernel: "iris360_gpu.mojo (Int8 + Spherical + Cube)", metric: "4.0× Int8 vs F32", parity: "rel_L2 0.00025 · 0.0 seam", wasm: "12.9 KiB", url: "https://flint-iris360.netlify.app" },
  { sys: "Flint REST3D", kernel: "rest3d_gpu.mojo (Parallel Batch CEM)", metric: "5,120 GPU scene evals", parity: "0.0 m pen · 0.0 m gap/drift", wasm: "21.0 KiB", url: "https://flint-rest3d.netlify.app" },
  { sys: "Flint Humanoit", kernel: "humanoit_gpu.mojo (Morph + Hair + Garment)", metric: "24,576 hair nodes + auto-refit", parity: "0.0 m morph · 0 hair/cloth clips", wasm: "13.9 KiB", url: "https://flint-humanoit.netlify.app" },
  { sys: "Flint MeshOpt", kernel: "meshopt_gpu.mojo (Quant + Morton + Cone Cull)", metric: "ACMR 3.0→0.76 · 4.02× codec", parity: "0 cull/Morton mismatch · bit-exact", wasm: "28.8 KiB", url: "https://flint-meshopt.netlify.app" },
  { sys: "Flint Earcut", kernel: "earcut_gpu.mojo (Z-Order + Holes + 3D Extrude)", metric: "1,024 footprints · 22,528 tris", parity: "dev 3.45e-16 · 0 mismatch/inv", wasm: "21.6 KiB", url: "https://flint-earcut.netlify.app" },
  { sys: "Flint Fflate", kernel: "fflate_gpu.mojo (DEFLATE/ZLIB/GZIP/PKZIP + GPU)", metric: "14.89× deflate · 64×4 KiB GPU", parity: "0 CRC/Adler mismatch · bit-exact", wasm: "22.8 KiB", url: "https://flint-fflate.netlify.app" },
  { sys: "Flint Physika", kernel: "physika_gpu.mojo (Rigid + Fracture + Cloth + PBF)", metric: "3,840 elements · 30f GPU bake", parity: "0 pen/esc/mis · fluid err 0.0 m", wasm: "34.7 KiB", url: "https://flint-physika.netlify.app" },
  { sys: "Flint FLiTo", kernel: "flito_gpu.mojo (1/4-Step Flow + 3DGS + 32³ SDF)", metric: "2,048 tokens → 8,192 3DGS + 32³ SDF", parity: "1/4-step 0.0 err · op_ok 1.0", wasm: "24.2 KiB", url: "https://flint-flito.netlify.app" },
  { sys: "Flint Scene-Anything", kernel: "scene_anything_gpu.mojo (Tri + Plane + EV)", metric: "1,024 feats · 4,096 photo px", parity: "0.008 cm scale · 0 cls/EV err", wasm: "24.9 KiB", url: "https://flint-scene-anything.netlify.app" },
  { sys: "Flint Forma123 v6", kernel: "brep_boolean_v6 + fillet + text_brep + car_1100 + 4/4 GPU", metric: "1,100-Part Car (0.39 ms LBVH) · .ttf/.otf Curved · 677 ms Studio RT", parity: "100% OCCT + 120% GPU/WASM · 0 open/nm · 20-cmd CLI & MCP", wasm: "48.4 KiB", url: "https://flint-forma123.netlify.app" },
  { sys: "Flint CADFit", kernel: "cadfit_gpu.mojo (MIT ICML 2026 · 256×32³ GPU IoU)", metric: "0.501 ms GPU (173× CPU) · 98.3–100% IoU · Tri-Syntax", parity: "max|CPU-GPU| = 0.0 · 0 open/nm · STL/OBJ→STEP/CadQuery", wasm: "19.4 KiB", url: "https://flint-cadfit.netlify.app" },
];

class FlintSkillsHub {
  constructor() {
    this.activeTab = "apps";
    this.cat = "All";
    this.query = "";
  }

  init() {
    this._bindTabs();
    this._renderApps();
    this._renderCatFilters();
    this._renderSkills();
    this._renderBenchmarks();
    this._bindModal();
  }

  _bindTabs() {
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTab = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === this.activeTab));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${this.activeTab}`));
      });
    });

    document.getElementById("skill-search")?.addEventListener("input", (e) => {
      this.query = e.target.value.trim().toLowerCase();
      this._renderSkills();
    });
  }

  _renderApps() {
    const grid = document.getElementById("apps-grid");
    if (!grid) return;
    grid.innerHTML = LIVE_APPS.map((a) => `
      <article class="card app-card">
        <div class="card-top">
          <span class="cat-pill">${a.tag}</span>
          <span class="wasm-pill">${a.wasm} WASM</span>
        </div>
        <h3>${a.name}</h3>
        <p>${a.desc}</p>
        <div class="meta-line"><span>GB10 GPU:</span> <strong>${a.gpu}</strong></div>
        <div class="meta-line"><span>Static Bundle:</span> <strong>${a.bundle} (Zero Three.js)</strong></div>
        <div class="card-actions">
          <a class="launch-btn" href="${a.url}" target="_blank" rel="noopener noreferrer">Open Live App ↗</a>
          <button class="ghost-btn" data-open-skill="${a.skill}">Skill Spec</button>
        </div>
      </article>
    `).join("");

    grid.querySelectorAll("[data-open-skill]").forEach((b) => {
      b.addEventListener("click", () => this.openSkillModal(b.dataset.openSkill));
    });
  }

  _renderCatFilters() {
    const cats = ["All", "Director & Deploy", "3D & CAD", "Skyboxes & PBR", "Physics & Stability", "Vision & SfM", "Audio & Games"];
    const bar = document.getElementById("cat-bar");
    if (!bar) return;
    bar.innerHTML = cats.map((c) => `<button class="${c === this.cat ? "active" : ""}" data-cat="${c}">${c}</button>`).join("");
    bar.querySelectorAll("[data-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.cat = btn.dataset.cat;
        bar.querySelectorAll("[data-cat]").forEach((b) => b.classList.toggle("active", b.dataset.cat === this.cat));
        this._renderSkills();
      });
    });
  }

  _renderSkills() {
    const grid = document.getElementById("skills-grid");
    if (!grid) return;
    const filtered = SKILLS.filter((s) => {
      if (this.cat !== "All" && s.cat !== this.cat) return false;
      if (!this.query) return true;
      return (s.name + " " + s.cat + " " + s.desc + " " + s.modules).toLowerCase().includes(this.query);
    });
    const cnt = document.getElementById("skills-count-lbl");
    if (cnt) cnt.textContent = `Showing ${filtered.length} of ${SKILLS.length} validated local skills ($0 cloud credits)`;

    grid.innerHTML = filtered.map((s) => `
      <article class="card skill-card">
        <div class="card-top">
          <span class="cat-pill">${s.cat}</span>
          <span class="free-pill">$0 Local</span>
        </div>
        <h3>${s.name}</h3>
        <p>${s.desc}</p>
        <div class="mod-path">${s.modules}</div>
        <div class="card-actions">
          <button class="primary-btn" data-inspect="${s.name}">Inspect &amp; Copy Prompt</button>
          ${s.demo ? `<a class="ghost-link" href="${s.demo}" target="_blank" rel="noopener noreferrer">Demo ↗</a>` : ""}
        </div>
      </article>
    `).join("");

    grid.querySelectorAll("[data-inspect]").forEach((b) => {
      b.addEventListener("click", () => this.openSkillModal(b.dataset.inspect));
    });
  }

  _renderBenchmarks() {
    const tbody = document.getElementById("bench-tbody");
    if (!tbody) return;
    tbody.innerHTML = BENCHMARKS.map((b) => `
      <tr>
        <td><strong>${b.sys}</strong></td>
        <td class="mono">${b.kernel}</td>
        <td style="color:var(--accent);font-weight:600;">${b.metric}</td>
        <td style="color:var(--emerald);font-weight:600;">${b.parity}</td>
        <td class="mono">${b.wasm}</td>
        <td><a class="tbl-link" href="${b.url}" target="_blank" rel="noopener noreferrer">Open ↗</a></td>
      </tr>
    `).join("");
  }

  openSkillModal(name) {
    const s = SKILLS.find((x) => x.name === name);
    if (!s) return;
    const modal = document.getElementById("skill-modal");
    document.getElementById("m-name").textContent = s.name;
    document.getElementById("m-cat").textContent = s.cat;
    document.getElementById("m-desc").textContent = s.desc;
    document.getElementById("m-path").textContent = `.agents/skills/${s.name}/SKILL.md`;
    document.getElementById("m-mods").textContent = s.modules;

    const promptTxt = `Read .agents/skills/${s.name}/SKILL.md and follow it. Use Flint Engine v5 Pure-Mojo 1.3 + MAX 26.8 GPU locally (zero external frameworks, --Werror clean), verify all outputs, and report measured metrics.`;
    document.getElementById("m-prompt").textContent = promptTxt;

    const demoLink = document.getElementById("m-demo-link");
    if (s.demo) {
      demoLink.href = s.demo;
      demoLink.classList.remove("hidden");
    } else {
      demoLink.classList.add("hidden");
    }

    document.getElementById("m-copy-status").textContent = "";
    modal.classList.add("open");
  }

  _bindModal() {
    const modal = document.getElementById("skill-modal");
    document.getElementById("m-close")?.addEventListener("click", () => modal.classList.remove("open"));
    modal?.addEventListener("click", (e) => { if (e.target === modal) modal.classList.remove("open"); });

    document.getElementById("m-copy-prompt")?.addEventListener("click", async () => {
      const txt = document.getElementById("m-prompt").textContent;
      try {
        await navigator.clipboard.writeText(txt);
        document.getElementById("m-copy-status").textContent = "Copied agent prompt to clipboard!";
      } catch {
        document.getElementById("m-copy-status").textContent = "Prompt ready above (select to copy).";
      }
    });

    document.getElementById("btn-copy-install")?.addEventListener("click", async () => {
      const cmd = "python3 tools/validate_skills.py  # 16 validated local skills in .agents/skills/ & .claude-plugin/marketplace.json";
      try { await navigator.clipboard.writeText(cmd); } catch {}
      const btn = document.getElementById("btn-copy-install");
      if (btn) {
        btn.textContent = "Copied CLI Check ✓";
        setTimeout(() => { btn.textContent = "Copy Validate Command"; }, 1800);
      }
    });
  }
}

const hub = new FlintSkillsHub();
window.__flintSkillsHub = hub;
hub.init();

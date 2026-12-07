"""Pure-Mojo 13 Expert 3D Prompts & Real-World Scale Reference Registry.

Provides Flint-tailored 3D production checklists and calibrated real-world
dimensions (metres, Y-up) for Studio MCP agents and `flint meshqa`.
"""
from std.collections import List


struct ExpertPrompt(Copyable, Movable):
    var id: String
    var title: String
    var category: String
    var guidance: String
    var checklist: List[String]

    def __init__(out self):
        self.id = ""
        self.title = ""
        self.category = ""
        self.guidance = ""
        self.checklist = List[String]()

    def __init__(
        out self,
        id: String,
        title: String,
        category: String,
        guidance: String,
        var checklist: List[String],
    ):
        self.id = id
        self.title = title
        self.category = category
        self.guidance = guidance
        self.checklist = checklist^


@fieldwise_init
struct ScaleReference(Copyable, Movable):
    var name: String
    var category: String
    var width_m: Float32
    var height_m: Float32
    var depth_m: Float32
    var notes: String


def _to_lower_ascii(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _contains_substr(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hl = len(hb)
    var nl = len(nb)
    if nl == 0:
        return True
    if nl > hl:
        return False
    for i in range(hl - nl + 1):
        var ok = True
        for j in range(nl):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def list_expert_prompts() -> List[String]:
    """Returns all 13 canonical Flint 3D expert prompt identifiers."""
    var ids = List[String]()
    ids.append("topology_best_practices")
    ids.append("real_world_scale")
    ids.append("three_point_lighting")
    ids.append("studio_lookdev")
    ids.append("character_basemesh")
    ids.append("pbr_material_calibration")
    ids.append("auto_critique_loop")
    ids.append("hard_surface_cad")
    ids.append("architectural_proportions")
    ids.append("vfx_effect_tree_craft")
    ids.append("rigging_and_ik")
    ids.append("meshlet_lod_budget")
    ids.append("game_readiness_checklist")
    return ids^


def get_expert_prompt(id: String) -> Tuple[Bool, ExpertPrompt]:
    """Looks up one of the 13 Flint-tailored 3D expert prompts by id."""
    var key = _to_lower_ascii(id)
    var cl = List[String]()

    if key == "topology_best_practices":
        cl.append("Keep manifold topology (0 non-manifold edges, consistent CCW outward winding).")
        cl.append("Eliminate zero-area triangles, loose vertices, and >20:1 sliver faces.")
        cl.append("Place edge loops around bending joints and silhouette transitions.")
        cl.append("Verify mesh with `flint meshqa analyze` and repair with `repair_mesh_topology`.")
        return (
            True,
            ExpertPrompt(
                "topology_best_practices",
                "Topology & Manifold Best Practices",
                "modeling",
                "Author clean, manifold, outward-wound geometry suited for VisBuffer meshlets, shadow cascades, and deformation without shading artifacts.",
                cl^,
            ),
        )

    if key == "real_world_scale":
        cl.append("Model in metres with Y-up and +Z forward (Flint canonical convention).")
        cl.append("Anchor ground-contact props at y=0.0 with pivot centered on the base footprint.")
        cl.append("Cross-check human-scale clearance: 1.75 m standing height, 0.90 x 2.10 m doors.")
        cl.append("Query `flint meshqa scale <object>` before blocking out new rooms or props.")
        return (
            True,
            ExpertPrompt(
                "real_world_scale",
                "Real-World Scale & Metric Anchoring",
                "layout",
                "Keep every character, vehicle, room, and prop strictly in metres so physics mass, camera FOV, lighting falloff, and NavMesh agent radius stay physically coherent.",
                cl^,
            ),
        )

    if key == "three_point_lighting":
        cl.append("Set Key light at 35-45 deg azimuth, 30-45 deg elevation with warm tint (~5200K).")
        cl.append("Set Fill light opposite Key at 25-40% key intensity with cooler tint (~7500K).")
        cl.append("Place Rim/Back light behind silhouette to carve separation against background.")
        cl.append("Check contact shadows and clipped highlights in ACES/AgX tonemapped view.")
        return (
            True,
            ExpertPrompt(
                "three_point_lighting",
                "Three-Point Lookdev Lighting",
                "lighting",
                "Establish readable form, material roughness separation, and silhouette contrast using calibrated Key, Fill, and Rim lighting before tweaking shader values.",
                cl^,
            ),
        )

    if key == "studio_lookdev":
        cl.append("Render a 4-view turnaround (front, 3/4, side, back) plus macro close-up.")
        cl.append("Include neutral 18% grey and chrome reference spheres to verify exposure.")
        cl.append("Inspect base color, roughness, metallic, and normal channels in isolation.")
        cl.append("Verify silhouette readability at gameplay camera distance and thumbnail size.")
        return (
            True,
            ExpertPrompt(
                "studio_lookdev",
                "Studio Lookdev & Turnaround Review",
                "lookdev",
                "Evaluate assets under controlled neutral lighting and multiple angles so albedo, specular response, and bevel highlights remain balanced across biomes.",
                cl^,
            ),
        )

    if key == "character_basemesh":
        cl.append("Build symmetric A-pose or T-pose centred at x=0 with heels resting on y=0.")
        cl.append("Maintain concentric loops around eyes, mouth, shoulders, elbows, hips, and knees.")
        cl.append("Verify realistic limb ratios (head ~1/7.5 of stature, elbow near waist, wrists near hip).")
        cl.append("Export with clean skin-weight normalization (<=4 joints/vertex) for Flint `CharacterController`.")
        return (
            True,
            ExpertPrompt(
                "character_basemesh",
                "Character Basemesh & Deformation Loops",
                "character",
                "Construct animation-ready character proportions and joint edge loops that deform cleanly under Flint SOMA/MotionBricks and foot-plant IK.",
                cl^,
            ),
        )

    if key == "pbr_material_calibration":
        cl.append("Keep dielectric albedo luminance inside sRGB 30-240 (no pure 0.0 black or 1.0 white).")
        cl.append("Keep metallic binary (0.0 dielectric or 1.0 conductor) except thin dust transitions.")
        cl.append("Author roughness variation (0.15-0.95) so surfaces catch grazing specular break-up.")
        cl.append("Bake cavity AO into ORM R-channel and keep normal maps OpenGL +Y tangent-space.")
        return (
            True,
            ExpertPrompt(
                "pbr_material_calibration",
                "PBR Material Calibration (Dielectric/Conductor)",
                "materials",
                "Calibrate Physically Based materials to avoid energy-conservation violations, plastic sheen, or crushed shadows under Flint SVGF/ReBLUR GI.",
                cl^,
            ),
        )

    if key == "auto_critique_loop":
        cl.append("Step 1: Run `flint meshqa analyze` to catch topology, winding, and UV defects.")
        cl.append("Step 2: Render multi-angle contact sheet with `render_model_contact_sheet`.")
        cl.append("Step 3: Critique silhouette, proportion, surface detail, and lighting contrast.")
        cl.append("Step 4: Apply targeted parametric or material edits and re-verify until health >= 95.")
        return (
            True,
            ExpertPrompt(
                "auto_critique_loop",
                "Iterative Visual & Metric Auto-Critique Loop",
                "workflow",
                "Close the build-render-inspect loop automatically by combining deterministic mesh QA metrics with multi-angle visual inspection.",
                cl^,
            ),
        )

    if key == "hard_surface_cad":
        cl.append("Author mechanical parts with exact B-Rep solids (`flint.procedural.brep` / `cad_kit`).")
        cl.append("Verify Euler characteristic (V - E + F = 2) and positive signed volume via `brep_validate`.")
        cl.append("Add micro-chamfers or bevels (1-3 mm) so hard edges catch specular highlights.")
        cl.append("Export ISO 10303-21 STEP (`flint cad export-step`) alongside game-ready GLB.")
        return (
            True,
            ExpertPrompt(
                "hard_surface_cad",
                "Hard-Surface & B-Rep Mechanical CAD",
                "cad",
                "Combine exact B-Rep booleans and chamfered silhouettes so mechanical parts stay watertight for both real-time rendering and CAD/3D-print export.",
                cl^,
            ),
        )

    if key == "architectural_proportions":
        cl.append("Snap modular kits to a 0.25 m / 1.0 m / 3.0 m structural grid (`flint.procedural.arch_kit`).")
        cl.append("Keep interior ceiling clearance >= 2.7 m (3.0-4.0 m for third-person camera headroom).")
        cl.append("Maintain corridor width >= 1.5 m (2.4 m+ for two-way combat or crowd ORCA avoidance).")
        cl.append("Use consistent stair rise (0.17-0.18 m) and tread depth (0.28-0.30 m) for step-up IK.")
        return (
            True,
            ExpertPrompt(
                "architectural_proportions",
                "Architectural Kit Proportions & Camera Clearance",
                "architecture",
                "Size modular walls, doorways, stairs, and rooms for comfortable third-person camera spring-arms, Recast NavMesh baking, and human scale cues.",
                cl^,
            ),
        )

    if key == "vfx_effect_tree_craft":
        cl.append("Structure effects into anticipation, impact burst, sustain, and dissipation phases.")
        cl.append("Keep emitter particle budgets deterministic and frame-rate independent.")
        cl.append("Layer primary silhouette shapes with subtle secondary sparks and ground decals.")
        cl.append("Validate effect tree determinism and bounding radius via `flint vfx eval`.")
        return (
            True,
            ExpertPrompt(
                "vfx_effect_tree_craft",
                "VFX Effect Tree Composition & Timing",
                "vfx",
                "Design readable, gameplay-clear VFX hierarchies in `flint.vfx` with crisp timing curves, controlled overdraw, and deterministic replay.",
                cl^,
            ),
        )

    if key == "rigging_and_ik":
        cl.append("Orient bone axes consistently along limbs with clean zeroed bind-pose rotations.")
        cl.append("Define angular joint limits and pole vectors before solving FABRIK/Jacobian IK.")
        cl.append("Blend animation transitions with `flint.anim.inertialize` to eliminate pop artifacts.")
        cl.append("Verify residual IK error and contact sheet silhouettes with `flint rig pipe`.")
        return (
            True,
            ExpertPrompt(
                "rigging_and_ik",
                "Rigging, Joint Limits & IK Verification",
                "animation",
                "Build stable skeletal rigs with physically grounded joint limits, polyhedral inertia tensors, and smooth inertialized transitions.",
                cl^,
            ),
        )

    if key == "meshlet_lod_budget":
        cl.append("Target 64 vertices / 124 triangles per VisBuffer meshlet cluster with tight bounding spheres.")
        cl.append("Provide LOD0-LOD3 chain with ~50% triangle reduction per tier and preserved UV seams.")
        cl.append("Avoid excessive micro-triangles (<4 px screen area) that waste rasterizer quads.")
        cl.append("Pack repeated environment props into instanced VAT/meshlet batches.")
        return (
            True,
            ExpertPrompt(
                "meshlet_lod_budget",
                "VisBuffer Meshlet & LOD Triangle Budgets",
                "performance",
                "Keep triangle density, cluster locality, and LOD transitions tuned for Flint's Vulkan VisBuffer + VSM pipeline.",
                cl^,
            ),
        )

    if key == "game_readiness_checklist":
        cl.append("Topology QA passes `flint meshqa analyze` with health_score >= 90 and 0 non-manifold edges.")
        cl.append("Real-world metric bounds, ground pivot (y=0), and forward axis (+Z) verified.")
        cl.append("All UVs packed inside [0, 1] with consistent texel density and calibrated PBR maps.")
        cl.append("Collision hull (convex decomposition / BVH) and LOD chain verified with zero warnings.")
        return (
            True,
            ExpertPrompt(
                "game_readiness_checklist",
                "Final Game-Readiness Asset Gate",
                "qa",
                "Final pre-commit ship checklist ensuring every mesh, material, rig, and collision proxy is production-safe in Flint Engine v5.",
                cl^,
            ),
        )

    return (False, ExpertPrompt())


def list_scale_references() -> List[ScaleReference]:
    """Returns 32 calibrated real-world scale references in metres (width, height, depth)."""
    var refs = List[ScaleReference]()
    refs.append(ScaleReference("human", "character", 0.50, 1.75, 0.30, "Average adult standing stature; eye height ~1.62 m"))
    refs.append(ScaleReference("door", "architecture", 0.90, 2.10, 0.05, "Standard single interior/exterior doorway"))
    refs.append(ScaleReference("double_door", "architecture", 1.80, 2.20, 0.06, "Double-leaf entrance or corridor doorway"))
    refs.append(ScaleReference("room_ceiling", "architecture", 4.00, 2.80, 4.00, "Residential ceiling 2.7-2.8 m; 3.2-4.0 m for 3rd-person games"))
    refs.append(ScaleReference("house_story", "architecture", 8.00, 3.20, 8.00, "Floor-to-floor residential story height including slab"))
    refs.append(ScaleReference("window", "architecture", 1.20, 1.40, 0.15, "Standard casement window; sill ~0.90 m above floor"))
    refs.append(ScaleReference("stair_step", "architecture", 1.10, 0.175, 0.29, "Comfortable ergonomic riser 0.175 m, tread 0.29 m"))
    refs.append(ScaleReference("fence", "architecture", 2.00, 1.20, 0.10, "Waist-to-chest residential fence panel"))
    refs.append(ScaleReference("bridge_lane", "architecture", 3.50, 0.40, 10.00, "Single standard vehicle traffic lane width"))
    refs.append(ScaleReference("chair", "furniture", 0.48, 0.85, 0.50, "Dining chair; seat height ~0.45 m"))
    refs.append(ScaleReference("dining_table", "furniture", 1.80, 0.75, 0.90, "6-seat rectangular dining table"))
    refs.append(ScaleReference("desk", "furniture", 1.40, 0.74, 0.70, "Standard office workstation desk"))
    refs.append(ScaleReference("bed", "furniture", 1.60, 0.55, 2.05, "Queen bed frame + mattress"))
    refs.append(ScaleReference("sofa", "furniture", 2.20, 0.85, 0.95, "3-seat living room sofa; seat height ~0.43 m"))
    refs.append(ScaleReference("bookshelf", "furniture", 0.90, 2.00, 0.35, "Full-height vertical bookcase"))
    refs.append(ScaleReference("bench", "furniture", 1.60, 0.82, 0.60, "Park bench; seat height ~0.45 m"))
    refs.append(ScaleReference("car", "vehicle", 1.85, 1.48, 4.55, "Mid-size passenger sedan"))
    refs.append(ScaleReference("pickup_truck", "vehicle", 2.05, 1.92, 5.80, "Full-size crew-cab pickup truck"))
    refs.append(ScaleReference("bicycle", "vehicle", 0.62, 1.05, 1.75, "Adult commuter bicycle, 700c wheels"))
    refs.append(ScaleReference("shipping_container", "prop", 2.44, 2.59, 6.06, "Standard 20-foot ISO intermodal container"))
    refs.append(ScaleReference("barrel", "prop", 0.58, 0.88, 0.58, "55-gallon / 200 L industrial or wooden barrel"))
    refs.append(ScaleReference("crate", "prop", 0.80, 0.80, 0.80, "Waist-high cargo/cover crate"))
    refs.append(ScaleReference("coffee_mug", "prop", 0.11, 0.095, 0.082, "Ceramic 350 ml mug including handle"))
    refs.append(ScaleReference("laptop", "prop", 0.34, 0.23, 0.24, "15-inch open laptop footprint"))
    refs.append(ScaleReference("guitar", "prop", 0.38, 1.02, 0.11, "Full-scale acoustic or electric guitar"))
    refs.append(ScaleReference("sword", "weapon", 0.22, 1.12, 0.04, "European longsword (blade ~0.88 m, hilt ~0.24 m)"))
    refs.append(ScaleReference("shield", "weapon", 0.62, 0.88, 0.08, "Medieval heater shield"))
    refs.append(ScaleReference("rifle", "weapon", 0.07, 0.22, 0.92, "Standard carbine/rifle overall length"))
    refs.append(ScaleReference("helmet", "prop", 0.24, 0.26, 0.28, "Full protective combat or riding helmet"))
    refs.append(ScaleReference("streetlamp", "environment", 0.85, 5.50, 0.85, "Pedestrian streetlamp pole & lantern arm"))
    refs.append(ScaleReference("fountain", "environment", 3.60, 2.10, 3.60, "Courtyard stone basin fountain"))
    refs.append(ScaleReference("tree_oak", "environment", 9.00, 12.00, 9.00, "Mature deciduous oak canopy and trunk"))
    return refs^


def lookup_scale_reference(query: String) -> Tuple[Bool, ScaleReference]:
    """Finds the closest scale reference by exact name or case-insensitive substring."""
    var q = _to_lower_ascii(query)
    var refs = list_scale_references()
    # Exact match first
    for i in range(len(refs)):
        if _to_lower_ascii(refs[i].name) == q:
            return (True, refs[i].copy())
    # Substring match on name or category
    for i in range(len(refs)):
        if _contains_substr(_to_lower_ascii(refs[i].name), q) or _contains_substr(
            _to_lower_ascii(refs[i].category), q
        ):
            return (True, refs[i].copy())
    return (False, ScaleReference("", "", 0.0, 0.0, 0.0, ""))

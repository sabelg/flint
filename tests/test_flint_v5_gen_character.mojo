"""Text to animated character (`tests/test_flint_v5_gen_character.mojo`): `flint.ml.gen_character`
and the `gen.*` MCP tools (`flint.devtools.mcp_gen`).

Without models: argument validation, the stage plan and file names, a `dry_run` pipeline
(placeholder mesh / texture / rig, the real BVH retarget and preview sheets) through
`generate_character`, then through `gen.character` (async: `gen.job_status` polled until done,
stages in order, every stage GLB loadable, viewport hook, undo; sync; cancel; sandbox).
With $FLINT_TRELLIS_DIR and $FLINT_MIA_DIR set, a real (small) run of every model stage.
"""
from std.ffi import external_call
from std.math import abs, sin
from flint.assets.glb_native import load_native_glb
from flint.assets.json import parse_json
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.devtools.mcp_v2 import McpServerV2
from flint.ml.gen_character import (
    GEN_STAGE_CLIP,
    GEN_STAGE_MESH,
    GEN_STAGE_RIG,
    GEN_STAGE_TEXTURE,
    GenCharacterRequest,
    GenCharacterRun,
    gen_character_plan,
    gen_character_stage_path,
    gen_character_validate,
    generate_character,
)
from flint.platform.os import env_value, file_size, make_dirs, remove_file, write_bytes
from flint.studio.studio_app import FlintStudioState

comptime SCRATCH = "build/test_gen_character"


def check(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)
    print("    ok:", what)


def write_bvh(path: String) -> Bool:
    """A 24-frame Mixamo-named BVH (T-pose reference): the hips walk forward 0.6 m, legs swing."""
    var s = String("HIERARCHY\nROOT Hips\n{\n OFFSET 0 95 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n")
    s += " JOINT LeftUpLeg\n {\n  OFFSET 10 -5 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  JOINT LeftLeg\n  {\n   OFFSET 0 -42 0\n   CHANNELS 3 Zrotation Xrotation Yrotation\n   End Site\n   {\n    OFFSET 0 -40 0\n   }\n  }\n }\n"
    s += " JOINT RightUpLeg\n {\n  OFFSET -10 -5 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  JOINT RightLeg\n  {\n   OFFSET 0 -42 0\n   CHANNELS 3 Zrotation Xrotation Yrotation\n   End Site\n   {\n    OFFSET 0 -40 0\n   }\n  }\n }\n"
    s += " JOINT Spine\n {\n  OFFSET 0 12 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  End Site\n  {\n   OFFSET 0 12 0\n  }\n }\n}\n"
    s += "MOTION\nFrames: 24\nFrame Time: 0.0333333\n"
    for f in range(24):
        var ph = Float32(f) / 24.0 * Float32(6.2831853)
        var swing = sin(ph) * 25.0
        s += "0 95 " + String(Float64(Float32(f) * 2.5)) + " 0 0 0 "
        s += "0 " + String(Float64(swing)) + " 0 0 " + String(Float64(max(Float32(0), -swing))) + " 0 "
        s += "0 " + String(Float64(-swing)) + " 0 0 " + String(Float64(max(Float32(0), swing))) + " 0 "
        s += "0 3 0\n"
    var b = List[UInt8](s.as_bytes())
    return write_bytes(path, b)


def raises_with(req: GenCharacterRequest, needle: String) -> Bool:
    try:
        gen_character_validate(req)
    except e:
        return String(e).find(needle).or_else(-1) >= 0
    return False


def dry_request(out_dir: String, clip: String) -> GenCharacterRequest:
    var req = GenCharacterRequest("a hooded ranger who walks", out_dir)
    req.dry_run = True
    req.clip_bvh = clip
    req.preview_frames = 4
    req.preview_size = 96
    return req^


# ============================================================================
# 1. Arguments, plan, paths
# ============================================================================

def test_arguments(ws: String) raises:
    print("  [1] arguments, plan and paths")
    var clip = ws + "/walk.bvh"
    var req = dry_request(ws + "/out", clip)
    gen_character_validate(req)
    check(True, "a dry-run request with a clip validates")
    var bad = req.copy()
    bad.prompt = "   "
    check(raises_with(bad, "prompt"), "blank prompt rejected")
    bad = req.copy()
    bad.name = "../evil"
    check(raises_with(bad, "name"), "name with a slash rejected")
    bad = req.copy()
    bad.texture_size = 1000
    check(raises_with(bad, "texture_size"), "texture_size must be a power of two")
    bad = req.copy()
    bad.height_m = 0.01
    check(raises_with(bad, "height_m"), "height_m range")
    bad = req.copy()
    bad.rig = False
    check(raises_with(bad, "needs the rig"), "a clip without the rig stage rejected")
    bad = req.copy()
    bad.clip_bvh = ws + "/missing.bvh"
    check(raises_with(bad, "cannot read clip"), "missing clip file rejected")
    bad = req.copy()
    bad.dry_run = False
    check(raises_with(bad, "TRELLIS"), "a real run needs the TRELLIS folder")
    bad.trellis_dir = ws
    check(raises_with(bad, "not a TRELLIS"), "a folder without the TRELLIS files rejected")

    var plan = gen_character_plan(req)
    check(len(plan) == 4 and plan[0] == GEN_STAGE_MESH and plan[1] == GEN_STAGE_TEXTURE and plan[2] == GEN_STAGE_RIG and plan[3] == GEN_STAGE_CLIP, "plan mesh, texture, rig, clip")
    var no_clip = req.copy()
    no_clip.clip_bvh = ""
    check(len(gen_character_plan(no_clip)) == 3, "no clip: three stages")
    no_clip.rig = False
    check(len(gen_character_plan(no_clip)) == 2, "no rig: mesh and texture only")
    check(gen_character_stage_path(req, GEN_STAGE_MESH).endswith("/out/character_mesh.glb"), "mesh stage path")
    check(gen_character_stage_path(req, GEN_STAGE_RIG).endswith("/out/character_rig.glb"), "rig stage path")
    check(gen_character_stage_path(req, GEN_STAGE_CLIP).endswith("/out/character.glb"), "clip stage writes the final GLB")


# ============================================================================
# 2. Engine pipeline (dry run)
# ============================================================================

def test_engine(ws: String) raises:
    print("  [2] generate_character (dry run)")
    var req = dry_request(ws + "/engine", ws + "/walk.bvh")
    req.name = "ranger"
    var run = GenCharacterRun(req)
    var order = List[Int]()
    while not run.done():
        order.append(run.run_next())
        check(len(run.last_glb) > 0, "stage " + String(order[len(order) - 1]) + " encoded a GLB")
    check(len(order) == 4 and order[0] == GEN_STAGE_MESH and order[3] == GEN_STAGE_CLIP, "stages ran in plan order")
    check(run.run_next() == -1, "run_next after the last stage returns -1")

    var res = generate_character(req)
    for st in range(4):
        check(file_size(res.stage_glb[st]) > 0, "stage GLB written: " + res.stage_glb[st])
        check(file_size(res.stage_preview[st]) > 0, "stage preview written: " + res.stage_preview[st])
    check(res.final_glb == ws + "/engine/ranger.glb" and file_size(res.final_glb) > 0, "final GLB")
    check(file_size(res.preview) > 0, "final preview sheet")

    var mesh = load_native_glb(res.stage_glb[GEN_STAGE_MESH])
    check(len(mesh.meshes) == 1 and len(mesh.skins) == 0 and len(mesh.meshes[0].colors) > 0, "mesh stage: one coloured static mesh")
    var lo = Float32(1e30)
    var hi = Float32(-1e30)
    for i in range(mesh.meshes[0].vertex_count()):
        lo = min(lo, mesh.meshes[0].positions[3 * i + 1])
        hi = max(hi, mesh.meshes[0].positions[3 * i + 1])
    check(abs(lo) < 1e-3 and abs(hi - req.height_m) < 1e-3, "placed: feet on y=0, height_m tall")
    var tex = load_native_glb(res.stage_glb[GEN_STAGE_TEXTURE])
    check(len(tex.textures) == 1 and tex.meshes[0].texture == 0 and len(tex.meshes[0].texcoords) > 0, "texture stage: textured mesh")
    var rig = load_native_glb(res.stage_glb[GEN_STAGE_RIG])
    check(len(rig.skins) == 1 and len(rig.skins[0].joints) == 52 and len(rig.animations) == 0, "rig stage: 52-joint skin, no clip")
    var fin = load_native_glb(res.final_glb)
    check(len(fin.animations) == 1 and fin.animations[0].name == "walk" and fin.animations[0].duration > 0.5, "clip stage: retargeted 'walk'")
    check(len(fin.textures) == 1, "final keeps the texture")


# ============================================================================
# 3. MCP tools
# ============================================================================

def call(mut mcp: McpServerV2, mut studio: FlintStudioState, mut assets: AssetServer, mut pool: JobPool, tool: String, args: String) raises -> String:
    var req = '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"' + tool + '","arguments":' + args + "}}"
    var resp = mcp.handle_jsonrpc(req, studio, assets, pool)
    var doc = parse_json(List[UInt8](resp.as_bytes()))
    var result = doc.object_get(doc.root, "result")
    var content = doc.object_get(result, "content")
    var text = doc.text(doc.object_get(doc.at(content, 0), "text"), "")
    if text.byte_length() == 0:
        raise Error(tool + ": no tool result in " + resp)
    return text


def num(js: String, key: String) raises -> Float64:
    var doc = parse_json(List[UInt8](js.as_bytes()))
    var node = doc.object_get(doc.root, key)
    if node < 0:
        raise Error("missing " + key + " in " + js)
    if doc.nodes[node].kind == 1:
        return 1.0 if doc.boolean(node) else 0.0
    return doc.number(node)


def text(js: String, key: String) -> String:
    var doc = parse_json(List[UInt8](js.as_bytes()))
    return doc.text(doc.object_get(doc.root, key), "")


def stage_glbs(js: String) -> List[String]:
    var doc = parse_json(List[UInt8](js.as_bytes()))
    var arr = doc.object_get(doc.root, "stages")
    var out = List[String]()
    for k in range(doc.array_size(arr)):
        var item = doc.at(arr, k)
        if doc.text(doc.object_get(item, "state"), "") == "done":
            out.append(doc.text(doc.object_get(item, "glb"), ""))
    return out^


def sleep_ms(ms: Int):
    _ = external_call["usleep", Int32](UInt32(ms * 1000))


def test_mcp(ws: String) raises:
    print("  [3] gen.* MCP tools")
    var mcp = McpServerV2(workspace_root=ws)
    var studio = FlintStudioState()
    var assets = AssetServer(enable_watcher=False)
    var pool = JobPool()

    var listed = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}', studio, assets, pool)
    check(listed.find('"gen.character"').or_else(-1) >= 0 and listed.find('"gen.job_status"').or_else(-1) >= 0 and listed.find('"gen.cancel"').or_else(-1) >= 0, "gen tools listed")

    var r = call(mcp, studio, assets, pool, "gen.character", '{"prompt":"","dry_run":true}')
    check(r.find('"ok":false').or_else(-1) >= 0 and r.find("prompt").or_else(-1) >= 0, "empty prompt is an error result")
    r = call(mcp, studio, assets, pool, "gen.character", '{"prompt":"x","dry_run":true,"out_dir":"../outside"}')
    check(r.find('"ok":false').or_else(-1) >= 0, "out_dir outside workspace_root rejected")
    r = call(mcp, studio, assets, pool, "gen.character", '{"prompt":"x","dry_run":true,"clip":"/etc/passwd"}')
    check(r.find('"ok":false').or_else(-1) >= 0, "clip outside workspace_root rejected")

    var rev0 = studio.viewport_model_revision
    var undo0 = len(studio.undo_stack)
    r = call(mcp, studio, assets, pool, "gen.character",
        '{"prompt":"a hooded ranger who walks","name":"hero","out_dir":"mcp","clip":"walk.bvh","dry_run":true,"preview_frames":2,"preview_size":64}')
    check(num(r, "ok") > 0.5 and num(r, "pending") > 0.5 and r.find('"stages":["mesh","texture","rig","clip"]').or_else(-1) >= 0, "async job started with four stages")
    var id = Int(num(r, "job_id"))
    var last_done = 0
    var sequenced = True
    var st = String()
    for _ in range(3000):
        mcp.poll_jobs(studio)  # what the Studio frame does
        st = call(mcp, studio, assets, pool, "gen.job_status", '{"job_id":' + String(id) + "}")
        var done_n = Int(num(st, "stages_done"))
        if done_n < last_done:
            sequenced = False
        if done_n > 0:
            var glbs = stage_glbs(st)
            if len(glbs) != done_n or file_size(glbs[done_n - 1]) <= 0:
                sequenced = False
        last_done = done_n
        if text(st, "state") != "running":
            break
        sleep_ms(10)
    check(text(st, "state") == "done" and num(st, "ok") > 0.5, "job done: " + String(st[byte = 0 : min(300, st.byte_length())]))
    check(sequenced, "stages_done never went back, each published stage's GLB already on disk")
    check(Int(num(st, "stages_done")) == 4 and num(st, "progress") > 0.99, "progress 4/4")
    var glbs = stage_glbs(st)
    check(len(glbs) == 4 and glbs[0].endswith("mcp/hero_mesh.glb") and glbs[3].endswith("mcp/hero.glb"), "stage GLB paths in order")
    for g in glbs:
        var m = load_native_glb(g)
        check(len(m.meshes) == 1, "loadable: " + g)
    check(text(st, "glb").endswith("mcp/hero.glb") and file_size(text(st, "preview")) > 0, "final glb + preview reported")
    check(studio.viewport_model_revision == rev0 + 4 and studio.viewport_model_path.endswith("mcp/hero.glb"), "every stage shown in the viewport, final last")
    check(studio.rig.loaded and studio.rig.path.endswith("mcp/hero.glb"), "rigged stage opened in the Rig panel")
    check(len(studio.undo_stack) == undo0 + 4, "four undoable file edits")

    var ur = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"undo"}}}', studio, assets, pool)
    _ = ur
    check(file_size(ws + "/mcp/hero.glb") < 0, "undo removes the final GLB (it did not exist before)")
    _ = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"studio.undo_redo","arguments":{"action":"redo"}}}', studio, assets, pool)
    check(file_size(ws + "/mcp/hero.glb") > 0, "redo writes it again")

    # synchronous, no clip, no rig
    r = call(mcp, studio, assets, pool, "gen.character", '{"prompt":"a lantern","name":"lantern","out_dir":"mcp","rig":false,"dry_run":true,"preview_frames":0,"async":false}')
    check(text(r, "state") == "done" and Int(num(r, "stages_total")) == 2, "sync run: mesh + texture")
    check(file_size(ws + "/mcp/lantern.glb") > 0 and file_size(ws + "/mcp/lantern_texture.glb") > 0, "sync: final = texture stage, both written")

    # cancel before the worker gets far: finished stages stay, state cancelled (or done if it won the race)
    r = call(mcp, studio, assets, pool, "gen.character", '{"prompt":"x","name":"cancelme","out_dir":"mcp","clip":"walk.bvh","dry_run":true,"preview_frames":0}')
    var cid = Int(num(r, "job_id"))
    _ = call(mcp, studio, assets, pool, "gen.cancel", '{"job_id":' + String(cid) + "}")
    for _ in range(3000):
        mcp.poll_jobs(studio)
        st = call(mcp, studio, assets, pool, "gen.job_status", '{"job_id":' + String(cid) + "}")
        if text(st, "state") != "running":
            break
        sleep_ms(5)
    check(text(st, "state") == "cancelled" or text(st, "state") == "done", "cancelled job stops: " + text(st, "state"))
    r = call(mcp, studio, assets, pool, "gen.job_status", '{"job_id":999}')
    check(r.find('"ok":false').or_else(-1) >= 0, "unknown job id")
    mcp.shutdown_jobs()


# ============================================================================
# 4. Real models (only with $FLINT_TRELLIS_DIR and $FLINT_MIA_DIR)
# ============================================================================

def test_real(ws: String) raises:
    var trellis = env_value("FLINT_TRELLIS_DIR")
    var mia = env_value("FLINT_MIA_DIR")
    if trellis.byte_length() == 0 or mia.byte_length() == 0:
        print("  [4] skip: real model stages ($FLINT_TRELLIS_DIR and $FLINT_MIA_DIR not set)")
        return
    print("  [4] real model stages")
    var req = GenCharacterRequest("a small wooden robot", ws + "/real")
    req.trellis_dir = trellis
    req.mia_dir = mia
    req.clip_bvh = ws + "/walk.bvh"
    req.steps = 12
    req.faces = 20000
    req.texture_size = 512
    req.preview_frames = 4
    req.preview_size = 128
    req.verbose = True
    var res = generate_character(req)
    var fin = load_native_glb(res.final_glb)
    check(len(fin.skins) == 1 and len(fin.skins[0].joints) == 52 and len(fin.animations) == 1, "real: rigged, animated GLB")
    check(len(fin.textures) >= 1, "real: textured")


def main() raises:
    var ws = String(SCRATCH)
    _ = make_dirs(ws)
    _ = remove_file(ws + "/mcp/hero.glb")
    print("test_flint_v5_gen_character")
    if not write_bvh(ws + "/walk.bvh"):
        raise Error("cannot write the test BVH")
    test_arguments(ws)
    test_engine(ws)
    test_mcp(ws)
    test_real(ws)
    print("ALL GEN CHARACTER TESTS PASSED")

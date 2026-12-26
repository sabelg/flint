"""Flint v5 Pure-Mojo Mesh QA, Auto-Repair, Expert Prompts, Scale & MCP Auth CLI (`tools/meshqa_tool.mojo`).

Subcommands:
  analyze <glb_or_preset> [--printability]
      Inspect topology, watertightness, winding, overhangs, UVs & optional BVH 3D-printability
  repair <glb_or_preset> [--watertight] [--printability] [--out <file.glb|file.stl>]
      Auto-weld duplicates, drop degenerate tris, compact loose verts (or full watertight repair) & export GLB/STL
  prompts [name]             List all 13 Flint 3D expert prompts or print one in full
  scale [query]              List all 32 real-world metric scale references or look up one
  auth-test                  Self-test FIPS 198-1 HMAC-SHA256 signed MCP envelope & anti-replay guard
"""
from std.collections import List
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import merge_native_model_meshes, write_binary_stl, write_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel
from flint.devtools.mcp_auth import (
    MCP_AUTH_ERR_BAD_SIGNATURE,
    MCP_AUTH_ERR_REPLAY_SEQ,
    McpSessionAuth,
    sign_mcp_envelope,
    verify_mcp_envelope,
)
from flint.procedural.brep import brep_box, brep_to_mesh, cad_preset_by_name
from flint.procedural.mesh_quality import (
    MeshQualityReport,
    MeshRepairReport,
    PrintabilityBvhReport,
    WatertightRepairReport,
    analyze_mesh_quality,
    check_3d_printability_bvh,
    repair_mesh_topology,
    repair_mesh_watertight,
)
from flint.studio.expert_prompts import (
    get_expert_prompt,
    list_expert_prompts,
    list_scale_references,
    lookup_scale_reference,
)


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def _ends_with_ci(s: String, suffix: String) -> Bool:
    var sb = s.as_bytes()
    var tb = suffix.as_bytes()
    if len(sb) < len(tb):
        return False
    var off = len(sb) - len(tb)
    for i in range(len(tb)):
        var c = sb[off + i]
        if c >= 65 and c <= 90:
            c += 32
        if c != tb[i]:
            return False
    return True


def _load_target_mesh(target: String) -> Tuple[Bool, String, NativeMesh]:
    if _ends_with_ci(target, ".glb") or _ends_with_ci(target, ".gltf"):
        var mdl = load_native_glb(target)
        if len(mdl.meshes) == 0:
            return (False, "failed to load any meshes from " + target, NativeMesh())
        return (True, target, merge_native_model_meshes(mdl))
    if target == "box" or target == "cube":
        var b = brep_box(1.0, 1.0, 1.0, name="unit_cube")
        return (True, "preset:box", brep_to_mesh(b))
    var solid = cad_preset_by_name(target)
    return (True, "preset:" + solid.name, brep_to_mesh(solid))


def _quality_json(rep: MeshQualityReport) -> String:
    var size_x = rep.bounds_max.x - rep.bounds_min.x
    var size_y = rep.bounds_max.y - rep.bounds_min.y
    var size_z = rep.bounds_max.z - rep.bounds_min.z
    return (
        '{"vertex_count":' + String(rep.vertex_count)
        + ',"triangle_count":' + String(rep.triangle_count)
        + ',"unique_edges":' + String(rep.unique_edges)
        + ',"non_manifold_edges":' + String(rep.non_manifold_edges)
        + ',"boundary_open_edges":' + String(rep.boundary_open_edges)
        + ',"flipped_winding_edges":' + String(rep.flipped_winding_edges)
        + ',"loose_vertices":' + String(rep.loose_vertices)
        + ',"duplicate_vertices":' + String(rep.duplicate_vertices)
        + ',"zero_area_faces":' + String(rep.zero_area_faces)
        + ',"sliver_faces":' + String(rep.sliver_faces)
        + ',"overhang_faces_deg45":' + String(rep.overhang_faces_deg45)
        + ',"has_uvs":' + ("true" if rep.has_uvs else "false")
        + ',"out_of_bounds_uvs":' + String(rep.out_of_bounds_uvs)
        + ',"size_m":[' + String(Float64(size_x)) + "," + String(Float64(size_y)) + "," + String(Float64(size_z)) + "]"
        + ',"is_watertight":' + ("true" if rep.is_watertight else "false")
        + ',"is_manifold":' + ("true" if rep.is_manifold else "false")
        + ',"consistent_winding":' + ("true" if rep.consistent_winding else "false")
        + ',"health_score":' + String(rep.health_score)
        + ',"recommendations":' + _str_list_json(rep.recommendations) + "}"
    )


def _repair_json(rep: MeshRepairReport) -> String:
    return (
        '{"vertices_before":' + String(rep.vertices_before)
        + ',"vertices_after":' + String(rep.vertices_after)
        + ',"triangles_before":' + String(rep.triangles_before)
        + ',"triangles_after":' + String(rep.triangles_after)
        + ',"welded_vertices":' + String(rep.welded_vertices)
        + ',"dropped_degenerate_triangles":' + String(rep.dropped_degenerate_triangles)
        + ',"removed_loose_vertices":' + String(rep.removed_loose_vertices)
        + ',"recomputed_normals":' + ("true" if rep.recomputed_normals else "false") + "}"
    )


def _watertight_json(rep: WatertightRepairReport) -> String:
    return (
        '{"vertices_welded":' + String(rep.vertices_welded)
        + ',"non_manifold_splits":' + String(rep.non_manifold_splits)
        + ',"holes_filled":' + String(rep.holes_filled)
        + ',"hole_tris_added":' + String(rep.hole_tris_added)
        + ',"faces_flipped":' + String(rep.faces_flipped)
        + ',"watertight_after":' + ("true" if rep.watertight_after else "false") + "}"
    )


def _printability_json(rep: PrintabilityBvhReport) -> String:
    return (
        '{"signed_volume":' + String(rep.signed_volume)
        + ',"min_wall_thickness_m":' + String(Float64(rep.min_wall_thickness))
        + ',"thin_wall_faces":' + String(rep.thin_wall_faces)
        + ',"self_intersecting_pairs":' + String(rep.self_intersecting_pairs)
        + ',"printable":' + ("true" if rep.printable else "false") + "}"
    )


def _write_mesh_output(out_path: String, mesh: NativeMesh) -> Tuple[Bool, String]:
    if _ends_with_ci(out_path, ".stl"):
        return (write_binary_stl(out_path, mesh), "stl")
    var mdl = NativeModel()
    mdl.meshes.append(mesh.copy())
    return (write_native_glb(out_path, mdl), "glb")


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-meshqa <analyze|repair|prompts|scale|auth-test> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "analyze":
        var target = String("mounting_plate")
        var want_printability = False
        var out_path = String()
        var i = 2
        while i < len(args):
            var tok = String(args[i])
            if tok == "--printability":
                want_printability = True
                i += 1
            elif tok == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            elif not tok.startswith("-"):
                target = tok
                i += 1
            else:
                i += 1
        var loaded = _load_target_mesh(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var rep = analyze_mesh_quality(loaded[2])
        var extra = String()
        if want_printability:
            var prep = check_3d_printability_bvh(loaded[2])
            extra += ',"printability":' + _printability_json(prep)
        if out_path.byte_length() > 0:
            var wr = _write_mesh_output(out_path, loaded[2])
            extra += ',"out_path":' + json_quote(out_path) + ',"out_format":' + json_quote(wr[1]) + ',"written":' + ("true" if wr[0] else "false")
        print('{"ok":true,"source":' + json_quote(loaded[1]) + ',"report":' + _quality_json(rep) + extra + "}")
        return

    if cmd == "repair":
        var target = String("mounting_plate")
        var want_watertight = False
        var want_printability = False
        var out_path = String()
        var i = 2
        while i < len(args):
            var tok = String(args[i])
            if tok == "--watertight":
                want_watertight = True
                i += 1
            elif tok == "--printability":
                want_printability = True
                i += 1
            elif tok == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            elif not tok.startswith("-"):
                target = tok
                i += 1
            else:
                i += 1
        var loaded = _load_target_mesh(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var before = analyze_mesh_quality(loaded[2])
        var out_mesh: NativeMesh
        var repair_field: String
        if want_watertight:
            var wr_wt = repair_mesh_watertight(loaded[2])
            out_mesh = wr_wt[0].copy()
            repair_field = ',"watertight_repair":' + _watertight_json(wr_wt[1])
        else:
            var repaired = repair_mesh_topology(loaded[2])
            out_mesh = repaired[0].copy()
            repair_field = ',"repair":' + _repair_json(repaired[1])
        var after = analyze_mesh_quality(out_mesh)
        var extra = String()
        if want_printability:
            var prep = check_3d_printability_bvh(out_mesh)
            extra += ',"printability":' + _printability_json(prep)
        if out_path.byte_length() > 0:
            var wr = _write_mesh_output(out_path, out_mesh)
            extra += ',"out_path":' + json_quote(out_path) + ',"out_format":' + json_quote(wr[1]) + ',"written":' + ("true" if wr[0] else "false")
        print(
            '{"ok":true,"source":' + json_quote(loaded[1])
            + ',"before":' + _quality_json(before)
            + repair_field
            + ',"after":' + _quality_json(after)
            + extra + "}"
        )
        return

    if cmd == "prompts":
        if len(args) >= 3:
            var name = String(args[2])
            var found = get_expert_prompt(name)
            if not found[0]:
                print('{"ok":false,"error":"unknown prompt","available":' + _str_list_json(list_expert_prompts()) + "}")
                return
            ref pr = found[1]
            print(
                '{"ok":true,"id":' + json_quote(pr.id)
                + ',"title":' + json_quote(pr.title)
                + ',"category":' + json_quote(pr.category)
                + ',"guidance":' + json_quote(pr.guidance)
                + ',"checklist":' + _str_list_json(pr.checklist) + "}"
            )
            return
        var ids = list_expert_prompts()
        print('{"ok":true,"count":' + String(len(ids)) + ',"prompts":' + _str_list_json(ids) + "}")
        return

    if cmd == "scale":
        if len(args) >= 3:
            var q = String(args[2])
            var found = lookup_scale_reference(q)
            if not found[0]:
                print('{"ok":false,"error":"no scale reference matched query","query":' + json_quote(q) + "}")
                return
            ref sr = found[1]
            print(
                '{"ok":true,"name":' + json_quote(sr.name)
                + ',"category":' + json_quote(sr.category)
                + ',"width_m":' + String(Float64(sr.width_m))
                + ',"height_m":' + String(Float64(sr.height_m))
                + ',"depth_m":' + String(Float64(sr.depth_m))
                + ',"notes":' + json_quote(sr.notes) + "}"
            )
            return
        var refs = list_scale_references()
        var arr = String("[")
        for i in range(len(refs)):
            if i > 0:
                arr += ","
            ref sr = refs[i]
            arr += (
                '{"name":' + json_quote(sr.name)
                + ',"category":' + json_quote(sr.category)
                + ',"width_m":' + String(Float64(sr.width_m))
                + ',"height_m":' + String(Float64(sr.height_m))
                + ',"depth_m":' + String(Float64(sr.depth_m)) + "}"
            )
        arr += "]"
        print('{"ok":true,"count":' + String(len(refs)) + ',"references":' + arr + "}")
        return

    if cmd == "auth-test":
        var client = McpSessionAuth(seed_entropy=0xF117BEEF12345678)
        var server = client.clone_peer()
        var rogue = McpSessionAuth(seed_entropy=0xDEAD000000000001)

        var payload = String('{"tool":"mesh.analyze_and_repair","preset":"mounting_plate"}')
        var env1 = sign_mcp_envelope(client, payload)
        var r_valid = verify_mcp_envelope(server, env1)
        var r_replay = verify_mcp_envelope(server, env1)

        var tampered = env1.replace("mounting_plate", "tampered_plate")
        var r_tamper = verify_mcp_envelope(server, tampered)
        var r_rogue = verify_mcp_envelope(rogue, env1)

        var all_ok = (
            r_valid.ok
            and r_valid.seq == 1
            and r_valid.payload == payload
            and (not r_replay.ok)
            and r_replay.error_code == MCP_AUTH_ERR_REPLAY_SEQ
            and (not r_tamper.ok)
            and r_tamper.error_code == MCP_AUTH_ERR_BAD_SIGNATURE
            and (not r_rogue.ok)
            and r_rogue.error_code == MCP_AUTH_ERR_BAD_SIGNATURE
        )
        print(
            '{"ok":' + ("true" if all_ok else "false")
            + ',"valid_roundtrip":' + ("true" if r_valid.ok else "false")
            + ',"replay_rejected":' + ("true" if (not r_replay.ok and r_replay.error_code == MCP_AUTH_ERR_REPLAY_SEQ) else "false")
            + ',"tamper_rejected":' + ("true" if (not r_tamper.ok and r_tamper.error_code == MCP_AUTH_ERR_BAD_SIGNATURE) else "false")
            + ',"wrong_token_rejected":' + ("true" if (not r_rogue.ok and r_rogue.error_code == MCP_AUTH_ERR_BAD_SIGNATURE) else "false") + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")

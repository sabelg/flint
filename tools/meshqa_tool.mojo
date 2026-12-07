"""Flint v5 Pure-Mojo Mesh QA, Auto-Repair, Expert Prompts, Scale & MCP Auth CLI (`tools/meshqa_tool.mojo`).

Subcommands:
  analyze <glb_or_preset>    Inspect topology, watertightness, winding, overhangs & UVs
  repair <glb_or_preset>     Auto-weld duplicates, drop degenerate tris, compact loose verts & re-QA
  prompts [name]             List all 13 Flint 3D expert prompts or print one in full
  scale [query]              List all 32 real-world metric scale references or look up one
  auth-test                  Self-test FIPS 198-1 HMAC-SHA256 signed MCP envelope & anti-replay guard
"""
from std.collections import List
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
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
    analyze_mesh_quality,
    repair_mesh_topology,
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
        return (True, target, mdl.meshes[0].copy())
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


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-meshqa <analyze|repair|prompts|scale|auth-test> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "analyze":
        var target = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var loaded = _load_target_mesh(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var rep = analyze_mesh_quality(loaded[2])
        print('{"ok":true,"source":' + json_quote(loaded[1]) + ',"report":' + _quality_json(rep) + "}")
        return

    if cmd == "repair":
        var target = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var loaded = _load_target_mesh(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var before = analyze_mesh_quality(loaded[2])
        var repaired = repair_mesh_topology(loaded[2])
        var after = analyze_mesh_quality(repaired[0])
        print(
            '{"ok":true,"source":' + json_quote(loaded[1])
            + ',"before":' + _quality_json(before)
            + ',"repair":' + _repair_json(repaired[1])
            + ',"after":' + _quality_json(after) + "}"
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

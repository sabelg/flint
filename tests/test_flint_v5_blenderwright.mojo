"""Flint v5 Blenderwright Capabilities Regression Suite (`tests/test_flint_v5_blenderwright.mojo`).

Verifies:
1. FIPS 198-1 HMAC-SHA256 RFC 4231 Test Case 1 + signed MCP envelope & anti-replay guard.
2. Mesh topology quality analyzer (3D-print overhang, manifoldness, winding, duplicates, loose verts)
   and one-call `repair_mesh_topology`.
3. 13 Flint expert 3D prompts and 32 real-world metric scale references.
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.devtools.mcp_auth import (
    MCP_AUTH_ERR_BAD_FORMAT,
    MCP_AUTH_ERR_BAD_SIGNATURE,
    MCP_AUTH_ERR_REPLAY_SEQ,
    McpSessionAuth,
    ct_equal_hex,
    hmac_sha256_hex,
    sign_mcp_envelope,
    verify_mcp_envelope,
)
from flint.procedural.brep import brep_box, brep_to_mesh
from flint.procedural.mesh_quality import analyze_mesh_quality, repair_mesh_topology
from flint.studio.expert_prompts import (
    get_expert_prompt,
    list_expert_prompts,
    list_scale_references,
    lookup_scale_reference,
)


def _make_clean_indexed_cube() -> NativeMesh:
    """Builds a watertight, manifold, outward-wound 8-vertex / 12-triangle unit cube with UVs."""
    var m = NativeMesh()
    m.name = "clean_cube"
    var pts: Array[Float32, 24] = [
        0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  1.0, 1.0, 0.0,  0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,  1.0, 0.0, 1.0,  1.0, 1.0, 1.0,  0.0, 1.0, 1.0,
    ]
    for i in range(24):
        m.positions.append(pts[i])
    for vi in range(8):
        m.texcoords.append(Float32(vi % 2) * 0.5 + 0.25)
        m.texcoords.append(Float32((vi // 2) % 2) * 0.5 + 0.25)
    # 12 CCW outward triangles (consistent opposing directed half-edges across all 18 edges)
    var tris: Array[Int, 36] = [
        0, 2, 1,  0, 3, 2,  # -Z
        4, 5, 6,  4, 6, 7,  # +Z
        0, 1, 5,  0, 5, 4,  # -Y
        3, 7, 6,  3, 6, 2,  # +Y
        0, 4, 7,  0, 7, 3,  # -X
        1, 2, 6,  1, 6, 5,  # +X
    ]
    for i in range(36):
        m.indices.append(tris[i])
    return m^


def test_hmac_sha256_rfc4231_and_mcp_anti_replay() raises:
    # RFC 4231 Test Case 1: key = 0x0b * 20, data = "Hi There"
    var rfc_key = List[UInt8](length=20, fill=UInt8(0x0B))
    var digest = hmac_sha256_hex(rfc_key, "Hi There")
    assert_equal(digest, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7")
    assert_true(ct_equal_hex(digest, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"))
    assert_false(ct_equal_hex(digest, "00344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"))

    # Signed envelope round-trip + replay rejection + tamper rejection + wrong secret rejection
    var client = McpSessionAuth(seed_entropy=424242)
    var server = client.clone_peer()
    var rogue = McpSessionAuth(seed_entropy=999999)

    var p1 = String('{"tool":"studio.expert_prompt","name":"auto_critique_loop"}')
    var env1 = sign_mcp_envelope(client, p1)
    var ok1 = verify_mcp_envelope(server, env1)
    assert_true(ok1.ok)
    assert_equal(ok1.seq, UInt64(1))
    assert_equal(ok1.payload, p1)

    # Replaying exact frame #1 must be rejected with E_REPLAY_SEQ
    var rep1 = verify_mcp_envelope(server, env1)
    assert_false(rep1.ok)
    assert_equal(rep1.error_code, MCP_AUTH_ERR_REPLAY_SEQ)

    # Tampered payload must be rejected with E_BAD_SIGNATURE
    var p2 = String('{"tool":"mesh.analyze_and_repair","preset":"mounting_plate"}')
    var env2 = sign_mcp_envelope(client, p2)
    var env2_tampered = env2.replace("mounting_plate", "evil_payload__")
    var bad_sig = verify_mcp_envelope(server, env2_tampered)
    assert_false(bad_sig.ok)
    assert_equal(bad_sig.error_code, MCP_AUTH_ERR_BAD_SIGNATURE)

    # Wrong session secret must be rejected with E_BAD_SIGNATURE
    var wrong_key = verify_mcp_envelope(rogue, env2)
    assert_false(wrong_key.ok)
    assert_equal(wrong_key.error_code, MCP_AUTH_ERR_BAD_SIGNATURE)

    # Malformed envelope must be rejected with E_BAD_FORMAT
    var bad_fmt = verify_mcp_envelope(server, '{"not":"an_envelope"}')
    assert_false(bad_fmt.ok)
    assert_equal(bad_fmt.error_code, MCP_AUTH_ERR_BAD_FORMAT)

    # Authentic frame #2 still succeeds after rejected probes
    var ok2 = verify_mcp_envelope(server, env2)
    assert_true(ok2.ok)
    assert_equal(ok2.seq, UInt64(2))
    assert_equal(ok2.payload, p2)


def test_mesh_quality_analysis_and_auto_repair() raises:
    # 1. Clean indexed watertight cube -> 100/100 health score
    var clean = _make_clean_indexed_cube()
    var q_clean = analyze_mesh_quality(clean)
    assert_equal(q_clean.vertex_count, 8)
    assert_equal(q_clean.triangle_count, 12)
    assert_equal(q_clean.non_manifold_edges, 0)
    assert_equal(q_clean.boundary_open_edges, 0)
    assert_equal(q_clean.flipped_winding_edges, 0)
    assert_equal(q_clean.loose_vertices, 0)
    assert_equal(q_clean.duplicate_vertices, 0)
    assert_equal(q_clean.zero_area_faces, 0)
    assert_true(q_clean.is_watertight)
    assert_true(q_clean.is_manifold)
    assert_true(q_clean.consistent_winding)
    assert_equal(q_clean.health_score, 100)
    # Bottom face has 2 triangles with normal.y == -1.0 (< -0.707) -> 2 overhang faces detected
    assert_equal(q_clean.overhang_faces_deg45, 2)

    # 2. B-Rep tessellated box is watertight & manifold, and repair welds coplanar per-tri dupes
    var brep_mesh = brep_to_mesh(brep_box(2.0, 1.0, 1.0, name="cad_box"))
    var q_brep = analyze_mesh_quality(brep_mesh)
    assert_true(q_brep.is_watertight)
    assert_true(q_brep.is_manifold)
    assert_true(q_brep.consistent_winding)
    var brep_rep = repair_mesh_topology(brep_mesh)
    assert_true(brep_rep[1].welded_vertices > 0)
    var q_brep_after = analyze_mesh_quality(brep_rep[0])
    assert_equal(q_brep_after.duplicate_vertices, 0)
    assert_true(q_brep_after.is_watertight)
    assert_true(q_brep_after.health_score == 100)

    # 3. Deliberately broken mesh: unwelded duplicates + 2 loose verts + 1 zero-area tri + missing top face
    var broken = _make_clean_indexed_cube()
    # Drop the last 2 triangles (one face open -> 4 open boundary edges)
    var trimmed = List[Int]()
    for i in range(len(broken.indices) - 6):
        trimmed.append(broken.indices[i])
    broken.indices = trimmed^
    # Add 2 duplicate vertices coincident with vertex 0 and vertex 1
    var dup0 = len(broken.positions) // 3
    broken.positions.append(0.0); broken.positions.append(0.0); broken.positions.append(0.0)
    broken.texcoords.append(0.25); broken.texcoords.append(0.25)
    var dup1 = len(broken.positions) // 3
    broken.positions.append(1.0); broken.positions.append(0.0); broken.positions.append(0.0)
    broken.texcoords.append(0.75); broken.texcoords.append(0.25)
    # Add 1 degenerate zero-area triangle referencing dup0, dup1, dup0
    broken.indices.append(dup0); broken.indices.append(dup1); broken.indices.append(dup0)
    # Add 2 unreferenced loose vertices
    broken.positions.append(5.0); broken.positions.append(5.0); broken.positions.append(5.0)
    broken.texcoords.append(0.5); broken.texcoords.append(0.5)
    broken.positions.append(6.0); broken.positions.append(6.0); broken.positions.append(6.0)
    broken.texcoords.append(0.5); broken.texcoords.append(0.5)

    var q_broken = analyze_mesh_quality(broken)
    assert_true(q_broken.duplicate_vertices >= 2)
    assert_equal(q_broken.loose_vertices, 2)
    assert_equal(q_broken.zero_area_faces, 1)
    assert_true(q_broken.boundary_open_edges > 0)
    assert_false(q_broken.is_watertight)
    assert_true(q_broken.health_score < 85)

    var fixed = repair_mesh_topology(broken)
    assert_true(fixed[1].welded_vertices >= 2)
    assert_equal(fixed[1].dropped_degenerate_triangles, 1)
    assert_equal(fixed[1].removed_loose_vertices, 2)
    assert_true(fixed[1].recomputed_normals)

    var q_fixed = analyze_mesh_quality(fixed[0])
    assert_equal(q_fixed.duplicate_vertices, 0)
    assert_equal(q_fixed.loose_vertices, 0)
    assert_equal(q_fixed.zero_area_faces, 0)
    assert_true(q_fixed.health_score > q_broken.health_score)


def test_expert_prompts_and_real_world_scale_registry() raises:
    var ids = list_expert_prompts()
    assert_equal(len(ids), 13)
    for i in range(len(ids)):
        var res = get_expert_prompt(ids[i])
        assert_true(res[0])
        assert_equal(res[1].id, ids[i])
        assert_true(res[1].guidance.byte_length() > 20)
        assert_true(len(res[1].checklist) >= 4)

    var missing_prompt = get_expert_prompt("nonexistent_prompt_xyz")
    assert_false(missing_prompt[0])

    var refs = list_scale_references()
    assert_true(len(refs) >= 30)

    var door = lookup_scale_reference("door")
    assert_true(door[0])
    assert_equal(door[1].name, "door")
    assert_true(door[1].width_m > 0.85 and door[1].width_m < 0.95)
    assert_true(door[1].height_m > 2.05 and door[1].height_m < 2.15)

    var human = lookup_scale_reference("HUMAN")
    assert_true(human[0])
    assert_true(human[1].height_m > 1.70 and human[1].height_m < 1.80)

    var sword = lookup_scale_reference("sword")
    assert_true(sword[0])
    assert_true(sword[1].height_m > 1.0)

    var car = lookup_scale_reference("car")
    assert_true(car[0])
    assert_true(car[1].depth_m > 4.0)


def main() raises:
    test_hmac_sha256_rfc4231_and_mcp_anti_replay()
    print("[PASS] test_hmac_sha256_rfc4231_and_mcp_anti_replay")
    test_mesh_quality_analysis_and_auto_repair()
    print("[PASS] test_mesh_quality_analysis_and_auto_repair")
    test_expert_prompts_and_real_world_scale_registry()
    print("[PASS] test_expert_prompts_and_real_world_scale_registry")
    print("ALL BLENDERWRIGHT TESTS PASSED (3/3)")

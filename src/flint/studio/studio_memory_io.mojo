"""Flint Studio persistent `.flint/memory/` scene baseline, diff & critic verdict I/O (`#090`)."""
from std.collections import List
from std.math import max
from flint.core.math import Vec3
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.platform.os import file_size, make_dirs, read_bytes, write_bytes
from flint.studio.agent_critic import AgentCritic, CriticVerdict
from flint.studio.agent_memory import (
    AgentMemoryStore,
    SceneEntitySnap,
    SceneSnapshotDigest,
    SemanticSceneDiff,
)


def _mem_parse_u64_str(s: String) -> UInt64:
    var b = s.as_bytes()
    var v = UInt64(0)
    for i in range(len(b)):
        var c = Int(b[i])
        if c >= 48 and c <= 57:
            v = v * UInt64(10) + UInt64(c - 48)
    return v


def _mem_str_bytes(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        out.append(b[i])
    return out^


def _mem_parse_u64_node(doc: JsonDocument, node: Int) -> UInt64:
    if node < 0:
        return UInt64(0)
    if doc.nodes[node].kind == 3:
        return _mem_parse_u64_str(doc.text(node, "0"))
    var iv = doc.integer(node, 0)
    return UInt64(iv) if iv > 0 else UInt64(0)


def _mem_fmt_vec3(v: Vec3) -> String:
    return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"


def _mem_parse_vec3(doc: JsonDocument, node: Int, default_v: Vec3 = Vec3()) -> Vec3:
    if node < 0 or doc.nodes[node].kind != 4 or doc.array_size(node) < 3:
        return default_v
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(default_v.x))),
        Float32(doc.number(doc.at(node, 1), Float64(default_v.y))),
        Float32(doc.number(doc.at(node, 2), Float64(default_v.z))),
    )


def save_memory_scene_state(store: AgentMemoryStore, mem_dir: String) -> Bool:
    """Persists `AgentMemoryStore.baseline_snap` and `AgentMemoryStore.last_diff` under `.flint/memory/`
    so scene baselines and semantic diffs survive Studio restarts (`#090`)."""
    if mem_dir.byte_length() == 0:
        return False
    _ = make_dirs(mem_dir)
    var ok_all = True
    if store.has_baseline_snap:
        ref bs = store.baseline_snap
        var ents_s = String("[")
        for i in range(len(bs.entities)):
            if i > 0:
                ents_s += ","
            ref e = bs.entities[i]
            ents_s += (
                '{"editor_id":' + json_quote(String(e.editor_id))
                + ',"name":' + json_quote(e.name)
                + ',"position":' + _mem_fmt_vec3(e.position)
                + ',"scale":' + _mem_fmt_vec3(e.scale)
                + ',"material_id":' + String(e.material_id)
                + ',"visible":' + ("true" if e.visible else "false")
                + ',"enabled":' + ("true" if e.enabled else "false")
                + "}"
            )
        ents_s += "]"
        var snap_json = (
            '{"version":1,"has_baseline":true'
            + ',"label":' + json_quote(bs.label)
            + ',"mood_name":' + json_quote(bs.mood_name)
            + ',"exposure":' + String(Float64(bs.exposure))
            + ',"fog_density":' + String(Float64(bs.fog_density))
            + ',"floating_count":' + String(bs.floating_count)
            + ',"penetration_count":' + String(bs.penetration_count)
            + ',"state_hash":' + json_quote(String(bs.state_hash))
            + ',"entities":' + ents_s + "}\n"
        )
        var snap_bytes = _mem_str_bytes(snap_json)
        ok_all = write_bytes(mem_dir + "/scene_baseline.json", snap_bytes) and ok_all
    var diff_json = store.last_diff.to_json() + "\n"
    var diff_bytes = _mem_str_bytes(diff_json)
    ok_all = write_bytes(mem_dir + "/last_diff.json", diff_bytes) and ok_all
    return ok_all


def load_memory_scene_state(mut store: AgentMemoryStore, mem_dir: String) -> Bool:
    """Restores persisted `baseline_snap` and `last_diff` from `.flint/memory/` (`#090`)."""
    if mem_dir.byte_length() == 0:
        return False
    var loaded_any = False
    var base_path = mem_dir + "/scene_baseline.json"
    if file_size(base_path) > 0:
        var bdoc = parse_json(read_bytes(base_path))
        if bdoc.valid and bdoc.root >= 0 and bdoc.nodes[bdoc.root].kind == 5:
            var snap = SceneSnapshotDigest(bdoc.text(bdoc.object_get(bdoc.root, "label"), "baseline"))
            snap.mood_name = bdoc.text(bdoc.object_get(bdoc.root, "mood_name"), "default")
            snap.exposure = Float32(bdoc.number(bdoc.object_get(bdoc.root, "exposure"), 1.0))
            snap.fog_density = Float32(bdoc.number(bdoc.object_get(bdoc.root, "fog_density"), 0.0))
            snap.floating_count = bdoc.integer(bdoc.object_get(bdoc.root, "floating_count"), 0)
            snap.penetration_count = bdoc.integer(bdoc.object_get(bdoc.root, "penetration_count"), 0)
            snap.state_hash = _mem_parse_u64_node(bdoc, bdoc.object_get(bdoc.root, "state_hash"))
            var earr = bdoc.object_get(bdoc.root, "entities")
            if earr >= 0 and bdoc.nodes[earr].kind == 4:
                for i in range(bdoc.array_size(earr)):
                    var en = bdoc.at(earr, i)
                    if en < 0 or bdoc.nodes[en].kind != 5:
                        continue
                    snap.entities.append(
                        SceneEntitySnap(
                            editor_id=_mem_parse_u64_node(bdoc, bdoc.object_get(en, "editor_id")),
                            name=bdoc.text(bdoc.object_get(en, "name"), ""),
                            position=_mem_parse_vec3(bdoc, bdoc.object_get(en, "position"), Vec3()),
                            scale=_mem_parse_vec3(bdoc, bdoc.object_get(en, "scale"), Vec3(1.0, 1.0, 1.0)),
                            material_id=bdoc.integer(bdoc.object_get(en, "material_id"), 0),
                            visible=bdoc.boolean(bdoc.object_get(en, "visible"), True),
                            enabled=bdoc.boolean(bdoc.object_get(en, "enabled"), True),
                        )
                    )
            store.set_baseline_snapshot(snap^)
            loaded_any = True

    var diff_path = mem_dir + "/last_diff.json"
    if file_size(diff_path) > 0:
        var ddoc = parse_json(read_bytes(diff_path))
        if ddoc.valid and ddoc.root >= 0 and ddoc.nodes[ddoc.root].kind == 5:
            var diff = SemanticSceneDiff(
                ddoc.text(ddoc.object_get(ddoc.root, "from"), "before"),
                ddoc.text(ddoc.object_get(ddoc.root, "to"), "after"),
            )
            var a_arr = ddoc.object_get(ddoc.root, "added")
            if a_arr >= 0 and ddoc.nodes[a_arr].kind == 4:
                for i in range(ddoc.array_size(a_arr)):
                    var it = ddoc.at(a_arr, i)
                    if it >= 0 and ddoc.nodes[it].kind == 5:
                        diff.added_ids.append(_mem_parse_u64_node(ddoc, ddoc.object_get(it, "editor_id")))
                        diff.added_names.append(ddoc.text(ddoc.object_get(it, "name"), ""))
            var r_arr = ddoc.object_get(ddoc.root, "removed")
            if r_arr >= 0 and ddoc.nodes[r_arr].kind == 4:
                for i in range(ddoc.array_size(r_arr)):
                    var it = ddoc.at(r_arr, i)
                    if it >= 0 and ddoc.nodes[it].kind == 5:
                        diff.removed_ids.append(_mem_parse_u64_node(ddoc, ddoc.object_get(it, "editor_id")))
                        diff.removed_names.append(ddoc.text(ddoc.object_get(it, "name"), ""))
            var m_arr = ddoc.object_get(ddoc.root, "moved")
            if m_arr >= 0 and ddoc.nodes[m_arr].kind == 4:
                for i in range(ddoc.array_size(m_arr)):
                    var it = ddoc.at(m_arr, i)
                    if it >= 0 and ddoc.nodes[it].kind == 5:
                        diff.moved_ids.append(_mem_parse_u64_node(ddoc, ddoc.object_get(it, "editor_id")))
                        diff.moved_names.append(ddoc.text(ddoc.object_get(it, "name"), ""))
                        diff.moved_deltas.append(_mem_parse_vec3(ddoc, ddoc.object_get(it, "delta"), Vec3()))
            var mc_arr = ddoc.object_get(ddoc.root, "material_changed_ids")
            if mc_arr >= 0 and ddoc.nodes[mc_arr].kind == 4:
                for i in range(ddoc.array_size(mc_arr)):
                    diff.material_changed_ids.append(_mem_parse_u64_node(ddoc, ddoc.at(mc_arr, i)))
            diff.mood_changed = ddoc.boolean(ddoc.object_get(ddoc.root, "mood_changed"), False)
            diff.prev_mood = ddoc.text(ddoc.object_get(ddoc.root, "prev_mood"), "")
            diff.next_mood = ddoc.text(ddoc.object_get(ddoc.root, "next_mood"), "")
            diff.exposure_delta = Float32(ddoc.number(ddoc.object_get(ddoc.root, "exposure_delta"), 0.0))
            diff.fog_delta = Float32(ddoc.number(ddoc.object_get(ddoc.root, "fog_delta"), 0.0))
            diff.delta_floating = ddoc.integer(ddoc.object_get(ddoc.root, "delta_floating"), 0)
            diff.delta_penetrations = ddoc.integer(ddoc.object_get(ddoc.root, "delta_penetrations"), 0)
            diff.flip_delta = ddoc.number(ddoc.object_get(ddoc.root, "flip_delta"), 0.0)
            store.last_diff = diff^
            loaded_any = True
    return loaded_any


def save_critic_verdict_state(
    critic: AgentCritic,
    web_preview_source: String,
    web_parity_flip: Float64,
    mem_dir: String,
) -> Bool:
    """Persists `AgentCritic.last_verdict` + WebGPU parity metadata to `.flint/memory/last_verdict.json` (`#090`)."""
    if mem_dir.byte_length() == 0:
        return False
    _ = make_dirs(mem_dir)
    ref v = critic.last_verdict
    var rem_s = String("[")
    for i in range(len(v.remediation)):
        if i > 0:
            rem_s += ","
        rem_s += json_quote(v.remediation[i])
    rem_s += "]"
    var body = (
        '{"version":1'
        + ',"passed":' + ("true" if v.passed else "false")
        + ',"ratchet_advanced":' + ("true" if v.ratchet_advanced else "false")
        + ',"should_rollback":' + ("true" if v.should_rollback else "false")
        + ',"rolled_back":' + ("true" if v.rolled_back else "false")
        + ',"spatial_status":' + String(v.spatial_status)
        + ',"visual_status":' + String(v.visual_status)
        + ',"gameplay_status":' + String(v.gameplay_status)
        + ',"web_status":' + String(v.web_status)
        + ',"flip_mean":' + String(v.flip_mean)
        + ',"flip_delta":' + String(v.flip_delta)
        + ',"health_score":' + String(v.health_score)
        + ',"ab_split_png_path":' + json_quote(v.ab_split_png_path)
        + ',"remediation":' + rem_s
        + ',"web_preview_source":' + json_quote(web_preview_source)
        + ',"web_parity_flip":' + String(web_parity_flip)
        + "}\n"
    )
    var verdict_bytes = _mem_str_bytes(body)
    return write_bytes(mem_dir + "/last_verdict.json", verdict_bytes)


def load_critic_verdict_state(
    mut critic: AgentCritic,
    mut web_preview_source: String,
    mut web_parity_flip: Float64,
    mem_dir: String,
) -> Bool:
    """Restores persisted `AgentCritic.last_verdict` + WebGPU parity metadata from `.flint/memory/last_verdict.json` (`#090`)."""
    if mem_dir.byte_length() == 0:
        return False
    var path = mem_dir + "/last_verdict.json"
    if file_size(path) <= 0:
        return False
    var doc = parse_json(read_bytes(path))
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
        return False
    var v = CriticVerdict()
    v.passed = doc.boolean(doc.object_get(doc.root, "passed"), True)
    v.ratchet_advanced = doc.boolean(doc.object_get(doc.root, "ratchet_advanced"), False)
    v.should_rollback = doc.boolean(doc.object_get(doc.root, "should_rollback"), False)
    v.rolled_back = doc.boolean(doc.object_get(doc.root, "rolled_back"), False)
    v.spatial_status = doc.integer(doc.object_get(doc.root, "spatial_status"), v.spatial_status)
    v.visual_status = doc.integer(doc.object_get(doc.root, "visual_status"), v.visual_status)
    v.gameplay_status = doc.integer(doc.object_get(doc.root, "gameplay_status"), v.gameplay_status)
    v.web_status = doc.integer(doc.object_get(doc.root, "web_status"), v.web_status)
    v.flip_mean = doc.number(doc.object_get(doc.root, "flip_mean"), 0.0)
    v.flip_delta = doc.number(doc.object_get(doc.root, "flip_delta"), 0.0)
    v.health_score = doc.number(doc.object_get(doc.root, "health_score"), 1.0)
    v.ab_split_png_path = doc.text(doc.object_get(doc.root, "ab_split_png_path"), "")
    var r_arr = doc.object_get(doc.root, "remediation")
    if r_arr >= 0 and doc.nodes[r_arr].kind == 4:
        for i in range(doc.array_size(r_arr)):
            var rs = doc.text(doc.at(r_arr, i), "")
            if rs.byte_length() > 0:
                v.remediation.append(rs)
    var ws = doc.text(doc.object_get(doc.root, "web_preview_source"), "")
    if ws.byte_length() > 0:
        v.web_preview_source = ws
        web_preview_source = ws
    critic.last_verdict = v^
    web_parity_flip = max(0.0, doc.number(doc.object_get(doc.root, "web_parity_flip"), web_parity_flip))
    return True



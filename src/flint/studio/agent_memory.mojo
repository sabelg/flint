"""Persistent Git-Committable Project Memory & Semantic Scene Diff (`flint.studio.agent_memory`).

Provides zero-dependency, git-committable `.flint/memory/` storage backed by human-readable
JSON & Markdown files (`decisions.json`, `style_bible.md`, `materials.json`, `regressions.json`)
served live through `flint://memory/*` MCP v2 resources and `memory.read` / `memory.write` tools,
plus a deterministic `diff_scene_snapshots()` Semantic Scene Diff engine.
"""
from std.collections import Dict, List
from std.math import abs, max, sqrt
from flint.app.engine_app import Resource
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.platform.os import make_dirs, read_bytes, write_bytes
from flint.studio.agent_bus import (
    ROLE_EXTERNAL_MCP,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
    agent_role_short_tag,
)

comptime MEMORY_SUBDIR: String = ".flint/memory"
comptime MEMORY_FILE_DECISIONS: String = "decisions.json"
comptime MEMORY_FILE_STYLE_BIBLE: String = "style_bible.md"
comptime MEMORY_FILE_MATERIALS: String = "materials.json"
comptime MEMORY_FILE_REGRESSIONS: String = "regressions.json"

comptime MEMORY_URI_DECISIONS: String = "flint://memory/decisions"
comptime MEMORY_URI_STYLE_BIBLE: String = "flint://memory/style_bible"
comptime MEMORY_URI_MATERIAL_LIBRARY: String = "flint://memory/material_library"
comptime MEMORY_URI_REGRESSIONS: String = "flint://memory/regressions"
comptime MEMORY_URI_DIGEST: String = "flint://memory/digest"
comptime MEMORY_URI_SCENE_DIFF: String = "flint://memory/scene_diff"


def _fmt_f64_short(v: Float64) -> String:
    var neg = v < 0.0
    var av = -v if neg else v
    var scaled = Int(av * 1000.0 + 0.5)
    var whole = scaled // 1000
    var frac = scaled % 1000
    var frac_s = String(frac)
    if frac < 10:
        frac_s = "00" + frac_s
    elif frac < 100:
        frac_s = "0" + frac_s
    return ("-" if neg else "") + String(whole) + "." + frac_s


def _fmt_v3_json(v: Vec3) -> String:
    return (
        "["
        + _fmt_f64_short(Float64(v.x))
        + ","
        + _fmt_f64_short(Float64(v.y))
        + ","
        + _fmt_f64_short(Float64(v.z))
        + "]"
    )


def _str_to_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


struct MemoryDecision(Copyable, Movable):
    """Single recorded project preference, approval/rejection rule, or architectural choice."""
    var id: String
    var category: String
    var key: String
    var value: String
    var rationale: String
    var author_role: String
    var pinned: Bool

    def __init__(
        out self,
        id: String = "",
        category: String = "decision",
        key: String = "",
        value: String = "",
        rationale: String = "",
        author_role: String = "Studio",
        pinned: Bool = False,
    ):
        self.id = id
        self.category = category
        self.key = key
        self.value = value
        self.rationale = rationale
        self.author_role = author_role
        self.pinned = pinned

    def to_json(self) -> String:
        return (
            '{"id":'
            + json_quote(self.id)
            + ',"category":'
            + json_quote(self.category)
            + ',"key":'
            + json_quote(self.key)
            + ',"value":'
            + json_quote(self.value)
            + ',"rationale":'
            + json_quote(self.rationale)
            + ',"author_role":'
            + json_quote(self.author_role)
            + ',"pinned":'
            + ("true" if self.pinned else "false")
            + "}"
        )


struct MemoryMaterialEntry(Copyable, Movable):
    """Saved procedural PBR / fitted material recipe in `.flint/memory/materials.json`."""
    var name: String
    var recipe_json: String
    var source_image: String
    var tags: String

    def __init__(
        out self,
        name: String = "",
        recipe_json: String = "{}",
        source_image: String = "",
        tags: String = "",
    ):
        self.name = name
        self.recipe_json = recipe_json
        self.source_image = source_image
        self.tags = tags

    def to_json(self) -> String:
        return (
            '{"name":'
            + json_quote(self.name)
            + ',"recipe_json":'
            + json_quote(self.recipe_json)
            + ',"source_image":'
            + json_quote(self.source_image)
            + ',"tags":'
            + json_quote(self.tags)
            + "}"
        )


struct MemoryRegressionEntry(Copyable, Movable):
    """Pinned `.flrp` deterministic playtest regression check."""
    var id: String
    var name: String
    var flrp_path: String
    var invariant: String
    var expected_hash: String
    var last_passed: Bool

    def __init__(
        out self,
        id: String = "",
        name: String = "",
        flrp_path: String = "",
        invariant: String = "",
        expected_hash: String = "",
        last_passed: Bool = True,
    ):
        self.id = id
        self.name = name
        self.flrp_path = flrp_path
        self.invariant = invariant
        self.expected_hash = expected_hash
        self.last_passed = last_passed

    def to_json(self) -> String:
        return (
            '{"id":'
            + json_quote(self.id)
            + ',"name":'
            + json_quote(self.name)
            + ',"flrp_path":'
            + json_quote(self.flrp_path)
            + ',"invariant":'
            + json_quote(self.invariant)
            + ',"expected_hash":'
            + json_quote(self.expected_hash)
            + ',"last_passed":'
            + ("true" if self.last_passed else "false")
            + "}"
        )


struct SceneEntitySnap(Copyable, Movable):
    """Lightweight semantic snapshot of a single Studio entity for checkpoint diffing."""
    var editor_id: UInt64
    var name: String
    var position: Vec3
    var scale: Vec3
    var material_id: Int
    var visible: Bool
    var enabled: Bool

    def __init__(
        out self,
        editor_id: UInt64 = 0,
        name: String = "",
        position: Vec3 = Vec3(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        material_id: Int = 0,
        visible: Bool = True,
        enabled: Bool = True,
    ):
        self.editor_id = editor_id
        self.name = name
        self.position = position
        self.scale = scale
        self.material_id = material_id
        self.visible = visible
        self.enabled = enabled


struct SceneSnapshotDigest(Copyable, Movable):
    """Compact semantic scene digest captured at stage boundaries or user checkpoints."""
    var label: String
    var entities: List[SceneEntitySnap]
    var mood_name: String
    var exposure: Float32
    var fog_density: Float32
    var floating_count: Int
    var penetration_count: Int
    var state_hash: UInt64

    def __init__(out self, label: String = "checkpoint"):
        self.label = label
        self.entities = List[SceneEntitySnap]()
        self.mood_name = "default"
        self.exposure = Float32(1.0)
        self.fog_density = Float32(0.0)
        self.floating_count = 0
        self.penetration_count = 0
        self.state_hash = UInt64(0)

    def __init__(out self, *, copy: Self):
        self.label = copy.label
        self.entities = copy.entities.copy()
        self.mood_name = copy.mood_name
        self.exposure = copy.exposure
        self.fog_density = copy.fog_density
        self.floating_count = copy.floating_count
        self.penetration_count = copy.penetration_count
        self.state_hash = copy.state_hash


struct SemanticSceneDiff(Copyable, Movable):
    """Structured semantic delta between two `SceneSnapshotDigest` captures."""
    var from_label: String
    var to_label: String
    var added_ids: List[UInt64]
    var added_names: List[String]
    var removed_ids: List[UInt64]
    var removed_names: List[String]
    var moved_ids: List[UInt64]
    var moved_names: List[String]
    var moved_deltas: List[Vec3]
    var material_changed_ids: List[UInt64]
    var mood_changed: Bool
    var prev_mood: String
    var next_mood: String
    var exposure_delta: Float32
    var fog_delta: Float32
    var delta_floating: Int
    var delta_penetrations: Int
    var flip_delta: Float64

    def __init__(out self, from_label: String = "before", to_label: String = "after"):
        self.from_label = from_label
        self.to_label = to_label
        self.added_ids = List[UInt64]()
        self.added_names = List[String]()
        self.removed_ids = List[UInt64]()
        self.removed_names = List[String]()
        self.moved_ids = List[UInt64]()
        self.moved_names = List[String]()
        self.moved_deltas = List[Vec3]()
        self.material_changed_ids = List[UInt64]()
        self.mood_changed = False
        self.prev_mood = ""
        self.next_mood = ""
        self.exposure_delta = Float32(0.0)
        self.fog_delta = Float32(0.0)
        self.delta_floating = 0
        self.delta_penetrations = 0
        self.flip_delta = Float64(0.0)

    def __init__(out self, *, copy: Self):
        self.from_label = copy.from_label
        self.to_label = copy.to_label
        self.added_ids = copy.added_ids.copy()
        self.added_names = copy.added_names.copy()
        self.removed_ids = copy.removed_ids.copy()
        self.removed_names = copy.removed_names.copy()
        self.moved_ids = copy.moved_ids.copy()
        self.moved_names = copy.moved_names.copy()
        self.moved_deltas = copy.moved_deltas.copy()
        self.material_changed_ids = copy.material_changed_ids.copy()
        self.mood_changed = copy.mood_changed
        self.prev_mood = copy.prev_mood
        self.next_mood = copy.next_mood
        self.exposure_delta = copy.exposure_delta
        self.fog_delta = copy.fog_delta
        self.delta_floating = copy.delta_floating
        self.delta_penetrations = copy.delta_penetrations
        self.flip_delta = copy.flip_delta

    def total_changes(self) -> Int:
        return (
            len(self.added_ids)
            + len(self.removed_ids)
            + len(self.moved_ids)
            + len(self.material_changed_ids)
            + (1 if self.mood_changed else 0)
        )

    def to_json(self) -> String:
        var added_s = String("[")
        for i in range(len(self.added_ids)):
            if i > 0:
                added_s += ","
            added_s += (
                '{"editor_id":'
                + String(self.added_ids[i])
                + ',"name":'
                + json_quote(self.added_names[i])
                + "}"
            )
        added_s += "]"

        var rem_s = String("[")
        for i in range(len(self.removed_ids)):
            if i > 0:
                rem_s += ","
            rem_s += (
                '{"editor_id":'
                + String(self.removed_ids[i])
                + ',"name":'
                + json_quote(self.removed_names[i])
                + "}"
            )
        rem_s += "]"

        var mov_s = String("[")
        for i in range(len(self.moved_ids)):
            if i > 0:
                mov_s += ","
            mov_s += (
                '{"editor_id":'
                + String(self.moved_ids[i])
                + ',"name":'
                + json_quote(self.moved_names[i])
                + ',"delta":'
                + _fmt_v3_json(self.moved_deltas[i])
                + "}"
            )
        mov_s += "]"

        var mat_s = String("[")
        for i in range(len(self.material_changed_ids)):
            if i > 0:
                mat_s += ","
            mat_s += String(self.material_changed_ids[i])
        mat_s += "]"

        return (
            '{"from":'
            + json_quote(self.from_label)
            + ',"to":'
            + json_quote(self.to_label)
            + ',"total_changes":'
            + String(self.total_changes())
            + ',"added":'
            + added_s
            + ',"removed":'
            + rem_s
            + ',"moved":'
            + mov_s
            + ',"material_changed_ids":'
            + mat_s
            + ',"mood_changed":'
            + ("true" if self.mood_changed else "false")
            + ',"prev_mood":'
            + json_quote(self.prev_mood)
            + ',"next_mood":'
            + json_quote(self.next_mood)
            + ',"exposure_delta":'
            + _fmt_f64_short(Float64(self.exposure_delta))
            + ',"fog_delta":'
            + _fmt_f64_short(Float64(self.fog_delta))
            + ',"delta_floating":'
            + String(self.delta_floating)
            + ',"delta_penetrations":'
            + String(self.delta_penetrations)
            + ',"flip_delta":'
            + _fmt_f64_short(self.flip_delta)
            + "}"
        )


def diff_scene_snapshots(
    before: SceneSnapshotDigest,
    after: SceneSnapshotDigest,
    flip_delta: Float64 = 0.0,
) -> SemanticSceneDiff:
    """Computes a deterministic semantic delta between two scene snapshots."""
    var out = SemanticSceneDiff(before.label, after.label)
    out.prev_mood = before.mood_name
    out.next_mood = after.mood_name
    out.mood_changed = before.mood_name != after.mood_name
    out.exposure_delta = after.exposure - before.exposure
    out.fog_delta = after.fog_density - before.fog_density
    out.delta_floating = after.floating_count - before.floating_count
    out.delta_penetrations = after.penetration_count - before.penetration_count
    out.flip_delta = flip_delta

    var before_map = Dict[UInt64, Int]()
    for i in range(len(before.entities)):
        before_map[before.entities[i].editor_id] = i

    var after_map = Dict[UInt64, Int]()
    for i in range(len(after.entities)):
        after_map[after.entities[i].editor_id] = i

    for i in range(len(after.entities)):
        ref ae = after.entities[i]
        var bi = before_map.get(ae.editor_id, -1)
        if bi < 0:
            out.added_ids.append(ae.editor_id)
            out.added_names.append(ae.name)
        else:
            ref be = before.entities[bi]
            var dp = Vec3(
                ae.position.x - be.position.x,
                ae.position.y - be.position.y,
                ae.position.z - be.position.z,
            )
            var d2 = dp.x * dp.x + dp.y * dp.y + dp.z * dp.z
            if d2 > Float32(1.0e-6):
                out.moved_ids.append(ae.editor_id)
                out.moved_names.append(ae.name)
                out.moved_deltas.append(dp)
            if ae.material_id != be.material_id:
                out.material_changed_ids.append(ae.editor_id)

    for i in range(len(before.entities)):
        ref be = before.entities[i]
        if after_map.get(be.editor_id, -1) < 0:
            out.removed_ids.append(be.editor_id)
            out.removed_names.append(be.name)

    return out^


struct AgentMemoryStore(Copyable, Movable, Resource):
    """Git-committable `.flint/memory/` persistent project memory backing `flint://memory/*`."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F4D454D32)

    var workspace_root: String
    var loaded: Bool
    var decisions: List[MemoryDecision]
    var style_bible: String
    var materials: List[MemoryMaterialEntry]
    var regressions: List[MemoryRegressionEntry]
    var has_baseline_snap: Bool
    var baseline_snap: SceneSnapshotDigest
    var last_diff: SemanticSceneDiff
    var next_decision_seq: Int

    def __init__(out self, workspace_root: String = ""):
        self.workspace_root = workspace_root
        self.loaded = False
        self.decisions = List[MemoryDecision]()
        self.style_bible = (
            "# Project Style Bible\n"
            + "- Keep scene grounding deterministic (0 floating props, 0 solid penetrations).\n"
            + "- Preserve artistic mood and lighting hierarchy across iterations.\n"
        )
        self.materials = List[MemoryMaterialEntry]()
        self.regressions = List[MemoryRegressionEntry]()
        self.has_baseline_snap = False
        self.baseline_snap = SceneSnapshotDigest("baseline")
        self.last_diff = SemanticSceneDiff("baseline", "live")
        self.next_decision_seq = 1

    def __init__(out self, *, copy: Self):
        self.workspace_root = copy.workspace_root
        self.loaded = copy.loaded
        self.decisions = copy.decisions.copy()
        self.style_bible = copy.style_bible
        self.materials = copy.materials.copy()
        self.regressions = copy.regressions.copy()
        self.has_baseline_snap = copy.has_baseline_snap
        self.baseline_snap = copy.baseline_snap.copy()
        self.last_diff = copy.last_diff.copy()
        self.next_decision_seq = copy.next_decision_seq

    def memory_dir(self, root_override: String = "") -> String:
        var base = root_override if root_override.byte_length() > 0 else self.workspace_root
        if base.byte_length() == 0:
            return MEMORY_SUBDIR
        var clean = base
        while clean.byte_length() > 1 and clean[byte = clean.byte_length() - 1] == "/":
            var next_clean = String(clean[byte = 0 : clean.byte_length() - 1])
            clean = next_clean
        return clean + "/" + MEMORY_SUBDIR

    def decisions_json(self) -> String:
        var out = String('{"version":1,"decisions":[')
        for i in range(len(self.decisions)):
            if i > 0:
                out += ","
            out += self.decisions[i].to_json()
        out += "]}"
        return out

    def materials_json(self) -> String:
        var out = String('{"version":1,"materials":[')
        for i in range(len(self.materials)):
            if i > 0:
                out += ","
            out += self.materials[i].to_json()
        out += "]}"
        return out

    def regressions_json(self) -> String:
        var out = String('{"version":1,"regressions":[')
        for i in range(len(self.regressions)):
            if i > 0:
                out += ","
            out += self.regressions[i].to_json()
        out += "]}"
        return out

    def save_to_disk(self, root_override: String = "") -> Bool:
        """Persists all 4 git-committable `.flint/memory/` files to disk."""
        var dir_path = self.memory_dir(root_override)
        if not make_dirs(dir_path):
            return False
        var b1 = _str_to_bytes(self.decisions_json() + "\n")
        var b2 = _str_to_bytes(self.style_bible)
        var b3 = _str_to_bytes(self.materials_json() + "\n")
        var b4 = _str_to_bytes(self.regressions_json() + "\n")
        var ok1 = write_bytes(dir_path + "/" + MEMORY_FILE_DECISIONS, b1)
        var ok2 = write_bytes(dir_path + "/" + MEMORY_FILE_STYLE_BIBLE, b2)
        var ok3 = write_bytes(dir_path + "/" + MEMORY_FILE_MATERIALS, b3)
        var ok4 = write_bytes(dir_path + "/" + MEMORY_FILE_REGRESSIONS, b4)
        return ok1 and ok2 and ok3 and ok4

    def load_from_disk(mut self, root_override: String = "") -> Bool:
        """Loads existing `.flint/memory/` JSON/Markdown files if present on disk."""
        if root_override.byte_length() > 0:
            self.workspace_root = root_override
        var dir_path = self.memory_dir(root_override)
        var loaded_any = False

        var dec_bytes = read_bytes(dir_path + "/" + MEMORY_FILE_DECISIONS)
        if len(dec_bytes) > 0:
            var doc = parse_json(dec_bytes)
            if doc.valid:
                var arr = doc.object_get(doc.root, "decisions")
                if arr >= 0 and doc.nodes[arr].kind == 4:
                    self.decisions.clear()
                    var n = doc.array_size(arr)
                    for i in range(n):
                        var item = doc.at(arr, i)
                        if item >= 0 and doc.nodes[item].kind == 5:
                            var d = MemoryDecision(
                                id=doc.text(doc.object_get(item, "id"), "dec_" + String(i + 1)),
                                category=doc.text(doc.object_get(item, "category"), "decision"),
                                key=doc.text(doc.object_get(item, "key"), ""),
                                value=doc.text(doc.object_get(item, "value"), ""),
                                rationale=doc.text(doc.object_get(item, "rationale"), ""),
                                author_role=doc.text(doc.object_get(item, "author_role"), "Studio"),
                                pinned=doc.boolean(doc.object_get(item, "pinned"), False),
                            )
                            self.decisions.append(d^)
                    self.next_decision_seq = max(self.next_decision_seq, len(self.decisions) + 1)
                    loaded_any = True

        var sb_bytes = read_bytes(dir_path + "/" + MEMORY_FILE_STYLE_BIBLE)
        if len(sb_bytes) > 0:
            self.style_bible = String(unsafe_from_utf8=sb_bytes)
            loaded_any = True

        var mat_bytes = read_bytes(dir_path + "/" + MEMORY_FILE_MATERIALS)
        if len(mat_bytes) > 0:
            var doc = parse_json(mat_bytes)
            if doc.valid:
                var arr = doc.object_get(doc.root, "materials")
                if arr >= 0 and doc.nodes[arr].kind == 4:
                    self.materials.clear()
                    var n = doc.array_size(arr)
                    for i in range(n):
                        var item = doc.at(arr, i)
                        if item >= 0 and doc.nodes[item].kind == 5:
                            var m = MemoryMaterialEntry(
                                name=doc.text(doc.object_get(item, "name"), ""),
                                recipe_json=doc.text(doc.object_get(item, "recipe_json"), "{}"),
                                source_image=doc.text(doc.object_get(item, "source_image"), ""),
                                tags=doc.text(doc.object_get(item, "tags"), ""),
                            )
                            self.materials.append(m^)
                    loaded_any = True

        var reg_bytes = read_bytes(dir_path + "/" + MEMORY_FILE_REGRESSIONS)
        if len(reg_bytes) > 0:
            var doc = parse_json(reg_bytes)
            if doc.valid:
                var arr = doc.object_get(doc.root, "regressions")
                if arr >= 0 and doc.nodes[arr].kind == 4:
                    self.regressions.clear()
                    var n = doc.array_size(arr)
                    for i in range(n):
                        var item = doc.at(arr, i)
                        if item >= 0 and doc.nodes[item].kind == 5:
                            var r = MemoryRegressionEntry(
                                id=doc.text(doc.object_get(item, "id"), "reg_" + String(i + 1)),
                                name=doc.text(doc.object_get(item, "name"), ""),
                                flrp_path=doc.text(doc.object_get(item, "flrp_path"), ""),
                                invariant=doc.text(doc.object_get(item, "invariant"), ""),
                                expected_hash=doc.text(doc.object_get(item, "expected_hash"), ""),
                                last_passed=doc.boolean(doc.object_get(item, "last_passed"), True),
                            )
                            self.regressions.append(r^)
                    loaded_any = True

        self.loaded = True
        return loaded_any

    def upsert_decision(
        mut self,
        key: String,
        value: String,
        category: String = "decision",
        rationale: String = "",
        author_role: String = "Studio",
        pinned: Bool = False,
    ) -> String:
        """Inserts or updates a project decision by `key` and returns its ID."""
        for i in range(len(self.decisions)):
            if self.decisions[i].key == key and key.byte_length() > 0:
                self.decisions[i].value = value
                self.decisions[i].category = category
                if rationale.byte_length() > 0:
                    self.decisions[i].rationale = rationale
                self.decisions[i].author_role = author_role
                self.decisions[i].pinned = pinned or self.decisions[i].pinned
                return self.decisions[i].id
        var did = "dec_" + String(self.next_decision_seq)
        self.next_decision_seq += 1
        self.decisions.append(
            MemoryDecision(did, category, key, value, rationale, author_role, pinned)
        )
        return did

    def record_approval_decision(
        mut self,
        approved: Bool,
        tool_or_key: String,
        detail: String,
        role: UInt8 = ROLE_EXTERNAL_MCP,
    ) -> String:
        """Records human approve/reject feedback so future sessions respect user taste."""
        var cat = "approval" if approved else "rejection"
        var val = ("approved: " if approved else "rejected: ") + detail
        return self.upsert_decision(
            key=cat + ":" + tool_or_key,
            value=val,
            category=cat,
            rationale="Recorded from Studio approval gate",
            author_role=agent_role_short_tag(role),
            pinned=(not approved),
        )

    def save_material_recipe(
        mut self,
        name: String,
        recipe_json: String,
        source_image: String = "",
        tags: String = "",
    ):
        for i in range(len(self.materials)):
            if self.materials[i].name == name:
                self.materials[i].recipe_json = recipe_json
                self.materials[i].source_image = source_image
                self.materials[i].tags = tags
                return
        self.materials.append(MemoryMaterialEntry(name, recipe_json, source_image, tags))

    def pin_regression(
        mut self,
        id: String,
        name: String,
        flrp_path: String,
        invariant: String,
        expected_hash: String = "",
        last_passed: Bool = True,
    ):
        for i in range(len(self.regressions)):
            if self.regressions[i].id == id:
                self.regressions[i].name = name
                self.regressions[i].flrp_path = flrp_path
                self.regressions[i].invariant = invariant
                self.regressions[i].expected_hash = expected_hash
                self.regressions[i].last_passed = last_passed
                return
        self.regressions.append(
            MemoryRegressionEntry(id, name, flrp_path, invariant, expected_hash, last_passed)
        )

    def set_baseline_snapshot(mut self, var snap: SceneSnapshotDigest):
        self.baseline_snap = snap^
        self.has_baseline_snap = True

    def compute_and_store_diff(
        mut self,
        live_snap: SceneSnapshotDigest,
        flip_delta: Float64 = 0.0,
    ) -> SemanticSceneDiff:
        if not self.has_baseline_snap:
            self.baseline_snap = live_snap.copy()
            self.has_baseline_snap = True
        var d = diff_scene_snapshots(self.baseline_snap, live_snap, flip_delta)
        self.last_diff = d.copy()
        return d^

    def read_entry(self, scope: String, key: String = "") -> Tuple[Bool, String]:
        """Handles `memory.read(scope, key)` queries."""
        if scope == "style_bible":
            return (True, '{"ok":true,"scope":"style_bible","content":' + json_quote(self.style_bible) + "}")
        if scope == "materials" or scope == "material_library":
            if key.byte_length() > 0:
                for i in range(len(self.materials)):
                    if self.materials[i].name == key:
                        return (True, '{"ok":true,"scope":"materials","entry":' + self.materials[i].to_json() + "}")
                return (False, '{"ok":false,"error":"material not found","key":' + json_quote(key) + "}")
            return (True, '{"ok":true,"scope":"materials","data":' + self.materials_json() + "}")
        if scope == "regressions":
            if key.byte_length() > 0:
                for i in range(len(self.regressions)):
                    if self.regressions[i].id == key or self.regressions[i].name == key:
                        return (True, '{"ok":true,"scope":"regressions","entry":' + self.regressions[i].to_json() + "}")
                return (False, '{"ok":false,"error":"regression not found","key":' + json_quote(key) + "}")
            return (True, '{"ok":true,"scope":"regressions","data":' + self.regressions_json() + "}")
        if scope == "scene_diff":
            return (True, '{"ok":true,"scope":"scene_diff","diff":' + self.last_diff.to_json() + "}")
        if scope == "digest":
            return (True, '{"ok":true,"scope":"digest","text":' + json_quote(self.build_preamble_digest()) + "}")
        if scope == "all":
            return (
                True,
                '{"ok":true,"scope":"all","decisions":'
                + self.decisions_json()
                + ',"materials":'
                + self.materials_json()
                + ',"regressions":'
                + self.regressions_json()
                + ',"style_bible":'
                + json_quote(self.style_bible)
                + "}",
            )
        # Default: decisions
        if key.byte_length() > 0:
            for i in range(len(self.decisions)):
                if self.decisions[i].key == key or self.decisions[i].id == key:
                    return (True, '{"ok":true,"scope":"decisions","entry":' + self.decisions[i].to_json() + "}")
            return (False, '{"ok":false,"error":"decision not found","key":' + json_quote(key) + "}")
        return (True, '{"ok":true,"scope":"decisions","data":' + self.decisions_json() + "}")

    def write_entry(
        mut self,
        scope: String,
        key: String,
        value: String,
        category: String = "decision",
        rationale: String = "",
        author_role: String = "Studio",
        pinned: Bool = False,
        persist_disk: Bool = True,
    ) -> Tuple[Bool, String]:
        """Handles `memory.write(...)` mutations and persists to `.flint/memory/`."""
        if scope == "style_bible":
            if key == "append":
                self.style_bible += "\n" + value
            else:
                self.style_bible = value
            var saved = self.save_to_disk() if persist_disk and self.workspace_root.byte_length() > 0 else True
            return (
                True,
                '{"ok":true,"scope":"style_bible","bytes":'
                + String(self.style_bible.byte_length())
                + ',"persisted":'
                + ("true" if saved else "false")
                + "}",
            )
        if scope == "materials" or scope == "material_library":
            if key.byte_length() == 0:
                return (False, '{"ok":false,"error":"materials write requires key (material name)"}')
            self.save_material_recipe(key, value, rationale, category)
            var saved = self.save_to_disk() if persist_disk and self.workspace_root.byte_length() > 0 else True
            return (
                True,
                '{"ok":true,"scope":"materials","name":'
                + json_quote(key)
                + ',"count":'
                + String(len(self.materials))
                + ',"persisted":'
                + ("true" if saved else "false")
                + "}",
            )
        if scope == "regressions":
            if key.byte_length() == 0:
                return (False, '{"ok":false,"error":"regressions write requires key (regression id)"}')
            self.pin_regression(key, key, value, rationale, category, True)
            var saved = self.save_to_disk() if persist_disk and self.workspace_root.byte_length() > 0 else True
            return (
                True,
                '{"ok":true,"scope":"regressions","id":'
                + json_quote(key)
                + ',"count":'
                + String(len(self.regressions))
                + ',"persisted":'
                + ("true" if saved else "false")
                + "}",
            )
        if key.byte_length() == 0:
            return (False, '{"ok":false,"error":"decisions write requires non-empty key"}')
        var did = self.upsert_decision(key, value, category, rationale, author_role, pinned)
        var saved = self.save_to_disk() if persist_disk and self.workspace_root.byte_length() > 0 else True
        return (
            True,
            '{"ok":true,"scope":"decisions","id":'
            + json_quote(did)
            + ',"key":'
            + json_quote(key)
            + ',"count":'
            + String(len(self.decisions))
            + ',"persisted":'
            + ("true" if saved else "false")
            + "}",
        )

    def render_digest(self, max_bytes: Int = 1400) -> String:
        """Compact `<1.5 KB` project memory digest for ACP session preambles & prompts."""
        return self.build_preamble_digest(max_bytes)

    def build_preamble_digest(self, max_bytes: Int = 1400) -> String:
        """Builds a compact project memory digest for ACP session startup.

        Honors `MemoryDecision.pinned`: every pinned decision (including human rejections)
        is emitted first and is NEVER evicted past the 8-item cap. Remaining unpinned
        decisions fill any remaining slots up to 8 (newest first), and `style_bible` is
        trimmed on a safe UTF-8 boundary to fit within `max_bytes`.
        """
        var out = String("# Flint Project Memory Digest\n")
        if len(self.decisions) > 0:
            var pinned_indices = List[Int]()
            var unpinned_indices = List[Int]()
            for i in range(len(self.decisions)):
                if self.decisions[i].pinned:
                    pinned_indices.append(i)
                else:
                    unpinned_indices.append(i)
            out += "## Pinned Decisions (" + String(len(pinned_indices)) + " pinned, " + String(len(self.decisions)) + " total)\n"
            for pi in range(len(pinned_indices)):
                ref d = self.decisions[pinned_indices[pi]]
                out += "- [PINNED][" + d.category + "] " + d.key + " = " + d.value + "\n"
            var unpinned_slots = 8 - len(pinned_indices)
            if unpinned_slots > 0 and len(unpinned_indices) > 0:
                var start_u = max(0, len(unpinned_indices) - unpinned_slots)
                for ui in range(start_u, len(unpinned_indices)):
                    ref d = self.decisions[unpinned_indices[ui]]
                    out += "- [" + d.category + "] " + d.key + " = " + d.value + "\n"
        var pinned_end_bytes = out.byte_length()
        if len(self.materials) > 0:
            var mat_block = String("## Saved Materials (" + String(len(self.materials)) + "): ")
            for i in range(len(self.materials)):
                if i > 0:
                    mat_block += ", "
                mat_block += self.materials[i].name
                if i >= 7:
                    break
            mat_block += "\n"
            if out.byte_length() + mat_block.byte_length() <= max_bytes:
                out += mat_block
        if len(self.regressions) > 0:
            var reg_hdr = String("## Pinned Regressions (" + String(len(self.regressions)) + ")\n")
            if out.byte_length() + reg_hdr.byte_length() <= max_bytes:
                out += reg_hdr
                for i in range(len(self.regressions)):
                    if i >= 5:
                        break
                    ref r = self.regressions[i]
                    var line = "- " + r.id + " (" + r.flrp_path + "): " + r.invariant + "\n"
                    if out.byte_length() + line.byte_length() <= max_bytes:
                        out += line
        var n_diff_changes = (
            len(self.last_diff.added_ids)
            + len(self.last_diff.removed_ids)
            + len(self.last_diff.moved_ids)
            + len(self.last_diff.material_changed_ids)
            + (1 if self.last_diff.mood_changed else 0)
        )
        if n_diff_changes > 0:
            var diff_line = (
                "## Recent Scene Diff ("
                + self.last_diff.from_label
                + " -> "
                + self.last_diff.to_label
                + "): +"
                + String(len(self.last_diff.added_ids))
                + " / -"
                + String(len(self.last_diff.removed_ids))
                + " / ~"
                + String(len(self.last_diff.moved_ids))
                + " moved"
                + (" / mood:" + self.last_diff.next_mood if self.last_diff.mood_changed else "")
                + "\n"
            )
            if out.byte_length() + diff_line.byte_length() <= max_bytes:
                out += diff_line
        if self.style_bible.byte_length() > 0:
            var sb_hdr = String("## Style Bible\n")
            var avail = max_bytes - out.byte_length() - sb_hdr.byte_length()
            if avail > 0:
                if self.style_bible.byte_length() <= avail:
                    out += sb_hdr + self.style_bible
                else:
                    # Trim on a UTF-8 lead-byte boundary (never mid-codepoint)
                    var cut = avail
                    var sb_bytes = self.style_bible.as_bytes()
                    while cut > 0 and (sb_bytes[cut] & UInt8(0xC0)) == UInt8(0x80):
                        cut -= 1
                    if cut > 0:
                        out += sb_hdr + String(self.style_bible[byte = 0 : cut])
        # Never truncate pinned decisions even if max_bytes is smaller than the pinned block
        if out.byte_length() > max_bytes and max_bytes >= pinned_end_bytes:
            var cut = max_bytes
            var ob = out.as_bytes()
            while cut > pinned_end_bytes and (ob[cut] & UInt8(0xC0)) == UInt8(0x80):
                cut -= 1
            return String(out[byte = 0 : cut])
        return out

    def render_resource(self, uri: String) -> Tuple[Bool, String, String]:
        """Serves `flint://memory/*` MCP resources as `(found, mime_type, text)`."""
        if uri == MEMORY_URI_DECISIONS:
            return (True, "application/json", self.decisions_json())
        if uri == MEMORY_URI_STYLE_BIBLE:
            return (True, "text/markdown", self.style_bible)
        if uri == MEMORY_URI_MATERIAL_LIBRARY or uri == "flint://memory/materials":
            return (True, "application/json", self.materials_json())
        if uri == MEMORY_URI_REGRESSIONS:
            return (True, "application/json", self.regressions_json())
        if uri == MEMORY_URI_DIGEST:
            return (True, "text/markdown", self.build_preamble_digest())
        if uri == MEMORY_URI_SCENE_DIFF:
            return (True, "application/json", self.last_diff.to_json())
        return (False, "application/json", "")

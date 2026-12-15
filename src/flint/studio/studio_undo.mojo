"""Flint Studio Undo/Redo Stack, Budget Eviction & Per-Entity Delta Transactions (`studio_undo.mojo`).

Standalone undo/redo subsystem extracted from `studio_app.mojo` (zero dependency on `FlintStudioState`):
  - `TX_*` op codes, `MAX_UNDO_STACK`, `MAX_UNDO_BLOB_BYTES`, `ENTITY_DELTA_FOURCC`.
  - `EditorTransaction` supporting both full LZ4 world snapshots (for structural / spawn / despawn /
    reparent / load / bulk operations) and lightweight per-entity delta blobs (`EDLT` v1) for
    single-entity transform, name, and material slider edits.
  - LZ4 undo blob packing (`pack_undo_blob`), in-place front eviction (`drop_undo_front`),
    total history byte accounting (`undo_history_bytes_of`), and save-point-preserving budget
    enforcement (`enforce_undo_budget`).
  - Generic single-entity delta capture & restore (`capture_entity_delta_blob`, `restore_entity_delta_blob`).
"""
from std.collections import Dict
from std.math import max, min
from std.memory import bitcast
from flint.core.lz4 import lz4_pack, lz4_packed_raw_size
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import Entity, World
from flint.net.coop_oplog import (
    ACTOR_HUMAN,
    CoopOp,
    CoopOpLog,
    CoopPeerPresence,
    EDLT_OP_DESPAWN,
    EDLT_OP_ENV_PATCH,
    EDLT_OP_PATCH_COMPONENT,
    EDLT_OP_PATCH_MATERIAL,
    EDLT_OP_PATCH_META,
    EDLT_OP_PATCH_TRANSFORM,
    EDLT_OP_REPARENT,
    EDLT_OP_SPAWN,
    EDLT_OP_TWEAK_SET,
    EDLT_V2_MTU_BYTES,
    EDLT_V2_VERSION,
    FIELD_MASK_MAT_ALL,
    FIELD_MASK_TRANSFORM_ALL,
    HybridLogicalClock,
    OP_CAP_ADMIN_ANY_ENTITY,
    OP_CAP_ALL,
    decode_component_payload,
    decode_edlt_v2,
    decode_edlt_v2_batch,
    decode_material_payload,
    decode_transform_payload,
    encode_component_payload,
    encode_edlt_v2,
    encode_edlt_v2_batch,
    encode_material_payload,
    encode_transform_payload,
)
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    ReplayWindow64,
    aead_open,
    aead_seal,
)
from flint.net.kex import (
    NOISE_PATTERN_XX,
    NoiseHandshakeState,
)
from flint.render.plugin import MaterialOverrideComponent, MeshRendererComponent
from flint.scene.transform_hierarchy import LocalTransform, SerializableComponent, clear_parent, set_parent
from flint.studio.studio_scene_io import IncrementalAutosaveJournal, StudioArtEnvState, _copy_str_u64_dict

comptime TX_SPAWN_ENTITY: Int = 1
comptime TX_DESPAWN_ENTITY: Int = 2
comptime TX_PATCH_ENTITY: Int = 3
comptime TX_REPARENT_ENTITY: Int = 4
comptime TX_BATCH_EDIT: Int = 5
comptime TX_FILE_EDIT: Int = 6
comptime TX_TIMELINE_EDIT: Int = 7

comptime MAX_UNDO_STACK: Int = 512
comptime MAX_UNDO_BLOB_BYTES: Int = 64 * 1024 * 1024
comptime ENTITY_DELTA_FOURCC: UInt32 = fourcc("EDLT")
comptime ENTITY_DELTA_VERSION_V2: UInt32 = UInt32(EDLT_V2_VERSION)


struct EditorTransaction(Copyable, Movable):
    var op: Int
    var entity_id: Int
    var affected_ids: List[Int]
    var before_world_blob: List[UInt8]
    var after_world_blob: List[UInt8]
    var is_entity_delta: Bool
    """True when this transaction stores a lightweight single-entity `EDLT` delta instead of full world blobs."""
    var before_delta_blob: List[UInt8]
    var after_delta_blob: List[UInt8]
    var prev_selected_id: Int
    var next_selected_id: Int
    var prev_selected_ids: List[Int]
    var next_selected_ids: List[Int]
    var prev_anchor_id: Int
    var next_anchor_id: Int
    var coalesce_key: UInt64
    var label: String
    var external_mat_reload_epochs: Dict[String, UInt64]
    var tx_id: UInt64
    var agent_id: Int
    var step_id: UInt64
    var changes_scene_path: Bool
    """A scene load: undo / redo also switch `scene_file_path`, so a save after undoing a load writes
    the scene the user is looking at to *its* file, never over the file that was loaded."""
    var prev_scene_path: String
    var next_scene_path: String
    var prev_saved_tx_id: UInt64
    """The save point before a load, so undoing the load knows whether the old file is clean again."""
    var load_leaves_clean: Bool
    """A plain load (not an autosave recovery) leaves the scene matching its file, so redo is clean."""
    var changes_art_view: Bool
    var prev_cam_pos: Vec3
    var prev_cam_target: Vec3
    var prev_fov_y_deg: Float32
    var next_cam_pos: Vec3
    var next_cam_target: Vec3
    var next_fov_y_deg: Float32
    var prev_art_env: StudioArtEnvState
    var next_art_env: StudioArtEnvState
    # Causal EDLT v2 co-editing metadata (backwards-compatible defaults for single-user undo)
    var peer_id: UInt16
    var hlc_ms: UInt64
    var hlc_ctr: UInt16
    var coop_entity_id: UInt64
    var before_edlt_v2_op: List[UInt8]
    var after_edlt_v2_op: List[UInt8]
    var before_edlt_v2_ops: List[List[UInt8]]
    var after_edlt_v2_ops: List[List[UInt8]]
    # File edit transaction (shared by Rig panel & anim.*/gen.* MCP tools)
    var file_path: String
    var file_before: List[UInt8]
    var file_after: List[UInt8]
    var file_existed: Bool
    # Timeline edit delta transaction (`TX_TIMELINE_EDIT`, unified Ctrl+Z / Ctrl+Y)
    var timeline_before_json: String
    var timeline_after_json: String

    def __init__(out self, op: Int = TX_PATCH_ENTITY, entity_id: Int = 0, label: String = "Edit"):
        self.op = op
        self.entity_id = entity_id
        self.affected_ids = List[Int]()
        self.before_world_blob = List[UInt8]()
        self.after_world_blob = List[UInt8]()
        self.is_entity_delta = False
        self.before_delta_blob = List[UInt8]()
        self.after_delta_blob = List[UInt8]()
        self.prev_selected_id = -1
        self.next_selected_id = -1
        self.prev_selected_ids = List[Int]()
        self.next_selected_ids = List[Int]()
        self.prev_anchor_id = -1
        self.next_anchor_id = -1
        self.coalesce_key = 0
        self.label = label
        self.external_mat_reload_epochs = Dict[String, UInt64]()
        self.tx_id = UInt64(0)
        self.agent_id = 0
        self.step_id = UInt64(0)
        self.changes_scene_path = False
        self.prev_scene_path = String()
        self.next_scene_path = String()
        self.prev_saved_tx_id = UInt64(0xFFFFFFFFFFFFFFFF)
        self.load_leaves_clean = False
        self.changes_art_view = False
        self.prev_cam_pos = Vec3()
        self.prev_cam_target = Vec3()
        self.prev_fov_y_deg = Float32(52.0)
        self.next_cam_pos = Vec3()
        self.next_cam_target = Vec3()
        self.next_fov_y_deg = Float32(52.0)
        self.prev_art_env = StudioArtEnvState()
        self.next_art_env = StudioArtEnvState()
        self.peer_id = UInt16(0)
        self.hlc_ms = UInt64(0)
        self.hlc_ctr = UInt16(0)
        self.coop_entity_id = UInt64(0)
        self.before_edlt_v2_op = List[UInt8]()
        self.after_edlt_v2_op = List[UInt8]()
        self.before_edlt_v2_ops = List[List[UInt8]]()
        self.after_edlt_v2_ops = List[List[UInt8]]()
        self.file_path = String()
        self.file_before = List[UInt8]()
        self.file_after = List[UInt8]()
        self.file_existed = False
        self.timeline_before_json = String()
        self.timeline_after_json = String()

    def __init__(out self, *, copy: Self):
        self.op = copy.op
        self.entity_id = copy.entity_id
        self.affected_ids = copy.affected_ids.copy()
        self.before_world_blob = copy.before_world_blob.copy()
        self.after_world_blob = copy.after_world_blob.copy()
        self.is_entity_delta = copy.is_entity_delta
        self.before_delta_blob = copy.before_delta_blob.copy()
        self.after_delta_blob = copy.after_delta_blob.copy()
        self.prev_selected_id = copy.prev_selected_id
        self.next_selected_id = copy.next_selected_id
        self.prev_selected_ids = copy.prev_selected_ids.copy()
        self.next_selected_ids = copy.next_selected_ids.copy()
        self.prev_anchor_id = copy.prev_anchor_id
        self.next_anchor_id = copy.next_anchor_id
        self.coalesce_key = copy.coalesce_key
        self.label = copy.label
        self.external_mat_reload_epochs = _copy_str_u64_dict(copy.external_mat_reload_epochs)
        self.tx_id = copy.tx_id
        self.agent_id = copy.agent_id
        self.step_id = copy.step_id
        self.changes_scene_path = copy.changes_scene_path
        self.prev_scene_path = copy.prev_scene_path
        self.next_scene_path = copy.next_scene_path
        self.prev_saved_tx_id = copy.prev_saved_tx_id
        self.load_leaves_clean = copy.load_leaves_clean
        self.changes_art_view = copy.changes_art_view
        self.prev_cam_pos = copy.prev_cam_pos
        self.prev_cam_target = copy.prev_cam_target
        self.prev_fov_y_deg = copy.prev_fov_y_deg
        self.next_cam_pos = copy.next_cam_pos
        self.next_cam_target = copy.next_cam_target
        self.next_fov_y_deg = copy.next_fov_y_deg
        self.prev_art_env = copy.prev_art_env.copy()
        self.next_art_env = copy.next_art_env.copy()
        self.peer_id = copy.peer_id
        self.hlc_ms = copy.hlc_ms
        self.hlc_ctr = copy.hlc_ctr
        self.coop_entity_id = copy.coop_entity_id
        self.before_edlt_v2_op = copy.before_edlt_v2_op.copy()
        self.after_edlt_v2_op = copy.after_edlt_v2_op.copy()
        self.before_edlt_v2_ops = List[List[UInt8]](capacity=len(copy.before_edlt_v2_ops))
        for i in range(len(copy.before_edlt_v2_ops)):
            self.before_edlt_v2_ops.append(copy.before_edlt_v2_ops[i].copy())
        self.after_edlt_v2_ops = List[List[UInt8]](capacity=len(copy.after_edlt_v2_ops))
        for i in range(len(copy.after_edlt_v2_ops)):
            self.after_edlt_v2_ops.append(copy.after_edlt_v2_ops[i].copy())
        self.file_path = copy.file_path
        self.file_before = copy.file_before.copy()
        self.file_after = copy.file_after.copy()
        self.file_existed = copy.file_existed
        self.timeline_before_json = copy.timeline_before_json
        self.timeline_after_json = copy.timeline_after_json

    def approx_bytes(self) -> Int:
        var extra_ops = 0
        for i in range(len(self.before_edlt_v2_ops)):
            extra_ops += len(self.before_edlt_v2_ops[i])
        for i in range(len(self.after_edlt_v2_ops)):
            extra_ops += len(self.after_edlt_v2_ops[i])
        return (
            len(self.before_world_blob)
            + len(self.after_world_blob)
            + len(self.before_delta_blob)
            + len(self.after_delta_blob)
            + len(self.before_edlt_v2_op)
            + len(self.after_edlt_v2_op)
            + extra_ops
            + len(self.file_before)
            + len(self.file_after)
            + self.timeline_before_json.byte_length()
            + self.timeline_after_json.byte_length()
            + 128
        )


def pack_undo_blob(var raw: List[UInt8]) -> List[UInt8]:
    """Undo keeps two world blobs per step; LZ4-packing them (with an integrity hash) cuts undo memory
    several-fold. Already-packed and tiny blobs are kept as they are."""
    if len(raw) < 1024 or lz4_packed_raw_size(raw) >= 0:
        return raw^
    var packed = lz4_pack(raw)
    if len(packed) >= len(raw):
        return raw^
    return packed^


def undo_history_bytes_of(
    undo_stack: List[EditorTransaction],
    redo_stack: List[EditorTransaction],
) -> Int:
    """Approximate bytes held by undo *and* redo history."""
    var total = 0
    for i in range(len(undo_stack)):
        total += undo_stack[i].approx_bytes()
    for i in range(len(redo_stack)):
        total += redo_stack[i].approx_bytes()
    return total


def drop_undo_front(mut stack: List[EditorTransaction], n: Int):
    """Removes the `n` oldest entries in place: entries are moved down (swapped), never deep-copied."""
    if n <= 0:
        return
    var count = len(stack)
    for i in range(n, count):
        stack.swap_elements(i - n, i)
    for _ in range(min(n, count)):
        _ = stack.pop()


def enforce_undo_budget(
    mut undo_stack: List[EditorTransaction],
    mut redo_stack: List[EditorTransaction],
    budget_bytes: Int,
    mut saved_tx_id: UInt64,
):
    """Keeps history within `MAX_UNDO_STACK` entries and `budget_bytes` (undo + redo), evicting
    the oldest undo entries first, then the furthest redo entries. The newest undo entry is always
    kept. When the saved state's entry is evicted, the save point moves to wherever it is still
    reachable (the bottom of the stack), or becomes unreachable so undo never fakes a clean scene."""
    var total = undo_history_bytes_of(undo_stack, redo_stack)
    var n = len(undo_stack)
    var drop = 0
    while n - drop > 1 and (n - drop > MAX_UNDO_STACK or total > budget_bytes):
        total -= undo_stack[drop].approx_bytes()
        drop += 1
    if drop > 0:
        var last_dropped = undo_stack[drop - 1].tx_id
        var saved_dropped = saved_tx_id == UInt64(0)
        for k in range(drop):
            if undo_stack[k].tx_id == saved_tx_id:
                saved_dropped = True
        if saved_tx_id == last_dropped:
            saved_tx_id = UInt64(0)  # the empty-undo state *is* the saved one now
        elif saved_dropped:
            saved_tx_id = UInt64(0xFFFFFFFFFFFFFFFF)
        drop_undo_front(undo_stack, drop)
    var rdrop = 0
    while rdrop < len(redo_stack) and total > budget_bytes:
        total -= redo_stack[rdrop].approx_bytes()
        rdrop += 1
    drop_undo_front(redo_stack, rdrop)


def _write_opt_comp[C: SerializableComponent](world: World, e: Entity, mut w: BlobWriter):
    var p = world.get_ptr[C](e)
    if p:
        w.u8(UInt8(1))
        w.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        p.value()[unsafe_offset=0].write_bin(w)
        w.end()
    else:
        w.u8(UInt8(0))


def _restore_opt_comp[C: SerializableComponent](mut world: World, e: Entity, mut r: BlobReader) raises:
    var present = r.u8()
    if r.failed:
        raise Error("Truncated entity delta component presence")
    if present != UInt8(0):
        var ver = r.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var comp = C.read_bin(r, ver)
        r.leave()
        _ = world.insert[C](e, comp^)
    else:
        if world.has[C](e):
            _ = world.remove[C](e)


def capture_entity_delta_blob[
    MetaT: SerializableComponent,
    StyleT: SerializableComponent,
](world: World, e: Entity) -> List[UInt8]:
    """Serializes the single-entity editable component state (`LocalTransform`, `MeshRendererComponent`,
    `MaterialOverrideComponent`, `MetaT`, `StyleT`) into a compact `EDLT` v1 blob (~150-300 bytes)."""
    if not e.valid() or not world.is_alive(e):
        return List[UInt8]()
    var w = BlobWriter()
    w.begin(ENTITY_DELTA_FOURCC, 1)
    _write_opt_comp[LocalTransform](world, e, w)
    _write_opt_comp[MeshRendererComponent](world, e, w)
    _write_opt_comp[MaterialOverrideComponent](world, e, w)
    _write_opt_comp[MetaT](world, e, w)
    _write_opt_comp[StyleT](world, e, w)
    w.end()
    var out = List[UInt8]()
    swap(out, w.data)
    return out^


def restore_entity_delta_blob[
    MetaT: SerializableComponent,
    StyleT: SerializableComponent,
](mut world: World, e: Entity, data: List[UInt8]) -> Bool:
    """Restores a single entity's editable components from an `EDLT` v1 delta blob."""
    if len(data) == 0 or not e.valid() or not world.is_alive(e):
        return False
    var r = BlobReader(data.copy())
    try:
        _ = r.enter(ENTITY_DELTA_FOURCC, 1)
        _restore_opt_comp[LocalTransform](world, e, r)
        _restore_opt_comp[MeshRendererComponent](world, e, r)
        _restore_opt_comp[MaterialOverrideComponent](world, e, r)
        _restore_opt_comp[MetaT](world, e, r)
        _restore_opt_comp[StyleT](world, e, r)
        r.leave()
        return not r.failed
    except:
        return False


def encode_transform_delta_blob(pos: Vec3, rot: Quat, scale: Vec3) -> List[UInt8]:
    """Encodes a standalone `ENTITY_DELTA_FOURCC` + `LocalTransform.SCHEMA_FOURCC` pre-edit payload."""
    var w = BlobWriter()
    w.begin(ENTITY_DELTA_FOURCC, 1)
    w.u8(UInt8(1))
    w.begin(LocalTransform.SCHEMA_FOURCC, LocalTransform.SCHEMA_VERSION)
    LocalTransform(pos, rot, scale).write_bin(w)
    w.end()
    w.end()
    var out = List[UInt8]()
    swap(out, w.data)
    return out^


def decode_entity_delta_transform(data: List[UInt8]) -> Tuple[Bool, Vec3, Quat, Vec3]:
    """Extracts the pre-edit `LocalTransform` (`SCHEMA_FOURCC`) from an `ENTITY_DELTA_FOURCC` blob."""
    if len(data) == 0:
        return (False, Vec3(), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    var r = BlobReader(data.copy())
    try:
        _ = r.enter(ENTITY_DELTA_FOURCC, 1)
        var present = r.u8()
        if r.failed or present == UInt8(0):
            return (False, Vec3(), Quat.identity(), Vec3(1.0, 1.0, 1.0))
        var ver = r.enter(LocalTransform.SCHEMA_FOURCC, LocalTransform.SCHEMA_VERSION)
        var tr = LocalTransform.read_bin(r, ver)
        r.leave()
        if r.failed:
            return (False, Vec3(), Quat.identity(), Vec3(1.0, 1.0, 1.0))
        return (True, tr.translation, tr.rotation, tr.scale)
    except:
        return (False, Vec3(), Quat.identity(), Vec3(1.0, 1.0, 1.0))


# ============================================================================
# Causal `EDLT` v2 Co-Editing & Per-Peer Selective Undo Hooks
# ============================================================================

def _edlt_op_coalesce_signature(op: CoopOp) -> String:
    """Identifies the target slot of an `EDLT` v2 op so coalesced edits preserve the initial
    `before_edlt_v2_op` for the same target while preserving distinct ops as a multi-op batch (`#101`)."""
    var base = String(Int(op.op_kind)) + ":" + String(op.entity_id)
    if op.op_kind == EDLT_OP_PATCH_COMPONENT:
        var bin_chk = is_binary_component_payload(op.payload)
        if bin_chk[0]:
            return base + ":bcmp:" + String(bin_chk[1])
        var dec_c = decode_component_patch_payload(op.payload)
        if dec_c[0]:
            return base + ":json:" + dec_c[1]
    elif op.op_kind == EDLT_OP_TWEAK_SET:
        var tw = decode_tweak_payload(op.payload)
        if tw[0]:
            return base + ":tweak:" + tw[1]
    return base^


def append_or_coalesce_transaction_hlc(
    mut tx: EditorTransaction,
    hlc: HybridLogicalClock,
    coop_entity_id: UInt64,
    before_op: CoopOp,
    after_op: CoopOp,
    preserve_initial_before: Bool = True,
):
    """Attaches or coalesces causal `EDLT` v2 HLC metadata and binary before/after ops onto `tx` (`#101`):
    - First op populates `before_edlt_v2_op` / `after_edlt_v2_op` AND `before_edlt_v2_ops[0]` / `after_edlt_v2_ops[0]`.
    - Repeated coalesced edits to the SAME `(op_kind, entity_id, component/tweak)` preserve the INITIAL
      `before_edlt_v2_op` and advance only `after_edlt_v2_op`!
    - Distinct ops within the same transaction/coalesced edit append to `before_edlt_v2_ops` / `after_edlt_v2_ops`
      so multi-component or transform+component batches undo/redo atomically without clobbering."""
    tx.peer_id = hlc.peer_id
    tx.hlc_ms = hlc.ms
    tx.hlc_ctr = hlc.ctr
    if tx.coop_entity_id == UInt64(0) or coop_entity_id != UInt64(0):
        tx.coop_entity_id = coop_entity_id
    var b_enc = encode_edlt_v2(before_op)
    var a_enc = encode_edlt_v2(after_op)
    if len(tx.before_edlt_v2_ops) == 0 and len(tx.before_edlt_v2_op) > 0:
        tx.before_edlt_v2_ops.append(tx.before_edlt_v2_op.copy())
        tx.after_edlt_v2_ops.append(tx.after_edlt_v2_op.copy())
    if len(tx.before_edlt_v2_ops) == 0:
        tx.before_edlt_v2_op = b_enc.copy()
        tx.after_edlt_v2_op = a_enc.copy()
        tx.before_edlt_v2_ops.append(b_enc^)
        tx.after_edlt_v2_ops.append(a_enc^)
        return
    var sig_new = _edlt_op_coalesce_signature(after_op)
    for i in range(len(tx.before_edlt_v2_ops)):
        var dec_ex = decode_edlt_v2(tx.before_edlt_v2_ops[i], 0)
        if dec_ex[0] and _edlt_op_coalesce_signature(dec_ex[1]) == sig_new:
            if not preserve_initial_before:
                tx.before_edlt_v2_ops[i] = b_enc.copy()
                if i == 0:
                    tx.before_edlt_v2_op = b_enc.copy()
            if i < len(tx.after_edlt_v2_ops):
                tx.after_edlt_v2_ops[i] = a_enc.copy()
            else:
                tx.after_edlt_v2_ops.append(a_enc.copy())
            if i == 0:
                tx.after_edlt_v2_op = a_enc.copy()
            return
    tx.before_edlt_v2_ops.append(b_enc^)
    tx.after_edlt_v2_ops.append(a_enc^)


def stamp_transaction_hlc(
    mut tx: EditorTransaction,
    hlc: HybridLogicalClock,
    coop_entity_id: UInt64,
    before_op: CoopOp,
    after_op: CoopOp,
):
    """Attaches causal `EDLT` v2 HLC metadata and compact binary before/after ops to `tx`,
    preserving initial `before_edlt_v2_op` and multi-op batches during coalesced edits (`#101`)."""
    append_or_coalesce_transaction_hlc(tx, hlc, coop_entity_id, before_op, after_op, preserve_initial_before=True)


def make_inverse_edlt_v2_ops(
    tx: EditorTransaction, mut clock: HybridLogicalClock, physical_ms: UInt64
) -> List[CoopOp]:
    """Emits ALL inverse causal `EDLT` v2 ops (reverse order) stamped with fresh HLCs (`#101`)."""
    var out = List[CoopOp]()
    if len(tx.before_edlt_v2_ops) > 0:
        for rev in range(len(tx.before_edlt_v2_ops) - 1, -1, -1):
            var dec = decode_edlt_v2(tx.before_edlt_v2_ops[rev], 0)
            if dec[0]:
                var inv = dec[1].copy()
                inv.hlc = clock.tick_local(physical_ms)
                out.append(inv^)
        return out^
    if len(tx.before_edlt_v2_op) > 0:
        var dec = decode_edlt_v2(tx.before_edlt_v2_op, 0)
        if dec[0]:
            var inv = dec[1].copy()
            inv.hlc = clock.tick_local(physical_ms)
            out.append(inv^)
    return out^


def make_forward_edlt_v2_ops(
    tx: EditorTransaction, mut clock: HybridLogicalClock, physical_ms: UInt64
) -> List[CoopOp]:
    """Emits ALL forward causal `EDLT` v2 ops stamped with fresh HLCs for redo (`#101`)."""
    var out = List[CoopOp]()
    if len(tx.after_edlt_v2_ops) > 0:
        for i in range(len(tx.after_edlt_v2_ops)):
            var dec = decode_edlt_v2(tx.after_edlt_v2_ops[i], 0)
            if dec[0]:
                var op = dec[1].copy()
                op.hlc = clock.tick_local(physical_ms)
                out.append(op^)
        return out^
    if len(tx.after_edlt_v2_op) > 0:
        var dec1 = decode_edlt_v2(tx.after_edlt_v2_op, 0)
        if dec1[0]:
            var op = dec1[1].copy()
            op.hlc = clock.tick_local(physical_ms)
            out.append(op^)
            return out^
        var dec = decode_edlt_v2_batch(tx.after_edlt_v2_op)
        for i in range(len(dec)):
            var op = dec[i].copy()
            op.hlc = clock.tick_local(physical_ms)
            out.append(op^)
    return out^


def pop_selective_peer_undo(
    mut undo_stack: List[EditorTransaction],
    local_peer_id: UInt16,
) -> Tuple[Bool, EditorTransaction]:
    """Figma-style per-peer selective undo: removes and returns the newest transaction authored
    by `local_peer_id` without rolling back intervening teammate or AI agent edits."""
    var target_idx = -1
    for i in range(len(undo_stack) - 1, -1, -1):
        if undo_stack[i].peer_id == local_peer_id:
            target_idx = i
            break
    if target_idx < 0:
        return (False, EditorTransaction())
    var chosen = undo_stack[target_idx].copy()
    for i in range(target_idx + 1, len(undo_stack)):
        undo_stack.swap_elements(i - 1, i)
    _ = undo_stack.pop()
    return (True, chosen^)


def make_inverse_edlt_v2_op(tx: EditorTransaction, new_hlc: HybridLogicalClock) -> Tuple[Bool, CoopOp]:
    """Emits an inverse causal `EDLT` v2 op stamped with a fresh HLC from `tx.before_edlt_v2_op`."""
    if len(tx.before_edlt_v2_op) == 0:
        return (False, CoopOp())
    var dec = decode_edlt_v2(tx.before_edlt_v2_op, 0)
    if not dec[0]:
        return (False, CoopOp())
    var inv = dec[1].copy()
    inv.hlc = new_hlc
    return (True, inv^)


def capture_edlt_v2_transform_op(
    world: World,
    e: Entity,
    coop_entity_id: UInt64,
    hlc: HybridLogicalClock,
    actor_kind: UInt8 = ACTOR_HUMAN,
) -> Tuple[Bool, CoopOp]:
    """Captures an entity's `LocalTransform` as a compact (~81 B) causal `EDLT` v2 transform op."""
    if not e.valid() or not world.is_alive(e):
        return (False, CoopOp())
    var tp = world.get_ptr[LocalTransform](e)
    if not tp:
        return (False, CoopOp())
    ref tr = tp.value()[unsafe_offset=0]
    var payload = encode_transform_payload(tr.translation, tr.rotation, tr.scale)
    return (
        True,
        CoopOp(hlc, EDLT_OP_PATCH_TRANSFORM, actor_kind, coop_entity_id, 0, FIELD_MASK_TRANSFORM_ALL, payload^),
    )


def capture_edlt_v2_material_op(
    world: World,
    e: Entity,
    coop_entity_id: UInt64,
    hlc: HybridLogicalClock,
    actor_kind: UInt8 = ACTOR_HUMAN,
) -> Tuple[Bool, CoopOp]:
    """Captures an entity's `MaterialOverrideComponent` as a compact (~77 B) causal `EDLT` v2 op."""
    if not e.valid() or not world.is_alive(e):
        return (False, CoopOp())
    var mp = world.get_ptr[MaterialOverrideComponent](e)
    if not mp:
        return (False, CoopOp())
    ref mat = mp.value()[unsafe_offset=0]
    var payload = encode_material_payload(mat.base_color, mat.roughness, mat.metallic, mat.emissive, mat.opacity)
    return (
        True,
        CoopOp(hlc, EDLT_OP_PATCH_MATERIAL, actor_kind, coop_entity_id, 0, FIELD_MASK_MAT_ALL, payload^),
    )


def encode_tweak_payload(key: String, val: Float32) -> List[UInt8]:
    """Packs `(key, val)` matching `CoopOpLog`'s `EDLT_OP_TWEAK_SET` wire format (`u16 len + utf8 + f32`)."""
    var kb = key.as_bytes()
    var klen = len(kb)
    var out = List[UInt8](capacity=2 + klen + 4)
    out.append(UInt8(klen & 0xFF))
    out.append(UInt8((klen >> 8) & 0xFF))
    for i in range(klen):
        out.append(kb[i])
    var bits = bitcast[DType.uint32](val)
    out.append(UInt8(bits & 0xFF))
    out.append(UInt8((bits >> 8) & 0xFF))
    out.append(UInt8((bits >> 16) & 0xFF))
    out.append(UInt8((bits >> 24) & 0xFF))
    return out^


def decode_tweak_payload(payload: List[UInt8]) -> Tuple[Bool, String, Float32]:
    if len(payload) < 6:
        return (False, "", Float32(0.0))
    var klen = Int(UInt16(payload[0]) | (UInt16(payload[1]) << 8))
    if len(payload) < 2 + klen + 4:
        return (False, "", Float32(0.0))
    var kb = List[UInt8](capacity=klen)
    for i in range(klen):
        kb.append(payload[2 + i])
    var off = 2 + klen
    var bits = (
        UInt32(payload[off])
        | (UInt32(payload[off + 1]) << 8)
        | (UInt32(payload[off + 2]) << 16)
        | (UInt32(payload[off + 3]) << 24)
    )
    return (True, String(unsafe_from_utf8=kb), bitcast[DType.float32](bits))


def comp_name_to_schema_fourcc(comp_name: String) -> UInt32:
    """Maps a component name deterministically to a non-zero `SCHEMA_FOURCC` for canonical
    `coop_oplog.EDLT_OP_PATCH_COMPONENT` binary payloads."""
    if comp_name == "LightComponent":
        return fourcc("LGHT")
    if comp_name == "CameraComponent":
        return fourcc("CAMR")
    if comp_name == "RigidBodyComponent":
        return fourcc("RGBD")
    if comp_name == "ColliderComponent":
        return fourcc("COLL")
    if comp_name == "AudioSourceComponent":
        return fourcc("AUDS")
    if comp_name == "StudioStyleComponent":
        return fourcc("STYL")
    if comp_name == "BehaviorTreeComponent":
        return fourcc("BTRE")
    if comp_name == "MeshRendererComponent":
        return fourcc("MSHR")
    var h = UInt32(0x811C9DC5)
    var nb = comp_name.as_bytes()
    for i in range(len(nb)):
        h ^= UInt32(nb[i])
        h *= UInt32(0x01000193)
    return h if h != UInt32(0) else fourcc("COMP")


comptime BINARY_COMP_FOURCC: UInt32 = fourcc("BCMP")
comptime COOP_NOISE_FRAME_HDR_BYTES: Int = 14  # "FNCP"(4) + nonce(8) + sender_peer_id(2)
comptime COOP_NOISE_OVERHEAD_BYTES: Int = COOP_NOISE_FRAME_HDR_BYTES + AEAD_TAG_BYTES


def encode_serializable_component_payload[C: SerializableComponent](comp: C) -> List[UInt8]:
    """Encodes any `SerializableComponent` via `BlobWriter` into an `EDLT_OP_PATCH_COMPONENT`
    binary payload (`BINARY_COMP_FOURCC` + `C.SCHEMA_VERSION` + `C.SCHEMA_FOURCC` + `write_bin`)."""
    var bw = BlobWriter()
    bw.begin(BINARY_COMP_FOURCC, C.SCHEMA_VERSION)
    bw.u32(C.SCHEMA_FOURCC)
    comp.write_bin(bw)
    bw.end()
    return encode_component_payload(C.SCHEMA_FOURCC, bw.data)


def decode_serializable_component_payload[C: SerializableComponent](payload: List[UInt8]) -> Optional[C]:
    """Decodes an `EDLT_OP_PATCH_COMPONENT` generic binary `BlobReader` payload for `C`."""
    var dec = decode_component_payload(payload)
    if not dec[0] or dec[1] != C.SCHEMA_FOURCC:
        return None
    var br = BlobReader(dec[2].copy())
    try:
        var ver = br.enter(BINARY_COMP_FOURCC, C.SCHEMA_VERSION)
        var inner_fcc = br.u32()
        if br.failed or inner_fcc != C.SCHEMA_FOURCC:
            return None
        var comp = C.read_bin(br, ver)
        br.leave()
        if br.failed:
            return None
        return comp^
    except:
        return None


def is_binary_component_payload(payload: List[UInt8]) -> Tuple[Bool, UInt32]:
    """Detects whether an `EDLT_OP_PATCH_COMPONENT` payload carries a generic binary `BCMP` blob."""
    var dec = decode_component_payload(payload)
    if not dec[0] or len(dec[2]) < 8:
        return (False, UInt32(0))
    var tag = (
        UInt32(dec[2][0])
        | (UInt32(dec[2][1]) << 8)
        | (UInt32(dec[2][2]) << 16)
        | (UInt32(dec[2][3]) << 24)
    )
    return (tag == BINARY_COMP_FOURCC, dec[1])


def _seal_coop_noise_frame(
    tx_key: AeadKey,
    nonce: UInt64,
    sender_peer_id: UInt16,
    plaintext: List[UInt8],
) -> List[UInt8]:
    """Wraps an `EDLT` v2 batch in an authenticated Noise-PFS ChaCha20-Poly1305 `"FNCP"` frame."""
    var aad = List[UInt8](capacity=COOP_NOISE_FRAME_HDR_BYTES)
    aad.append(UInt8(0x46))  # 'F'
    aad.append(UInt8(0x4E))  # 'N'
    aad.append(UInt8(0x43))  # 'C'
    aad.append(UInt8(0x50))  # 'P'
    for bi in range(8):
        aad.append(UInt8((nonce >> UInt64(bi * 8)) & UInt64(0xFF)))
    aad.append(UInt8(sender_peer_id & UInt16(0xFF)))
    aad.append(UInt8((sender_peer_id >> UInt16(8)) & UInt16(0xFF)))
    var ct_tag = List[UInt8]()
    aead_seal(tx_key, nonce, aad, plaintext, ct_tag)
    var out = List[UInt8](capacity=len(aad) + len(ct_tag))
    for i in range(len(aad)):
        out.append(aad[i])
    for i in range(len(ct_tag)):
        out.append(ct_tag[i])
    return out^


def _open_coop_noise_frame(
    rx_key: AeadKey,
    mut replay: ReplayWindow64,
    frame: List[UInt8],
) -> Tuple[Bool, UInt16, List[UInt8]]:
    """Fail-closed decryption + replay verification for `"FNCP"` Noise-PFS frames."""
    if len(frame) < COOP_NOISE_OVERHEAD_BYTES:
        return (False, UInt16(0), List[UInt8]())
    if (
        frame[0] != UInt8(0x46)
        or frame[1] != UInt8(0x4E)
        or frame[2] != UInt8(0x43)
        or frame[3] != UInt8(0x50)
    ):
        return (False, UInt16(0), List[UInt8]())
    var nonce = UInt64(0)
    for bi in range(8):
        nonce |= UInt64(frame[4 + bi]) << UInt64(bi * 8)
    var sender_peer = UInt16(frame[12]) | (UInt16(frame[13]) << UInt16(8))
    if not replay.would_accept(nonce):
        return (False, UInt16(0), List[UInt8]())
    var aad = List[UInt8](capacity=COOP_NOISE_FRAME_HDR_BYTES)
    for i in range(COOP_NOISE_FRAME_HDR_BYTES):
        aad.append(frame[i])
    var ct_tag = List[UInt8](capacity=len(frame) - COOP_NOISE_FRAME_HDR_BYTES)
    for i in range(COOP_NOISE_FRAME_HDR_BYTES, len(frame)):
        ct_tag.append(frame[i])
    var pt = List[UInt8]()
    if not aead_open(rx_key, nonce, aad, ct_tag, pt):
        return (False, UInt16(0), List[UInt8]())
    replay.record(nonce)
    return (True, sender_peer, pt^)


def encode_component_patch_payload(comp_name: String, patch_json: String) -> List[UInt8]:
    """Encodes an `EDLT_OP_PATCH_COMPONENT` payload using `coop_oplog.encode_component_payload`
    canonical binary wire format (`[u32 SCHEMA_FOURCC | u32 blob_len | BlobWriter(comp_name, patch_json)]`)."""
    var schema_fourcc = comp_name_to_schema_fourcc(comp_name)
    var bw = BlobWriter()
    bw.begin(schema_fourcc, 1)
    bw.text(comp_name)
    bw.text(patch_json)
    bw.end()
    return encode_component_payload(schema_fourcc, bw.data)


def decode_component_patch_payload(payload: List[UInt8]) -> Tuple[Bool, String, String]:
    """Decodes a canonical `coop_oplog.EDLT_OP_PATCH_COMPONENT` payload into `(ok, comp_name, patch_json)`."""
    var dec = decode_component_payload(payload)
    if not dec[0]:
        return (False, String(""), String(""))
    var br = BlobReader(dec[2].copy())
    try:
        _ = br.enter(dec[1], 1)
        var comp_name = br.text()
        var patch_json = br.text()
        br.leave()
        if br.failed:
            return (False, String(""), String(""))
        return (True, comp_name, patch_json)
    except:
        return (False, String(""), String(""))


def _str_to_utf8_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def apply_coop_edlt_v2_to_world(mut world: World, e: Entity, op: CoopOp) -> Bool:
    """Applies a causal `EDLT` v2 op directly into a live Studio ECS `World`."""
    if op.op_kind == EDLT_OP_SPAWN:
        if not e.valid() or not world.is_alive(e):
            return False
        if len(op.payload) >= 40:
            var dec = decode_transform_payload(op.payload)
            if dec[0]:
                _ = world.insert[LocalTransform](e, LocalTransform(dec[1], dec[2], dec[3]))
        return True
    if op.op_kind == EDLT_OP_DESPAWN:
        if e.valid() and world.is_alive(e):
            _ = world.despawn(e)
            return True
        return False
    if not e.valid() or not world.is_alive(e):
        return False
    if op.op_kind == EDLT_OP_PATCH_TRANSFORM:
        var dec = decode_transform_payload(op.payload)
        if not dec[0]:
            return False
        _ = world.insert[LocalTransform](e, LocalTransform(dec[1], dec[2], dec[3]))
        return True
    if op.op_kind == EDLT_OP_PATCH_MATERIAL:
        var dec = decode_material_payload(op.payload)
        if not dec[0]:
            return False
        var mp = world.get_ptr[MaterialOverrideComponent](e)
        var mat = mp.value()[unsafe_offset=0].copy() if mp else MaterialOverrideComponent()
        mat.base_color = dec[1]
        mat.roughness = dec[2]
        mat.metallic = dec[3]
        mat.emissive = dec[4]
        mat.opacity = dec[5]
        mat.enabled = True
        _ = world.insert[MaterialOverrideComponent](e, mat^)
        return True
    if (
        op.op_kind == EDLT_OP_PATCH_META
        or op.op_kind == EDLT_OP_ENV_PATCH
        or op.op_kind == EDLT_OP_TWEAK_SET
        or op.op_kind == EDLT_OP_PATCH_COMPONENT
    ):
        return True
    return False


comptime OP_CAP_DEFAULT_NON_ADMIN: UInt32 = OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY


def _const_time_token_eq(a: String, b: String) -> Bool:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    if len(ab) == 0 or len(ab) != len(bb):
        return False
    var diff: UInt8 = 0
    for i in range(len(ab)):
        diff |= ab[i] ^ bb[i]
    return diff == 0


struct StudioCoopBridge(Movable):
    """Live causal `EDLT` v2 co-editing controller bridging all 9 `EDLT` v2 ops (including
    `EDLT_OP_PATCH_COMPONENT`) across `CoopOpLog`, per-peer selective undo, MTU-batched UDP
    replication, ECS `World` application, decoupled incremental delta autosave framing (`FLAD`
    via `autosave_journal_cursor`), and 20 Hz `CoopPeerPresence` cursors."""
    var oplog: CoopOpLog
    var coop_to_entity: Dict[UInt64, UInt64]
    var entity_to_coop: Dict[UInt64, UInt64]
    var entity_meta_names: Dict[UInt64, String]
    var synced_tweaks: Dict[String, Float32]
    var component_patches: Dict[String, String]
    var component_patch_hlcs: Dict[String, HybridLogicalClock]
    var pending_component_applies: List[Tuple[UInt64, String, String]]
    var pending_binary_component_applies: List[Tuple[UInt64, UInt32, List[UInt8]]]
    var last_binary_components: Dict[String, List[UInt8]]
    var latest_env_patch: String
    var autosave_journal: IncrementalAutosaveJournal
    var autosave_journal_cursor: Int
    var remote_peers: List[CoopPeerPresence]
    var outbound_ops: List[CoopOp]
    var batches_sent: Int
    var remote_ops_applied: Int
    # Noise-PFS transport authentication & encryption state (`#101`)
    var noise_pfs_enabled: Bool
    var noise_tx_key: AeadKey
    var noise_rx_key: AeadKey
    var noise_tx_nonce: UInt64
    var noise_rx_replay: ReplayWindow64
    var noise_remote_peer_id: UInt16
    var noise_remote_auth_id: UInt64
    var noise_auth_rejected: Int

    def __init__(out self, peer_id: UInt16, actor_kind: UInt8 = ACTOR_HUMAN):
        self.oplog = CoopOpLog(peer_id, actor_kind)
        self.coop_to_entity = Dict[UInt64, UInt64]()
        self.entity_to_coop = Dict[UInt64, UInt64]()
        self.entity_meta_names = Dict[UInt64, String]()
        self.synced_tweaks = Dict[String, Float32]()
        self.component_patches = Dict[String, String]()
        self.component_patch_hlcs = Dict[String, HybridLogicalClock]()
        self.pending_component_applies = List[Tuple[UInt64, String, String]]()
        self.pending_binary_component_applies = List[Tuple[UInt64, UInt32, List[UInt8]]]()
        self.last_binary_components = Dict[String, List[UInt8]]()
        self.latest_env_patch = String("")
        self.autosave_journal = IncrementalAutosaveJournal()
        self.autosave_journal_cursor = 0
        self.remote_peers = List[CoopPeerPresence]()
        self.outbound_ops = List[CoopOp]()
        self.batches_sent = 0
        self.remote_ops_applied = 0
        self.noise_pfs_enabled = False
        self.noise_tx_key = AeadKey()
        self.noise_rx_key = AeadKey()
        self.noise_tx_nonce = UInt64(1)
        self.noise_rx_replay = ReplayWindow64()
        self.noise_remote_peer_id = UInt16(0)
        self.noise_remote_auth_id = UInt64(0)
        self.noise_auth_rejected = 0

    def install_noise_pfs_session(
        mut self,
        tx_key: AeadKey,
        rx_key: AeadKey,
        remote_peer_id: UInt16,
        remote_auth_client_id: UInt64,
        caps: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
        enforce_ownership: Bool = True,
    ):
        """Enables fail-closed Noise-PFS AEAD framing with non-admin default capabilities
        (`OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY`) and `enforce_ownership = True` (`#094`)."""
        self.noise_tx_key = tx_key
        self.noise_rx_key = rx_key
        self.noise_tx_nonce = UInt64(1)
        self.noise_rx_replay = ReplayWindow64()
        self.noise_remote_peer_id = remote_peer_id
        self.noise_remote_auth_id = remote_auth_client_id
        self.noise_pfs_enabled = True
        self.oplog.enforce_capabilities = True
        self.oplog.enforce_ownership = enforce_ownership
        self.oplog.bind_peer_client_id(remote_peer_id, remote_auth_client_id, caps)

    def elevate_peer_admin_with_token(
        mut self,
        peer_id: UInt16,
        supplied_token: String,
        expected_admin_token: String,
    ) -> Bool:
        """Explicitly elevates a bound co-op peer with `OP_CAP_ADMIN_ANY_ENTITY` only when
        `supplied_token` matches `expected_admin_token` in constant time (`#094`)."""
        if not _const_time_token_eq(supplied_token, expected_admin_token):
            return False
        var cur = self.oplog.peer_capabilities.get(Int(peer_id), OP_CAP_DEFAULT_NON_ADMIN)
        self.oplog.grant_peer_caps(peer_id, cur | OP_CAP_ADMIN_ANY_ENTITY)
        return True

    @staticmethod
    def _bytes_equal(a: List[UInt8], b: List[UInt8]) -> Bool:
        if len(a) != len(b):
            return False
        for i in range(len(a)):
            if a[i] != b[i]:
                return False
        return True

    def stamp_existing_tx_diffed_binary_component[
        C: SerializableComponent
    ](
        mut self,
        e: Entity,
        next_comp: C,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Diffs `next_comp` against the last-broadcast `BCMP` bytes for `(coop_id, C.SCHEMA_FOURCC)`.
        Emits a binary `BCMP` `EDLT_OP_PATCH_COMPONENT` and appends/coalesces it onto `tx` ONLY when
        the serialized component actually changed (zero traffic for untouched components, `#101`)."""
        var cid = self.ensure_coop_id(e)
        var next_bytes = encode_serializable_component_payload[C](next_comp)
        var cache_key = String(cid) + ":" + String(C.SCHEMA_FOURCC)
        var prev_opt = self.last_binary_components.get(cache_key)
        var prev_bytes = prev_opt.value().copy() if prev_opt else next_bytes.copy()
        if prev_opt and Self._bytes_equal(prev_bytes, next_bytes):
            return False
        var ts = self.oplog.clock.tick_local(physical_ms)
        var before_hlc = HybridLogicalClock(ts.ms, ts.ctr, self.oplog.peer_id)
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            prev_bytes^,
        )
        var after_op = CoopOp(
            ts,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            next_bytes.copy(),
        )
        self.last_binary_components[cache_key] = next_bytes^
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        append_or_coalesce_transaction_hlc(tx, ts, cid, before_op, after_op, preserve_initial_before=True)
        return True

    def record_binary_component_patch[
        C: SerializableComponent
    ](
        mut self,
        e: Entity,
        prev_comp: C,
        next_comp: C,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Binary Component",
    ) -> Bool:
        """Records a generic `SerializableComponent` binary `BlobWriter`/`BlobReader` `EDLT_OP_PATCH_COMPONENT`
        into `CoopOpLog`, `outbound_ops`, and stamps/coalesces `undo_stack`."""
        var cid = self.ensure_coop_id(e)
        var prev_bytes = encode_serializable_component_payload[C](prev_comp)
        var next_bytes = encode_serializable_component_payload[C](next_comp)
        var ts = self.oplog.clock.tick_local(physical_ms)
        var before_hlc = HybridLogicalClock(ts.ms, ts.ctr, self.oplog.peer_id)
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            prev_bytes^,
        )
        var after_op = CoopOp(
            ts,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            next_bytes.copy(),
        )
        var cache_key = String(cid) + ":" + String(C.SCHEMA_FOURCC)
        self.last_binary_components[cache_key] = next_bytes^
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, Int(cid), label)
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return True

    def drain_binary_component_applies[C: SerializableComponent](mut self, mut world: World) -> Int:
        """Applies queued generic binary `BCMP` component ops matching `C.SCHEMA_FOURCC` into `world`."""
        var applied = 0
        var remaining = List[Tuple[UInt64, UInt32, List[UInt8]]]()
        for i in range(len(self.pending_binary_component_applies)):
            ref item = self.pending_binary_component_applies[i]
            if item[1] == C.SCHEMA_FOURCC:
                var tbits = self.coop_to_entity.get(item[0])
                if tbits:
                    var e = Entity.from_bits(tbits.value())
                    if e.valid() and world.is_alive(e):
                        var dec = decode_serializable_component_payload[C](item[2])
                        if dec:
                            _ = world.insert[C](e, dec.value().copy())
                            applied += 1
                            continue
            remaining.append((item[0], item[1], item[2].copy()))
        self.pending_binary_component_applies = remaining^
        return applied

    def bind_entity(mut self, e: Entity, coop_id: UInt64):
        var bits = e.to_bits()
        self.coop_to_entity[coop_id] = bits
        self.entity_to_coop[bits] = coop_id

    def ensure_coop_id(mut self, e: Entity) -> UInt64:
        var bits = e.to_bits()
        var existing = self.entity_to_coop.get(bits)
        if existing:
            return existing.value()
        var cid = self.oplog.alloc_entity_id()
        self.bind_entity(e, cid)
        return cid

    def record_transform_edit(
        mut self,
        world: World,
        e: Entity,
        before_pos: Vec3,
        before_rot: Quat,
        before_scale: Vec3,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Transform",
    ) -> Tuple[Bool, CoopOp]:
        """Records a live transform edit into `CoopOpLog`, stamps an HLC `EditorTransaction` on
        `undo_stack` for Figma-style selective peer undo, and queues the op for MTU broadcast."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_TRANSFORM,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(before_pos, before_rot, before_scale),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var cap = capture_edlt_v2_transform_op(world, e, cid, ts, self.oplog.actor_kind)
        if not cap[0]:
            return (False, CoopOp())
        _ = self.oplog.apply_op(cap[1], physical_ms)
        self.outbound_ops.append(cap[1].copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, cap[1])
        undo_stack.append(tx^)
        return (True, cap[1].copy())

    def record_material_edit(
        mut self,
        world: World,
        e: Entity,
        before_mat: MaterialOverrideComponent,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Material",
    ) -> Tuple[Bool, CoopOp]:
        """Records a live material edit into `CoopOpLog`, stamps `undo_stack`, and queues for broadcast."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_MATERIAL,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_MAT_ALL,
            encode_material_payload(
                before_mat.base_color,
                before_mat.roughness,
                before_mat.metallic,
                before_mat.emissive,
                before_mat.opacity,
            ),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var cap = capture_edlt_v2_material_op(world, e, cid, ts, self.oplog.actor_kind)
        if not cap[0]:
            return (False, CoopOp())
        _ = self.oplog.apply_op(cap[1], physical_ms)
        self.outbound_ops.append(cap[1].copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, cap[1])
        undo_stack.append(tx^)
        return (True, cap[1].copy())

    def record_spawn_edit(
        mut self,
        world: World,
        e: Entity,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Spawn",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_SPAWN` op with initial `LocalTransform`, inverse `DESPAWN`, and outbound queue."""
        if not e.valid() or not world.is_alive(e):
            return (False, CoopOp())
        var cid = self.ensure_coop_id(e)
        var tp = world.get_ptr[LocalTransform](e)
        var pos = tp.value()[unsafe_offset=0].translation if tp else Vec3()
        var rot = tp.value()[unsafe_offset=0].rotation if tp else Quat.identity()
        var scale = tp.value()[unsafe_offset=0].scale if tp else Vec3(1.0, 1.0, 1.0)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(before_hlc, EDLT_OP_DESPAWN, self.oplog.actor_kind, cid, 0, 0, List[UInt8]())
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts,
            EDLT_OP_SPAWN,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(pos, rot, scale),
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_SPAWN_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def record_despawn_edit(
        mut self,
        world: World,
        e: Entity,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Despawn",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_DESPAWN` tombstone op with inverse `SPAWN` payload for selective undo."""
        var cid = self.ensure_coop_id(e)
        var tp = world.get_ptr[LocalTransform](e) if (e.valid() and world.is_alive(e)) else None
        var pos = tp.value()[unsafe_offset=0].translation if tp else Vec3()
        var rot = tp.value()[unsafe_offset=0].rotation if tp else Quat.identity()
        var scale = tp.value()[unsafe_offset=0].scale if tp else Vec3(1.0, 1.0, 1.0)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_SPAWN,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(pos, rot, scale),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(ts, EDLT_OP_DESPAWN, self.oplog.actor_kind, cid, 0, 0, List[UInt8]())
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_DESPAWN_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def record_reparent_edit(
        mut self,
        e: Entity,
        new_parent_coop_id: UInt64,
        prev_parent_coop_id: UInt64,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Reparent",
    ) -> Tuple[Bool, CoopOp]:
        """Records a cycle-safe `EDLT_OP_REPARENT` op into `CoopOpLog` and queues for replication."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_REPARENT, self.oplog.actor_kind, cid, prev_parent_coop_id, 0, List[UInt8]()
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_REPARENT, self.oplog.actor_kind, cid, new_parent_coop_id, 0, List[UInt8]()
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_REPARENT_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def record_meta_edit(
        mut self,
        e: Entity,
        prev_name: String,
        new_name: String,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Rename",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_PATCH_META` entity name/metadata edit."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_PATCH_META, self.oplog.actor_kind, cid, 0, 0, _str_to_utf8_bytes(prev_name)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_PATCH_META, self.oplog.actor_kind, cid, 0, 0, _str_to_utf8_bytes(new_name)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.entity_meta_names[cid] = new_name
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def record_env_patch(
        mut self,
        prev_env_json: String,
        new_env_json: String,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Env",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_ENV_PATCH` lighting/mood/post-FX patch."""
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_ENV_PATCH, self.oplog.actor_kind, 0, 0, 0, _str_to_utf8_bytes(prev_env_json)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_ENV_PATCH, self.oplog.actor_kind, 0, 0, 0, _str_to_utf8_bytes(new_env_json)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.latest_env_patch = new_env_json
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, 0, label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, 0, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def record_tweak_set(
        mut self,
        key: String,
        prev_val: Float32,
        new_val: Float32,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Tweak",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_TWEAK_SET` live F6 TweakPanel scalar change."""
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_TWEAK_SET, self.oplog.actor_kind, 0, 0, 0, encode_tweak_payload(key, prev_val)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_TWEAK_SET, self.oplog.actor_kind, 0, 0, 0, encode_tweak_payload(key, new_val)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.synced_tweaks[key] = new_val
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, 0, label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, 0, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def stamp_existing_tx_transform_edit(
        mut self,
        world: World,
        e: Entity,
        before_pos: Vec3,
        before_rot: Quat,
        before_scale: Vec3,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT` v2 transform op into `CoopOpLog` + `outbound_ops` and stamps an existing
        `EditorTransaction` in-place (avoiding duplicate undo entries during Studio `commit_node_edit`)."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_TRANSFORM,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(before_pos, before_rot, before_scale),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var cap = capture_edlt_v2_transform_op(world, e, cid, ts, self.oplog.actor_kind)
        if not cap[0]:
            return False
        _ = self.oplog.apply_op(cap[1], physical_ms)
        self.outbound_ops.append(cap[1].copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, cap[1])
        return True

    def stamp_existing_tx_meta_edit(
        mut self,
        e: Entity,
        prev_name: String,
        new_name: String,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_PATCH_META` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_PATCH_META, self.oplog.actor_kind, cid, 0, 0, _str_to_utf8_bytes(prev_name)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_PATCH_META, self.oplog.actor_kind, cid, 0, 0, _str_to_utf8_bytes(new_name)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.entity_meta_names[cid] = new_name
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        return True

    def stamp_existing_tx_material_edit(
        mut self,
        world: World,
        e: Entity,
        before_color: Vec3,
        before_roughness: Float32,
        before_metallic: Float32,
        before_emissive: Vec3,
        before_opacity: Float32,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_PATCH_MATERIAL` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_MATERIAL,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_MAT_ALL,
            encode_material_payload(before_color, before_roughness, before_metallic, before_emissive, before_opacity),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var cap = capture_edlt_v2_material_op(world, e, cid, ts, self.oplog.actor_kind)
        if not cap[0]:
            return False
        _ = self.oplog.apply_op(cap[1], physical_ms)
        self.outbound_ops.append(cap[1].copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, cap[1])
        return True

    def stamp_existing_tx_spawn_edit(
        mut self,
        world: World,
        e: Entity,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_SPAWN` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        if not e.valid() or not world.is_alive(e):
            return False
        var cid = self.ensure_coop_id(e)
        var tp = world.get_ptr[LocalTransform](e)
        var pos = tp.value()[unsafe_offset=0].translation if tp else Vec3()
        var rot = tp.value()[unsafe_offset=0].rotation if tp else Quat.identity()
        var scale = tp.value()[unsafe_offset=0].scale if tp else Vec3(1.0, 1.0, 1.0)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(before_hlc, EDLT_OP_DESPAWN, self.oplog.actor_kind, cid, 0, 0, List[UInt8]())
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts,
            EDLT_OP_SPAWN,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(pos, rot, scale),
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        return True

    def stamp_existing_tx_despawn_by_coop_id(
        mut self,
        cid: UInt64,
        before_pos: Vec3,
        before_rot: Quat,
        before_scale: Vec3,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_DESPAWN` op directly by persistent `coop_id` (valid even after `World.despawn`)."""
        if cid == UInt64(0):
            return False
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_SPAWN,
            self.oplog.actor_kind,
            cid,
            0,
            FIELD_MASK_TRANSFORM_ALL,
            encode_transform_payload(before_pos, before_rot, before_scale),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(ts, EDLT_OP_DESPAWN, self.oplog.actor_kind, cid, 0, 0, List[UInt8]())
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        return True

    def stamp_existing_tx_despawn_edit(
        mut self,
        e: Entity,
        before_pos: Vec3,
        before_rot: Quat,
        before_scale: Vec3,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_DESPAWN` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var cid = self.ensure_coop_id(e)
        return self.stamp_existing_tx_despawn_by_coop_id(cid, before_pos, before_rot, before_scale, physical_ms, tx)

    def stamp_existing_tx_reparent_edit(
        mut self,
        e: Entity,
        prev_parent_coop_id: UInt64,
        new_parent_coop_id: UInt64,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_REPARENT` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_REPARENT, self.oplog.actor_kind, cid, prev_parent_coop_id, 0, List[UInt8]()
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_REPARENT, self.oplog.actor_kind, cid, new_parent_coop_id, 0, List[UInt8]()
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        return True

    def stamp_existing_tx_env_patch(
        mut self,
        prev_env_json: String,
        new_env_json: String,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_ENV_PATCH` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_ENV_PATCH, self.oplog.actor_kind, 0, 0, 0, _str_to_utf8_bytes(prev_env_json)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_ENV_PATCH, self.oplog.actor_kind, 0, 0, 0, _str_to_utf8_bytes(new_env_json)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.latest_env_patch = new_env_json
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, 0, before_op, after_op)
        return True

    def stamp_existing_tx_tweak_set(
        mut self,
        key: String,
        prev_val: Float32,
        new_val: Float32,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_TWEAK_SET` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc, EDLT_OP_TWEAK_SET, self.oplog.actor_kind, 0, 0, 0, encode_tweak_payload(key, prev_val)
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts, EDLT_OP_TWEAK_SET, self.oplog.actor_kind, 0, 0, 0, encode_tweak_payload(key, new_val)
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        self.synced_tweaks[key] = new_val
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, 0, before_op, after_op)
        return True

    def emit_tx_undo_op(mut self, tx: EditorTransaction, physical_ms: UInt64) -> Bool:
        """Emits ALL inverse `EDLT` v2 ops for a unified `undo()` transaction so remote peers stay converged (`#101`)."""
        var invs = make_inverse_edlt_v2_ops(tx, self.oplog.clock, physical_ms)
        if len(invs) == 0:
            return False
        for i in range(len(invs)):
            _ = self.oplog.apply_op(invs[i], physical_ms)
            self.outbound_ops.append(invs[i].copy())
        return True

    def emit_tx_redo_op(mut self, tx: EditorTransaction, physical_ms: UInt64) -> Bool:
        """Re-emits ALL forward `EDLT` v2 ops with fresh HLCs for a unified `redo()` transaction (`#101`)."""
        var fwds = make_forward_edlt_v2_ops(tx, self.oplog.clock, physical_ms)
        if len(fwds) == 0:
            return False
        for i in range(len(fwds)):
            _ = self.oplog.apply_op(fwds[i], physical_ms)
            self.outbound_ops.append(fwds[i].copy())
        return True

    def record_component_patch(
        mut self,
        e: Entity,
        comp_name: String,
        prev_json: String,
        new_json: String,
        physical_ms: UInt64,
        mut undo_stack: List[EditorTransaction],
        label: String = "Coop Component",
    ) -> Tuple[Bool, CoopOp]:
        """Records an `EDLT_OP_PATCH_COMPONENT` generic component JSON patch into `CoopOpLog`."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            encode_component_patch_payload(comp_name, prev_json),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            encode_component_patch_payload(comp_name, new_json),
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        var pkey = String(cid) + ":" + comp_name
        self.component_patches[pkey] = new_json
        self.component_patch_hlcs[pkey] = ts
        self.outbound_ops.append(after_op.copy())
        var tx = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), label)
        tx.is_entity_delta = True
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        undo_stack.append(tx^)
        return (True, after_op^)

    def stamp_existing_tx_component_patch(
        mut self,
        e: Entity,
        comp_name: String,
        prev_json: String,
        new_json: String,
        physical_ms: UInt64,
        mut tx: EditorTransaction,
    ) -> Bool:
        """Records an `EDLT_OP_PATCH_COMPONENT` op into `CoopOpLog` + `outbound_ops` and stamps `tx`."""
        var cid = self.ensure_coop_id(e)
        var before_hlc = self.oplog.clock
        var before_op = CoopOp(
            before_hlc,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            encode_component_patch_payload(comp_name, prev_json),
        )
        var ts = self.oplog.clock.tick_local(physical_ms)
        var after_op = CoopOp(
            ts,
            EDLT_OP_PATCH_COMPONENT,
            self.oplog.actor_kind,
            cid,
            0,
            0,
            encode_component_patch_payload(comp_name, new_json),
        )
        _ = self.oplog.apply_op(after_op, physical_ms)
        var pkey = String(cid) + ":" + comp_name
        self.component_patches[pkey] = new_json
        self.component_patch_hlcs[pkey] = ts
        self.outbound_ops.append(after_op.copy())
        stamp_transaction_hlc(tx, ts, cid, before_op, after_op)
        return True

    def flush_incremental_autosave(mut self) -> UInt64:
        """Encodes newly logged `CoopOpLog` ops since `autosave_journal_cursor` into an
        integrity-checked `FLAD` incremental delta frame without ever touching `outbound_ops`."""
        var total = len(self.oplog.log)
        if self.autosave_journal_cursor >= total:
            return UInt64(0)
        var pending = List[CoopOp](capacity=total - self.autosave_journal_cursor)
        for i in range(self.autosave_journal_cursor, total):
            pending.append(self.oplog.log[i].copy())
        var enc = encode_edlt_v2_batch(pending, 65536)
        if enc[1] <= 0:
            return UInt64(0)
        self.autosave_journal_cursor += enc[1]
        return self.autosave_journal.append_delta_batch(enc[0])

    def selective_undo_local(
        mut self,
        mut world: World,
        mut undo_stack: List[EditorTransaction],
        physical_ms: UInt64,
    ) -> Tuple[Bool, CoopOp]:
        """Selectively undoes only this peer's newest transaction without reverting remote edits."""
        var dummy_redo = List[EditorTransaction]()
        return self.selective_undo_local_unified(world, undo_stack, dummy_redo, physical_ms)

    def selective_undo_local_unified(
        mut self,
        mut world: World,
        mut undo_stack: List[EditorTransaction],
        mut redo_stack: List[EditorTransaction],
        physical_ms: UInt64,
    ) -> Tuple[Bool, CoopOp]:
        """Unified selective undo: pops this peer's newest transaction, applies & broadcasts ALL its
        inverse `EDLT` v2 ops (including multi-op batches), and pushes the transaction onto `redo_stack` (`#101`)."""
        var popped = pop_selective_peer_undo(undo_stack, self.oplog.peer_id)
        if not popped[0]:
            return (False, CoopOp())
        var invs = make_inverse_edlt_v2_ops(popped[1], self.oplog.clock, physical_ms)
        if len(invs) == 0:
            undo_stack.append(popped[1].copy())
            return (False, CoopOp())
        for ii in range(len(invs)):
            ref inv_op = invs[ii]
            _ = self.oplog.apply_op(inv_op, physical_ms)
            if inv_op.op_kind == EDLT_OP_ENV_PATCH:
                var eb = self.oplog.env_patch_blob.copy()
                self.latest_env_patch = String(unsafe_from_utf8=eb) if len(eb) > 0 else String("")
            elif inv_op.op_kind == EDLT_OP_TWEAK_SET:
                var tw = decode_tweak_payload(inv_op.payload)
                if tw[0]:
                    self.synced_tweaks[tw[1]] = tw[2]
            elif inv_op.op_kind == EDLT_OP_PATCH_META:
                var st_m = self.oplog.get_entity(inv_op.entity_id)
                if st_m[0]:
                    self.entity_meta_names[inv_op.entity_id] = st_m[1].meta_name
                else:
                    var pb = inv_op.payload.copy()
                    self.entity_meta_names[inv_op.entity_id] = String(unsafe_from_utf8=pb) if len(pb) > 0 else String("")
            elif inv_op.op_kind == EDLT_OP_PATCH_COMPONENT:
                var bin_chk = is_binary_component_payload(inv_op.payload)
                if bin_chk[0]:
                    var ckey = String(inv_op.entity_id) + ":" + String(bin_chk[1])
                    self.last_binary_components[ckey] = inv_op.payload.copy()
                    self.pending_binary_component_applies.append((inv_op.entity_id, bin_chk[1], inv_op.payload.copy()))
                else:
                    var dec_c = decode_component_patch_payload(inv_op.payload)
                    if dec_c[0]:
                        var pkey = String(inv_op.entity_id) + ":" + dec_c[1]
                        self.component_patches[pkey] = dec_c[2]
                        self.component_patch_hlcs[pkey] = inv_op.hlc
                        self.pending_component_applies.append((inv_op.entity_id, dec_c[1], dec_c[2]))
            elif inv_op.op_kind == EDLT_OP_REPARENT:
                var target_bits = self.coop_to_entity.get(inv_op.entity_id)
                if target_bits:
                    var e = Entity.from_bits(target_bits.value())
                    if e.valid() and world.is_alive(e):
                        if inv_op.parent_id == 0:
                            _ = clear_parent(world, e)
                        else:
                            var pbits = self.coop_to_entity.get(inv_op.parent_id)
                            if pbits:
                                var pe = Entity.from_bits(pbits.value())
                                if pe.valid() and world.is_alive(pe):
                                    _ = set_parent(world, e, pe)
            elif inv_op.op_kind == EDLT_OP_SPAWN:
                var existing = self.coop_to_entity.get(inv_op.entity_id)
                var e = Entity.from_bits(existing.value()) if existing else Entity()
                if (not e.valid()) or (not world.is_alive(e)):
                    e = world.spawn()
                    self.bind_entity(e, inv_op.entity_id)
                _ = apply_coop_edlt_v2_to_world(world, e, inv_op)
            else:
                var target_bits = self.coop_to_entity.get(inv_op.entity_id)
                if target_bits:
                    _ = apply_coop_edlt_v2_to_world(world, Entity.from_bits(target_bits.value()), inv_op)
            self.outbound_ops.append(inv_op.copy())
        redo_stack.append(popped[1].copy())
        return (True, invs[0].copy())

    def drain_outbound_batches(mut self, mtu_bytes: Int = EDLT_V2_MTU_BYTES) -> List[List[UInt8]]:
        """Encodes pending local ops into MTU-bounded `EDLT` v2 binary batches (Noise-PFS AEAD sealed when enabled)."""
        var batches = List[List[UInt8]]()
        if len(self.outbound_ops) == 0:
            return batches^
        var remaining = List[CoopOp]()
        for i in range(len(self.outbound_ops)):
            remaining.append(self.outbound_ops[i].copy())
        self.outbound_ops.clear()
        var payload_mtu = max(128, mtu_bytes - COOP_NOISE_OVERHEAD_BYTES) if self.noise_pfs_enabled else mtu_bytes
        var start = 0
        while start < len(remaining):
            var slice = List[CoopOp](capacity=len(remaining) - start)
            for j in range(start, len(remaining)):
                slice.append(remaining[j].copy())
            var enc = encode_edlt_v2_batch(slice, payload_mtu)
            if enc[1] <= 0:
                break
            if self.noise_pfs_enabled:
                var nonce = self.noise_tx_nonce
                self.noise_tx_nonce += UInt64(1)
                batches.append(_seal_coop_noise_frame(self.noise_tx_key, nonce, self.oplog.peer_id, enc[0]))
            else:
                batches.append(enc[0].copy())
            self.batches_sent += 1
            start += enc[1]
        return batches^

    def apply_verified_remote_op(mut self, mut world: World, op: CoopOp) -> Bool:
        """Applies an already-authenticated `EDLT` v2 op (merged into `self.oplog`) across all 9
        op kinds — including generic binary `BCMP` components, `EDLT_OP_PATCH_META`,
        `EDLT_OP_ENV_PATCH`, `EDLT_OP_TWEAK_SET`, spawn/despawn, reparent, transform, and material."""
        if op.op_kind == EDLT_OP_PATCH_COMPONENT:
            var bin_chk = is_binary_component_payload(op.payload)
            if bin_chk[0]:
                self.pending_binary_component_applies.append((op.entity_id, bin_chk[1], op.payload.copy()))
                return True
            var dec_c = decode_component_patch_payload(op.payload)
            if dec_c[0]:
                var pkey = String(op.entity_id) + ":" + dec_c[1]
                var prev_hlc = self.component_patch_hlcs.get(pkey)
                if (not prev_hlc) or (op.hlc > prev_hlc.value()):
                    self.component_patches[pkey] = dec_c[2]
                    self.component_patch_hlcs[pkey] = op.hlc
                    self.pending_component_applies.append((op.entity_id, dec_c[1], dec_c[2]))
                    return True
            return False

        if op.op_kind == EDLT_OP_ENV_PATCH:
            var eb = self.oplog.env_patch_blob.copy()
            self.latest_env_patch = String(unsafe_from_utf8=eb) if len(eb) > 0 else String("")
            return True

        if op.op_kind == EDLT_OP_TWEAK_SET:
            var tw = decode_tweak_payload(op.payload)
            if tw[0]:
                var win_val = tw[2]
                for ti in range(len(self.oplog.tweaks_keys)):
                    if self.oplog.tweaks_keys[ti] == tw[1]:
                        win_val = self.oplog.tweaks_vals[ti]
                        break
                self.synced_tweaks[tw[1]] = win_val
                return True
            return False

        var st = self.oplog.get_entity(op.entity_id)
        if not st[0]:
            return False

        if op.op_kind == EDLT_OP_SPAWN:
            var existing = self.coop_to_entity.get(op.entity_id)
            var e = Entity.from_bits(existing.value()) if existing else Entity()
            if (not e.valid()) or (not world.is_alive(e)):
                if st[1].alive:
                    e = world.spawn()
                    self.bind_entity(e, op.entity_id)
            if e.valid() and world.is_alive(e):
                _ = world.insert[LocalTransform](e, LocalTransform(st[1].pos, st[1].rot, st[1].scale))
                return True
            return False

        var target_bits = self.coop_to_entity.get(op.entity_id)
        if not target_bits:
            if op.op_kind == EDLT_OP_PATCH_META:
                self.entity_meta_names[op.entity_id] = st[1].meta_name
                return True
            return False
        var e = Entity.from_bits(target_bits.value())

        if op.op_kind == EDLT_OP_DESPAWN:
            if not st[1].alive and e.valid() and world.is_alive(e):
                _ = world.despawn(e)
                return True
        elif op.op_kind == EDLT_OP_REPARENT:
            if e.valid() and world.is_alive(e):
                if st[1].parent_id == 0:
                    _ = clear_parent(world, e)
                    return True
                var pbits = self.coop_to_entity.get(st[1].parent_id)
                if pbits:
                    var pe = Entity.from_bits(pbits.value())
                    if pe.valid() and world.is_alive(pe):
                        _ = set_parent(world, e, pe)
                        return True
        elif op.op_kind == EDLT_OP_PATCH_META:
            self.entity_meta_names[op.entity_id] = st[1].meta_name
            return True
        elif op.op_kind == EDLT_OP_PATCH_TRANSFORM:
            var win_op = CoopOp(
                st[1].transform_hlc,
                EDLT_OP_PATCH_TRANSFORM,
                op.actor_kind,
                op.entity_id,
                0,
                FIELD_MASK_TRANSFORM_ALL,
                encode_transform_payload(st[1].pos, st[1].rot, st[1].scale),
            )
            return apply_coop_edlt_v2_to_world(world, e, win_op)
        elif op.op_kind == EDLT_OP_PATCH_MATERIAL:
            var win_op = CoopOp(
                st[1].material_hlc,
                EDLT_OP_PATCH_MATERIAL,
                op.actor_kind,
                op.entity_id,
                0,
                FIELD_MASK_MAT_ALL,
                encode_material_payload(
                    st[1].base_color,
                    st[1].roughness,
                    st[1].metallic,
                    st[1].emissive,
                    st[1].opacity,
                ),
            )
            return apply_coop_edlt_v2_to_world(world, e, win_op)
        return False

    def ingest_remote_batch(
        mut self, mut world: World, batch_bytes: List[UInt8], physical_ms: UInt64
    ) -> Int:
        """Decodes a remote `EDLT` v2 batch (verifying & decrypting Noise-PFS `"FNCP"` envelopes and
        enforcing `CoopOpLog.apply_remote_authenticated` when enabled), merges into `CoopOpLog`,
        and applies all 9 op kinds (including generic binary `BCMP` components) to ECS `World`."""
        var plain = batch_bytes.copy()
        if self.noise_pfs_enabled:
            var opened = _open_coop_noise_frame(self.noise_rx_key, self.noise_rx_replay, batch_bytes)
            if not opened[0] or opened[1] != self.noise_remote_peer_id:
                self.noise_auth_rejected += 1
                return 0
            plain = opened[2].copy()
        var dec = decode_edlt_v2_batch(plain)
        if len(dec) == 0:
            return 0
        var applied = 0
        for i in range(len(dec)):
            ref op = dec[i]
            var ok_op = (
                self.oplog.apply_remote_authenticated(op, self.noise_remote_auth_id, physical_ms)
                if self.noise_pfs_enabled
                else self.oplog.apply_op(op, physical_ms)
            )
            if not ok_op:
                if self.noise_pfs_enabled:
                    self.noise_auth_rejected += 1
                continue
            self.remote_ops_applied += 1
            if self.apply_verified_remote_op(world, op):
                applied += 1
        return applied

    def ingest_local_recovery_batch(
        mut self, mut world: World, batch_bytes: List[UInt8], physical_ms: UInt64
    ) -> Int:
        """Replays a local CRC32-verified plaintext `FLAD` crash-recovery `EDLT` v2 delta batch
        even while network Noise-PFS AEAD enforcement is active (`#094`/`#101`)."""
        var dec = decode_edlt_v2_batch(batch_bytes)
        if len(dec) == 0:
            return 0
        var prev_cap = self.oplog.enforce_capabilities
        var prev_own = self.oplog.enforce_ownership
        self.oplog.enforce_capabilities = False
        self.oplog.enforce_ownership = False
        var applied = 0
        for i in range(len(dec)):
            ref op = dec[i]
            if not self.oplog.apply_op(op, physical_ms):
                continue
            if self.apply_verified_remote_op(world, op):
                applied += 1
        self.oplog.enforce_capabilities = prev_cap
        self.oplog.enforce_ownership = prev_own
        return applied

    def upsert_remote_presence(mut self, presence: CoopPeerPresence):
        """Updates or inserts a remote peer's 20 Hz camera frustum & 3D cursor presence."""
        if presence.peer_id == self.oplog.peer_id:
            return
        for i in range(len(self.remote_peers)):
            if self.remote_peers[i].peer_id == presence.peer_id:
                self.remote_peers[i] = presence
                return
        self.remote_peers.append(presence)

    def prune_remote_presence(mut self, peer_id: UInt16):
        for i in range(len(self.remote_peers)):
            if self.remote_peers[i].peer_id == peer_id:
                var last = len(self.remote_peers) - 1
                if i != last:
                    self.remote_peers[i] = self.remote_peers[last]
                _ = self.remote_peers.pop()
                return


def establish_coop_noise_pfs_pair(
    mut bridge_a: StudioCoopBridge,
    mut bridge_b: StudioCoopBridge,
    static_priv_a: List[UInt8],
    static_priv_b: List[UInt8],
    ed_seed_a: List[UInt8] = List[UInt8](),
    ed_seed_b: List[UInt8] = List[UInt8](),
    caps_for_a: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
    caps_for_b: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
    enforce_ownership: Bool = True,
) -> Bool:
    """Runs a mutual 3-message `Noise_XX` ephemeral-over-static X25519 (+ optional Ed25519)
    Perfect Forward Secrecy handshake between `bridge_a` and `bridge_b`, installs directional
    ChaCha20-Poly1305 transport keys, and binds each peer's authenticated client ID in `CoopOpLog`
    with non-admin default capabilities and `enforce_ownership = True` (`#094`)."""
    var require_ed = len(ed_seed_a) > 0 and len(ed_seed_b) > 0
    var init_hs = NoiseHandshakeState(
        NOISE_PATTERN_XX, True, static_priv_a, List[UInt8](), ed_seed_a, List[UInt8](), require_ed
    )
    var resp_hs = NoiseHandshakeState(
        NOISE_PATTERN_XX, False, static_priv_b, List[UInt8](), ed_seed_b, List[UInt8](), require_ed
    )
    var m1 = init_hs.write_message()
    if not m1[0]:
        return False
    var r1 = resp_hs.read_message(m1[1])
    if not r1[0]:
        return False
    var m2 = resp_hs.write_message()
    if not m2[0]:
        return False
    var r2 = init_hs.read_message(m2[1])
    if not r2[0]:
        return False
    var m3 = init_hs.write_message()
    if not m3[0]:
        return False
    var r3 = resp_hs.read_message(m3[1])
    if not r3[0] or not init_hs.complete or not resp_hs.complete:
        return False
    var auth_b = init_hs.authenticated_peer_id()
    var auth_a = resp_hs.authenticated_peer_id()
    if auth_a == UInt64(0) or auth_b == UInt64(0):
        return False
    var keys_a = init_hs.split_transport_keys()
    var keys_b = resp_hs.split_transport_keys()
    bridge_a.install_noise_pfs_session(
        keys_a[0], keys_a[1], bridge_b.oplog.peer_id, auth_b, caps_for_b, enforce_ownership
    )
    bridge_b.install_noise_pfs_session(
        keys_b[0], keys_b[1], bridge_a.oplog.peer_id, auth_a, caps_for_a, enforce_ownership
    )
    return True

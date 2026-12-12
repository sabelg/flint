"""Project-local scene recovery. The scene snapshot and its original path survive a restart."""

from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.platform.os import file_size, file_stamp, list_directory, make_dirs, read_bytes, remove_file, write_file_durable
from flint.studio.studio_scene_io import IncrementalAutosaveJournal, unwrap_incremental_autosave_delta


def recovery_directory(project: String) -> String:
    return (project if project else String(".")) + "/.flint/autosave"


def snapshot_path(project: String, original: String) -> String:
    """`<project>/.flint/autosave/<scene stem>-<fnv64 hex of the full path>.autosave.flscnb`.
    The stem keeps the file recognisable; the hash keeps `a/level.flscn` and `b/level.flscn` apart."""
    var b = original.as_bytes()
    var start = 0
    var stop = len(b)
    for i in range(len(b)):
        if b[i] == 47:  # '/'
            start = i + 1
    for i in range(len(b) - 1, start - 1, -1):
        if b[i] == 46:  # '.'
            stop = i
            break
    var name = String("untitled")
    if stop > start:
        name = String(unsafe_from_utf8=b[start:stop])
    # Never stack suffixes (`level.autosave.autosave`) if a path ever points at an autosave.
    while name.endswith(".autosave"):
        var trimmed = String(name[byte=0 : name.byte_length() - 9])
        name = trimmed^
    if name.byte_length() == 0:
        name = String("untitled")
    var key = List[UInt8](capacity=original.byte_length())
    for c in b:
        key.append(c)
    var h = fnv64(key)
    var digits = String("0123456789abcdef").as_bytes()
    var hex = List[UInt8](capacity=16)
    for k in range(16):
        hex.append(digits[Int((h >> UInt64(60 - 4 * k)) & UInt64(15))])
    return recovery_directory(project) + "/" + name + "-" + String(unsafe_from_utf8=hex) + ".autosave.flscnb"


def write_snapshot(project: String, original: String, mut packed_scene: List[UInt8]) -> Bool:
    if not original or not packed_scene or not make_dirs(recovery_directory(project)):
        return False
    var target = snapshot_path(project, original)
    var identity = BlobWriter()
    identity.begin(fourcc("ASRC"), 1)
    identity.text(original)
    identity.end()
    # Publish identity before the first snapshot. An interruption can only leave an unused identity.
    if file_size(target + ".origin") < 0 and not write_file_durable(target + ".origin", identity.data):
        return False
    return write_file_durable(target, packed_scene)


def delta_journal_path(project: String, original: String) -> String:
    """Sidecar `FLAD` v1 incremental autosave delta journal adjacent to `snapshot_path`."""
    return snapshot_path(project, original) + ".flad"


def write_delta_journal(
    project: String, original: String, journal: IncrementalAutosaveJournal
) -> Bool:
    """Durably writes integrity-checked `FLAD` v1 delta frames alongside the base autosave snapshot."""
    if not original or journal.frame_count() == 0 or not make_dirs(recovery_directory(project)):
        return False
    var target = delta_journal_path(project, original)
    var w = BlobWriter()
    w.begin(fourcc("FLAJ"), 1)
    w.u64(journal.base_scene_hash)
    w.u64(journal.next_seq)
    w.u32(UInt32(len(journal.frames)))
    for i in range(len(journal.frames)):
        ref fr = journal.frames[i]
        w.u32(UInt32(len(fr)))
        for bi in range(len(fr)):
            w.u8(fr[bi])
    w.end()
    return write_file_durable(target, w.data)


def read_delta_journal(project: String, original: String) -> Tuple[Bool, List[List[UInt8]]]:
    """Reads and verifies every `FLAD` v1 delta batch from the sidecar journal (`EDLT` v2 payloads)."""
    var batches = List[List[UInt8]]()
    if not original:
        return (False, batches^)
    var raw = read_bytes(delta_journal_path(project, original))
    if len(raw) == 0:
        return (False, batches^)
    var r = BlobReader(raw^)
    try:
        _ = r.enter(fourcc("FLAJ"), 1)
        _ = r.u64()  # base_scene_hash
        _ = r.u64()  # next_seq
        var count = Int(r.u32())
        for _ in range(count):
            var flen = Int(r.u32())
            var frame = List[UInt8](capacity=max(0, flen))
            for _ in range(flen):
                frame.append(r.u8())
            var un = unwrap_incremental_autosave_delta(frame)
            if un[0] and len(un[3]) > 0:
                batches.append(un[3].copy())
        r.leave()
        return (len(batches) > 0, batches^)
    except:
        return (False, List[List[UInt8]]())


def discard_snapshot(project: String, original: String):
    var target = snapshot_path(project, original)
    if file_size(target) >= 0 and not remove_file(target):
        return
    if file_size(target + ".origin") >= 0:
        _ = remove_file(target + ".origin")
    if file_size(target + ".flad") >= 0:
        _ = remove_file(target + ".flad")


def snapshot_original(project: String, path: String) -> String:
    var meta = BlobReader(read_bytes(path + ".origin"))
    try:
        _ = meta.enter(fourcc("ASRC"), 1)
        var original = meta.text()
        meta.leave()
        if original and snapshot_path(project, original) == path:
            return original
    except:
        pass
    return ""


def recovery_original(project: String, current: String) -> String:
    """Prefer this scene, then the newest recoverable scene in the same project."""
    var latest = String()
    var latest_stamp = -1
    var directory = recovery_directory(project)
    for name in list_directory(directory):
        if not name.endswith(".autosave.flscnb"):
            continue
        var path = directory + "/" + name
        var stamp = file_stamp(path)
        if stamp[0] <= 0:
            continue
        var original = snapshot_original(project, path)
        if not original:
            continue
        var saved = file_stamp(original)
        if saved[0] >= 0 and saved[1] > stamp[1]:
            continue
        if original == current:
            return original
        if stamp[1] > latest_stamp:
            latest_stamp = stamp[1]
            latest = original
    return latest

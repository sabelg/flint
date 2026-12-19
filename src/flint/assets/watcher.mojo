"""Generic non-blocking Linux `inotify` live asset watcher for Flint.

Watches any game-registered directories and file extensions (e.g., `.png`, `.glb`,
`.json`, `.ttf`), coalesces multi-file editor writes over a short quiet window,
and automatically disables itself during deterministic replays and CI runs.
"""
from std.collections import Dict
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.platform.os import close_fd, file_stamp, get_time, is_symlink, list_directory, os_opendir

comptime IN_CLOSE_WRITE: UInt32 = 0x00000008
comptime IN_MOVED_FROM: UInt32 = 0x00000040
comptime IN_MOVED_TO: UInt32 = 0x00000080
comptime IN_CREATE: UInt32 = 0x00000100
comptime IN_DELETE: UInt32 = 0x00000200
comptime IN_DELETE_SELF: UInt32 = 0x00000400
comptime IN_MOVE_SELF: UInt32 = 0x00000800
comptime IN_Q_OVERFLOW: UInt32 = 0x00004000
comptime IN_IGNORED: UInt32 = 0x00008000
comptime IN_ISDIR: UInt32 = 0x40000000
comptime IN_NONBLOCK: Int32 = 0x800
comptime IN_CLOEXEC: Int32 = 0x80000
comptime EVENT_HEADER_BYTES: Int = 16
comptime MAX_WATCH_DEPTH: Int = 64
comptime QUIET_SECONDS: Float64 = 0.15
comptime MAX_COALESCE_SECONDS: Float64 = 0.60
comptime POLL_FALLBACK_INTERVAL_SECONDS: Float64 = 0.25


def _is_symlink(path: String) -> Bool:
    """Returns True if `path` is a symbolic link, guarding against symlink loops."""
    return is_symlink(path)


def _strip_trailing_slash(path: String) -> String:
    var b = path.as_bytes()
    var end = len(b)
    while end > 1 and b[end - 1] == 47:
        end -= 1
    if end == len(b):
        return path
    return String(path[byte=0:end])


def _is_directory_path(path: String) -> Bool:
    if path.byte_length() == 0:
        return False
    var ds = os_opendir(path)
    var ok = ds.is_open()
    ds.close()
    return ok


def _watcher_init_fd(enabled: Bool) -> Int32:
    if not enabled:
        return Int32(-1)
    comptime if CompilationTarget.is_linux():
        return external_call["inotify_init1", Int32](IN_NONBLOCK | IN_CLOEXEC)
    else:
        return Int32(-1)


struct AssetWatcher(Movable):
    var fd: Int32
    var watch_descriptors: List[Int32]
    var watch_folders: List[String]
    var watch_roots: List[String]
    var extensions: List[String]
    var pending_paths: List[String]
    var pending_deletes: List[String]
    var first_event_at: Float64
    var last_event_at: Float64
    var overflow_count: Int
    var needs_full_resync: Bool
    var enabled: Bool
    var fallback_roots: List[String]
    var snapshot_stamps: Dict[String, Tuple[Int, Int]]
    var snapshot_seeded: Bool
    var poll_interval_sec: Float64
    var last_snapshot_poll_at: Float64
    var snapshot_scans: Int

    def __init__(out self, enabled: Bool = True):
        self.enabled = enabled
        self.fd = _watcher_init_fd(enabled)
        self.watch_descriptors = List[Int32]()
        self.watch_folders = List[String]()
        self.watch_roots = List[String]()
        self.extensions = List[String]()
        self.pending_paths = List[String]()
        self.pending_deletes = List[String]()
        self.first_event_at = 0.0
        self.last_event_at = 0.0
        self.overflow_count = 0
        self.needs_full_resync = False
        self.fallback_roots = List[String]()
        self.snapshot_stamps = Dict[String, Tuple[Int, Int]]()
        self.snapshot_seeded = False
        self.poll_interval_sec = POLL_FALLBACK_INTERVAL_SECONDS
        self.last_snapshot_poll_at = -1.0
        self.snapshot_scans = 0

    def __init__(out self, root_dir: String, enabled: Bool = True):
        self.enabled = enabled
        self.fd = _watcher_init_fd(enabled)
        self.watch_descriptors = List[Int32]()
        self.watch_folders = List[String]()
        self.watch_roots = List[String]()
        self.extensions = List[String]()
        self.pending_paths = List[String]()
        self.pending_deletes = List[String]()
        self.first_event_at = 0.0
        self.last_event_at = 0.0
        self.overflow_count = 0
        self.needs_full_resync = False
        self.fallback_roots = List[String]()
        self.snapshot_stamps = Dict[String, Tuple[Int, Int]]()
        self.snapshot_seeded = False
        self.poll_interval_sec = POLL_FALLBACK_INTERVAL_SECONDS
        self.last_snapshot_poll_at = -1.0
        self.snapshot_scans = 0
        if enabled and root_dir.byte_length() > 0:
            _ = self.watch_recursive(root_dir)

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self.watch_descriptors = move.watch_descriptors^
        self.watch_folders = move.watch_folders^
        self.watch_roots = move.watch_roots^
        self.extensions = move.extensions^
        self.pending_paths = move.pending_paths^
        self.pending_deletes = move.pending_deletes^
        self.first_event_at = move.first_event_at
        self.last_event_at = move.last_event_at
        self.overflow_count = move.overflow_count
        self.needs_full_resync = move.needs_full_resync
        self.enabled = move.enabled
        self.fallback_roots = move.fallback_roots^
        self.snapshot_stamps = move.snapshot_stamps^
        self.snapshot_seeded = move.snapshot_seeded
        self.poll_interval_sec = move.poll_interval_sec
        self.last_snapshot_poll_at = move.last_snapshot_poll_at
        self.snapshot_scans = move.snapshot_scans

    def __deinit__(deinit self):
        if self.fd >= 0:
            close_fd(Int(self.fd))

    def allow_extension(mut self, ext: String):
        """Registers an extension like `.png`, `.glb`, `.json`, or `.ttf` (empty list = allow all)."""
        self.extensions.append(ext)

    def _add_watch_with_root_status(mut self, folder: String, root_dir: String) -> Int:
        """Returns `1` if newly watched, `0` if already watched (same path or inode `wd`), `-1` on failure."""
        if not self.enabled or self.fd < 0:
            return -1
        var clean_folder = _strip_trailing_slash(folder)
        for i in range(len(self.watch_folders)):
            if self.watch_folders[i] == clean_folder:
                return 0
        var path_copy = clean_folder
        var wd: Int32
        comptime if CompilationTarget.is_linux():
            wd = external_call["inotify_add_watch", Int32](
                self.fd,
                path_copy.as_c_string_span(),
                IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_DELETE_SELF | IN_MOVE_SELF,
            )
        else:
            wd = Int32(-1)
        if wd < 0:
            return -1
        for i in range(len(self.watch_descriptors)):
            if self.watch_descriptors[i] == wd:
                # Same kernel inode already watched (e.g. via symlink/bind mount) — do not re-descend!
                return 0
        self.watch_descriptors.append(wd)
        self.watch_folders.append(clean_folder)
        self.watch_roots.append(root_dir)
        return 1

    def _add_watch_with_root(mut self, folder: String, root_dir: String) -> Bool:
        return self._add_watch_with_root_status(folder, root_dir) >= 0

    def add_directory(mut self, folder: String) -> Bool:
        return self._add_watch_with_root(folder, "")

    def _watch_recursive_under(mut self, cur_dir: String, root_dir: String, depth: Int = 0) -> Int:
        if not self.enabled or self.fd < 0 or depth >= MAX_WATCH_DEPTH:
            return 0
        var status = self._add_watch_with_root_status(cur_dir, root_dir)
        if status <= 0:
            return 0
        var count = 1
        var entries = list_directory(cur_dir)
        for name in entries:
            var child = (cur_dir + "/" + name) if cur_dir != "/" else ("/" + name)
            if _is_symlink(child):
                continue
            if _is_directory_path(child):
                count += self._watch_recursive_under(child, root_dir, depth + 1)
        return count

    def _register_fallback_root(mut self, clean_root: String):
        for i in range(len(self.fallback_roots)):
            if self.fallback_roots[i] == clean_root:
                return
        self.fallback_roots.append(clean_root)

    def _scan_dir_stamps(
        self,
        cur_dir: String,
        rel_prefix: String,
        mut out: Dict[String, Tuple[Int, Int]],
        depth: Int = 0,
    ):
        """Recursively snapshots `(mtime, size)` via `file_stamp` for non-inotify fallback diffing (`#068`)."""
        if depth >= MAX_WATCH_DEPTH or cur_dir.byte_length() == 0:
            return
        var entries = list_directory(cur_dir)
        for name in entries:
            var child = (cur_dir + "/" + name) if cur_dir != "/" else ("/" + name)
            if _is_symlink(child):
                continue
            var rel = (rel_prefix + "/" + name) if rel_prefix.byte_length() > 0 else name
            if _is_directory_path(child):
                self._scan_dir_stamps(child, rel, out, depth + 1)
            elif self._matches_ext(name):
                var st = file_stamp(child)
                if st[0] != 0 or st[1] != 0:
                    out[rel] = st

    def seed_snapshot(mut self) -> Int:
        """Captures an initial `(mtime, size)` baseline across all watched fallback roots without firing changes."""
        var next_stamps = Dict[String, Tuple[Int, Int]]()
        for ri in range(len(self.fallback_roots)):
            self._scan_dir_stamps(self.fallback_roots[ri], "", next_stamps)
        self.snapshot_stamps = next_stamps^
        self.snapshot_seeded = True
        self.last_snapshot_poll_at = -1.0
        return len(self.snapshot_stamps)

    def watch_recursive(mut self, root_dir: String) -> Int:
        """Recursively registers `root_dir` and all existing subdirectories with `inotify`
        (and seeds `file_stamp` fallback snapshot when `fd < 0`), returning relative paths from
        `poll_ready` / `poll_throttled` and auto-watching newly created subdirectories."""
        var clean_root = _strip_trailing_slash(root_dir)
        if clean_root.byte_length() == 0:
            return 0
        if self.enabled:
            self._register_fallback_root(clean_root)
        var watched = self._watch_recursive_under(clean_root, clean_root)
        if self.enabled and self.fd < 0:
            var seeded = self.seed_snapshot()
            return max(1, seeded)
        return watched

    def _matches_ext(self, name: String) -> Bool:
        if len(self.extensions) == 0:
            return True
        for ext in self.extensions:
            if name.endswith(ext):
                return True
        return False

    def _folder_for_wd(self, wd: Int32) -> String:
        for i in range(len(self.watch_descriptors)):
            if self.watch_descriptors[i] == wd:
                return self.watch_folders[i]
        return ""

    def _root_for_wd(self, wd: Int32) -> String:
        for i in range(len(self.watch_descriptors)):
            if self.watch_descriptors[i] == wd:
                return self.watch_roots[i]
        return ""

    def _format_event_path(self, dir_prefix: String, root_prefix: String, fname: String) -> String:
        if root_prefix.byte_length() > 0:
            if dir_prefix == root_prefix:
                return fname
            var rlen = root_prefix.byte_length()
            if dir_prefix.byte_length() > rlen and String(dir_prefix[byte=0:rlen]) == root_prefix:
                if root_prefix == "/":
                    var sub = String(dir_prefix[byte=1 : dir_prefix.byte_length()])
                    return (sub + "/" + fname) if sub.byte_length() > 0 else fname
                if dir_prefix[byte=rlen] == "/":
                    var sub = String(dir_prefix[byte=rlen + 1 : dir_prefix.byte_length()])
                    return (sub + "/" + fname) if sub.byte_length() > 0 else fname
        return (dir_prefix + "/" + fname) if dir_prefix.byte_length() > 0 else fname

    @staticmethod
    def _remove_from_list(mut lst: List[String], value: String):
        var i = len(lst) - 1
        while i >= 0:
            if lst[i] == value:
                _ = lst.pop(i)
            i -= 1

    def _enqueue_pending(mut self, rel_or_full: String, t: Float64):
        Self._remove_from_list(self.pending_deletes, rel_or_full)
        var seen = False
        for existing in self.pending_paths:
            if existing == rel_or_full:
                seen = True
                break
        if not seen:
            if len(self.pending_paths) == 0 and len(self.pending_deletes) == 0:
                self.first_event_at = t
            self.pending_paths.append(rel_or_full)
        self.last_event_at = t

    def _enqueue_deleted(mut self, rel_or_full: String, t: Float64):
        Self._remove_from_list(self.pending_paths, rel_or_full)
        var seen = False
        for existing in self.pending_deletes:
            if existing == rel_or_full:
                seen = True
                break
        if not seen:
            if len(self.pending_paths) == 0 and len(self.pending_deletes) == 0:
                self.first_event_at = t
            self.pending_deletes.append(rel_or_full)
        self.last_event_at = t

    def _prune_watch_descriptor(mut self, wd: Int32):
        var i = len(self.watch_descriptors) - 1
        while i >= 0:
            if self.watch_descriptors[i] == wd:
                _ = self.watch_descriptors.pop(i)
                _ = self.watch_folders.pop(i)
                _ = self.watch_roots.pop(i)
            i -= 1

    def _prune_watch_subtree(mut self, dir_prefix: String):
        var slash_prefix = dir_prefix + "/"
        var i = len(self.watch_folders) - 1
        while i >= 0:
            var f = self.watch_folders[i]
            if f == dir_prefix or f.startswith(slash_prefix):
                if self.fd >= 0 and self.watch_descriptors[i] >= 0:
                    comptime if CompilationTarget.is_linux():
                        _ = external_call["inotify_rm_watch", Int32](self.fd, self.watch_descriptors[i])
                _ = self.watch_descriptors.pop(i)
                _ = self.watch_folders.pop(i)
                _ = self.watch_roots.pop(i)
            i -= 1

    def _resync_all_roots(mut self, t: Float64):
        """Re-walks watched roots after `IN_Q_OVERFLOW` to re-register any missed directories and
        re-queue files so hot-reload never silently drops events."""
        var roots = List[String]()
        for i in range(len(self.watch_roots)):
            var r = self.watch_roots[i] if self.watch_roots[i].byte_length() > 0 else self.watch_folders[i]
            if r.byte_length() == 0:
                continue
            var dup = False
            for er in roots:
                if er == r:
                    dup = True
                    break
            if not dup:
                roots.append(r)
        for ri in range(len(roots)):
            var r = roots[ri]
            if _is_directory_path(r):
                _ = self._watch_recursive_under(r, r)
                self._scan_existing_files_in_new_dir(r, r, t)

    def _scan_existing_files_in_new_dir(mut self, dir_path: String, root_prefix: String, t: Float64, depth: Int = 0):
        if depth >= MAX_WATCH_DEPTH:
            return
        var entries = list_directory(dir_path)
        for name in entries:
            var child = (dir_path + "/" + name) if dir_path != "/" else ("/" + name)
            if _is_symlink(child):
                continue
            if _is_directory_path(child):
                self._scan_existing_files_in_new_dir(child, root_prefix, t, depth + 1)
            elif self._matches_ext(name):
                var formatted = self._format_event_path(dir_path, root_prefix, name)
                self._enqueue_pending(formatted, t)

    def process_inotify_buffer(mut self, buf: List[UInt8], n: Int, t: Float64) -> Int:
        """Parses a raw `inotify` event buffer (`n` bytes), handling `IN_CLOSE_WRITE`, `IN_MOVED_TO`,
        `IN_CREATE`, `IN_DELETE`, `IN_MOVED_FROM`, `IN_DELETE_SELF`, `IN_MOVE_SELF`, `IN_IGNORED`,
        and triggering a full-tree resync on `IN_Q_OVERFLOW`."""
        var parsed = 0
        var offset = 0
        while offset + EVENT_HEADER_BYTES <= n:
            var wd = Int32(
                Int(buf[offset])
                | (Int(buf[offset + 1]) << 8)
                | (Int(buf[offset + 2]) << 16)
                | (Int(buf[offset + 3]) << 24)
            )
            var mask = UInt32(
                UInt32(buf[offset + 4])
                | (UInt32(buf[offset + 5]) << 8)
                | (UInt32(buf[offset + 6]) << 16)
                | (UInt32(buf[offset + 7]) << 24)
            )
            var name_len = (
                Int(buf[offset + 12])
                | (Int(buf[offset + 13]) << 8)
                | (Int(buf[offset + 14]) << 16)
                | (Int(buf[offset + 15]) << 24)
            )
            var name_start = offset + EVENT_HEADER_BYTES
            offset = name_start + name_len
            if name_len < 0 or offset > n:
                break
            parsed += 1
            if (mask & IN_Q_OVERFLOW) != 0:
                self.overflow_count += 1
                self.needs_full_resync = True
                self._resync_all_roots(t)
                continue
            if (mask & IN_IGNORED) != 0 or (mask & (IN_DELETE_SELF | IN_MOVE_SELF)) != 0:
                if wd >= 0:
                    self._prune_watch_descriptor(wd)
                if name_len == 0:
                    continue
            if name_len == 0:
                continue
            var end_idx = name_start
            while end_idx < name_start + name_len and buf[end_idx] != 0:
                end_idx += 1
            if end_idx > name_start:
                var name_bytes = List[UInt8]()
                for bi in range(name_start, end_idx):
                    name_bytes.append(buf[bi])
                var fname = String(unsafe_from_utf8=name_bytes)
                var dir_prefix = self._folder_for_wd(wd)
                var root_prefix = self._root_for_wd(wd)
                var is_dir_ev = (mask & IN_ISDIR) != 0
                if is_dir_ev and ((mask & IN_CREATE) != 0 or (mask & IN_MOVED_TO) != 0):
                    if dir_prefix.byte_length() > 0:
                        var new_sub = (dir_prefix + "/" + fname) if dir_prefix != "/" else ("/" + fname)
                        if not _is_symlink(new_sub):
                            _ = self._watch_recursive_under(new_sub, root_prefix)
                            self._scan_existing_files_in_new_dir(new_sub, root_prefix, t)
                elif is_dir_ev and ((mask & (IN_DELETE | IN_MOVED_FROM)) != 0):
                    if dir_prefix.byte_length() > 0:
                        var old_sub = (dir_prefix + "/" + fname) if dir_prefix != "/" else ("/" + fname)
                        self._prune_watch_subtree(old_sub)
                elif (not is_dir_ev) and ((mask & (IN_CLOSE_WRITE | IN_MOVED_TO)) != 0):
                    if self._matches_ext(fname):
                        var out_path = self._format_event_path(dir_prefix, root_prefix, fname)
                        self._enqueue_pending(out_path, t)
                elif (not is_dir_ev) and ((mask & (IN_DELETE | IN_MOVED_FROM)) != 0):
                    if self._matches_ext(fname):
                        var out_path = self._format_event_path(dir_prefix, root_prefix, fname)
                        self._enqueue_deleted(out_path, t)
        return parsed

    def _drain_fd(mut self, t: Float64):
        if not self.enabled or self.fd < 0:
            return
        comptime if CompilationTarget.is_linux():
            var buf = List[UInt8](length=4096, fill=0)
            while True:
                var n = Int(external_call["read", Int64](self.fd, buf.unsafe_ptr(), Int64(4096)))
                if n <= 0:
                    break
                _ = self.process_inotify_buffer(buf, n, t)

    def poll_ready(mut self, now: Float64 = -1.0) -> List[String]:
        """Returns coalesced modified file paths ready for hot-reload."""
        var ready = List[String]()
        if not self.enabled or self.fd < 0:
            return ready^
        var t = get_time() if now < 0.0 else now
        self._drain_fd(t)

        if len(self.pending_paths) > 0:
            if (t - self.last_event_at) >= QUIET_SECONDS or (t - self.first_event_at) >= MAX_COALESCE_SECONDS:
                for p in self.pending_paths:
                    ready.append(p)
                self.pending_paths.clear()
        return ready^

    def poll_deleted(mut self, now: Float64 = -1.0) -> List[String]:
        """Returns coalesced deleted or moved-away file paths."""
        var deleted = List[String]()
        if not self.enabled:
            return deleted^
        var t = get_time() if now < 0.0 else now
        if self.fd >= 0:
            self._drain_fd(t)
        if len(self.pending_deletes) > 0:
            if (t - self.last_event_at) >= QUIET_SECONDS or (t - self.first_event_at) >= MAX_COALESCE_SECONDS:
                for p in self.pending_deletes:
                    deleted.append(p)
                self.pending_deletes.clear()
        return deleted^

    def poll_throttled(mut self, now_sec: Float64 = -1.0) -> Tuple[List[String], List[String]]:
        """Returns `(changed, deleted)` paths. Uses `inotify` when `fd >= 0`, or throttled `0.25s`
        recursive `file_stamp` snapshot diffing routed through `_enqueue_pending` / `_enqueue_deleted`
        and debounced over `QUIET_SECONDS` / `MAX_COALESCE_SECONDS` when `fd < 0` (`#068`)."""
        var changed = List[String]()
        var deleted = List[String]()
        if not self.enabled:
            return (changed^, deleted^)
        var t = get_time() if now_sec < 0.0 else now_sec
        if self.fd >= 0:
            changed = self.poll_ready(t)
            deleted = self.poll_deleted(t)
            return (changed^, deleted^)
        if len(self.fallback_roots) == 0:
            return (changed^, deleted^)
        var scan_due = (
            not self.snapshot_seeded
            or self.last_snapshot_poll_at < 0.0
            or t < self.last_snapshot_poll_at
            or (t - self.last_snapshot_poll_at) >= self.poll_interval_sec
        )
        if scan_due:
            var cur = Dict[String, Tuple[Int, Int]]()
            for ri in range(len(self.fallback_roots)):
                self._scan_dir_stamps(self.fallback_roots[ri], "", cur)
            self.snapshot_scans += 1
            self.last_snapshot_poll_at = t
            if not self.snapshot_seeded:
                self.snapshot_stamps = cur^
                self.snapshot_seeded = True
                return (changed^, deleted^)
            var new_changed = List[String]()
            for item in cur.items():
                var prev = self.snapshot_stamps.get(item.key)
                if not prev or prev.value()[0] != item.value[0] or prev.value()[1] != item.value[1]:
                    new_changed.append(item.key)
            var new_deleted = List[String]()
            for old_item in self.snapshot_stamps.items():
                if not cur.get(old_item.key):
                    new_deleted.append(old_item.key)
            self.snapshot_stamps = cur^
            for i in range(len(new_changed)):
                self._enqueue_pending(new_changed[i], t)
            for i in range(len(new_deleted)):
                self._enqueue_deleted(new_deleted[i], t)

        if len(self.pending_paths) > 0 or len(self.pending_deletes) > 0:
            if (t - self.last_event_at) >= QUIET_SECONDS or (t - self.first_event_at) >= MAX_COALESCE_SECONDS:
                for p in self.pending_paths:
                    changed.append(p)
                self.pending_paths.clear()
                for p in self.pending_deletes:
                    deleted.append(p)
                self.pending_deletes.clear()
        return (changed^, deleted^)

    def consume_overflow_resync(mut self) -> Bool:
        """Returns `True` once if an `IN_Q_OVERFLOW` triggered a full-tree resync since last check."""
        var flag = self.needs_full_resync
        self.needs_full_resync = False
        return flag

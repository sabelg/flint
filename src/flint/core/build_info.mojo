"""The build stamp: which commit, whether the tree had changes, which Mojo.

Post-link binary metadata carries the build stamp without requiring a generated
compile-time `.mojo` file (so incremental caches and `.mojoc` layers never bust):
  - Linux: ELF `.note.flint.stamp` (`PT_NOTE`, owner `"FLINT"`, type `0x464C4E54`)
  - macOS: Mach-O `__DATA,__flint_stamp` section or `LC_NOTE` (`"FLINT"`)
  - Windows: PE `.flntstmp` section
Falls back cleanly to `env_value("FLINT_BUILD_STAMP")` and `"dev mojo 1.3.0"`.
The stamp goes into screenshots (a PNG text chunk), replay headers, saves, crash
reports and the performance history, so any of those can be traced back to its build.
"""
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.platform.os import env_value

comptime STAMP_MAX_BYTES: Int = 96  # what saves and replay headers reserve for it
comptime FLINT_VERSION_MAJOR: Int = 5
comptime FLINT_VERSION_MINOR: Int = 0
comptime FLINT_VERSION_PATCH: Int = 0
comptime FLINT_ENGINE_VERSION: String = "5.0.0"
comptime FLINT_DEFAULT_BUILD_STAMP: String = "dev mojo 1.3.0"
comptime FLINT_ELF_NOTE_SECTION: String = ".note.flint.stamp"
comptime FLINT_ELF_NOTE_OWNER: String = "FLINT"
comptime FLINT_ELF_NOTE_TYPE: UInt32 = 0x464C4E54  # "FLNT"
comptime FLINT_MACHO_STAMP_SEGMENT: String = "__DATA"
comptime FLINT_MACHO_STAMP_SECTION: String = "__flint_stamp"
comptime FLINT_PE_STAMP_SECTION: String = ".flntstmp"
comptime _ELF_PT_NOTE: UInt32 = 4
comptime _ELF64_PHDR_BYTES: Int = 56
comptime _MACHO_MAGIC_64: UInt32 = 0xFEEDFACF
comptime _MACHO_LC_SEGMENT_64: UInt32 = 0x19
comptime _MACHO_LC_NOTE: UInt32 = 0x31


def _build_commit_clean() -> String:
    """Short commit without any `+dirty` suffix."""
    var c = build_commit()
    var plus = c.find("+").or_else(-1)
    if plus > 0:
        return String(c[byte=0:plus])
    return c^


def flint_version_pin() -> String:
    """Canonical engine version + commit pin (`5.0.0+<commit>`)."""
    return String(FLINT_ENGINE_VERSION) + "+" + _build_commit_clean()


def _trim_toml_span(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    var s = start
    var e = end
    while s < e and (bytes[s] == 32 or bytes[s] == 9 or bytes[s] == 13):
        s += 1
    while e > s and (bytes[e - 1] == 32 or bytes[e - 1] == 9 or bytes[e - 1] == 13):
        e -= 1
    var out = List[UInt8](capacity=e - s if e > s else 0)
    for i in range(s, e):
        out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def _unquote_toml_val(text: String) -> String:
    var b = text.as_bytes()
    var n = len(b)
    if n >= 2 and ((b[0] == 34 and b[n - 1] == 34) or (b[0] == 39 and b[n - 1] == 39)):
        var out = List[UInt8](capacity=n - 2)
        for i in range(1, n - 1):
            out.append(b[i])
        return String(unsafe_from_utf8=out)
    return text


def parse_flint_version_from_toml_bytes(raw: Span[UInt8, _]) -> String:
    """Extracts `[engine] flint_version` from `flint.toml` bytes (empty if omitted)."""
    var section = String("")
    var line_start = 0
    var n = len(raw)
    for idx in range(n + 1):
        if idx < n and raw[idx] != 10:
            continue
        var line_end = idx
        var quote_char: UInt8 = 0
        var escaped = False
        for c in range(line_start, line_end):
            var ch = raw[c]
            if quote_char == 0:
                if ch == 34 or ch == 39:
                    quote_char = ch
                    escaped = False
                elif ch == 35:
                    line_end = c
                    break
            else:
                if quote_char == 34 and escaped:
                    escaped = False
                elif quote_char == 34 and ch == 92:
                    escaped = True
                elif ch == quote_char:
                    quote_char = 0
        var trimmed = _trim_toml_span(raw, line_start, line_end)
        line_start = idx + 1
        var tb = trimmed.as_bytes()
        if len(tb) == 0:
            continue
        if len(tb) >= 2 and tb[0] == 91 and tb[len(tb) - 1] == 93:
            section = _trim_toml_span(tb, 1, len(tb) - 1)
            continue
        if section != "engine":
            continue
        var eq_pos = -1
        for c in range(len(tb)):
            if tb[c] == 61:
                eq_pos = c
                break
        if eq_pos <= 0:
            continue
        var key = _trim_toml_span(tb, 0, eq_pos)
        if key == "flint_version":
            return _unquote_toml_val(_trim_toml_span(tb, eq_pos + 1, len(tb)))
    return String()


def _parse_uint_digits(text: String) -> Tuple[Bool, Int]:
    var b = text.as_bytes()
    if len(b) == 0:
        return (False, 0)
    var val = 0
    for i in range(len(b)):
        if b[i] < 48 or b[i] > 57:
            return (False, 0)
        val = val * 10 + Int(b[i] - 48)
    return (True, val)


def _cmp_semver_tuple(a0: Int, a1: Int, a2: Int, b0: Int, b1: Int, b2: Int) -> Int:
    if a0 != b0:
        return 1 if a0 > b0 else -1
    if a1 != b1:
        return 1 if a1 > b1 else -1
    if a2 != b2:
        return 1 if a2 > b2 else -1
    return 0


def check_flint_version_pin(pin: String) -> Tuple[Bool, String]:
    """Validates an optional `[engine] flint_version` pin against this engine build."""
    var pb = pin.as_bytes()
    var trimmed = _trim_toml_span(pb, 0, len(pb))
    if trimmed.byte_length() == 0:
        return (True, String())

    var op = String("")
    var rest = trimmed
    if rest.startswith(">=") or rest.startswith("<=") or rest.startswith("==") or rest.startswith("~="):
        op = String(rest[byte=0:2])
        var r = String(rest[byte=2:])
        rest = r^
    elif rest.startswith(">") or rest.startswith("<") or rest.startswith("=") or rest.startswith("~") or rest.startswith("^"):
        op = String(rest[byte=0:1])
        var r = String(rest[byte=1:])
        rest = r^

    var rb = rest.as_bytes()
    var trimmed_rest = _trim_toml_span(rb, 0, len(rb))
    rest = trimmed_rest^
    if rest.startswith("v") or rest.startswith("V"):
        var r = String(rest[byte=1:])
        rest = r^

    var ver_part = rest
    var commit_part = String("")
    var plus_pos = rest.find("+").or_else(-1)
    if plus_pos >= 0:
        ver_part = String(rest[byte=0:plus_pos])
        commit_part = String(rest[byte=plus_pos + 1 :])

    var dash_pos = ver_part.find("-").or_else(-1)
    if dash_pos >= 0:
        var v = String(ver_part[byte=0:dash_pos])
        ver_part = v^

    var vb = ver_part.as_bytes()
    var parts = List[String]()
    var seg_start = 0
    for i in range(len(vb) + 1):
        if i == len(vb) or vb[i] == 46:
            var sb = List[UInt8](capacity=i - seg_start if i > seg_start else 0)
            for j in range(seg_start, i):
                sb.append(vb[j])
            parts.append(String(unsafe_from_utf8=sb))
            seg_start = i + 1

    if len(parts) < 1 or len(parts) > 3:
        return (False, "flint_version invalid: '" + pin + "' (expected semver like '5.0.0')")

    var p0 = _parse_uint_digits(parts[0])
    var p1 = _parse_uint_digits(parts[1]) if len(parts) >= 2 else (True, 0)
    var p2 = _parse_uint_digits(parts[2]) if len(parts) >= 3 else (True, 0)
    if not p0[0] or not p1[0] or not p2[0]:
        return (False, "flint_version invalid: '" + pin + "' (non-numeric version component)")

    var req_maj = p0[1]
    var req_min = p1[1]
    var req_pat = p2[1]
    var cmp = _cmp_semver_tuple(
        FLINT_VERSION_MAJOR,
        FLINT_VERSION_MINOR,
        FLINT_VERSION_PATCH,
        req_maj,
        req_min,
        req_pat,
    )

    var ver_ok: Bool
    if op == ">=":
        ver_ok = cmp >= 0
    elif op == ">":
        ver_ok = cmp > 0
    elif op == "<=":
        ver_ok = cmp <= 0
    elif op == "<":
        ver_ok = cmp < 0
    elif op == "^" or op == "~" or op == "~=":
        ver_ok = (req_maj == FLINT_VERSION_MAJOR) and (cmp >= 0)
    else:
        ver_ok = cmp == 0

    if not ver_ok:
        return (
            False,
            "flint_version mismatch: project requires '"
            + pin
            + "', incompatible with Flint Engine "
            + flint_version_pin(),
        )

    var cb = commit_part.as_bytes()
    var clean_commit = _trim_toml_span(cb, 0, len(cb))
    var cur_commit = _build_commit_clean()
    if (
        clean_commit.byte_length() > 0
        and clean_commit != "dirty"
        and cur_commit != "dev"
        and clean_commit != cur_commit
    ):
        return (
            False,
            "flint_version commit mismatch: project pins '"
            + pin
            + "', engine build is '"
            + flint_version_pin()
            + "'",
        )

    return (True, String())


def build_commit() -> String:
    """The short commit (with `+dirty` when stamped dirty), extracted from `build_stamp()`."""
    var stamp = build_stamp()
    var sp = stamp.find(" ").or_else(-1)
    if sp > 0:
        return String(stamp[byte=0:sp])
    if stamp.byte_length() > 0:
        return stamp^
    return String("dev")


@always_inline
def _note_align(n: Int, align: Int) -> Int:
    var a = 8 if align == 8 else 4
    return (n + a - 1) & ~(a - 1)


@always_inline
def _note_read_u32_addr(addr: Int) -> UInt32:
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=addr)
    return (
        UInt32(p[unsafe_offset=0])
        | (UInt32(p[unsafe_offset=1]) << 8)
        | (UInt32(p[unsafe_offset=2]) << 16)
        | (UInt32(p[unsafe_offset=3]) << 24)
    )


def pack_elf_note_flint_stamp(stamp: String) -> List[UInt8]:
    """Packs a standard 4-byte-aligned ELF note (`Elf64_Nhdr` + owner `'FLINT\\0'` + stamp)
    for embedding in `.note.flint.stamp` post-link without touching `build_stamp.mojo`."""
    var owner = FLINT_ELF_NOTE_OWNER.as_bytes()
    var namesz = len(owner) + 1
    var sb = stamp.as_bytes()
    var desc_len = min(len(sb), STAMP_MAX_BYTES)
    var descsz = desc_len + 1
    var name_aligned = _note_align(namesz, 4)
    var desc_aligned = _note_align(descsz, 4)
    var out = List[UInt8](length=12 + name_aligned + desc_aligned, fill=0)
    # n_namesz, n_descsz, n_type
    out[0] = UInt8(namesz & 0xFF)
    out[1] = UInt8((namesz >> 8) & 0xFF)
    out[2] = UInt8((namesz >> 16) & 0xFF)
    out[3] = UInt8((namesz >> 24) & 0xFF)
    out[4] = UInt8(descsz & 0xFF)
    out[5] = UInt8((descsz >> 8) & 0xFF)
    out[6] = UInt8((descsz >> 16) & 0xFF)
    out[7] = UInt8((descsz >> 24) & 0xFF)
    out[8] = UInt8(FLINT_ELF_NOTE_TYPE & 0xFF)
    out[9] = UInt8((FLINT_ELF_NOTE_TYPE >> 8) & 0xFF)
    out[10] = UInt8((FLINT_ELF_NOTE_TYPE >> 16) & 0xFF)
    out[11] = UInt8((FLINT_ELF_NOTE_TYPE >> 24) & 0xFF)
    for i in range(len(owner)):
        out[12 + i] = owner[i]
    for i in range(desc_len):
        out[12 + name_aligned + i] = sb[i]
    return out^


def _scan_elf_note_mem(base_addr: Int, byte_len: Int, align: Int, out_buf_addr: Int) -> Int:
    """Scans a `PT_NOTE` memory range for a `FLINT` (`0x464C4E54`) stamp note, copies it into
    `out_buf_addr`, and returns its byte length (`0` if absent)."""
    if base_addr == 0 or byte_len < 12 or out_buf_addr == 0:
        return 0
    var off = 0
    while off + 12 <= byte_len:
        var namesz = Int(_note_read_u32_addr(base_addr + off))
        var descsz = Int(_note_read_u32_addr(base_addr + off + 4))
        var ntype = _note_read_u32_addr(base_addr + off + 8)
        if namesz < 0 or descsz < 0 or namesz > 4096 or descsz > 4096:
            break
        var name_off = off + 12
        var desc_off = name_off + _note_align(namesz, align)
        var next_off = desc_off + _note_align(descsz, align)
        if desc_off > byte_len or desc_off + descsz > byte_len:
            break
        if ntype == FLINT_ELF_NOTE_TYPE and namesz >= 5:
            var np = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=base_addr + name_off)
            if (
                np[unsafe_offset=0] == 70  # 'F'
                and np[unsafe_offset=1] == 76  # 'L'
                and np[unsafe_offset=2] == 73  # 'I'
                and np[unsafe_offset=3] == 78  # 'N'
                and np[unsafe_offset=4] == 84  # 'T'
            ):
                var dp = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=base_addr + desc_off)
                var dst = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=out_buf_addr)
                var n = 0
                var cap = min(descsz, STAMP_MAX_BYTES)
                while n < cap:
                    var b = dp[unsafe_offset=n]
                    if b == 0:
                        break
                    if b >= 32 and b <= 126:
                        dst[unsafe_offset=n] = b
                        n += 1
                    else:
                        n = 0
                        break
                if n > 0:
                    return n
        if next_off <= off:
            break
        off = next_off
    return 0


def parse_elf_note_flint_stamp(note_bytes: List[UInt8], align: Int = 4) -> String:
    """Parses a `.note.flint.stamp` ELF note payload buffer into its stamp string (empty if absent)."""
    if len(note_bytes) < 12:
        return String()
    var out = List[UInt8](length=STAMP_MAX_BYTES, fill=0)
    var out_len = _scan_elf_note_mem(
        Int(note_bytes.unsafe_ptr()),
        len(note_bytes),
        align,
        Int(out.unsafe_ptr()),
    )
    _ = len(note_bytes)
    if out_len <= 0 or out_len > STAMP_MAX_BYTES:
        return String()
    var trimmed = List[UInt8](capacity=out_len)
    for i in range(out_len):
        trimmed.append(out[i])
    return String(unsafe_from_utf8=trimmed)


def _dl_phdr_flint_note_cb(info_addr: Int, size: Int, data_addr: Int) abi("C") -> Int32:
    """`dl_iterate_phdr` callback inspecting loaded `PT_NOTE` segments for `.note.flint.stamp`."""
    _ = size
    if info_addr == 0 or data_addr == 0:
        return Int32(0)
    var dlpi_addr = Pointer[Int, origin=ImmAnyOrigin](unsafe_from_address=info_addr)[unsafe_offset=0]
    var dlpi_phdr = Pointer[Int, origin=ImmAnyOrigin](unsafe_from_address=info_addr + 16)[unsafe_offset=0]
    var dlpi_phnum = Int(Pointer[UInt16, origin=ImmAnyOrigin](unsafe_from_address=info_addr + 24)[unsafe_offset=0])
    if dlpi_phdr == 0 or dlpi_phnum <= 0:
        return Int32(0)
    var ctx_ptr = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=data_addr)
    var out_buf_addr = ctx_ptr[unsafe_offset=0]
    for i in range(dlpi_phnum):
        var ph = dlpi_phdr + i * _ELF64_PHDR_BYTES
        var p_type = _note_read_u32_addr(ph)
        if p_type != _ELF_PT_NOTE:
            continue
        var p_vaddr = Pointer[Int, origin=ImmAnyOrigin](unsafe_from_address=ph + 16)[unsafe_offset=0]
        var p_memsz = Pointer[Int, origin=ImmAnyOrigin](unsafe_from_address=ph + 40)[unsafe_offset=0]
        var p_align = Pointer[Int, origin=ImmAnyOrigin](unsafe_from_address=ph + 48)[unsafe_offset=0]
        if p_memsz >= 12 and p_memsz <= 1048576:
            var seg_addr = dlpi_addr + p_vaddr
            var al = 8 if p_align == 8 else 4
            var n = _scan_elf_note_mem(seg_addr, p_memsz, al, out_buf_addr)
            if n > 0:
                ctx_ptr[unsafe_offset=1] = n
                return Int32(1)
            if al == 8:
                n = _scan_elf_note_mem(seg_addr, p_memsz, 4, out_buf_addr)
                if n > 0:
                    ctx_ptr[unsafe_offset=1] = n
                    return Int32(1)
    return Int32(0)


def read_elf_note_flint_stamp() -> String:
    """Reads a post-link `.note.flint.stamp` ELF note from the running binary via `dl_iterate_phdr` on Linux.
    Returns an empty string when no post-link note is embedded or on non-Linux hosts."""
    comptime if CompilationTarget.is_linux():
        comptime PhdrCbFn = def(Int, Int, Int) abi("C") thin -> Int32
        var out = List[UInt8](length=STAMP_MAX_BYTES, fill=0)
        var ctx = List[Int](length=2, fill=0)
        ctx[0] = Int(out.unsafe_ptr())
        ctx[1] = 0
        var cb: PhdrCbFn = _dl_phdr_flint_note_cb
        _ = external_call["dl_iterate_phdr", Int32](cb, ctx.unsafe_ptr())
        var out_len = ctx[1]
        if out_len > 0 and out_len <= STAMP_MAX_BYTES:
            var trimmed = List[UInt8](capacity=out_len)
            for i in range(out_len):
                trimmed.append(out[i])
            return String(unsafe_from_utf8=trimmed)
        _ = len(out)
        return String()
    else:
        return String()


@always_inline
def _note_read_u16_addr(addr: Int) -> UInt16:
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=addr)
    return UInt16(p[unsafe_offset=0]) | (UInt16(p[unsafe_offset=1]) << 8)


@always_inline
def _note_read_u64_addr(addr: Int) -> UInt64:
    var lo = UInt64(_note_read_u32_addr(addr))
    var hi = UInt64(_note_read_u32_addr(addr + 4))
    return lo | (hi << 32)


def _sanitize_stamp_mem(base_addr: Int, byte_len: Int) -> String:
    """Reads up to `STAMP_MAX_BYTES` printable ASCII bytes (stopping at NUL/newline) from `base_addr`."""
    if base_addr == 0 or byte_len <= 0:
        return String()
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=base_addr)
    var cap = min(byte_len, STAMP_MAX_BYTES)
    var out = List[UInt8](capacity=cap)
    for i in range(cap):
        var b = p[unsafe_offset=i]
        if b == 0 or b == 10 or b == 13:
            break
        if b >= 32 and b <= 126:
            out.append(b)
        else:
            return String()
    if len(out) == 0:
        return String()
    var trimmed = _trim_toml_span(out, 0, len(out))
    return trimmed^


def _mem_name_eq(addr: Int, max_len: Int, expected: String) -> Bool:
    """Compares a fixed-width NUL-padded section/segment/owner name at `addr` with `expected`."""
    var eb = expected.as_bytes()
    var n = len(eb)
    if n > max_len:
        return False
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=addr)
    for i in range(n):
        if p[unsafe_offset=i] != eb[i]:
            return False
    if n < max_len and p[unsafe_offset=n] != 0:
        return False
    return True


def parse_macho_flint_stamp(macho_bytes: List[UInt8]) -> String:
    """Parses a 64-bit Mach-O binary buffer for `__DATA,__flint_stamp` or `LC_NOTE` (`FLINT`)."""
    var total = len(macho_bytes)
    if total < 32:
        return String()
    var base = Int(macho_bytes.unsafe_ptr())
    if _note_read_u32_addr(base) != _MACHO_MAGIC_64:
        _ = len(macho_bytes)
        return String()
    var ncmds = Int(_note_read_u32_addr(base + 16))
    var sizeofcmds = Int(_note_read_u32_addr(base + 20))
    if ncmds <= 0 or sizeofcmds <= 0 or 32 + sizeofcmds > total:
        _ = len(macho_bytes)
        return String()
    var off = 32
    var cmd_end = 32 + sizeofcmds
    for _ in range(ncmds):
        if off + 8 > cmd_end:
            break
        var cmd = _note_read_u32_addr(base + off)
        var cmdsize = Int(_note_read_u32_addr(base + off + 4))
        if cmdsize < 8 or off + cmdsize > cmd_end:
            break
        if cmd == _MACHO_LC_SEGMENT_64 and cmdsize >= 72:
            if _mem_name_eq(base + off + 8, 16, FLINT_MACHO_STAMP_SEGMENT):
                var nsects = Int(_note_read_u32_addr(base + off + 64))
                var sec_off = off + 72
                for _ in range(nsects):
                    if sec_off + 80 > off + cmdsize:
                        break
                    if _mem_name_eq(base + sec_off, 16, FLINT_MACHO_STAMP_SECTION):
                        var sec_size = Int(_note_read_u64_addr(base + sec_off + 40))
                        var sec_file_off = Int(_note_read_u32_addr(base + sec_off + 48))
                        if sec_size > 0 and sec_file_off >= 0 and sec_file_off + sec_size <= total:
                            var stamp = _sanitize_stamp_mem(base + sec_file_off, sec_size)
                            _ = len(macho_bytes)
                            if stamp.byte_length() > 0:
                                return stamp^
                    sec_off += 80
        elif cmd == _MACHO_LC_NOTE and cmdsize >= 40:
            if (
                _mem_name_eq(base + off + 8, 16, FLINT_ELF_NOTE_OWNER)
                or _mem_name_eq(base + off + 8, 16, "flint.stamp")
            ):
                var note_off = Int(_note_read_u64_addr(base + off + 24))
                var note_sz = Int(_note_read_u64_addr(base + off + 32))
                if note_sz > 0 and note_off >= 0 and note_off + note_sz <= total:
                    var stamp = _sanitize_stamp_mem(base + note_off, note_sz)
                    _ = len(macho_bytes)
                    if stamp.byte_length() > 0:
                        return stamp^
        off += cmdsize
    _ = len(macho_bytes)
    return String()


def read_macho_flint_stamp() -> String:
    """Reads a post-link Mach-O `__DATA,__flint_stamp` section or `LC_NOTE` on macOS."""
    comptime if CompilationTarget.is_macos():
        var mh = external_call["_dyld_get_image_header", Int](UInt32(0))
        if mh == 0:
            return String()
        var seg_name = String(FLINT_MACHO_STAMP_SEGMENT)
        var sec_name = String(FLINT_MACHO_STAMP_SECTION)
        var sec_sz = UInt64(0)
        var sec_ptr = external_call["getsectiondata", Int](
            mh,
            seg_name.as_c_string_span(),
            sec_name.as_c_string_span(),
            Pointer(to=sec_sz),
        )
        _ = seg_name.byte_length()
        _ = sec_name.byte_length()
        if sec_ptr != 0 and sec_sz > UInt64(0):
            var s = _sanitize_stamp_mem(sec_ptr, Int(sec_sz))
            if s.byte_length() > 0:
                return s^
        # Fallback: inspect in-memory LC_SEGMENT_64 / LC_NOTE headers directly.
        if _note_read_u32_addr(mh) != _MACHO_MAGIC_64:
            return String()
        var slide = external_call["_dyld_get_image_vmaddr_slide", Int](UInt32(0))
        var ncmds = Int(_note_read_u32_addr(mh + 16))
        var sizeofcmds = Int(_note_read_u32_addr(mh + 20))
        var off = 32
        var cmd_end = 32 + sizeofcmds
        for _ in range(ncmds):
            if off + 8 > cmd_end:
                break
            var cmd = _note_read_u32_addr(mh + off)
            var cmdsize = Int(_note_read_u32_addr(mh + off + 4))
            if cmdsize < 8 or off + cmdsize > cmd_end:
                break
            if cmd == _MACHO_LC_SEGMENT_64 and cmdsize >= 72:
                if _mem_name_eq(mh + off + 8, 16, FLINT_MACHO_STAMP_SEGMENT):
                    var nsects = Int(_note_read_u32_addr(mh + off + 64))
                    var sec_off = off + 72
                    for _ in range(nsects):
                        if sec_off + 80 > off + cmdsize:
                            break
                        if _mem_name_eq(mh + sec_off, 16, FLINT_MACHO_STAMP_SECTION):
                            var vmaddr = Int(_note_read_u64_addr(mh + sec_off + 32))
                            var sz = Int(_note_read_u64_addr(mh + sec_off + 40))
                            if vmaddr != 0 and sz > 0:
                                var s = _sanitize_stamp_mem(vmaddr + slide, sz)
                                if s.byte_length() > 0:
                                    return s^
                        sec_off += 80
            off += cmdsize
        return String()
    else:
        return String()


def _pe_section_matches_stamp(
    img_base: Int,
    sh_addr: Int,
    strtab_addr: Int,
    strtab_len: Int,
) -> Bool:
    """Matches a PE/COFF 8-byte section header name against `.flntstmp` (8-byte prefix `.flntstm`
    or COFF `/<offset>` long-name string table reference)."""
    if _mem_name_eq(sh_addr, 8, ".flntstm"):
        return True
    if strtab_addr == 0 or strtab_len <= 4:
        return False
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=sh_addr)
    if p[unsafe_offset=0] != 47:  # '/'
        return False
    var str_off = 0
    var digits = 0
    for i in range(1, 8):
        var b = p[unsafe_offset=i]
        if b == 0:
            break
        if b < 48 or b > 57:
            return False
        str_off = str_off * 10 + Int(b - 48)
        digits += 1
    if digits == 0 or str_off < 4 or str_off >= strtab_len:
        return False
    var max_rem = strtab_len - str_off
    return _mem_name_eq(strtab_addr + str_off, max_rem, FLINT_PE_STAMP_SECTION)


def parse_pe_flint_stamp(pe_bytes: List[UInt8]) -> String:
    """Parses a PE/COFF binary buffer for the `.flntstmp` post-link stamp section
    (supporting both 8-byte truncated `.flntstm` and COFF `/<offset>` long names)."""
    var total = len(pe_bytes)
    if total < 64:
        return String()
    var base = Int(pe_bytes.unsafe_ptr())
    var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=base)
    if p[unsafe_offset=0] != 77 or p[unsafe_offset=1] != 90:  # 'M', 'Z'
        _ = len(pe_bytes)
        return String()
    var pe_off = Int(_note_read_u32_addr(base + 60))
    if pe_off < 64 or pe_off + 24 > total:
        _ = len(pe_bytes)
        return String()
    if (
        p[unsafe_offset=pe_off] != 80
        or p[unsafe_offset=pe_off + 1] != 69
        or p[unsafe_offset=pe_off + 2] != 0
        or p[unsafe_offset=pe_off + 3] != 0
    ):
        _ = len(pe_bytes)
        return String()
    var num_sections = Int(_note_read_u16_addr(base + pe_off + 6))
    var symtab_ptr = Int(_note_read_u32_addr(base + pe_off + 12))
    var num_syms = Int(_note_read_u32_addr(base + pe_off + 16))
    var strtab_off = symtab_ptr + num_syms * 18 if (symtab_ptr > 0 and num_syms >= 0) else 0
    var strtab_addr = (base + strtab_off) if (strtab_off > 0 and strtab_off + 4 <= total) else 0
    var strtab_len = (total - strtab_off) if strtab_addr != 0 else 0
    var opt_hdr_sz = Int(_note_read_u16_addr(base + pe_off + 20))
    var sec_table = pe_off + 24 + opt_hdr_sz
    for i in range(num_sections):
        var sh = sec_table + i * 40
        if sh + 40 > total:
            break
        if _pe_section_matches_stamp(base, base + sh, strtab_addr, strtab_len):
            var raw_sz = Int(_note_read_u32_addr(base + sh + 16))
            var raw_ptr = Int(_note_read_u32_addr(base + sh + 20))
            if raw_sz > 0 and raw_ptr >= 0 and raw_ptr + raw_sz <= total:
                var stamp = _sanitize_stamp_mem(base + raw_ptr, raw_sz)
                _ = len(pe_bytes)
                if stamp.byte_length() > 0:
                    return stamp^
    _ = len(pe_bytes)
    return String()


def read_pe_flint_stamp() -> String:
    """Reads a post-link PE `.flntstmp` section from the loaded executable image on Windows."""
    comptime if (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos()):
        var img_base = external_call["GetModuleHandleA", Int](Int(0))
        if img_base == 0:
            return String()
        var p = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=img_base)
        if p[unsafe_offset=0] != 77 or p[unsafe_offset=1] != 90:
            return String()
        var pe_off = Int(_note_read_u32_addr(img_base + 60))
        if pe_off < 64 or pe_off > 65536:
            return String()
        if (
            p[unsafe_offset=pe_off] != 80
            or p[unsafe_offset=pe_off + 1] != 69
            or p[unsafe_offset=pe_off + 2] != 0
            or p[unsafe_offset=pe_off + 3] != 0
        ):
            return String()
        var num_sections = Int(_note_read_u16_addr(img_base + pe_off + 6))
        var opt_hdr_sz = Int(_note_read_u16_addr(img_base + pe_off + 20))
        var sec_table = pe_off + 24 + opt_hdr_sz
        for i in range(num_sections):
            var sh = sec_table + i * 40
            if _pe_section_matches_stamp(img_base, img_base + sh, 0, 0):
                var virt_sz = Int(_note_read_u32_addr(img_base + sh + 8))
                var virt_rva = Int(_note_read_u32_addr(img_base + sh + 12))
                var raw_sz = Int(_note_read_u32_addr(img_base + sh + 16))
                var eff_sz = virt_sz if virt_sz > 0 else raw_sz
                if virt_rva > 0 and eff_sz > 0:
                    var stamp = _sanitize_stamp_mem(img_base + virt_rva, eff_sz)
                    if stamp.byte_length() > 0:
                        return stamp^
        return String()
    else:
        return String()


def read_binary_flint_stamp() -> String:
    """Reads the post-link build stamp embedded in the running binary:
    ELF `.note.flint.stamp` (Linux), Mach-O `__DATA,__flint_stamp`/`LC_NOTE` (macOS),
    or PE `.flntstmp` (Windows)."""
    comptime if CompilationTarget.is_linux():
        return read_elf_note_flint_stamp()
    elif CompilationTarget.is_macos():
        return read_macho_flint_stamp()
    else:
        return read_pe_flint_stamp()


def build_stamp() -> String:
    """One line: "<commit>[+dirty] mojo <version>". Reads post-link binary metadata
    (ELF `.note.flint.stamp`, Mach-O `__DATA,__flint_stamp`/`LC_NOTE`, PE `.flntstmp`),
    falling back cleanly to `env_value("FLINT_BUILD_STAMP")` and `"dev mojo 1.3.0"`."""
    var bin_stamp = read_binary_flint_stamp()
    if bin_stamp.byte_length() > 0:
        if bin_stamp.byte_length() > STAMP_MAX_BYTES:
            return String(bin_stamp[byte=0:STAMP_MAX_BYTES])
        return bin_stamp^
    var env_stamp = env_value("FLINT_BUILD_STAMP")
    if env_stamp.byte_length() > 0:
        var eb = env_stamp.as_bytes()
        var trimmed = _trim_toml_span(eb, 0, len(eb))
        if trimmed.byte_length() > 0:
            if trimmed.byte_length() > STAMP_MAX_BYTES:
                return String(trimmed[byte=0:STAMP_MAX_BYTES])
            return trimmed^
    return String(FLINT_DEFAULT_BUILD_STAMP)


def stamp_words(stamp: String) -> List[Int32]:
    """The stamp packed four bytes to a word, little-endian, length first, for saves."""
    var bytes = stamp.as_bytes()
    var count = min(len(bytes), STAMP_MAX_BYTES)
    var words = List[Int32]()
    words.append(Int32(count))
    var index = 0
    while index < count:
        var word = UInt32(0)
        for shift in range(4):
            if index + shift < count:
                word |= UInt32(bytes[index + shift]) << UInt32(shift * 8)
        words.append(Int32(Int(word)))
        index += 4
    return words^


def stamp_from_words(words: List[Int32], start: Int) -> String:
    """Reverses `stamp_words` from `start`. Empty if the words are not a stamp."""
    if start < 0 or start >= len(words):
        return String()
    var count = Int(words[start])
    if count < 0 or count > STAMP_MAX_BYTES or start + 1 + (count + 3) // 4 > len(words):
        return String()
    var bytes = List[UInt8]()
    for index in range(count):
        var word = UInt32(Int(words[start + 1 + index // 4]) & 0xFFFFFFFF)
        var byte = UInt8((word >> UInt32((index % 4) * 8)) & 0xFF)
        if byte < 32 or byte > 126:
            return String()
        bytes.append(byte)
    return String(unsafe_from_utf8=bytes)

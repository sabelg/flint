"""Pure-Mojo cross-platform native OS file & folder dialogs (`flint.platform.file_dialog`).

Zero C/C++ wrapper libraries:
  - Windows: `comdlg32.dll` (`GetOpenFileNameW`, `GetSaveFileNameW`) & `shell32.dll`
    (`SHBrowseForFolderW` / `SHGetPathFromIDListW`) with Win64 `OPENFILENAMEW` ABI packing.
  - macOS: `AppKit.framework` (`NSOpenPanel` / `NSSavePanel`) via `libobjc.A.dylib` `objc_msgSend`.
  - Linux: `org.freedesktop.portal.FileChooser` (`gdbus` / XDG Desktop Portal) with automatic
    fallback to `zenity` and `kdialog` via `flint.platform.os.run_process_redirected`.
  - Pure-Mojo ABI packers, CLI builders, and output parsers are 100% testable cross-platform
    in headless CI (`dry_run=True` or direct builder calls).
"""
from std.collections import List
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.platform.dynlib import dl_open, dl_sym, dl_close
from flint.platform.os import (
    env_now,
    file_size,
    make_secure_temp_path,
    read_bytes,
    remove_file,
    run_process_stdout_to_file,
)
from flint.platform.win32_window import utf8_to_utf16le, utf16le_to_utf8

comptime FILE_DIALOG_OPEN: Int = 0
comptime FILE_DIALOG_SAVE: Int = 1
comptime FILE_DIALOG_FOLDER: Int = 2

# Win64 OPENFILENAMEW ABI constants
comptime WIN32_OPENFILENAMEW_BYTES: Int = 152
comptime OFN_OVERWRITEPROMPT: UInt32 = 0x00000002
comptime OFN_HIDEREADONLY: UInt32 = 0x00000004
comptime OFN_NOCHANGEDIR: UInt32 = 0x00000008
comptime OFN_ALLOWMULTISELECT: UInt32 = 0x00000200
comptime OFN_PATHMUSTEXIST: UInt32 = 0x00000800
comptime OFN_FILEMUSTEXIST: UInt32 = 0x00001000
comptime OFN_EXPLORER: UInt32 = 0x00080000

# Win64 BROWSEINFOW ABI constants
comptime WIN32_BROWSEINFOW_BYTES: Int = 64
comptime BIF_RETURNONLYFSDIRS: UInt32 = 0x00000001
comptime BIF_NEWDIALOGSTYLE: UInt32 = 0x00000040

# macOS NSModalResponseOK
comptime NS_MODAL_RESPONSE_OK: Int = 1

comptime _FD_IS_WINDOWS: Bool = (
    is_defined["_WIN32"]()
    or is_defined["FLINT_TARGET_WINDOWS"]()
    or (
        (not CompilationTarget.is_linux())
        and (not CompilationTarget.is_macos())
        and (not is_defined["TARGET_OS_IPHONE"]())
        and (not is_defined["FLINT_TARGET_IOS"]())
        and (not is_defined["__ANDROID__"]())
        and (not is_defined["FLINT_TARGET_ANDROID"]())
        and (not is_defined["__wasm__"]())
        and (not is_defined["FLINT_TARGET_WASM"]())
    )
)


@fieldwise_init
struct FileFilter(Copyable, Movable):
    """File type filter pair (`label`, semicolon-separated glob `patterns` like `"*.png;*.jpg"`)."""
    var label: String
    var patterns: String

    def __init__(out self):
        self.label = "All Files"
        self.patterns = "*.*"


@fieldwise_init
struct FileDialogRequest(Copyable, Movable):
    """Structured cross-platform file/folder dialog configuration."""
    var title: String
    var default_dir: String
    var default_name: String
    var filters: List[FileFilter]
    var allow_multiple: Bool

    def __init__(
        out self,
        title: String = "Select File",
        default_dir: String = "",
        default_name: String = "",
        allow_multiple: Bool = False,
    ):
        self.title = title
        self.default_dir = default_dir
        self.default_name = default_name
        self.filters = List[FileFilter]()
        self.allow_multiple = allow_multiple


@fieldwise_init
struct FileDialogResult(Copyable, Movable):
    """Result returned by `open_file_dialog`, `save_file_dialog`, or `pick_folder_dialog`."""
    var accepted: Bool
    var paths: List[String]
    var backend: String
    var error: String

    def __init__(out self):
        self.accepted = False
        self.paths = List[String]()
        self.backend = "none"
        self.error = ""

    def path(self) -> String:
        """Returns the first selected path, or empty string if cancelled."""
        return self.paths[0] if len(self.paths) > 0 else String()


@always_inline
def _fd_put32(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


@always_inline
def _fd_put64(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


def win32_build_ofn_filter_utf16(filters: List[FileFilter]) -> List[UInt16]:
    """Builds a double-NUL-terminated Win32 `OPENFILENAMEW.lpstrFilter` UTF-16LE buffer."""
    var out = List[UInt16]()
    if len(filters) == 0:
        var lbl = utf8_to_utf16le("All Files (*.*)", True)
        var pat = utf8_to_utf16le("*.*", True)
        for u in lbl:
            out.append(u)
        for u in pat:
            out.append(u)
        out.append(UInt16(0))
        return out^
    for i in range(len(filters)):
        var f_lbl = filters[i].label if filters[i].label.byte_length() > 0 else String("Files")
        var f_pat = filters[i].patterns if filters[i].patterns.byte_length() > 0 else String("*.*")
        var lbl = utf8_to_utf16le(f_lbl + " (" + f_pat + ")", True)
        var pat = utf8_to_utf16le(f_pat, True)
        for u in lbl:
            out.append(u)
        for u in pat:
            out.append(u)
    out.append(UInt16(0))
    return out^


def win32_pack_openfilenamew(
    hwnd_owner: UInt64,
    filter_ptr: UInt64,
    file_buf_ptr: UInt64,
    max_file_chars: UInt32,
    initial_dir_ptr: UInt64,
    title_ptr: UInt64,
    flags: UInt32,
) -> List[UInt8]:
    """Packs a 152-byte Win64 `OPENFILENAMEW` structure."""
    var buf = List[UInt8](length=WIN32_OPENFILENAMEW_BYTES, fill=0)
    _fd_put32(buf, 0, UInt32(WIN32_OPENFILENAMEW_BYTES))  # lStructSize
    _fd_put64(buf, 8, hwnd_owner)                         # hwndOwner
    _fd_put64(buf, 24, filter_ptr)                        # lpstrFilter
    _fd_put32(buf, 44, UInt32(1))                         # nFilterIndex
    _fd_put64(buf, 48, file_buf_ptr)                      # lpstrFile
    _fd_put32(buf, 56, max_file_chars)                    # nMaxFile
    _fd_put64(buf, 80, initial_dir_ptr)                   # lpstrInitialDir
    _fd_put64(buf, 88, title_ptr)                         # lpstrTitle
    _fd_put32(buf, 96, flags)                             # Flags
    return buf^


def win32_parse_ofn_paths(file_buf: List[UInt16], allow_multiple: Bool) -> List[String]:
    """Decodes single or multi-select double-NUL-terminated `OPENFILENAMEW` output buffer."""
    var out = List[String]()
    if len(file_buf) == 0 or file_buf[0] == 0:
        return out^
    var parts = List[String]()
    var cur = List[UInt16]()
    var i = 0
    while i < len(file_buf):
        var u = file_buf[i]
        if u == 0:
            if len(cur) == 0:
                break
            parts.append(utf16le_to_utf8(cur))
            cur.clear()
            if not allow_multiple:
                break
        else:
            cur.append(u)
        i += 1
    if len(parts) == 0:
        return out^
    if len(parts) == 1 or not allow_multiple:
        out.append(parts[0])
        return out^
    var dir_prefix = parts[0]
    for k in range(1, len(parts)):
        if dir_prefix.endswith("\\") or dir_prefix.endswith("/"):
            out.append(dir_prefix + parts[k])
        else:
            out.append(dir_prefix + "\\" + parts[k])
    return out^


def _split_filter_patterns(patterns: String) -> List[String]:
    var out = List[String]()
    var cur = List[UInt8]()
    var b = patterns.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == 59 or c == 44 or c == 32:  # ';', ',', ' '
            if len(cur) > 0:
                out.append(String(unsafe_from_utf8=cur))
                cur.clear()
        else:
            cur.append(c)
    if len(cur) > 0:
        out.append(String(unsafe_from_utf8=cur))
    return out^


def _strip_glob_prefix(pat: String) -> String:
    var b = pat.as_bytes()
    var start = 0
    if len(b) >= 2 and b[0] == 42 and b[1] == 46:  # "*."
        start = 2
    elif len(b) >= 1 and b[0] == 46:  # "."
        start = 1
    return String(pat[byte=start : len(b)])


def build_zenity_argv(mode: Int, req: FileDialogRequest, exe_path: String = "/usr/bin/zenity") -> List[String]:
    """Builds Linux `zenity --file-selection` argv list (no shell interpolation)."""
    var argv = List[String]()
    argv.append(exe_path)
    argv.append("--file-selection")
    if req.title.byte_length() > 0:
        argv.append("--title=" + req.title)
    if mode == FILE_DIALOG_SAVE:
        argv.append("--save")
        argv.append("--confirm-overwrite")
    elif mode == FILE_DIALOG_FOLDER:
        argv.append("--directory")
    elif req.allow_multiple:
        argv.append("--multiple")
        argv.append("--separator=\n")
    var hint = req.default_dir
    if mode == FILE_DIALOG_SAVE and req.default_name.byte_length() > 0:
        if hint.byte_length() > 0:
            hint = hint + ("" if hint.endswith("/") else "/") + req.default_name
        else:
            hint = req.default_name
    elif mode == FILE_DIALOG_FOLDER and hint.byte_length() > 0 and not hint.endswith("/"):
        hint = hint + "/"
    if hint.byte_length() > 0:
        argv.append("--filename=" + hint)
    if mode != FILE_DIALOG_FOLDER:
        for i in range(len(req.filters)):
            var pats = _split_filter_patterns(req.filters[i].patterns)
            if len(pats) == 0:
                continue
            var fstr = req.filters[i].label + " |"
            for p in pats:
                fstr += " " + p
            argv.append("--file-filter=" + fstr)
    return argv^


def build_kdialog_argv(mode: Int, req: FileDialogRequest, exe_path: String = "/usr/bin/kdialog") -> List[String]:
    """Builds Linux `kdialog` argv list (no shell interpolation)."""
    var argv = List[String]()
    argv.append(exe_path)
    if req.title.byte_length() > 0:
        argv.append("--title")
        argv.append(req.title)
    if mode == FILE_DIALOG_SAVE:
        argv.append("--getsavefilename")
    elif mode == FILE_DIALOG_FOLDER:
        argv.append("--getexistingdirectory")
    else:
        argv.append("--getopenfilename")
        if req.allow_multiple:
            argv.append("--multiple")
            argv.append("--separate-output")
    var start = req.default_dir if req.default_dir.byte_length() > 0 else String(".")
    if mode == FILE_DIALOG_SAVE and req.default_name.byte_length() > 0:
        start = start + ("" if start.endswith("/") else "/") + req.default_name
    argv.append("--")
    argv.append(start)
    if mode != FILE_DIALOG_FOLDER and len(req.filters) > 0:
        var fparts = String("")
        for i in range(len(req.filters)):
            var pats = _split_filter_patterns(req.filters[i].patterns)
            if len(pats) == 0:
                continue
            if fparts.byte_length() > 0:
                fparts += "\n"
            var joined = String("")
            for k in range(len(pats)):
                if k > 0:
                    joined += " "
                joined += pats[k]
            fparts += req.filters[i].label + " (" + joined + ")"
        if fparts.byte_length() > 0:
            argv.append(fparts)
    return argv^


def escape_gvariant_string(s: String) -> String:
    """Escapes `\\`, `'`, and control characters for single-quoted GVariant text literals."""
    var out = List[UInt8](capacity=s.byte_length() + 8)
    for b in s.as_bytes():
        if b == 92:  # '\\'
            out.append(92)
            out.append(92)
        elif b == 39:  # '\''
            out.append(92)
            out.append(39)
        elif b == 10:  # '\n'
            out.append(92)
            out.append(110)
        elif b == 13:  # '\r'
            out.append(92)
            out.append(114)
        elif b != 0:
            out.append(b)
    return String(unsafe_from_utf8=out)


def build_xdg_portal_filechooser_argv(
    mode: Int, req: FileDialogRequest, exe_path: String = "/usr/bin/gdbus"
) -> List[String]:
    """Builds a `gdbus call` argv invoking `org.freedesktop.portal.FileChooser.{OpenFile|SaveFile}`."""
    var argv = List[String]()
    argv.append(exe_path)
    argv.append("call")
    argv.append("--session")
    argv.append("--dest")
    argv.append("org.freedesktop.portal.Desktop")
    argv.append("--object-path")
    argv.append("/org/freedesktop/portal/desktop")
    argv.append("--method")
    if mode == FILE_DIALOG_SAVE:
        argv.append("org.freedesktop.portal.FileChooser.SaveFile")
    else:
        argv.append("org.freedesktop.portal.FileChooser.OpenFile")
    argv.append("")  # parent_window
    argv.append(req.title if req.title.byte_length() > 0 else String("Select File"))
    var opts = String("{")
    var has_opt = False
    if mode == FILE_DIALOG_FOLDER:
        opts += "'directory': <true>"
        has_opt = True
    if mode == FILE_DIALOG_OPEN and req.allow_multiple:
        if has_opt:
            opts += ", "
        opts += "'multiple': <true>"
        has_opt = True
    if mode == FILE_DIALOG_SAVE and req.default_name.byte_length() > 0:
        if has_opt:
            opts += ", "
        opts += "'current_name': <'" + escape_gvariant_string(req.default_name) + "'>"
    opts += "}"
    argv.append(opts)
    return argv^


def parse_dialog_stdout_paths(stdout_text: String) -> List[String]:
    """Parses newline-separated file paths from `zenity`/`kdialog` stdout (trimming CR/LF)."""
    var out = List[String]()
    var b = stdout_text.as_bytes()
    var cur = List[UInt8]()
    for i in range(len(b)):
        var c = b[i]
        if c == 10:  # '\n'
            if len(cur) > 0:
                out.append(String(unsafe_from_utf8=cur))
                cur.clear()
        elif c != 13:  # ignore '\r'
            cur.append(c)
    if len(cur) > 0:
        out.append(String(unsafe_from_utf8=cur))
    return out^


def _find_linux_tool(name: String) -> String:
    var candidates = List[String]()
    candidates.append("/usr/bin/" + name)
    candidates.append("/bin/" + name)
    candidates.append("/usr/local/bin/" + name)
    for i in range(len(candidates)):
        if file_size(candidates[i]) > 0:
            return candidates[i]
    return String()


def _dispatch_win32_file_dialog(mode: Int, req: FileDialogRequest) -> FileDialogResult:
    var res = FileDialogResult()
    res.backend = "win32_comdlg32"
    comptime if _FD_IS_WINDOWS:
        if mode == FILE_DIALOG_FOLDER:
            var shell32 = dl_open("shell32.dll")
            var ole32 = dl_open("ole32.dll")
            if shell32 == 0:
                if ole32 != 0:
                    _ = dl_close(ole32)
                res.error = "shell32.dll unavailable"
                return res^
            var fn_co_init = dl_sym(ole32, "CoInitializeEx") if ole32 != 0 else 0
            var fn_co_uninit = dl_sym(ole32, "CoUninitialize") if ole32 != 0 else 0
            var fn_co_free = dl_sym(ole32, "CoTaskMemFree") if ole32 != 0 else 0
            var com_inited = False
            if fn_co_init != 0:
                comptime CoInitFn = def(Int, UInt32) thin abi("C") -> Int32
                # COINIT_APARTMENTTHREADED (0x2) | COINIT_DISABLE_OLE1DDE (0x4)
                var hr = Pointer(to=fn_co_init).unsafe_bitcast[CoInitFn]()[unsafe_offset=0](0, UInt32(0x6))
                com_inited = hr == Int32(0) or hr == Int32(1)
            var fn_browse = dl_sym(shell32, "SHBrowseForFolderW")
            var fn_get_path = dl_sym(shell32, "SHGetPathFromIDListW")
            if fn_browse != 0 and fn_get_path != 0:
                var title_w = utf8_to_utf16le(req.title, True)
                var disp_buf = List[UInt16](length=32768, fill=0)
                var bi = List[UInt8](length=WIN32_BROWSEINFOW_BYTES, fill=0)
                _fd_put64(bi, 16, UInt64(Int(disp_buf.unsafe_ptr())))
                _fd_put64(bi, 24, UInt64(Int(title_w.unsafe_ptr())))
                _fd_put32(bi, 32, BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE)
                comptime BrowseFn = def(Int) thin abi("C") -> UInt64
                comptime GetPathFn = def(UInt64, Int) thin abi("C") -> Int32
                comptime CoFreeFn = def(UInt64) thin abi("C") -> None
                var pidl = Pointer(to=fn_browse).unsafe_bitcast[BrowseFn]()[unsafe_offset=0](Int(bi.unsafe_ptr()))
                _ = len(bi)
                _ = len(title_w)
                if pidl != 0:
                    var path_buf = List[UInt16](length=32768, fill=0)
                    if Pointer(to=fn_get_path).unsafe_bitcast[GetPathFn]()[unsafe_offset=0](
                        pidl, Int(path_buf.unsafe_ptr())
                    ) != 0:
                        var p = utf16le_to_utf8(path_buf)
                        if p.byte_length() > 0:
                            res.accepted = True
                            res.paths.append(p)
                    if fn_co_free != 0:
                        Pointer(to=fn_co_free).unsafe_bitcast[CoFreeFn]()[unsafe_offset=0](pidl)
                _ = len(disp_buf)
            if com_inited and fn_co_uninit != 0:
                comptime CoUninitFn = def() thin abi("C") -> None
                Pointer(to=fn_co_uninit).unsafe_bitcast[CoUninitFn]()[unsafe_offset=0]()
            if ole32 != 0:
                _ = dl_close(ole32)
            _ = dl_close(shell32)
            return res^

        var comdlg = dl_open("comdlg32.dll")
        if comdlg == 0:
            res.error = "comdlg32.dll unavailable"
            return res^
        var fn_sym = dl_sym(comdlg, "GetSaveFileNameW" if mode == FILE_DIALOG_SAVE else "GetOpenFileNameW")
        if fn_sym == 0:
            _ = dl_close(comdlg)
            res.error = "GetOpenFileNameW/GetSaveFileNameW missing"
            return res^
        var max_chars = 32768
        var file_buf = List[UInt16](length=max_chars, fill=0)
        if req.default_name.byte_length() > 0:
            var def_w = utf8_to_utf16le(req.default_name, True)
            var copy_n = min(len(def_w), max_chars - 1)
            for i in range(copy_n):
                file_buf[i] = def_w[i]
        var filt_w = win32_build_ofn_filter_utf16(req.filters)
        var dir_w = utf8_to_utf16le(req.default_dir, True)
        var title_w = utf8_to_utf16le(req.title, True)
        var flags = OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_HIDEREADONLY
        if mode == FILE_DIALOG_SAVE:
            flags |= OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST
        else:
            flags |= OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST
            if req.allow_multiple:
                flags |= OFN_ALLOWMULTISELECT
        var ofn = win32_pack_openfilenamew(
            0,
            UInt64(Int(filt_w.unsafe_ptr())),
            UInt64(Int(file_buf.unsafe_ptr())),
            UInt32(max_chars),
            UInt64(Int(dir_w.unsafe_ptr())) if req.default_dir.byte_length() > 0 else UInt64(0),
            UInt64(Int(title_w.unsafe_ptr())) if req.title.byte_length() > 0 else UInt64(0),
            flags,
        )
        comptime OfnFn = def(Int) thin abi("C") -> Int32
        var ok = Pointer(to=fn_sym).unsafe_bitcast[OfnFn]()[unsafe_offset=0](Int(ofn.unsafe_ptr())) != 0
        _ = len(ofn)
        _ = len(filt_w)
        _ = len(dir_w)
        _ = len(title_w)
        _ = dl_close(comdlg)
        if ok:
            res.paths = win32_parse_ofn_paths(file_buf, req.allow_multiple)
            res.accepted = len(res.paths) > 0
        return res^
    else:
        _ = mode
        _ = req
        res.error = "not on Windows target"
        return res^


def _fd_objc_cls(fn_cls: Int, name: String) -> UInt64:
    comptime GetClsFn = def(Int) thin abi("C") -> UInt64
    var f = fn_cls
    var s = name
    var c = Pointer(to=f).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](Int(s.as_c_string_span().ptr()))
    _ = s.byte_length()
    return c


def _fd_objc_sel(fn_sel: Int, name: String) -> UInt64:
    comptime SelFn = def(Int) thin abi("C") -> UInt64
    var f = fn_sel
    var s = name
    var r = Pointer(to=f).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s.as_c_string_span().ptr()))
    _ = s.byte_length()
    return r


def _fd_objc_nsstr(fn_cls: Int, fn_sel: Int, fn_msg: Int, text: String) -> UInt64:
    comptime Msg1Fn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
    var fm = fn_msg
    var s = text
    var ns_cls = _fd_objc_cls(fn_cls, "NSString")
    var r = Pointer(to=fm).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
        ns_cls, _fd_objc_sel(fn_sel, "stringWithUTF8String:"), UInt64(Int(s.as_c_string_span().ptr()))
    )
    _ = s.byte_length()
    return r


def _fd_objc_nsstr_utf8(fn_sel: Int, fn_msg: Int, ns_obj: UInt64) -> String:
    if ns_obj == 0:
        return String()
    comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
    var fm = fn_msg
    var cptr = Int(Pointer(to=fm).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](ns_obj, _fd_objc_sel(fn_sel, "UTF8String")))
    if cptr == 0:
        return String()
    var bytes = List[UInt8]()
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cptr)
    var idx = 0
    while idx < 32768:
        var b = p[unsafe_offset=idx]
        if b == 0:
            break
        bytes.append(b)
        idx += 1
    return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()


def _dispatch_macos_file_dialog(mode: Int, req: FileDialogRequest) -> FileDialogResult:
    var res = FileDialogResult()
    res.backend = "macos_appkit_panel"
    comptime if CompilationTarget.is_macos():
        var objc = dl_open("/usr/lib/libobjc.A.dylib")
        var appkit = dl_open("/System/Library/Frameworks/AppKit.framework/AppKit")
        if objc == 0 or appkit == 0:
            if appkit != 0:
                _ = dl_close(appkit)
            if objc != 0:
                _ = dl_close(objc)
            res.error = "AppKit/libobjc unavailable"
            return res^
        var fn_cls = dl_sym(objc, "objc_getClass")
        var fn_sel = dl_sym(objc, "sel_registerName")
        var fn_msg = dl_sym(objc, "objc_msgSend")
        if fn_cls != 0 and fn_sel != 0 and fn_msg != 0:
            comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
            comptime Msg1Fn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
            var panel_cls = _fd_objc_cls(fn_cls, "NSSavePanel" if mode == FILE_DIALOG_SAVE else "NSOpenPanel")
            var panel = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](
                panel_cls, _fd_objc_sel(fn_sel, "savePanel" if mode == FILE_DIALOG_SAVE else "openPanel")
            )
            if panel != 0:
                if req.title.byte_length() > 0:
                    _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        panel, _fd_objc_sel(fn_sel, "setTitle:"), _fd_objc_nsstr(fn_cls, fn_sel, fn_msg, req.title)
                    )
                if mode == FILE_DIALOG_SAVE and req.default_name.byte_length() > 0:
                    _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        panel,
                        _fd_objc_sel(fn_sel, "setNameFieldStringValue:"),
                        _fd_objc_nsstr(fn_cls, fn_sel, fn_msg, req.default_name),
                    )
                if mode != FILE_DIALOG_SAVE:
                    _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        panel, _fd_objc_sel(fn_sel, "setCanChooseFiles:"), UInt64(0 if mode == FILE_DIALOG_FOLDER else 1)
                    )
                    _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        panel, _fd_objc_sel(fn_sel, "setCanChooseDirectories:"), UInt64(1 if mode == FILE_DIALOG_FOLDER else 0)
                    )
                    _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        panel, _fd_objc_sel(fn_sel, "setAllowsMultipleSelection:"), UInt64(1 if req.allow_multiple else 0)
                    )
                if req.default_dir.byte_length() > 0:
                    var url_cls = _fd_objc_cls(fn_cls, "NSURL")
                    var dir_url = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                        url_cls, _fd_objc_sel(fn_sel, "fileURLWithPath:"), _fd_objc_nsstr(fn_cls, fn_sel, fn_msg, req.default_dir)
                    )
                    if dir_url != 0:
                        _ = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                            panel, _fd_objc_sel(fn_sel, "setDirectoryURL:"), dir_url
                        )
                var resp = Int(Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](panel, _fd_objc_sel(fn_sel, "runModal")))
                if resp == NS_MODAL_RESPONSE_OK:
                    if mode == FILE_DIALOG_OPEN and req.allow_multiple:
                        var urls = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](panel, _fd_objc_sel(fn_sel, "URLs"))
                        var count = Int(Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](urls, _fd_objc_sel(fn_sel, "count")))
                        for i in range(min(count, 256)):
                            var u = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                                urls, _fd_objc_sel(fn_sel, "objectAtIndex:"), UInt64(i)
                            )
                            var pstr = _fd_objc_nsstr_utf8(
                                fn_sel,
                                fn_msg,
                                Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](u, _fd_objc_sel(fn_sel, "path")),
                            )
                            if pstr.byte_length() > 0:
                                res.paths.append(pstr)
                    else:
                        var u = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](panel, _fd_objc_sel(fn_sel, "URL"))
                        var pstr = _fd_objc_nsstr_utf8(
                            fn_sel,
                            fn_msg,
                            Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](u, _fd_objc_sel(fn_sel, "path")),
                        )
                        if pstr.byte_length() > 0:
                            res.paths.append(pstr)
                    res.accepted = len(res.paths) > 0
        _ = dl_close(appkit)
        _ = dl_close(objc)
        return res^
    else:
        _ = mode
        _ = req
        res.error = "not on macOS target"
        return res^


def _dispatch_linux_file_dialog(mode: Int, req: FileDialogRequest) -> FileDialogResult:
    var res = FileDialogResult()
    if env_now("DISPLAY").byte_length() == 0 and env_now("WAYLAND_DISPLAY").byte_length() == 0:
        res.backend = "linux_headless"
        res.error = "no DISPLAY or WAYLAND_DISPLAY"
        return res^
    # 1. Try zenity (supports native XDG portal when GTK_USE_PORTAL=1)
    var zenity = _find_linux_tool("zenity")
    if zenity.byte_length() > 0:
        res.backend = "linux_zenity"
        var tmp_out = make_secure_temp_path("flint_fd", ".out")
        var argv = build_zenity_argv(mode, req, zenity)
        var rc = run_process_stdout_to_file(argv, "", tmp_out, redirect_stderr=False)
        var raw = read_bytes(tmp_out)
        _ = remove_file(tmp_out)
        if rc == 0 and len(raw) > 0:
            res.paths = parse_dialog_stdout_paths(String(unsafe_from_utf8=raw))
            res.accepted = len(res.paths) > 0
        return res^

    # 2. Fallback to kdialog
    var kdialog = _find_linux_tool("kdialog")
    if kdialog.byte_length() > 0:
        res.backend = "linux_kdialog"
        var tmp_out = make_secure_temp_path("flint_fd", ".out")
        var argv = build_kdialog_argv(mode, req, kdialog)
        var rc = run_process_stdout_to_file(argv, "", tmp_out, redirect_stderr=False)
        var raw = read_bytes(tmp_out)
        _ = remove_file(tmp_out)
        if rc == 0 and len(raw) > 0:
            res.paths = parse_dialog_stdout_paths(String(unsafe_from_utf8=raw))
            res.accepted = len(res.paths) > 0
        return res^

    # 3. Fallback to xdg-desktop-portal FileChooser via gdbus
    var gdbus = _find_linux_tool("gdbus")
    if gdbus.byte_length() > 0:
        res.backend = "linux_xdg_portal"
        var tmp_out = make_secure_temp_path("flint_fd", ".out")
        var argv = build_xdg_portal_filechooser_argv(mode, req, gdbus)
        var rc = run_process_stdout_to_file(argv, "", tmp_out, redirect_stderr=False)
        _ = remove_file(tmp_out)
        if rc != 0:
            res.error = "xdg portal call failed"
        return res^

    res.backend = "linux_none"
    res.error = "no zenity, kdialog, or gdbus portal found"
    return res^


def run_file_dialog(mode: Int, req: FileDialogRequest, dry_run: Bool = False) -> FileDialogResult:
    """Dispatches a native OS file/folder dialog (returns immediately with metadata when `dry_run=True`)."""
    if dry_run:
        var res = FileDialogResult()
        comptime if _FD_IS_WINDOWS:
            res.backend = "win32_comdlg32"
        elif CompilationTarget.is_macos():
            res.backend = "macos_appkit_panel"
        elif CompilationTarget.is_linux():
            res.backend = "linux_portal_zenity_kdialog"
        else:
            res.backend = "unsupported"
        return res^
    comptime if _FD_IS_WINDOWS:
        return _dispatch_win32_file_dialog(mode, req)
    elif CompilationTarget.is_macos():
        return _dispatch_macos_file_dialog(mode, req)
    elif CompilationTarget.is_linux():
        return _dispatch_linux_file_dialog(mode, req)
    else:
        var res = FileDialogResult()
        res.backend = "unsupported"
        res.error = "native file dialogs unsupported on this target"
        return res^


def open_file_dialog(
    title: String = "Open File",
    default_dir: String = "",
    filters: List[FileFilter] = List[FileFilter](),
    allow_multiple: Bool = False,
    dry_run: Bool = False,
) -> FileDialogResult:
    """Opens a native OS file-open dialog."""
    var req = FileDialogRequest(title, default_dir, "", filters.copy(), allow_multiple)
    return run_file_dialog(FILE_DIALOG_OPEN, req, dry_run=dry_run)


def save_file_dialog(
    title: String = "Save File",
    default_dir: String = "",
    default_name: String = "",
    filters: List[FileFilter] = List[FileFilter](),
    dry_run: Bool = False,
) -> FileDialogResult:
    """Opens a native OS file-save dialog."""
    var req = FileDialogRequest(title, default_dir, default_name, filters.copy(), False)
    return run_file_dialog(FILE_DIALOG_SAVE, req, dry_run=dry_run)


def pick_folder_dialog(
    title: String = "Select Folder",
    default_dir: String = "",
    dry_run: Bool = False,
) -> FileDialogResult:
    """Opens a native OS folder-picker dialog."""
    var req = FileDialogRequest(title, default_dir, "", List[FileFilter](), False)
    return run_file_dialog(FILE_DIALOG_FOLDER, req, dry_run=dry_run)

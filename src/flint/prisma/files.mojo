"""Linux Studio output. Publish only complete files and never replace an existing name."""
from std.ffi import external_call
from flint.prisma.geometry import require
from flint.platform.os import (
    make_dirs,
    parent_directory,
    open_path_fd,
    remove_file,
    _write_synced_fd,
    _current_process_id,
    last_errno,
)


def save_new(var path: String, var data: List[UInt8]) raises:
    require(path != "" and path.find("\x00").or_else(-1) < 0 and len(data) > 0, "Invalid output")
    var folder = parent_directory(path)
    require(make_dirs(folder), "Cannot create output directory")
    var prefix = folder + "/.prisma-" + String(_current_process_id()) + "-"
    for i in range(100):
        var tmp = prefix + String(i) + ".tmp"
        var fd = open_path_fd(tmp, Int32(1 | 64 | 128), Int32(0o600))
        if fd < 0:
            require(last_errno() == 17, "Cannot create temporary file")
            continue
        var complete = _write_synced_fd(fd, data, 0, True)
        var linked = (
            complete and external_call["link", Int32](tmp.as_c_string_span(), path.as_c_string_span()) == 0
        )
        _ = remove_file(tmp)
        require(linked, "Cannot save " + path + " (check permissions or choose a new filename)")
        return
    raise Error("Cannot reserve temporary output")

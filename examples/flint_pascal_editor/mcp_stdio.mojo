"""Runnable Pure-Mojo Local-First Flint BIM MCP Stdio Daemon (`examples/flint_pascal_editor/mcp_stdio.mojo`).

Usage:
    ./build/flint-bim-mcp [project_path.json]

Connect from Claude Code, Cursor, or Antigravity as an MCP stdio server:
    Reads newline-delimited JSON-RPC 2.0 MCP messages from stdin (fd 0),
    mutates the shared durable `BimSceneAuthority` (auto-reloaded & auto-saved on disk),
    and writes JSON-RPC 2.0 responses to stdout (fd 1).
"""

from std.collections import List
from std.ffi import external_call
from std.sys import argv
from flint.bim.graph import BimSceneAuthority
from flint.bim.mcp_server import FlintBimMcpServer
from flint.platform.os import read_bytes, write_bytes


def _bytes_to_string(data: List[UInt8]) -> String:
    var out = String()
    for i in range(len(data)):
        out += chr(Int(data[i]))
    return out


def _string_to_bytes(s: String) -> List[UInt8]:
    var sp = s.as_bytes()
    var out = List[UInt8](capacity=len(sp))
    for i in range(len(sp)):
        out.append(sp[i])
    return out^


def _read_stdin_line() -> Tuple[Bool, String]:
    """Read one newline-terminated line from POSIX stdin (fd 0) without buffering overshoot."""
    var line = List[UInt8]()
    var buf = List[UInt8](length=1, fill=0)
    while True:
        var got = Int(external_call["read", Int64](Int32(0), buf.unsafe_ptr(), Int64(1)))
        if got <= 0:
            if len(line) == 0:
                return (False, String(""))
            break
        var ch = buf[0]
        if ch == UInt8(10):  # '\n'
            break
        if ch != UInt8(13):  # skip '\r'
            line.append(ch)
    return (True, _bytes_to_string(line))


def main() raises:
    var args = argv()
    var project_path = String("flint_pascal_project.json")
    if len(args) > 1:
        project_path = String(args[1])

    # Load existing local-first project if present, else start fresh
    var auth = BimSceneAuthority("Flint Pascal Local Project")
    var existing = read_bytes(project_path)
    if len(existing) > 2:
        auth = BimSceneAuthority.import_graph_json(_bytes_to_string(existing))

    var server = FlintBimMcpServer(auth^)
    while True:
        var res = _read_stdin_line()
        if not res[0]:
            break
        var line = String(res[1].strip())
        if line.byte_length() == 0:
            continue
        var resp = server.handle_json_rpc(line)
        print(resp, flush=True)
        # Durable write-through on every mutating call
        if "create_node" in line or "update_node" in line or "delete_node" in line or "extract_scan_to_bim" in line or "undo" in line or "redo" in line:
            var snap = _string_to_bytes(server.auth.export_graph_json())
            _ = write_bytes(project_path, snap)

"""Reopenable, content-addressed evidence under the active project."""
from flint.assets.cooker_v2 import sha256_bytes
from flint.devtools.safe_fs import SAFE_FS_MISSING, SAFE_FS_OK, read_agent_file, resolve_confined_path, write_confined_durable_bytes


def revision_digest(data: List[UInt8]) -> String:
    var digest = sha256_bytes(data)
    var alphabet = "0123456789abcdef".as_bytes()
    var hex = List[UInt8](capacity=64)
    for word in digest:
        for i in range(8):
            hex.append(alphabet[Int((word >> UInt32(28 - 4*i)) & 15)])
    return String(unsafe_from_utf8=hex)


def publish_revision_artifact(root: String, path: String, mut data: List[UInt8]) raises:
    var existing = read_agent_file(root, path, len(data) + 1)
    if existing[0] == SAFE_FS_MISSING:
        var cp = resolve_confined_path(root, path)
        var written = write_confined_durable_bytes(cp, data)
        if not written[0]:
            raise Error(written[1])
    elif existing[0] != SAFE_FS_OK or existing[1] != data:
        raise Error("existing artifact does not match its content address")

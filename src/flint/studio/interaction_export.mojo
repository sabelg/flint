"""Emit an editable native and web plate-gate sketch using the selected scene anchors."""
from std.ffi import external_call
from flint.core.math import Vec3
from flint.platform.os import last_errno, make_dirs, read_bytes, remove_file, write_file_durable

def _world_point(p: Vec3) -> String:
    return "Vec3(" + String(p.x) + ", " + String(p.y) + ", " + String(p.z) + ")"

def export_plate_gate(template_dir: String, project_dir: String, plate: Vec3, gate: Vec3) raises -> String:
    var parent = project_dir + "/interactions"
    if not make_dirs(parent):
        raise Error("Cannot create interactions folder")
    var index = 1
    var target = parent + "/plate-gate-1"
    while external_call["mkdirat", Int32](Int32(-100), target.as_c_string_span(), Int32(511)) != 0:
        if last_errno() != 17:
            raise Error("Cannot create interaction sketch folder")
        index += 1
        target = parent + "/plate-gate-" + String(index)
    var files = [String("main.mojo"), String("behavior.mojo"), String("motion.mojo"), String("interaction_layout.mojo")]
    try:
        for name in files:
            var bytes = List[UInt8]()
            if name == "interaction_layout.mojo":
                var layout = "from flint.core.math import Vec3\n\ndef plate_top() -> Vec3:\n    return " + _world_point(plate) + "\n\ndef gate_hinge() -> Vec3:\n    return " + _world_point(gate) + "\n"
                for byte in layout.as_bytes():
                    bytes.append(byte)
            else:
                bytes = read_bytes(template_dir + "/" + name)
            if len(bytes) == 0 or not write_file_durable(target + "/" + name, bytes):
                raise Error("Cannot export " + name)
    except e:
        for name in files:
            _ = remove_file(target + "/" + name)
        _ = external_call["rmdir", Int32](target.as_c_string_span())
        raise e
    return target + "/main.mojo"

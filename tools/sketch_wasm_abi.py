"""Read Flint's linked core Wasm modules. No target code runs in the build process."""
import hashlib
import struct


class Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, size):
        end = self.pos + size
        if end > len(self.data):
            raise ValueError("Truncated Wasm section")
        data = self.data[self.pos:end]
        self.pos = end
        return data

    def byte(self):
        return self.take(1)[0]

    def uint(self):
        value = 0
        for shift in range(0, 35, 7):
            b = self.byte()
            value |= (b & 127) << shift
            if b < 128:
                return value
        raise ValueError("Invalid Wasm integer")

    def name(self):
        return bytes(self.take(self.uint())).decode()


def leb(value):
    data = bytearray()
    while value >= 128:
        data.append(128 | value & 127)
        value >>= 7
    data.append(value)
    return bytes(data)


def sized(data):
    return leb(len(data)) + data


def section(kind, payload):
    return bytes([kind]) + sized(payload)


def custom(name, payload):
    return section(0, sized(name.encode()) + payload)


def limits(r):
    flags = r.uint()
    if flags & ~3:
        raise ValueError("Expected a wasm32 memory or table")
    return {"min": r.uint(), "max": r.uint() if flags & 1 else None, "shared": bool(flags & 2)}


_TYPES = {127: "i32", 126: "i64", 125: "f32", 124: "f64", 123: "v128", 112: "funcref", 111: "externref"}
_MAGIC = b"FLNTPABI"


def inspect(data):
    reader = Reader(data)
    if reader.take(8) != b"\0asm\1\0\0\0":
        raise ValueError("Expected a linked Wasm 1 module")
    functions, types, exports, features = [], [], {}, []
    memories, signatures, imports = [], {}, []
    type_section = layout = b""
    while reader.pos < len(data):
        kind = reader.byte()
        r = Reader(reader.take(reader.uint()))
        if kind == 0 and r.name() == "target_features":
            for _ in range(r.uint()):
                features.append(chr(r.byte()) + r.name())
        elif kind == 1:
            type_section = bytes(r.data)
            for _ in range(r.uint()):
                if r.byte() != 96:
                    raise ValueError("Expected a core function type")
                types.append([[_TYPES[r.byte()] for _ in range(r.uint())] for _ in range(2)])
        elif kind == 2:
            for _ in range(r.uint()):
                module, name, tag = r.name(), r.name(), r.byte()
                if tag == 0:
                    functions.append(r.uint())
                elif tag == 1:
                    r.byte()
                    limits(r)
                elif tag == 2:
                    memories.append({"module": module, "name": name, **limits(r)})
                elif tag == 3:
                    r.take(2)
                else:
                    raise ValueError("Unsupported Wasm import")
        elif kind == 3:
            functions.extend(r.uint() for _ in range(r.uint()))
        elif kind == 5:
            memories.extend(limits(r) for _ in range(r.uint()))
        elif kind == 7:
            for _ in range(r.uint()):
                name, tag, index = r.name(), r.byte(), r.uint()
                if tag == 0:
                    exports[name] = functions[index]
        elif kind == 11 and ("flint_pcg_layout_ptr" in exports or "flint_world_layout_ptr" in exports):
            for _ in range(r.uint()):
                flags = r.uint()
                if flags == 2:
                    r.uint()
                if flags in (0, 2):
                    if r.byte() != 65:
                        raise ValueError("Expected a constant wasm32 data address")
                    r.uint()
                    if r.byte() != 11:
                        raise ValueError("Invalid Wasm data offset")
                elif flags != 1:
                    raise ValueError("Unknown data segment")
                payload = bytes(r.take(r.uint()))
                start = payload.find(_MAGIC)
                if start >= 0:
                    version, words = struct.unpack_from("<II", payload, start + 8)
                    if layout or version != 1 or words < 4 or start+words*4 > len(payload):
                        raise ValueError("Invalid compiled PCG descriptor")
                    layout = payload[start:start+words*4]
    for name, type_index in sorted(exports.items()):
        signatures[name] = types[type_index]
        imports.append(sized(b"guest") + sized(name.encode()) + b"\0" + leb(type_index))
    # A typed import checks the actual exported function, including its return type.
    shim = b""
    if imports:
        shim = (b"\0asm\1\0\0\0" + section(1, type_section)
                + section(2, leb(len(imports)) + b"".join(imports)))
    metadata = {"features": sorted(features), "memories": memories, "exports": signatures}
    if layout:
        words = struct.unpack(f"<{len(layout) // 4}I", layout)
        cursor = 4
        records = {}
        for record in ("worldStorage", "recipe", "sdfProp"):
            size, alignment, count = words[cursor:cursor + 3]
            cursor += 3
            fields = []
            for _ in range(count):
                name, offset, width, align, typ = words[cursor:cursor + 5]
                fields.append({"nameId": name, "typeId": typ, "offset": offset,
                               "size": width, "align": align})
                cursor += 5
            records[record] = {"size": size, "align": alignment, "fields": fields}
        if cursor != len(words):
            raise ValueError("Invalid compiled PCG field count")
        metadata["layout"] = {"version": 1, "sha256": hashlib.sha256(layout).hexdigest(),
                              "records": records}
    return metadata, layout, shim

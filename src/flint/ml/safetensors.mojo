"""Memory-mapped `.safetensors` weights (`flint.ml.safetensors`).

The format is an 8-byte little-endian header length, a JSON header mapping each tensor name to
`{"dtype", "shape", "data_offsets": [begin, end]}`, then the raw little-endian tensor bytes.
`SafeTensors.open(path)` maps the file once (`SafeTensorWeights` below is the bounded, copy-on-write
reader the TRELLIS / UltraTex / Hi3D / FLUX.2 ports use); `weight(name)` returns a float32 `Tensor` that
borrows F32 data straight from the mapping (zero copy) and converts F16 / BF16 to owned floats.
"""

from std.ffi import external_call
from std.collections import Dict
from flint.assets.json import parse_json
from flint.platform.os import open_read, close_fd
from flint.ml.tensor import Tensor, f32_from_bits
from std.memory import bitcast
from flint.assets.json import JsonDocument
from flint.ml.tensor import numel_of
from flint.platform.os import file_size, read_bytes


struct SafeEntry(Copyable, Movable):
    var dtype: String
    var shape: List[Int]
    var begin: Int
    var end: Int

    def __init__(out self, dtype: String, var shape: List[Int], begin: Int, end: Int):
        self.dtype = dtype
        self.shape = shape^
        self.begin = begin
        self.end = end


def _f16_to_f32(h: UInt32) -> Float32:
    var sign = (h >> 15) & 1
    var expo = (h >> 10) & 0x1F
    var mant = h & 0x3FF
    var bits: UInt32
    if expo == 0:
        if mant == 0:
            bits = sign << 31
        else:
            # subnormal: renormalise
            var e: UInt32 = 127 - 15 + 1
            while (mant & 0x400) == 0:
                mant <<= 1
                e -= 1
            mant &= 0x3FF
            bits = (sign << 31) | (e << 23) | (mant << 13)
    elif expo == 0x1F:
        bits = (sign << 31) | (UInt32(0xFF) << 23) | (mant << 13)
    else:
        bits = (sign << 31) | ((expo + 127 - 15) << 23) | (mant << 13)
    return f32_from_bits(bits)


struct SafeTensors(Movable):
    var path: String
    var map_addr: Int
    var map_size: Int
    var data_start: Int
    var entries: Dict[String, SafeEntry]
    var names: List[String]

    def __init__(out self):
        self.path = String()
        self.map_addr = 0
        self.map_size = 0
        self.data_start = 0
        self.entries = Dict[String, SafeEntry]()
        self.names = List[String]()

    def __deinit__(deinit self):
        if self.map_addr != 0:
            _ = external_call["munmap", Int32](self.map_addr, Int64(self.map_size))

    @staticmethod
    def open(path: String) raises -> SafeTensors:
        var st = SafeTensors()
        st.path = path
        var fd = open_read(path)
        if fd < 0:
            raise Error("safetensors: cannot open " + path)
        var size = Int(external_call["lseek", Int64](Int32(fd), Int64(0), Int32(2)))
        # PROT_READ = 1, MAP_PRIVATE = 2
        var addr = external_call["mmap", Int](Int(0), Int64(size), Int32(1), Int32(2), Int32(fd), Int64(0))
        close_fd(fd)
        if addr == 0 or addr == -1 or size < 8:
            raise Error("safetensors: cannot map " + path)
        st.map_addr = addr
        st.map_size = size
        var pb = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=addr)
        var hlen = 0
        for i in range(8):
            hlen |= Int(pb.unsafe_offset(i).unsafe_load()) << (8 * i)
        if hlen <= 0 or 8 + hlen > size:
            raise Error("safetensors: bad header length in " + path)
        var header = List[UInt8](length=hlen, fill=0)
        _ = external_call["memcpy", Int](Int(header.unsafe_ptr()), addr + 8, hlen)
        st.data_start = addr + 8 + hlen
        var doc = parse_json(header)
        if not doc.valid:
            raise Error("safetensors: header is not valid JSON in " + path)
        var root = doc.root
        var keys = doc.nodes[root].keys.copy()
        for k in range(len(keys)):
            var name = keys[k]
            if name == "__metadata__":
                continue
            var node = doc.nodes[root].children[k]
            var dtype = doc.text(doc.object_get(node, "dtype"))
            var shape_node = doc.object_get(node, "shape")
            var shape = List[Int]()
            for i in range(doc.array_size(shape_node)):
                shape.append(doc.integer(doc.at(shape_node, i), 0))
            var offs = doc.object_get(node, "data_offsets")
            var b = doc.integer(doc.at(offs, 0), 0)
            var e = doc.integer(doc.at(offs, 1), 0)
            if st.data_start + e > addr + size or b > e:
                raise Error("safetensors: tensor " + name + " lies outside " + path)
            st.entries[name] = SafeEntry(dtype, shape^, b, e)
            st.names.append(name)
        return st^

    def has(self, name: String) -> Bool:
        return name in self.entries

    def shape(self, name: String) raises -> List[Int]:
        var e = self.entries.get(name)
        if not e:
            raise Error("safetensors: no tensor " + name + " in " + self.path)
        return e.value().shape.copy()

    def weight(self, name: String) raises -> Tensor:
        """`name` as float32: borrowed from the mapping for F32, converted for F16 / BF16."""
        var found = self.entries.get(name)
        if not found:
            raise Error("safetensors: no tensor " + name + " in " + self.path)
        var e = found.value().copy()
        var addr = self.data_start + e.begin
        var n = 1
        for d in e.shape:
            n *= d
        if e.dtype == "F32":
            return Tensor.borrowed(e.shape.copy(), addr)
        var out = List[Float32](length=n, fill=0.0)
        var ph = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=addr)
        if e.dtype == "BF16":
            for i in range(n):
                out[i] = f32_from_bits(UInt32(ph.unsafe_offset(i).unsafe_load[alignment=1]()) << 16)
        elif e.dtype == "F16":
            for i in range(n):
                out[i] = _f16_to_f32(UInt32(ph.unsafe_offset(i).unsafe_load[alignment=1]()))
        else:
            raise Error("safetensors: unsupported dtype " + e.dtype + " for " + name)
        return Tensor.floats(e.shape.copy(), out^)

    def scalar(self, name: String) raises -> Float32:
        var t = self.weight(name)
        return t.fget(0)


# ---- `SafeTensorWeights`: bounded private-mapping reader (TRELLIS / UltraTex / Hi3D / PIXAL3D / FLUX.2) ----

struct _PrivateCheckpointMap(Movable):
    """Copy-on-write Linux mapping for adapting weights without changing the checkpoint."""

    var address: Int
    var size: Int

    def __init__(out self):
        self.address = 0
        self.size = 0

    def open(mut self, path: String, max_bytes: Int) raises:
        var fd = open_read(path)
        if fd < 0:
            raise Error("Cannot open checkpoint " + path)
        var size = Int(external_call["lseek", Int64](Int32(fd), Int64(0), Int32(2)))
        if size < 10 or size > max_bytes:
            close_fd(fd)
            raise Error("Invalid SafeTensors file length")
        var addr = external_call["mmap", Int](Int(0), Int64(size), Int32(3), Int32(2), Int32(fd), Int64(0))
        close_fd(fd)
        if addr == 0 or addr == -1:
            raise Error("Cannot map checkpoint " + path)
        self.address = addr
        self.size = size

    def __deinit__(deinit self):
        if self.address:
            _ = external_call["munmap", Int32](self.address, Int64(self.size))


struct SafeTensorWeights(Movable):
    var archive: List[UInt8]
    var mapping: _PrivateCheckpointMap
    var header: JsonDocument
    var data_offset: Int

    def __init__(out self, path: String, max_bytes: Int, private_mapping: Bool = False) raises:
        self.mapping = _PrivateCheckpointMap()
        self.archive = List[UInt8]()
        var addr: Int
        var size: Int
        if private_mapping:
            self.mapping.open(path, max_bytes)
            addr = self.mapping.address
            size = self.mapping.size
        else:
            size = file_size(path)
            if size < 10 or size > max_bytes:
                raise Error("Missing or oversized SafeTensors checkpoint")
            self.archive = read_bytes(path)
            if len(self.archive) != size:
                raise Error("Truncated SafeTensors checkpoint")
            addr = Int(self.archive.unsafe_ptr())
        self.header = JsonDocument()
        self.data_offset = 0
        self._parse_header(addr, size)

    def __init__(out self, var archive: List[UInt8]) raises:
        """Wrap an in-memory SafeTensors archive, for example one with renamed tensors."""
        self.mapping = _PrivateCheckpointMap()
        self.archive = archive^
        self.header = JsonDocument()
        self.data_offset = 0
        if len(self.archive) < 10:
            raise Error("Truncated SafeTensors archive")
        self._parse_header(Int(self.archive.unsafe_ptr()), len(self.archive))

    def _parse_header(mut self, addr: Int, size: Int) raises:
        var bytes = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=addr)
        var header_size = Int(0)
        for i in range(8):
            if i >= 4 and bytes.unsafe_load(i) != 0:
                raise Error("Invalid SafeTensors header length")
            if i < 4:
                header_size |= Int(bytes.unsafe_load(i)) << (8 * i)
        if header_size < 2 or header_size > min(1 << 20, size - 8):
            raise Error("Invalid SafeTensors header length")
        var header_bytes = List[UInt8](capacity=header_size)
        for i in range(header_size):
            header_bytes.append(bytes.unsafe_load(8 + i))
        self.header = parse_json(header_bytes)
        if not self.header.valid or self.header.nodes[self.header.root].kind != 5:
            raise Error("Invalid SafeTensors header")
        self.data_offset = 8 + header_size

    def address(self) -> Int:
        return self.mapping.address if self.mapping.address else Int(self.archive.unsafe_ptr())

    def discard_private_changes(mut self) raises:
        # MADV_DONTNEED restores the private mapping from its original file.
        if (
            self.mapping.address == 0
            or external_call["madvise", Int32](self.mapping.address, Int64(self.mapping.size), Int32(4)) != 0
        ):
            raise Error("Cannot restore private checkpoint mapping")

    def storage(self, key: String, shape: List[Int]) raises -> Tuple[Int, String]:
        """Validate a tensor and return its absolute archive offset and storage dtype."""
        var node = self.header.object_get(self.header.root, key)
        var dims = self.header.object_get(node, "shape")
        var dtype = self.header.text(self.header.object_get(node, "dtype"))
        if self.header.array_size(dims) != len(shape) or (
            dtype != "F16" and dtype != "BF16" and dtype != "F32"
        ):
            raise Error("Missing or incompatible tensor: " + key)
        for i in range(len(shape)):
            if self.header.integer(self.header.at(dims, i)) != shape[i]:
                raise Error("Unexpected shape for " + key)
        var pair = self.header.object_get(node, "data_offsets")
        var start = self.header.integer(self.header.at(pair, 0))
        var end = self.header.integer(self.header.at(pair, 1))
        var count = numel_of(shape)
        var stride = 4 if dtype == "F32" else 2
        if (
            self.header.array_size(pair) != 2
            or start < 0
            or end < start
            or end > (self.mapping.size if self.mapping.address else len(self.archive)) - self.data_offset
            or end - start != count * stride
        ):
            raise Error("Invalid byte offsets for " + key)
        return self.data_offset + start, dtype^

    def tensor(self, key: String, var shape: List[Int]) raises -> Tensor:
        var offset, dtype = self.storage(key, shape)
        var count = numel_of(shape)
        var result = Tensor.zeros(shape^)
        var address = self.address() + offset
        if dtype == "F16":
            var src = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                result.f[i] = Float32(src.unsafe_load[alignment=1](i))
        elif dtype == "BF16":
            var src = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                var high = UInt32(src.unsafe_load[alignment=1](i))
                result.f[i] = bitcast[DType.float32](high << 16)
        else:
            var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                result.f[i] = src.unsafe_load[alignment=1](i)
        return result^

"""Read and write named float16, bfloat16, int8, uint8 and float32 weights from a SafeTensors archive."""

from std.memory import bitcast
from std.ffi import external_call
from flint.assets.json import JsonDocument, parse_json
from flint.ml.tensor import (
    DT_BF16,
    DT_F16,
    DT_F32,
    DT_I8,
    DT_U8,
    Tensor,
    dtype_bytes,
    numel_of,
)
from flint.platform.os import close_fd, file_size, open_read, read_bytes, write_bytes


struct _PrivateCheckpointMap(Movable):
    """Copy-on-write Linux mapping for adapting weights without changing the checkpoint."""

    var address: Int
    var size: Int

    def __init__(out self):
        self.address = 0
        self.size = 0

    def open(mut self, path: String, max_bytes: Int) raises -> Bool:
        """Maps `path` copy-on-write (`MAP_PRIVATE`); returns `False` only if `mmap` itself is unsupported."""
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
            return False
        self.address = addr
        self.size = size
        return True

    def __deinit__(deinit self):
        if self.address:
            _ = external_call["munmap", Int32](self.address, Int64(self.size))


struct SafeTensorWeights(Movable):
    var archive: List[UInt8]
    var mapping: _PrivateCheckpointMap
    var header: JsonDocument
    var data_offset: Int

    def __init__(out self, path: String, max_bytes: Int, private_mapping: Bool = True) raises:
        self.mapping = _PrivateCheckpointMap()
        self.archive = List[UInt8]()
        var addr: Int
        var size: Int
        var mapped = False
        if private_mapping:
            mapped = self.mapping.open(path, max_bytes)
        if mapped:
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
            dtype != "F16"
            and dtype != "BF16"
            and dtype != "F32"
            and dtype != "I8"
            and dtype != "U8"
        ):
            raise Error("Missing or incompatible tensor: " + key)
        for i in range(len(shape)):
            if self.header.integer(self.header.at(dims, i)) != shape[i]:
                raise Error("Unexpected shape for " + key)
        var pair = self.header.object_get(node, "data_offsets")
        var start = self.header.integer(self.header.at(pair, 0))
        var end = self.header.integer(self.header.at(pair, 1))
        var count = numel_of(shape)
        var stride = 4 if dtype == "F32" else (2 if (dtype == "F16" or dtype == "BF16") else 1)
        if (
            self.header.array_size(pair) != 2
            or start < 0
            or end < start
            or end > (self.mapping.size if self.mapping.address else len(self.archive)) - self.data_offset
            or end - start != count * stride
        ):
            raise Error("Invalid byte offsets for " + key)
        return self.data_offset + start, dtype^

    def tensor_compact(
        self,
        key: String,
        var shape: List[Int],
        borrowed: Bool = True,
        scale: Float32 = Float32(1.0),
        zero_point: Int = 0,
    ) raises -> Tensor:
        """Zero-upcast SafeTensors load keeping F16/BF16 in 2 B/elem and I8/U8 in 1 B/elem.

        When `borrowed=True`, returns a zero-copy borrowed `Tensor` pointing directly into the
        memory-mapped archive. When `borrowed=False`, copies only the compact native bytes.
        """
        var offset, dtype = self.storage(key, shape)
        var count = numel_of(shape)
        var addr = self.address() + offset
        var dt = DT_F32
        if dtype == "F16":
            dt = DT_F16
        elif dtype == "BF16":
            dt = DT_BF16
        elif dtype == "I8":
            dt = DT_I8
        elif dtype == "U8":
            dt = DT_U8
        if borrowed:
            return Tensor.borrowed_typed(dt, shape^, addr, scale, zero_point)
        if dt == DT_F32:
            var out = Tensor.zeros(shape^)
            var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=addr)
            for i in range(count):
                out.f[i] = src.unsafe_load[alignment=1](i)
            return out^
        var nbytes = count * dtype_bytes(dt)
        var raw = List[UInt8](length=nbytes, fill=0)
        var src_b = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=addr)
        for i in range(nbytes):
            raw[i] = src_b.unsafe_load(i)
        if dt == DT_F16:
            return Tensor.f16(shape^, raw^)
        if dt == DT_BF16:
            return Tensor.bf16(shape^, raw^)
        if dt == DT_I8:
            return Tensor.int8(shape^, raw^, scale, zero_point)
        return Tensor.uint8(shape^, raw^, scale, zero_point)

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
        elif dtype == "I8":
            var src = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                result.f[i] = Float32(Int(src.unsafe_load(i)))
        elif dtype == "U8":
            var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                result.f[i] = Float32(Int(src.unsafe_load(i)))
        else:
            var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=address)
            for i in range(count):
                result.f[i] = src.unsafe_load[alignment=1](i)
        return result^


def write_safetensors(
    path: String, names: List[String], tensors: List[Tensor]
) raises:
    """Write a compliant SafeTensors archive preserving native F32/F16/BF16/I8/U8 payloads."""
    if len(names) != len(tensors):
        raise Error("write_safetensors: names/tensors length mismatch")
    var hdr = String("{")
    var offset = 0
    for idx in range(len(names)):
        ref t = tensors[idx]
        var dt_str = String("F32")
        if t.dtype == DT_F16:
            dt_str = String("F16")
        elif t.dtype == DT_BF16:
            dt_str = String("BF16")
        elif t.dtype == DT_I8:
            dt_str = String("I8")
        elif t.dtype == DT_U8:
            dt_str = String("U8")
        var nbytes = t.storage_bytes()
        if idx > 0:
            hdr += ","
        hdr += '"' + names[idx] + '":{"dtype":"' + dt_str + '","shape":['
        for d in range(len(t.shape)):
            if d > 0:
                hdr += ","
            hdr += String(t.shape[d])
        hdr += '],"data_offsets":[' + String(offset) + "," + String(offset + nbytes) + "]}"
        offset += nbytes
    hdr += "}"
    var hdr_bytes = List[UInt8](hdr.as_bytes())
    var hdr_len = len(hdr_bytes)
    var out = List[UInt8](capacity=8 + hdr_len + offset)
    for b in range(8):
        out.append(UInt8((hdr_len >> (8 * b)) & 0xFF))
    for i in range(hdr_len):
        out.append(hdr_bytes[i])
    for idx in range(len(tensors)):
        ref t = tensors[idx]
        var nbytes = t.storage_bytes()
        if nbytes <= 0:
            continue
        var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=t.raw_ptr())
        for i in range(nbytes):
            out.append(ptr.unsafe_load(i))
    if not write_bytes(path, out):
        raise Error("write_safetensors: failed to write " + path)

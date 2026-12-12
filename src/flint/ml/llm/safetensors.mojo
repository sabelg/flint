"""Sharded SafeTensors adapter (`flint.ml.llm.safetensors`) delegating directly to `flint.ml.safetensors`.

Zero duplicated mmap/header/JSON parsing logic: each shard is opened via `flint.ml.safetensors.SafeTensors.open`
and exposed through the sharded `SafeTensors` / `SafeTensor` API used by LLM/audio-codec loaders.
"""

from std.collections import Dict, List
from std.ffi import external_call
from std.memory import bitcast
from flint.ml.safetensors import SafeTensors as CoreSafeTensors
from flint.ml.tensor import (
    DT_BF16,
    DT_F16,
    DT_F32,
    DT_I8,
    DT_U8,
    Tensor,
    bf16_bits_to_f32,
    f16_bits_to_f32,
)
from flint.platform.os import list_directory


@fieldwise_init
struct SafeTensor(Copyable, Movable):
    var name: String
    var dtype: String       # "BF16", "F16", "F32", ...
    var shape: List[Int]
    var addr: Int           # first byte inside the mapping

    def numel(self) -> Int:
        var n = 1
        for d in self.shape:
            n *= d
        return n

    def rows(self) -> Int:
        return self.shape[0] if len(self.shape) > 0 else 1

    def cols(self) -> Int:
        var n = 1
        for i in range(1, len(self.shape)):
            n *= self.shape[i]
        return n


@always_inline
def bf16_to_f32(bits: UInt16) -> Float32:
    return bf16_bits_to_f32(bits)


@always_inline
def f16_to_f32(h: UInt16) -> Float32:
    return f16_bits_to_f32(h)


def widen_to_f32(t: SafeTensor, dst: Int, start: Int, count: Int) raises:
    """Writes elements [start, start + count) of `t` as float32 to `dst`."""
    var out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=dst)
    if t.dtype == "F32":
        _ = external_call["memcpy", Int](dst, t.addr + start * 4, count * 4)
        return
    var src = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=t.addr + start * 2)
    if t.dtype == "BF16":
        var i = 0
        while i + 8 <= count:
            var v = src.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
            var w = v.cast[DType.uint32]() << 16
            out.unsafe_offset(i).unsafe_store[alignment=1](bitcast[DType.float32, 8](w))
            i += 8
        while i < count:
            out.unsafe_offset(i).unsafe_store(bf16_to_f32(src.unsafe_offset(i).unsafe_load[alignment=1]()))
            i += 1
        return
    if t.dtype == "F16":
        for i in range(count):
            out.unsafe_offset(i).unsafe_store(f16_to_f32(src.unsafe_offset(i).unsafe_load[alignment=1]()))
        return
    raise Error("safetensors: unsupported dtype " + t.dtype + " for " + t.name)


struct SafeTensors(Movable):
    var shards: List[CoreSafeTensors]
    var tensors: List[SafeTensor]
    var index: Dict[String, Int]

    def __init__(out self):
        self.shards = List[CoreSafeTensors]()
        self.tensors = List[SafeTensor]()
        self.index = Dict[String, Int]()

    @staticmethod
    def open_dir(dir: String) raises -> SafeTensors:
        var st = SafeTensors()
        var names = list_directory(dir)
        for n in names:
            if n.endswith(".safetensors"):
                st.add_file(dir + "/" + n)
        if len(st.tensors) == 0:
            raise Error("safetensors: no *.safetensors in " + dir)
        return st^

    def add_file(mut self, path: String) raises:
        var shard = CoreSafeTensors.open(path)
        for ni in range(len(shard.names)):
            var name = shard.names[ni]
            var entry_opt = shard.entries.get(name)
            if not entry_opt:
                continue
            var e = entry_opt.value().copy()
            self.index[name] = len(self.tensors)
            self.tensors.append(SafeTensor(name, e.dtype, e.shape^, shard.data_start + e.begin))
        self.shards.append(shard^)

    def has(self, name: String) -> Bool:
        return name in self.index

    def get(self, name: String) raises -> SafeTensor:
        var i = self.index.get(name)
        if not i:
            raise Error("safetensors: missing tensor " + name)
        return self.tensors[i.value()].copy()

    def to_f32(self, name: String) raises -> Int:
        """A new calloc'd float32 copy of tensor `name` (the caller frees it)."""
        var t = self.get(name)
        var n = t.numel()
        var p = external_call["malloc", Int](n * 4)
        widen_to_f32(t, p, 0, n)
        return p

    def as_tensor(self, name: String) raises -> Tensor:
        """Unified zero-copy `Tensor.borrowed_typed` view into the sharded mmap."""
        var t = self.get(name)
        if t.dtype == "F32":
            return Tensor.borrowed_typed(DT_F32, t.shape.copy(), t.addr)
        if t.dtype == "F16":
            return Tensor.borrowed_typed(DT_F16, t.shape.copy(), t.addr)
        if t.dtype == "BF16":
            return Tensor.borrowed_typed(DT_BF16, t.shape.copy(), t.addr)
        if t.dtype == "I8":
            return Tensor.borrowed_typed(DT_I8, t.shape.copy(), t.addr)
        if t.dtype == "U8":
            return Tensor.borrowed_typed(DT_U8, t.shape.copy(), t.addr)
        raise Error("safetensors: unsupported dtype " + t.dtype + " for " + name)

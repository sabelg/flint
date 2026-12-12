"""Dense CPU tensors for the ONNX interpreter and ML runtimes.

Supports native Float32 (ONNX type 1), compact IEEE Float16 (10, 2 B/elem), BFloat16 (16,
2 B/elem), quantized Int8 (3, 1 B/elem) / UInt8 (2, 1 B/elem), and integer/bool tensors
(Int32=6, Int64=7, Bool=9). Weights can borrow directly from memory-mapped files (`ext`)
with zero upcasting or heap copy.
"""

from std.memory import bitcast

comptime DT_F32: Int = 1
comptime DT_U8: Int = 2
comptime DT_I8: Int = 3
comptime DT_I32: Int = 6
comptime DT_I64: Int = 7
comptime DT_BOOL: Int = 9
comptime DT_F16: Int = 10
comptime DT_BF16: Int = 16

comptime DTYPE_F32: Int = DT_F32
comptime DTYPE_UINT8: Int = DT_U8
comptime DTYPE_INT8: Int = DT_I8
comptime DTYPE_F16: Int = DT_F16
comptime DTYPE_BF16: Int = DT_BF16


def dtype_bytes(dtype: Int) -> Int:
    """Byte width per element for a tensor dtype."""
    if dtype == DT_F32 or dtype == DT_I32:
        return 4
    if dtype == DT_F16 or dtype == DT_BF16:
        return 2
    if dtype == DT_I64:
        return 8
    return 1


@always_inline
def fptr_at(address: Int) -> Pointer[Float32, MutAnyOrigin]:
    return Pointer[Float32, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def u8ptr_at(address: Int) -> Pointer[UInt8, MutAnyOrigin]:
    return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def u16ptr_at(address: Int) -> Pointer[UInt16, MutAnyOrigin]:
    return Pointer[UInt16, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def f16ptr_at(address: Int) -> Pointer[Float16, MutAnyOrigin]:
    return Pointer[Float16, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def i8ptr_at(address: Int) -> Pointer[Int8, MutAnyOrigin]:
    return Pointer[Int8, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def f32_to_f16_bits(x: Float32) -> UInt16:
    var h = Float16(x)
    return bitcast[DType.uint16, 1](SIMD[DType.float16, 1](h))[0]


@always_inline
def f16_bits_to_f32(bits: UInt16) -> Float32:
    var h = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](bits))[0]
    return Float32(h)


@always_inline
def f32_to_bf16_bits(x: Float32) -> UInt16:
    if x != x:
        return UInt16(0x7FC0)
    var u = bitcast[DType.uint32, 1](SIMD[DType.float32, 1](x))[0]
    var rounded = u + UInt32(0x7FFF) + ((u >> 16) & UInt32(1))
    return UInt16(rounded >> 16)


@always_inline
def bf16_bits_to_f32(bits: UInt16) -> Float32:
    var u = UInt32(bits) << 16
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](u))[0]


def numel_of(shape: List[Int]) -> Int:
    var n = 1
    for d in shape:
        if d < 0:
            return -1
        if d == 0:
            n = 0
        elif n > 0 and d > 0x7FFFFFFFFFFFFFFF // n:
            return -1
        else:
            n *= d
    return n


def shape_str(shape: List[Int]) -> String:
    var s = String("[")
    for k in range(len(shape)):
        if k > 0:
            s += ","
        s += String(shape[k])
    return s + "]"


def strides_of(shape: List[Int]) -> List[Int]:
    var st = List[Int](length=len(shape), fill=1)
    var acc = 1
    var k = len(shape) - 1
    while k >= 0:
        st[k] = acc
        acc *= shape[k]
        k -= 1
    return st^


def _invalid_tensor(dtype: Int = DT_F32) -> Tensor:
    var t = Tensor()
    t.dtype = dtype
    t.shape = [0]
    return t^


struct Tensor(Copyable, Movable):
    var dtype: Int
    var shape: List[Int]
    var f: List[Float32]
    var i: List[Int]
    var raw: List[UInt8]
    var ext: Int
    var scale: Float32
    var zero_point: Int

    def __init__(out self):
        self.dtype = DT_F32
        self.shape = List[Int]()
        self.f = List[Float32]()
        self.i = List[Int]()
        self.raw = List[UInt8]()
        self.ext = 0
        self.scale = Float32(1.0)
        self.zero_point = 0

    @staticmethod
    def floats(var shape: List[Int], var data: List[Float32]) -> Tensor:
        var n = numel_of(shape)
        if n < 0 or len(data) < n:
            return _invalid_tensor(DT_F32)
        var t = Tensor()
        t.shape = shape^
        t.f = data^
        return t^

    @staticmethod
    def zeros(var shape: List[Int]) -> Tensor:
        var n = numel_of(shape)
        if n < 0:
            return _invalid_tensor(DT_F32)
        var t = Tensor()
        t.shape = shape^
        t.f = List[Float32](length=n, fill=0.0)
        return t^

    @staticmethod
    def ints(dtype: Int, var shape: List[Int], var data: List[Int]) -> Tensor:
        var n = numel_of(shape)
        if n < 0 or len(data) < n:
            return _invalid_tensor(dtype)
        var t = Tensor()
        t.dtype = dtype
        t.shape = shape^
        t.i = data^
        return t^

    @staticmethod
    def f16(var shape: List[Int], var raw_bytes: List[UInt8]) -> Tensor:
        """Compact IEEE float16 tensor stored in 2 B/elem raw bytes."""
        var n = numel_of(shape)
        if n < 0 or len(raw_bytes) < n * 2:
            return _invalid_tensor(DT_F16)
        var t = Tensor()
        t.dtype = DT_F16
        t.shape = shape^
        t.raw = raw_bytes^
        return t^

    @staticmethod
    def bf16(var shape: List[Int], var raw_bytes: List[UInt8]) -> Tensor:
        """Compact bfloat16 tensor stored in 2 B/elem raw bytes."""
        var n = numel_of(shape)
        if n < 0 or len(raw_bytes) < n * 2:
            return _invalid_tensor(DT_BF16)
        var t = Tensor()
        t.dtype = DT_BF16
        t.shape = shape^
        t.raw = raw_bytes^
        return t^

    @staticmethod
    def int8(
        var shape: List[Int],
        var raw_bytes: List[UInt8],
        scale: Float32 = Float32(1.0),
        zero_point: Int = 0,
    ) -> Tensor:
        """Compact quantized signed int8 tensor stored in 1 B/elem raw bytes."""
        var n = numel_of(shape)
        if n < 0 or len(raw_bytes) < n:
            return _invalid_tensor(DT_I8)
        var t = Tensor()
        t.dtype = DT_I8
        t.shape = shape^
        t.raw = raw_bytes^
        t.scale = scale
        t.zero_point = zero_point
        return t^

    @staticmethod
    def uint8(
        var shape: List[Int],
        var raw_bytes: List[UInt8],
        scale: Float32 = Float32(1.0),
        zero_point: Int = 0,
    ) -> Tensor:
        """Compact quantized unsigned uint8 tensor stored in 1 B/elem raw bytes."""
        var n = numel_of(shape)
        if n < 0 or len(raw_bytes) < n:
            return _invalid_tensor(DT_U8)
        var t = Tensor()
        t.dtype = DT_U8
        t.shape = shape^
        t.raw = raw_bytes^
        t.scale = scale
        t.zero_point = zero_point
        return t^

    @staticmethod
    def from_f32_as_f16(var shape: List[Int], data: List[Float32]) -> Tensor:
        var n = numel_of(shape)
        if n < 0 or len(data) < n:
            return _invalid_tensor(DT_F16)
        var raw = List[UInt8](length=n * 2, fill=0)
        for k in range(n):
            var bits = f32_to_f16_bits(data[k])
            raw[k * 2] = UInt8(bits & UInt16(0xFF))
            raw[k * 2 + 1] = UInt8((bits >> 8) & UInt16(0xFF))
        return Tensor.f16(shape^, raw^)

    @staticmethod
    def from_f32_as_bf16(var shape: List[Int], data: List[Float32]) -> Tensor:
        var n = numel_of(shape)
        if n < 0 or len(data) < n:
            return _invalid_tensor(DT_BF16)
        var raw = List[UInt8](length=n * 2, fill=0)
        for k in range(n):
            var bits = f32_to_bf16_bits(data[k])
            raw[k * 2] = UInt8(bits & UInt16(0xFF))
            raw[k * 2 + 1] = UInt8((bits >> 8) & UInt16(0xFF))
        return Tensor.bf16(shape^, raw^)

    @staticmethod
    def quantize_int8(src: Tensor) -> Tensor:
        """Symmetric per-tensor INT8 quantization (1 B/elem, 4x smaller than F32)."""
        var n = src.numel()
        if n < 0:
            return _invalid_tensor(DT_I8)
        var amax = Float32(0.0)
        for k in range(n):
            var v = src.fget(k)
            var av = -v if v < Float32(0.0) else v
            if av > amax:
                amax = av
        var scale = amax / Float32(127.0) if amax > Float32(1.0e-12) else Float32(1.0)
        var inv_scale = Float32(1.0) / scale
        var raw = List[UInt8](length=n, fill=0)
        for k in range(n):
            var scaled = src.fget(k) * inv_scale
            var q = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else Int(scaled - Float32(0.5))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            raw[k] = UInt8(q & 0xFF)
        return Tensor.int8(src.shape.copy(), raw^, scale, 0)

    @staticmethod
    def borrowed(var shape: List[Int], address: Int) -> Tensor:
        var n = numel_of(shape)
        if n < 0 or (n > 0 and address == 0):
            return _invalid_tensor(DT_F32)
        var t = Tensor()
        t.shape = shape^
        t.ext = address
        return t^

    @staticmethod
    def borrowed_typed(
        dtype: Int,
        var shape: List[Int],
        address: Int,
        scale: Float32 = Float32(1.0),
        zero_point: Int = 0,
    ) -> Tensor:
        """Zero-copy borrowed view for F32/F16/BF16/I8/U8 mapped buffers."""
        var n = numel_of(shape)
        if n < 0 or (n > 0 and address == 0):
            return _invalid_tensor(dtype)
        var t = Tensor()
        t.dtype = dtype
        t.shape = shape^
        t.ext = address
        t.scale = scale
        t.zero_point = zero_point
        return t^

    @staticmethod
    def like(src: Tensor, var shape: List[Int]) -> Tensor:
        """An empty (zero) tensor of `src`'s type."""
        var n = numel_of(shape)
        if n < 0:
            return _invalid_tensor(src.dtype)
        var t = Tensor()
        t.dtype = src.dtype
        t.shape = shape^
        t.scale = src.scale
        t.zero_point = src.zero_point
        if src.dtype == DT_F32:
            t.f = List[Float32](length=n, fill=0.0)
        elif src.dtype == DT_F16 or src.dtype == DT_BF16:
            t.raw = List[UInt8](length=n * 2, fill=0)
        elif src.dtype == DT_I8 or src.dtype == DT_U8:
            t.raw = List[UInt8](length=n, fill=0)
        else:
            t.i = List[Int](length=n, fill=0)
        return t^

    def numel(self) -> Int:
        return numel_of(self.shape)

    def storage_bytes(self) -> Int:
        """Active payload byte size (compact for F16/BF16/INT8/UINT8)."""
        var n = self.numel()
        if n <= 0:
            return 0
        return n * dtype_bytes(self.dtype)

    def is_compact_storage(self) -> Bool:
        return (
            self.dtype == DT_F16
            or self.dtype == DT_BF16
            or self.dtype == DT_I8
            or self.dtype == DT_U8
        )

    def is_quantized(self) -> Bool:
        return self.dtype == DT_I8 or self.dtype == DT_U8

    def has_valid_storage(self) -> Bool:
        var n = self.numel()
        if n < 0:
            return False
        if n == 0:
            return True
        if self.dtype == DT_F32:
            return self.ext != 0 or len(self.f) >= n
        if self.dtype == DT_F16 or self.dtype == DT_BF16:
            return self.ext != 0 or len(self.raw) >= n * 2
        if self.dtype == DT_I8 or self.dtype == DT_U8:
            return self.ext != 0 or len(self.raw) >= n
        return len(self.i) >= n

    def rank(self) -> Int:
        return len(self.shape)

    def is_float(self) -> Bool:
        return self.dtype == DT_F32 or self.dtype == DT_F16 or self.dtype == DT_BF16

    def is_numeric_float_or_quant(self) -> Bool:
        return self.is_float() or self.is_quantized()

    def fptr(self) -> Int:
        if self.ext != 0:
            return self.ext
        if self.is_compact_storage():
            return Int(self.raw.unsafe_ptr())
        return Int(self.f.unsafe_ptr())

    def raw_ptr(self) -> Int:
        if self.ext != 0:
            return self.ext
        if self.is_compact_storage():
            return Int(self.raw.unsafe_ptr())
        return Int(self.f.unsafe_ptr())

    @always_inline
    def fget(self, k: Int) -> Float32:
        if self.dtype == DT_F32:
            if self.ext != 0:
                return fptr_at(self.ext).unsafe_offset(k).unsafe_load[alignment=1]()
            return self.f[k]
        if self.dtype == DT_F16:
            if self.ext != 0:
                var bits = u16ptr_at(self.ext).unsafe_offset(k).unsafe_load[alignment=1]()
                return f16_bits_to_f32(bits)
            var lo = UInt16(self.raw[k * 2])
            var hi = UInt16(self.raw[k * 2 + 1])
            return f16_bits_to_f32(lo | (hi << 8))
        if self.dtype == DT_BF16:
            if self.ext != 0:
                var bits = u16ptr_at(self.ext).unsafe_offset(k).unsafe_load[alignment=1]()
                return bf16_bits_to_f32(bits)
            var lo = UInt16(self.raw[k * 2])
            var hi = UInt16(self.raw[k * 2 + 1])
            return bf16_bits_to_f32(lo | (hi << 8))
        if self.dtype == DT_I8:
            var raw_b: UInt8
            if self.ext != 0:
                raw_b = u8ptr_at(self.ext).unsafe_offset(k).unsafe_load()
            else:
                raw_b = self.raw[k]
            var signed_v = Int(raw_b) - 256 if Int(raw_b) >= 128 else Int(raw_b)
            return Float32(signed_v - self.zero_point) * self.scale
        if self.dtype == DT_U8:
            var raw_u: UInt8
            if self.ext != 0:
                raw_u = u8ptr_at(self.ext).unsafe_offset(k).unsafe_load()
            else:
                raw_u = self.raw[k]
            return Float32(Int(raw_u) - self.zero_point) * self.scale
        if k < len(self.i):
            return Float32(self.i[k])
        return Float32(0.0)

    def owned_floats(self) -> List[Float32]:
        """The float values as an owned list (dequantizes compact/borrowed weights on demand)."""
        if self.dtype == DT_F32 and self.ext == 0:
            return self.f.copy()
        var n = self.numel()
        if n <= 0:
            return List[Float32]()
        var out = List[Float32](length=n, fill=0.0)
        for k in range(n):
            out[k] = self.fget(k)
        return out^

    def to_f32(self) -> Tensor:
        """Return an owned Float32 copy of this tensor."""
        return Tensor.floats(self.shape.copy(), self.owned_floats())

    def get(self, k: Int) -> Float64:
        """Element `k` as a double, whatever the type."""
        if k < 0:
            return Float64(0)
        if self.dtype == DT_F32:
            if self.ext != 0:
                if k >= self.numel():
                    return Float64(0)
                return Float64(self.fget(k))
            if k >= len(self.f):
                return Float64(0)
            return Float64(self.f[k])
        if self.is_compact_storage():
            var bpe = dtype_bytes(self.dtype)
            if self.ext != 0:
                if k >= self.numel():
                    return Float64(0)
            elif (k + 1) * bpe > len(self.raw):
                return Float64(0)
            return Float64(self.fget(k))
        if k >= len(self.i):
            return Float64(0)
        return Float64(self.i[k])

    def int_at(self, k: Int) -> Int:
        if k < 0:
            return 0
        if self.dtype == DT_F32:
            if self.ext != 0:
                if k >= self.numel():
                    return 0
            elif k >= len(self.f):
                return 0
            var v = self.fget(k)
            if v != v or v <= Float32(-9e18) or v >= Float32(9e18):
                return 0
            return Int(v)
        if self.is_compact_storage():
            var bpe = dtype_bytes(self.dtype)
            if self.ext != 0:
                if k >= self.numel():
                    return 0
            elif (k + 1) * bpe > len(self.raw):
                return 0
            var v = self.fget(k)
            if v != v or v <= Float32(-9e18) or v >= Float32(9e18):
                return 0
            return Int(v)
        if k >= len(self.i):
            return 0
        return self.i[k]

    def int_list(self) -> List[Int]:
        var n = self.numel()
        if n <= 0 or not self.has_valid_storage():
            return List[Int]()
        var out = List[Int](capacity=n)
        for k in range(n):
            out.append(self.int_at(k))
        return out^

    def reshaped(self, var shape: List[Int]) -> Tensor:
        """The same values with another shape (borrowed weights stay borrowed)."""
        var n = numel_of(shape)
        var sn = self.numel()
        if n < 0 or sn < 0 or n != sn:
            return _invalid_tensor(self.dtype)
        var t = Tensor()
        t.dtype = self.dtype
        t.shape = shape^
        t.ext = self.ext
        t.scale = self.scale
        t.zero_point = self.zero_point
        if self.ext == 0:
            if self.dtype == DT_F32:
                t.f = self.f.copy()
            elif self.is_compact_storage():
                t.raw = self.raw.copy()
            else:
                t.i = self.i.copy()
        return t^

    def clear(mut self):
        self.shape = List[Int]()
        self.f = List[Float32]()
        self.i = List[Int]()
        self.raw = List[UInt8]()
        self.ext = 0
        self.scale = Float32(1.0)
        self.zero_point = 0


def broadcast_shape(a: List[Int], b: List[Int]) raises -> List[Int]:
    var r = max(len(a), len(b))
    var out = List[Int](length=r, fill=1)
    for k in range(r):
        var da = a[k - (r - len(a))] if k >= r - len(a) else 1
        var db = b[k - (r - len(b))] if k >= r - len(b) else 1
        if da < 0 or db < 0:
            raise Error("broadcast: negative dimension")
        if da == db or db == 1:
            out[k] = da
        elif da == 1:
            out[k] = db
        else:
            raise Error("broadcast: incompatible shapes " + shape_str(a) + " " + shape_str(b))
    return out^


def broadcast_offsets(shape: List[Int], out_shape: List[Int]) -> List[Int]:
    """For each element of `out_shape` (row major), the offset of the element of a tensor of
    `shape` that numpy broadcasting maps to it."""
    var r = len(out_shape)
    var n = numel_of(out_shape)
    if n < 0:
        return List[Int]()
    var st = List[Int](length=r, fill=0)
    var acc = 1
    var k = len(shape) - 1
    var o = r - 1
    while o >= 0:
        if k >= 0:
            st[o] = 0 if shape[k] == 1 and out_shape[o] != 1 else acc
            acc *= shape[k]
        k -= 1
        o -= 1
    var offs = List[Int](length=n, fill=0)
    if n == 0:
        return offs^
    var ctr = List[Int](length=r, fill=0)
    var cur = 0
    for e in range(n):
        offs[e] = cur
        var d = r - 1
        while d >= 0:
            ctr[d] += 1
            cur += st[d]
            if ctr[d] < out_shape[d]:
                break
            cur -= st[d] * ctr[d]
            ctr[d] = 0
            d -= 1
    return offs^


def norm_axis(axis: Int, rank: Int) -> Int:
    return axis + rank if axis < 0 else axis


def f32_from_bits(bits: UInt32) -> Float32:
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](bits))[0]


@always_inline
def bf16_round(x: Float32) -> Float32:
    """`x` rounded to the nearest bfloat16 (ties to even), as a float32 (NaN stays NaN)."""
    if x != x:
        return x
    var u = bitcast[DType.uint32, 1](x)
    u = (u + UInt32(0x7FFF) + ((u >> 16) & UInt32(1))) & UInt32(0xFFFF0000)
    return bitcast[DType.float32, 1](u)


def dequantize_matmul_cpu(
    a: Tensor,
    b: Tensor,
    trans_b: Bool = False,
) raises -> Tensor:
    """SIMD8-accelerated on-the-fly dequantizing 2D matmul `C[M,N] = A[M,K] @ B` supporting
    F32/F16/BF16/INT8/UINT8 without expanding compact weight tensors into an intermediate F32 matrix."""
    if a.rank() != 2 or b.rank() != 2:
        raise Error("dequantize_matmul_cpu: expected 2D tensors")
    var m = a.shape[0]
    var k = a.shape[1]
    var kb = b.shape[1] if trans_b else b.shape[0]
    var n = b.shape[0] if trans_b else b.shape[1]
    if k != kb:
        raise Error("dequantize_matmul_cpu: inner dimension mismatch")
    var out = Tensor.zeros([m, n])
    var out_ptr = out.f.unsafe_ptr()
    var row_b = List[Float32](length=n, fill=Float32(0.0))
    var rb_ptr = row_b.unsafe_ptr()
    if not trans_b:
        # Row-major streaming B[kk, 0..n) with 8-wide SIMD FMA into C[r, 0..n)
        for kk in range(k):
            var bk_base = kk * n
            for c in range(n):
                row_b[c] = b.fget(bk_base + c)
            for r in range(m):
                var av = a.fget(r * k + kk)
                if av == Float32(0.0):
                    continue
                var av8 = SIMD[DType.float32, 8](av)
                var c_base = r * n
                var c = 0
                while c + 8 <= n:
                    var cur = out_ptr.unsafe_load[width=8](c_base + c)
                    var bv = rb_ptr.unsafe_load[width=8](c)
                    out_ptr.unsafe_store[width=8](c_base + c, cur + av8 * bv)
                    c += 8
                while c < n:
                    out.f[c_base + c] += av * row_b[c]
                    c += 1
    else:
        # Transposed B[c, kk]: inner K-loop with 8-wide SIMD dot accumulation
        var row_a = List[Float32](length=k, fill=Float32(0.0))
        var ra_ptr = row_a.unsafe_ptr()
        for r in range(m):
            var ar_base = r * k
            for kk in range(k):
                row_a[kk] = a.fget(ar_base + kk)
            for c in range(n):
                var bc_base = c * k
                var acc8 = SIMD[DType.float32, 8](0.0)
                var kk = 0
                while kk + 8 <= k:
                    var av = ra_ptr.unsafe_load[width=8](kk)
                    var bv = SIMD[DType.float32, 8](
                        b.fget(bc_base + kk + 0),
                        b.fget(bc_base + kk + 1),
                        b.fget(bc_base + kk + 2),
                        b.fget(bc_base + kk + 3),
                        b.fget(bc_base + kk + 4),
                        b.fget(bc_base + kk + 5),
                        b.fget(bc_base + kk + 6),
                        b.fget(bc_base + kk + 7),
                    )
                    acc8 += av * bv
                    kk += 8
                var acc = acc8.reduce_add()
                while kk < k:
                    acc += row_a[kk] * b.fget(bc_base + kk)
                    kk += 1
                out.f[r * n + c] = acc
    return out^

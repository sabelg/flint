"""Uniform Partitioned Overlap-Add (UPOLA) FFT Convolution Reverb (`flint.audio.convolution`).

100% Pure-Mojo 1.2 real-time finite impulse response convolution:
  - `fft_radix2`: in-place Cooley-Tukey radix-2 FFT / IFFT with zero C/FFTW dependencies.
  - `PartitionedConvolver`: uniform partitioned Frequency-Domain Delay Line (FDL)
    overlap-add convolver reproducing exact linear convolution (`y = x * h`) in real-time
    fixed-size blocks.
  - `StereoPartitionedConvolver`: stereo wet/dry convolver supporting distinct L/R IRs.
  - `synthesize_procedural_room_ir`: generates deterministic room impulse responses
    directly from `RoomProbeResult` / Sabine `RT60` parameters.
"""
from std.collections import List
from std.math import abs, cos, exp, isfinite, max, min, sin, sqrt
from flint.core.rng import DetRng
from flint.platform.dsp import CytomicSVF, DSP_PI
from flint.audio.acoustics import MultiBandRoomAcoustics


@always_inline
def is_power_of_two(n: Int) -> Bool:
    return n >= 2 and ((n & (n - 1)) == 0)


def fft_radix2(mut re: List[Float32], mut im: List[Float32], inverse: Bool = False):
    """In-place iterative Cooley-Tukey radix-2 FFT (`inverse=True` divides by `N`)."""
    var n = len(re)
    if not is_power_of_two(n) or len(im) != n:
        return

    # 1. Bit-reversal permutation
    var j = 0
    for i in range(1, n):
        var bit = n >> 1
        while (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re[i]
            re[i] = re[j]
            re[j] = tr
            var ti = im[i]
            im[i] = im[j]
            im[j] = ti

    # 2. Butterfly stages (Float64 twiddle recurrence for high precision)
    var sign = 1.0 if inverse else -1.0
    var length = 2
    while length <= n:
        var half = length >> 1
        var ang = sign * (2.0 * Float64(DSP_PI) / Float64(length))
        var wlen_re = cos(ang)
        var wlen_im = sin(ang)
        var i = 0
        while i < n:
            var w_re = 1.0
            var w_im = 0.0
            for k in range(half):
                var idx_u = i + k
                var idx_v = idx_u + half
                var ur = Float64(re[idx_u])
                var ui = Float64(im[idx_u])
                var vr = Float64(re[idx_v])
                var vi = Float64(im[idx_v])
                var tr = vr * w_re - vi * w_im
                var ti = vr * w_im + vi * w_re
                re[idx_u] = Float32(ur + tr)
                im[idx_u] = Float32(ui + ti)
                re[idx_v] = Float32(ur - tr)
                im[idx_v] = Float32(ui - ti)
                var next_wre = w_re * wlen_re - w_im * wlen_im
                var next_wim = w_re * wlen_im + w_im * wlen_re
                w_re = next_wre
                w_im = next_wim
            i += length
        length <<= 1

    if inverse:
        var inv_n = Float32(1.0) / Float32(n)
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n


struct PartitionedConvolver(Copyable, Movable):
    """Uniform Partitioned Overlap-Add (UPOLA) real-time FFT convolver."""
    var block_size: Int
    var fft_size: Int
    var num_partitions: Int
    var ir_len: Int
    # Flattened [num_partitions * fft_size] spectra for IR partitions and FDL input ring
    var ir_re: List[Float32]
    var ir_im: List[Float32]
    var fdl_re: List[Float32]
    var fdl_im: List[Float32]
    var fdl_head: Int
    # Scratch & overlap-add tail buffers (allocated once in load_ir/init)
    var overlap: List[Float32]
    var work_re: List[Float32]
    var work_im: List[Float32]
    var acc_re: List[Float32]
    var acc_im: List[Float32]

    def __init__(out self, block_size: Int = 256):
        var b = 256
        if is_power_of_two(block_size) and block_size >= 16 and block_size <= 16384:
            b = block_size
        self.block_size = b
        self.fft_size = b * 2
        self.num_partitions = 0
        self.ir_len = 0
        self.ir_re = List[Float32]()
        self.ir_im = List[Float32]()
        self.fdl_re = List[Float32]()
        self.fdl_im = List[Float32]()
        self.fdl_head = 0
        self.overlap = List[Float32](length=b, fill=Float32(0.0))
        self.work_re = List[Float32](length=b * 2, fill=Float32(0.0))
        self.work_im = List[Float32](length=b * 2, fill=Float32(0.0))
        self.acc_re = List[Float32](length=b * 2, fill=Float32(0.0))
        self.acc_im = List[Float32](length=b * 2, fill=Float32(0.0))

    def reset(mut self):
        for i in range(len(self.fdl_re)):
            self.fdl_re[i] = Float32(0.0)
            self.fdl_im[i] = Float32(0.0)
        for i in range(len(self.overlap)):
            self.overlap[i] = Float32(0.0)
        self.fdl_head = 0

    def load_ir(mut self, ir: List[Float32]):
        """Partitions `ir` into `block_size` chunks, zero-pads each to `2 * block_size`,
        and precomputes all partition FFT spectra."""
        self.ir_len = len(ir)
        if self.ir_len == 0:
            self.num_partitions = 0
            self.ir_re.clear()
            self.ir_im.clear()
            self.fdl_re.clear()
            self.fdl_im.clear()
            self.reset()
            return

        var b = self.block_size
        var n_fft = self.fft_size
        var p_count = (self.ir_len + b - 1) // b
        self.num_partitions = p_count
        self.ir_re = List[Float32](length=p_count * n_fft, fill=Float32(0.0))
        self.ir_im = List[Float32](length=p_count * n_fft, fill=Float32(0.0))
        self.fdl_re = List[Float32](length=p_count * n_fft, fill=Float32(0.0))
        self.fdl_im = List[Float32](length=p_count * n_fft, fill=Float32(0.0))
        self.fdl_head = 0
        for i in range(b):
            self.overlap[i] = Float32(0.0)

        for p in range(p_count):
            for k in range(n_fft):
                self.work_re[k] = Float32(0.0)
                self.work_im[k] = Float32(0.0)
            var base = p * b
            var count = min(b, self.ir_len - base)
            for k in range(count):
                var v = ir[base + k]
                self.work_re[k] = v if isfinite(v) else Float32(0.0)
            fft_radix2(self.work_re, self.work_im, False)
            var dst = p * n_fft
            for k in range(n_fft):
                self.ir_re[dst + k] = self.work_re[k]
                self.ir_im[dst + k] = self.work_im[k]

    def process_block(mut self, input_block: List[Float32], mut output_block: List[Float32]):
        """Processes one `block_size` input frame block into `output_block` via UPOLA FDL convolution."""
        var b = self.block_size
        var n_fft = self.fft_size
        if len(output_block) < b:
            output_block.resize(b, Float32(0.0))
        if self.num_partitions == 0:
            for k in range(b):
                output_block[k] = Float32(0.0)
            return

        # 1. Zero-pad input block to 2*B and FFT into current FDL slot
        var in_n = min(b, len(input_block))
        for k in range(in_n):
            var v = input_block[k]
            self.work_re[k] = v if isfinite(v) else Float32(0.0)
            self.work_im[k] = Float32(0.0)
        for k in range(in_n, n_fft):
            self.work_re[k] = Float32(0.0)
            self.work_im[k] = Float32(0.0)
        fft_radix2(self.work_re, self.work_im, False)

        var head_off = self.fdl_head * n_fft
        for k in range(n_fft):
            self.fdl_re[head_off + k] = self.work_re[k]
            self.fdl_im[head_off + k] = self.work_im[k]
            self.acc_re[k] = Float32(0.0)
            self.acc_im[k] = Float32(0.0)

        # 2. Frequency-Domain Delay Line complex multiply-accumulate (Hermitian half-spectrum SIMD4)
        var p_count = self.num_partitions
        var half_n = n_fft >> 1
        var half_vec = half_n & ~3
        for p in range(p_count):
            var slot = (self.fdl_head - p + p_count) % p_count
            var x_off = slot * n_fft
            var h_off = p * n_fft
            var k = 0
            while k < half_vec:
                var xr = SIMD[DType.float32, 4](
                    self.fdl_re[x_off + k], self.fdl_re[x_off + k + 1],
                    self.fdl_re[x_off + k + 2], self.fdl_re[x_off + k + 3],
                )
                var xi = SIMD[DType.float32, 4](
                    self.fdl_im[x_off + k], self.fdl_im[x_off + k + 1],
                    self.fdl_im[x_off + k + 2], self.fdl_im[x_off + k + 3],
                )
                var hr = SIMD[DType.float32, 4](
                    self.ir_re[h_off + k], self.ir_re[h_off + k + 1],
                    self.ir_re[h_off + k + 2], self.ir_re[h_off + k + 3],
                )
                var hi = SIMD[DType.float32, 4](
                    self.ir_im[h_off + k], self.ir_im[h_off + k + 1],
                    self.ir_im[h_off + k + 2], self.ir_im[h_off + k + 3],
                )
                var pr = xr * hr - xi * hi
                var pi = xr * hi + xi * hr
                self.acc_re[k + 0] += pr[0]; self.acc_im[k + 0] += pi[0]
                self.acc_re[k + 1] += pr[1]; self.acc_im[k + 1] += pi[1]
                self.acc_re[k + 2] += pr[2]; self.acc_im[k + 2] += pi[2]
                self.acc_re[k + 3] += pr[3]; self.acc_im[k + 3] += pi[3]
                k += 4
            while k <= half_n:
                var xr = self.fdl_re[x_off + k]
                var xi = self.fdl_im[x_off + k]
                var hr = self.ir_re[h_off + k]
                var hi = self.ir_im[h_off + k]
                self.acc_re[k] += xr * hr - xi * hi
                self.acc_im[k] += xr * hi + xi * hr
                k += 1

        # Reconstruct Hermitian conjugate mirror for real-valued IFFT
        for k in range(1, half_n):
            self.acc_re[n_fft - k] = self.acc_re[k]
            self.acc_im[n_fft - k] = -self.acc_im[k]

        # 3. Inverse FFT + overlap-add tail
        fft_radix2(self.acc_re, self.acc_im, True)
        for k in range(b):
            var y = self.acc_re[k] + self.overlap[k]
            output_block[k] = y if isfinite(y) else Float32(0.0)
            self.overlap[k] = self.acc_re[b + k]

        self.fdl_head = (self.fdl_head + 1) % p_count

    def clear_amortized_acc(mut self):
        """Zeroes frequency-domain accumulator at the start of an amortized super-block."""
        for k in range(self.fft_size):
            self.acc_re[k] = Float32(0.0)
            self.acc_im[k] = Float32(0.0)

    def accum_fdl_range(mut self, p_start: Int, p_end: Int):
        """Amortized FDL complex MAC over historical partitions `[p_start, p_end)` (with `p >= 1`)."""
        var p_count = self.num_partitions
        if p_count <= 1:
            return
        var lo = max(1, p_start)
        var hi = min(p_count, p_end)
        if lo >= hi:
            return
        var n_fft = self.fft_size
        var half_n = n_fft >> 1
        var half_vec = half_n & ~3
        for p in range(lo, hi):
            var slot = (self.fdl_head - p + p_count) % p_count
            var x_off = slot * n_fft
            var h_off = p * n_fft
            var k = 0
            while k < half_vec:
                var xr = SIMD[DType.float32, 4](
                    self.fdl_re[x_off + k], self.fdl_re[x_off + k + 1],
                    self.fdl_re[x_off + k + 2], self.fdl_re[x_off + k + 3],
                )
                var xi = SIMD[DType.float32, 4](
                    self.fdl_im[x_off + k], self.fdl_im[x_off + k + 1],
                    self.fdl_im[x_off + k + 2], self.fdl_im[x_off + k + 3],
                )
                var hr = SIMD[DType.float32, 4](
                    self.ir_re[h_off + k], self.ir_re[h_off + k + 1],
                    self.ir_re[h_off + k + 2], self.ir_re[h_off + k + 3],
                )
                var hi_v = SIMD[DType.float32, 4](
                    self.ir_im[h_off + k], self.ir_im[h_off + k + 1],
                    self.ir_im[h_off + k + 2], self.ir_im[h_off + k + 3],
                )
                var pr = xr * hr - xi * hi_v
                var pi = xr * hi_v + xi * hr
                self.acc_re[k + 0] += pr[0]; self.acc_im[k + 0] += pi[0]
                self.acc_re[k + 1] += pr[1]; self.acc_im[k + 1] += pi[1]
                self.acc_re[k + 2] += pr[2]; self.acc_im[k + 2] += pi[2]
                self.acc_re[k + 3] += pr[3]; self.acc_im[k + 3] += pi[3]
                k += 4
            while k <= half_n:
                var xr = self.fdl_re[x_off + k]
                var xi = self.fdl_im[x_off + k]
                var hr = self.ir_re[h_off + k]
                var hi_s = self.ir_im[h_off + k]
                self.acc_re[k] += xr * hr - xi * hi_s
                self.acc_im[k] += xr * hi_s + xi * hr
                k += 1

    def finish_amortized_block(mut self, input_block: List[Float32], mut output_block: List[Float32]):
        """Completes an amortized super-block: forward FFT of current `input_block`, partition-0 MAC,
        Hermitian mirror, IFFT, and overlap-add (bit-exact with `process_block`)."""
        var b = self.block_size
        var n_fft = self.fft_size
        var p_count = self.num_partitions
        if p_count == 0:
            for k in range(b):
                output_block[k] = Float32(0.0)
            return
        var in_n = min(b, len(input_block))
        for k in range(in_n):
            var s = input_block[k]
            self.work_re[k] = s if isfinite(s) else Float32(0.0)
            self.work_im[k] = Float32(0.0)
        for k in range(in_n, n_fft):
            self.work_re[k] = Float32(0.0)
            self.work_im[k] = Float32(0.0)
        fft_radix2(self.work_re, self.work_im, False)

        var head_off = self.fdl_head * n_fft
        for k in range(n_fft):
            self.fdl_re[head_off + k] = self.work_re[k]
            self.fdl_im[head_off + k] = self.work_im[k]

        var half_n = n_fft >> 1
        var half_vec = half_n & ~3
        var k = 0
        while k < half_vec:
            var xr = SIMD[DType.float32, 4](
                self.work_re[k], self.work_re[k + 1], self.work_re[k + 2], self.work_re[k + 3]
            )
            var xi = SIMD[DType.float32, 4](
                self.work_im[k], self.work_im[k + 1], self.work_im[k + 2], self.work_im[k + 3]
            )
            var hr = SIMD[DType.float32, 4](
                self.ir_re[k], self.ir_re[k + 1], self.ir_re[k + 2], self.ir_re[k + 3]
            )
            var hi_v = SIMD[DType.float32, 4](
                self.ir_im[k], self.ir_im[k + 1], self.ir_im[k + 2], self.ir_im[k + 3]
            )
            var pr = xr * hr - xi * hi_v
            var pi = xr * hi_v + xi * hr
            self.acc_re[k + 0] += pr[0]; self.acc_im[k + 0] += pi[0]
            self.acc_re[k + 1] += pr[1]; self.acc_im[k + 1] += pi[1]
            self.acc_re[k + 2] += pr[2]; self.acc_im[k + 2] += pi[2]
            self.acc_re[k + 3] += pr[3]; self.acc_im[k + 3] += pi[3]
            k += 4
        while k <= half_n:
            var xr = self.work_re[k]
            var xi = self.work_im[k]
            var hr = self.ir_re[k]
            var hi_s = self.ir_im[k]
            self.acc_re[k] += xr * hr - xi * hi_s
            self.acc_im[k] += xr * hi_s + xi * hr
            k += 1

        for m in range(1, half_n):
            self.acc_re[n_fft - m] = self.acc_re[m]
            self.acc_im[n_fft - m] = -self.acc_im[m]

        fft_radix2(self.acc_re, self.acc_im, True)
        for m in range(b):
            var y = self.acc_re[m] + self.overlap[m]
            output_block[m] = y if isfinite(y) else Float32(0.0)
            self.overlap[m] = self.acc_re[b + m]

        self.fdl_head = (self.fdl_head + 1) % p_count

    def swap_prebaked(
        mut self,
        num_partitions: Int,
        ir_len: Int,
        mut ir_re: List[Float32],
        mut ir_im: List[Float32],
        mut fdl_re: List[Float32],
        mut fdl_im: List[Float32],
    ):
        """RT-safe zero-allocation swap of precomputed partition spectra and FDL ring buffers.
        Old buffers are moved into the caller's lists for off-RT retirement."""
        swap(self.ir_re, ir_re)
        swap(self.ir_im, ir_im)
        swap(self.fdl_re, fdl_re)
        swap(self.fdl_im, fdl_im)
        self.num_partitions = num_partitions
        self.ir_len = ir_len
        self.fdl_head = 0
        for i in range(len(self.overlap)):
            self.overlap[i] = Float32(0.0)

    def convolve_signal(mut self, signal: List[Float32], total_out_samples: Int = -1) -> List[Float32]:
        """Helper processing an arbitrary-length signal in `block_size` chunks."""
        var b = self.block_size
        var out_len = total_out_samples if total_out_samples > 0 else (len(signal) + max(0, self.ir_len - 1))
        var out = List[Float32](length=out_len, fill=Float32(0.0))
        var in_blk = List[Float32](length=b, fill=Float32(0.0))
        var out_blk = List[Float32](length=b, fill=Float32(0.0))
        var pos = 0
        while pos < out_len:
            for k in range(b):
                var idx = pos + k
                in_blk[k] = signal[idx] if idx < len(signal) else Float32(0.0)
            self.process_block(in_blk, out_blk)
            var copy_n = min(b, out_len - pos)
            for k in range(copy_n):
                out[pos + k] = out_blk[k]
            pos += b
        return out^


struct PrebakedConvolutionIr(Copyable, Movable):
    """Off-RT precomputed stereo UPOLA partition spectra & zeroed FDL rings for lock-free RT handoff."""
    var block_size: Int
    var wet_mix: Float32
    var num_partitions_l: Int
    var num_partitions_r: Int
    var ir_len_l: Int
    var ir_len_r: Int
    var ir_l_re: List[Float32]
    var ir_l_im: List[Float32]
    var fdl_l_re: List[Float32]
    var fdl_l_im: List[Float32]
    var ir_r_re: List[Float32]
    var ir_r_im: List[Float32]
    var fdl_r_re: List[Float32]
    var fdl_r_im: List[Float32]

    def __init__(out self, block_size: Int = 256, wet_mix: Float32 = 0.25):
        self.block_size = block_size
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.num_partitions_l = 0
        self.num_partitions_r = 0
        self.ir_len_l = 0
        self.ir_len_r = 0
        self.ir_l_re = List[Float32]()
        self.ir_l_im = List[Float32]()
        self.fdl_l_re = List[Float32]()
        self.fdl_l_im = List[Float32]()
        self.ir_r_re = List[Float32]()
        self.ir_r_im = List[Float32]()
        self.fdl_r_re = List[Float32]()
        self.fdl_r_im = List[Float32]()

    @staticmethod
    def bake(
        ir_l: List[Float32],
        ir_r: List[Float32],
        block_size: Int = 256,
        wet_mix: Float32 = 0.25,
    ) -> Self:
        """Computes all partition FFTs and pre-allocates FDL rings on the caller (non-RT) thread."""
        var b = 256
        if is_power_of_two(block_size) and block_size >= 16 and block_size <= 4096:
            b = block_size
        var out = Self(b, wet_mix)
        var tmp_l = PartitionedConvolver(b)
        tmp_l.load_ir(ir_l)
        out.num_partitions_l = tmp_l.num_partitions
        out.ir_len_l = tmp_l.ir_len
        swap(out.ir_l_re, tmp_l.ir_re)
        swap(out.ir_l_im, tmp_l.ir_im)
        swap(out.fdl_l_re, tmp_l.fdl_re)
        swap(out.fdl_l_im, tmp_l.fdl_im)

        var tmp_r = PartitionedConvolver(b)
        tmp_r.load_ir(ir_r)
        out.num_partitions_r = tmp_r.num_partitions
        out.ir_len_r = tmp_r.ir_len
        swap(out.ir_r_re, tmp_r.ir_re)
        swap(out.ir_r_im, tmp_r.ir_im)
        swap(out.fdl_r_re, tmp_r.fdl_re)
        swap(out.fdl_r_im, tmp_r.fdl_im)
        return out^


struct StereoPartitionedConvolver(Copyable, Movable):
    """Stereo uniform partitioned FFT reverb with pre-allocated scratch buffers (zero RT heap allocs)."""
    var left: PartitionedConvolver
    var right: PartitionedConvolver
    var wet_mix: Float32
    var scratch_in_l: List[Float32]
    var scratch_in_r: List[Float32]
    var scratch_wet_l: List[Float32]
    var scratch_wet_r: List[Float32]

    def __init__(out self, block_size: Int = 256, wet_mix: Float32 = 0.35):
        self.left = PartitionedConvolver(block_size)
        self.right = PartitionedConvolver(block_size)
        var b = self.left.block_size
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.scratch_in_l = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_in_r = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_wet_l = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_wet_r = List[Float32](length=b, fill=Float32(0.0))

    @always_inline
    def has_ir(self) -> Bool:
        return self.left.num_partitions > 0 or self.right.num_partitions > 0

    def load_stereo_ir(mut self, ir_l: List[Float32], ir_r: List[Float32]):
        self.left.load_ir(ir_l)
        self.right.load_ir(ir_r)

    def swap_prebaked_ir(mut self, mut pre: PrebakedConvolutionIr):
        """RT-safe zero-alloc IR installation swapping old spectra back into `pre` for off-RT free."""
        self.left.swap_prebaked(
            pre.num_partitions_l, pre.ir_len_l, pre.ir_l_re, pre.ir_l_im, pre.fdl_l_re, pre.fdl_l_im
        )
        self.right.swap_prebaked(
            pre.num_partitions_r, pre.ir_len_r, pre.ir_r_re, pre.ir_r_im, pre.fdl_r_re, pre.fdl_r_im
        )
        self.wet_mix = pre.wet_mix

    def process_interleaved_block(mut self, in_lr: List[Float32], mut out_lr: List[Float32]):
        """Processes one `block_size` interleaved stereo block with ZERO heap allocations
        when `len(out_lr) >= block_size * 2`."""
        var b = self.left.block_size
        var frames = min(b, len(in_lr) // 2)
        for i in range(frames):
            self.scratch_in_l[i] = in_lr[i * 2 + 0]
            self.scratch_in_r[i] = in_lr[i * 2 + 1]
        for i in range(frames, b):
            self.scratch_in_l[i] = Float32(0.0)
            self.scratch_in_r[i] = Float32(0.0)
        self.left.process_block(self.scratch_in_l, self.scratch_wet_l)
        self.right.process_block(self.scratch_in_r, self.scratch_wet_r)
        if len(out_lr) < b * 2:
            out_lr.resize(b * 2, Float32(0.0))
        var dry = Float32(1.0) - self.wet_mix
        for i in range(b):
            out_lr[i * 2 + 0] = self.scratch_in_l[i] * dry + self.scratch_wet_l[i] * self.wet_mix
            out_lr[i * 2 + 1] = self.scratch_in_r[i] * dry + self.scratch_wet_r[i] * self.wet_mix

    def process_wet_block(mut self, in_lr: List[Float32], mut wet_lr: List[Float32]):
        """Processes one `block_size` interleaved block outputting 100% wet convolution (zero RT allocs)."""
        var b = self.left.block_size
        var frames = min(b, len(in_lr) // 2)
        for i in range(frames):
            self.scratch_in_l[i] = in_lr[i * 2 + 0]
            self.scratch_in_r[i] = in_lr[i * 2 + 1]
        for i in range(frames, b):
            self.scratch_in_l[i] = Float32(0.0)
            self.scratch_in_r[i] = Float32(0.0)
        self.left.process_block(self.scratch_in_l, self.scratch_wet_l)
        self.right.process_block(self.scratch_in_r, self.scratch_wet_r)
        if len(wet_lr) < b * 2:
            wet_lr.resize(b * 2, Float32(0.0))
        for i in range(b):
            wet_lr[i * 2 + 0] = self.scratch_wet_l[i]
            wet_lr[i * 2 + 1] = self.scratch_wet_r[i]


struct CrossfadingConvolver(Movable):
    """Dual-slot equal-power crossfading UPOLA/NUPOLA convolver with zero RT-thread allocations."""
    var block_size: Int
    var slot_a: StereoPartitionedConvolver
    var slot_b: StereoPartitionedConvolver
    var nupola_a: StereoNupolaConvolver
    var nupola_b: StereoNupolaConvolver
    var slot_a_is_nupola: Bool
    var slot_b_is_nupola: Bool
    var active_slot: Int  # 0 = slot_a, 1 = slot_b
    var xfade_active: Bool
    var xfade_pos: Int
    var xfade_len: Int
    var wet_mix: Float32
    var tmp_a_lr: List[Float32]
    var tmp_b_lr: List[Float32]
    var stage_in_lr: List[Float32]
    var stage_out_lr: List[Float32]
    var stage_pos: Int

    def __init__(out self, block_size: Int = 256, wet_mix: Float32 = 0.25, xfade_samples: Int = 512):
        var b = 256
        if is_power_of_two(block_size) and block_size >= 16 and block_size <= 4096:
            b = block_size
        self.block_size = b
        self.slot_a = StereoPartitionedConvolver(b, Float32(1.0))
        self.slot_b = StereoPartitionedConvolver(b, Float32(1.0))
        self.nupola_a = StereoNupolaConvolver(b, Float32(1.0))
        self.nupola_b = StereoNupolaConvolver(b, Float32(1.0))
        self.slot_a_is_nupola = False
        self.slot_b_is_nupola = False
        self.active_slot = 0
        self.xfade_active = False
        self.xfade_pos = 0
        self.xfade_len = max(b, xfade_samples)
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.tmp_a_lr = List[Float32](length=b * 2, fill=Float32(0.0))
        self.tmp_b_lr = List[Float32](length=b * 2, fill=Float32(0.0))
        self.stage_in_lr = List[Float32](length=b * 2, fill=Float32(0.0))
        self.stage_out_lr = List[Float32](length=b * 2, fill=Float32(0.0))
        self.stage_pos = 0

    @always_inline
    def has_ir(self) -> Bool:
        return (
            self.slot_a.has_ir()
            or self.slot_b.has_ir()
            or self.nupola_a.has_ir()
            or self.nupola_b.has_ir()
        )

    def load_stereo_ir(mut self, ir_l: List[Float32], ir_r: List[Float32]):
        """Loads a new IR (using NUPOLA automatically for long IRs > 16*block_size) into the
        inactive slot and begins a click-free equal-power crossfade."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        var use_nup = max(len(ir_l), len(ir_r)) > self.block_size * 16
        if target == 0:
            self.slot_a_is_nupola = use_nup
            if use_nup:
                self.nupola_a.load_stereo_ir(ir_l, ir_r)
            else:
                self.slot_a.load_stereo_ir(ir_l, ir_r)
        else:
            self.slot_b_is_nupola = use_nup
            if use_nup:
                self.nupola_b.load_stereo_ir(ir_l, ir_r)
            else:
                self.slot_b.load_stereo_ir(ir_l, ir_r)
        if had_active:
            self.active_slot = target
            self.xfade_active = True
            self.xfade_pos = 0
        else:
            self.active_slot = target
            self.xfade_active = False
            self.xfade_pos = 0

    def swap_prebaked_ir(mut self, mut pre: PrebakedConvolutionIr):
        """RT-safe zero-alloc IR swap into the inactive slot with automatic equal-power crossfade.
        Old spectra are swapped back into `pre` for main-thread retirement."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        self.wet_mix = pre.wet_mix
        if target == 0:
            self.slot_a_is_nupola = False
            self.slot_a.swap_prebaked_ir(pre)
        else:
            self.slot_b_is_nupola = False
            self.slot_b.swap_prebaked_ir(pre)
        if had_active:
            self.active_slot = target
            self.xfade_active = True
            self.xfade_pos = 0
        else:
            self.active_slot = target
            self.xfade_active = False
            self.xfade_pos = 0

    def swap_prebaked_nupola_ir(mut self, mut pre: PrebakedNupolaIr):
        """RT-safe zero-alloc NUPOLA 1-4s IR swap into the inactive slot with equal-power crossfade."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        self.wet_mix = pre.wet_mix
        if target == 0:
            self.slot_a_is_nupola = True
            self.nupola_a.swap_prebaked_ir(pre)
        else:
            self.slot_b_is_nupola = True
            self.nupola_b.swap_prebaked_ir(pre)
        if had_active:
            self.active_slot = target
            self.xfade_active = True
            self.xfade_pos = 0
        else:
            self.active_slot = target
            self.xfade_active = False
            self.xfade_pos = 0

    def _process_staged_block_wet(mut self):
        """Processes `self.stage_in_lr` -> `self.stage_out_lr` with zero aliasing and zero RT allocs."""
        var b = self.block_size
        if not self.has_ir():
            for i in range(b * 2):
                self.stage_out_lr[i] = Float32(0.0)
            return
        if not self.xfade_active:
            if self.active_slot == 0:
                if self.slot_a_is_nupola:
                    self.nupola_a.process_wet_block(self.stage_in_lr, self.stage_out_lr)
                else:
                    self.slot_a.process_wet_block(self.stage_in_lr, self.stage_out_lr)
            else:
                if self.slot_b_is_nupola:
                    self.nupola_b.process_wet_block(self.stage_in_lr, self.stage_out_lr)
                else:
                    self.slot_b.process_wet_block(self.stage_in_lr, self.stage_out_lr)
            return

        # Dual-slot equal-power crossfade from old slot -> new active_slot
        if self.slot_a_is_nupola:
            self.nupola_a.process_wet_block(self.stage_in_lr, self.tmp_a_lr)
        else:
            self.slot_a.process_wet_block(self.stage_in_lr, self.tmp_a_lr)
        if self.slot_b_is_nupola:
            self.nupola_b.process_wet_block(self.stage_in_lr, self.tmp_b_lr)
        else:
            self.slot_b.process_wet_block(self.stage_in_lr, self.tmp_b_lr)
        var inv_len = Float32(1.0) / Float32(max(1, self.xfade_len))
        var half_pi = Float32(DSP_PI) * Float32(0.5)
        for i in range(b):
            var t = min(Float32(1.0), Float32(self.xfade_pos) * inv_len)
            var g_new = sin(t * half_pi)
            var g_old = cos(t * half_pi)
            if self.active_slot == 0:
                self.stage_out_lr[i * 2 + 0] = self.tmp_b_lr[i * 2 + 0] * g_old + self.tmp_a_lr[i * 2 + 0] * g_new
                self.stage_out_lr[i * 2 + 1] = self.tmp_b_lr[i * 2 + 1] * g_old + self.tmp_a_lr[i * 2 + 1] * g_new
            else:
                self.stage_out_lr[i * 2 + 0] = self.tmp_a_lr[i * 2 + 0] * g_old + self.tmp_b_lr[i * 2 + 0] * g_new
                self.stage_out_lr[i * 2 + 1] = self.tmp_a_lr[i * 2 + 1] * g_old + self.tmp_b_lr[i * 2 + 1] * g_new
            self.xfade_pos += 1
            if self.xfade_pos >= self.xfade_len:
                self.xfade_active = False

    def process_interleaved_block(mut self, in_lr: List[Float32], mut out_lr: List[Float32]):
        """Processes one `block_size` interleaved stereo block with wet/dry mix (zero RT allocs)."""
        var b = self.block_size
        if len(out_lr) < b * 2:
            out_lr.resize(b * 2, Float32(0.0))
        var frames = min(b, len(in_lr) // 2)
        for i in range(frames):
            self.stage_in_lr[i * 2 + 0] = in_lr[i * 2 + 0]
            self.stage_in_lr[i * 2 + 1] = in_lr[i * 2 + 1]
        for i in range(frames, b):
            self.stage_in_lr[i * 2 + 0] = Float32(0.0)
            self.stage_in_lr[i * 2 + 1] = Float32(0.0)
        self._process_staged_block_wet()
        var dry = Float32(1.0) - self.wet_mix
        for i in range(frames):
            out_lr[i * 2 + 0] = in_lr[i * 2 + 0] * dry + self.stage_out_lr[i * 2 + 0] * self.wet_mix
            out_lr[i * 2 + 1] = in_lr[i * 2 + 1] * dry + self.stage_out_lr[i * 2 + 1] * self.wet_mix

    def process_wet_frames_additive(
        mut self,
        in_l: List[Float32],
        in_r: List[Float32],
        in_offset: Int,
        mut dst_lr: List[Float32],
        frames: Int,
        send_gain: Float32 = 1.0,
    ):
        """RT-safe zero-alloc arbitrary-frame-count wet convolution mixed additively into `dst_lr`."""
        if not self.has_ir() or frames <= 0 or send_gain <= Float32(1.0e-5):
            return
        var b = self.block_size
        var g = self.wet_mix * send_gain
        if self.stage_pos == 0 and frames == b:
            for i in range(b):
                self.stage_in_lr[i * 2 + 0] = in_l[in_offset + i]
                self.stage_in_lr[i * 2 + 1] = in_r[in_offset + i]
            self._process_staged_block_wet()
            for i in range(b):
                dst_lr[i * 2 + 0] += self.stage_out_lr[i * 2 + 0] * g
                dst_lr[i * 2 + 1] += self.stage_out_lr[i * 2 + 1] * g
            return
        for i in range(frames):
            var p = self.stage_pos
            self.stage_in_lr[p * 2 + 0] = in_l[in_offset + i]
            self.stage_in_lr[p * 2 + 1] = in_r[in_offset + i]
            dst_lr[i * 2 + 0] += self.stage_out_lr[p * 2 + 0] * g
            dst_lr[i * 2 + 1] += self.stage_out_lr[p * 2 + 1] * g
            self.stage_pos = p + 1
            if self.stage_pos >= b:
                self._process_staged_block_wet()
                self.stage_pos = 0

    def process_wet_frames_additive_planar(
        mut self,
        in_l: List[Float32],
        in_r: List[Float32],
        in_offset: Int,
        mut dst_l: List[Float32],
        mut dst_r: List[Float32],
        dst_offset: Int,
        frames: Int,
        send_gain: Float32 = 1.0,
    ):
        """RT-safe zero-alloc arbitrary-frame-count wet convolution mixed additively into planar `(dst_l, dst_r)`."""
        if not self.has_ir() or frames <= 0 or send_gain <= Float32(1.0e-5):
            return
        var b = self.block_size
        var g = self.wet_mix * send_gain
        if self.stage_pos == 0 and frames == b:
            for i in range(b):
                self.stage_in_lr[i * 2 + 0] = in_l[in_offset + i]
                self.stage_in_lr[i * 2 + 1] = in_r[in_offset + i]
            self._process_staged_block_wet()
            for i in range(b):
                dst_l[dst_offset + i] += self.stage_out_lr[i * 2 + 0] * g
                dst_r[dst_offset + i] += self.stage_out_lr[i * 2 + 1] * g
            return
        for i in range(frames):
            var p = self.stage_pos
            self.stage_in_lr[p * 2 + 0] = in_l[in_offset + i]
            self.stage_in_lr[p * 2 + 1] = in_r[in_offset + i]
            dst_l[dst_offset + i] += self.stage_out_lr[p * 2 + 0] * g
            dst_r[dst_offset + i] += self.stage_out_lr[p * 2 + 1] * g
            self.stage_pos = p + 1
            if self.stage_pos >= b:
                self._process_staged_block_wet()
                self.stage_pos = 0


def synthesize_procedural_room_ir(
    rt60_sec: Float32 = 1.2,
    predelay_ms: Float32 = 12.0,
    sample_rate: Float32 = 48000.0,
    max_len_samples: Int = 4096,
    seed: Int = 9001,
) -> List[Float32]:
    """Synthesizes a deterministic, finite exponentially-decaying room IR matching Sabine `RT60`."""
    var sr = max(Float32(8000.0), sample_rate if isfinite(sample_rate) else Float32(48000.0))
    var rt = max(Float32(0.08), min(Float32(6.0), rt60_sec if isfinite(rt60_sec) else Float32(1.2)))
    var pre = max(0, Int(sr * max(Float32(0.0), predelay_ms) * Float32(0.001)))
    var n = max(64, min(max_len_samples, Int(sr * min(rt, Float32(2.0)))))
    var ir = List[Float32](length=n, fill=Float32(0.0))
    var rng = DetRng(UInt64(seed if seed != 0 else 1))

    # Direct impulse + 4 discrete early reflections
    ir[0] = Float32(0.65)
    var er_ms = Array[Float32, 4](fill=Float32(0.0))
    er_ms[0] = Float32(7.5); er_ms[1] = Float32(14.2); er_ms[2] = Float32(23.1); er_ms[3] = Float32(34.8)
    var er_gain = Array[Float32, 4](fill=Float32(0.0))
    er_gain[0] = Float32(0.32); er_gain[1] = Float32(-0.24); er_gain[2] = Float32(0.18); er_gain[3] = Float32(-0.13)
    for k in range(4):
        var idx = pre + Int(sr * er_ms[k] * Float32(0.001))
        if idx > 0 and idx < n:
            ir[idx] += er_gain[k]

    # Diffuse exponentially decaying late tail: -60 dB at t = RT60 => exp(-6.907755 * t / RT60)
    var decay_rate = Float32(6.907755) / (rt * sr)
    var lp_state = Float32(0.0)
    var start_tail = min(n - 1, max(1, pre))
    for i in range(start_tail, n):
        var env = exp(-decay_rate * Float32(i - start_tail))
        var white = rng.next_f32() * Float32(2.0) - Float32(1.0)
        # Mild air-absorption low-pass progression
        lp_state = lp_state * Float32(0.45) + white * Float32(0.55)
        ir[i] += lp_state * env * Float32(0.22)
    return ir^


# ---------------------------------------------------------------------------
# Non-Uniform Partitioned Overlap-Add (NUPOLA) Convolver (1-4+ Second IRs)
# ---------------------------------------------------------------------------


struct NupolaConvolver(Copyable, Movable):
    """3-tier Gardner Non-Uniform Partitioned Overlap-Add (NUPOLA) FFT convolver.
    Zero extra latency (`B0 = base_block` for `[0, 4*B0)`), mid-tier `B1 = 4*B0`
    for `[4*B0, 16*B0)`, and long-tail `B2 = 16*B0` for `[16*B0, end)`, enabling
    exact 1-4+ second (48k-192k sample) convolution at real-time CPU budgets."""
    var base_block: Int
    var t1_block: Int
    var t2_block: Int
    var ir_len: Int
    var block_counter: Int
    var tier0: PartitionedConvolver
    var tier1: PartitionedConvolver
    var tier2: PartitionedConvolver
    var t1_in: List[Float32]
    var t1_out: List[Float32]
    var t2_in: List[Float32]
    var t2_out: List[Float32]

    def __init__(out self, base_block: Int = 256):
        var b = 256
        if is_power_of_two(base_block) and base_block >= 16 and base_block <= 1024:
            b = base_block
        self.base_block = b
        self.t1_block = b * 4
        self.t2_block = b * 16
        self.ir_len = 0
        self.block_counter = 0
        self.tier0 = PartitionedConvolver(b)
        self.tier1 = PartitionedConvolver(self.t1_block)
        self.tier2 = PartitionedConvolver(self.t2_block)
        self.t1_in = List[Float32](length=self.t1_block, fill=Float32(0.0))
        self.t1_out = List[Float32](length=self.t1_block, fill=Float32(0.0))
        self.t2_in = List[Float32](length=self.t2_block, fill=Float32(0.0))
        self.t2_out = List[Float32](length=self.t2_block, fill=Float32(0.0))

    @always_inline
    def has_ir(self) -> Bool:
        return self.ir_len > 0

    def reset(mut self):
        self.tier0.reset()
        self.tier1.reset()
        self.tier2.reset()
        for i in range(len(self.t1_in)):
            self.t1_in[i] = Float32(0.0)
            self.t1_out[i] = Float32(0.0)
        for i in range(len(self.t2_in)):
            self.t2_in[i] = Float32(0.0)
            self.t2_out[i] = Float32(0.0)
        self.block_counter = 0

    def load_ir(mut self, ir: List[Float32]):
        """Splits `ir` across the 3 non-uniform tiers `[0, 4B)`, `[4B, 16B)`, `[16B, N)`."""
        var n = len(ir)
        self.ir_len = n
        self.block_counter = 0
        for i in range(len(self.t1_in)):
            self.t1_in[i] = Float32(0.0)
            self.t1_out[i] = Float32(0.0)
        for i in range(len(self.t2_in)):
            self.t2_in[i] = Float32(0.0)
            self.t2_out[i] = Float32(0.0)

        if n == 0:
            var empty = List[Float32]()
            self.tier0.load_ir(empty)
            self.tier1.load_ir(empty)
            self.tier2.load_ir(empty)
            return

        var cut1 = self.t1_block       # 4 * B
        var cut2 = self.t2_block       # 16 * B

        var n0 = min(n, cut1)
        var s0 = List[Float32](length=n0, fill=Float32(0.0))
        for i in range(n0):
            s0[i] = ir[i]
        self.tier0.load_ir(s0)

        if n > cut1:
            var n1 = min(n, cut2) - cut1
            var s1 = List[Float32](length=n1, fill=Float32(0.0))
            for i in range(n1):
                s1[i] = ir[cut1 + i]
            self.tier1.load_ir(s1)
        else:
            self.tier1.load_ir(List[Float32]())

        if n > cut2:
            var n2 = n - cut2
            var s2 = List[Float32](length=n2, fill=Float32(0.0))
            for i in range(n2):
                s2[i] = ir[cut2 + i]
            self.tier2.load_ir(s2)
        else:
            self.tier2.load_ir(List[Float32]())

    def swap_from(mut self, mut other: NupolaConvolver):
        """RT-safe zero-allocation swap of all 3 tier spectra/FDLs and staging rings."""
        self.tier0.swap_prebaked(
            other.tier0.num_partitions, other.tier0.ir_len,
            other.tier0.ir_re, other.tier0.ir_im, other.tier0.fdl_re, other.tier0.fdl_im,
        )
        self.tier1.swap_prebaked(
            other.tier1.num_partitions, other.tier1.ir_len,
            other.tier1.ir_re, other.tier1.ir_im, other.tier1.fdl_re, other.tier1.fdl_im,
        )
        self.tier2.swap_prebaked(
            other.tier2.num_partitions, other.tier2.ir_len,
            other.tier2.ir_re, other.tier2.ir_im, other.tier2.fdl_re, other.tier2.fdl_im,
        )
        self.ir_len = other.ir_len
        self.block_counter = 0
        for i in range(len(self.t1_in)):
            self.t1_in[i] = Float32(0.0)
            self.t1_out[i] = Float32(0.0)
        for i in range(len(self.t2_in)):
            self.t2_in[i] = Float32(0.0)
            self.t2_out[i] = Float32(0.0)

    def process_block(mut self, input_block: List[Float32], mut output_block: List[Float32]):
        """Processes one `base_block` input frame block with zero RT allocations and zero extra latency."""
        var b = self.base_block
        if len(output_block) < b:
            output_block.resize(b, Float32(0.0))
        if self.ir_len == 0:
            for i in range(b):
                output_block[i] = Float32(0.0)
            return

        # 1. Tier 0 immediate direct/early response [0, 4*B)
        self.tier0.process_block(input_block, output_block)

        var sub1 = self.block_counter & 3
        var sub2 = self.block_counter & 15
        var in_n = min(b, len(input_block))

        # 2. Tier 1 mid response [4*B, 16*B) — amortized FDL MACs across sub-blocks 0..2, FFT/p0/IFFT on sub 3
        if self.tier1.num_partitions > 0:
            var off1 = sub1 * b
            for i in range(b):
                output_block[i] += self.t1_out[off1 + i]
                self.t1_in[off1 + i] = input_block[i] if i < in_n else Float32(0.0)
            var p1_hist = self.tier1.num_partitions - 1
            if sub1 == 0:
                self.tier1.clear_amortized_acc()
            if sub1 < 3 and p1_hist > 0:
                var ps = 1 + (sub1 * p1_hist) // 3
                var pe = 1 + ((sub1 + 1) * p1_hist) // 3
                self.tier1.accum_fdl_range(ps, pe)
            elif sub1 == 3:
                self.tier1.finish_amortized_block(self.t1_in, self.t1_out)

        # 3. Tier 2 long diffuse tail [16*B, end) — amortized FDL MACs across sub-blocks 0..14, FFT/p0/IFFT on sub 15
        if self.tier2.num_partitions > 0:
            var off2 = sub2 * b
            for i in range(b):
                output_block[i] += self.t2_out[off2 + i]
                self.t2_in[off2 + i] = input_block[i] if i < in_n else Float32(0.0)
            var p2_hist = self.tier2.num_partitions - 1
            if sub2 == 0:
                self.tier2.clear_amortized_acc()
            if sub2 < 15 and p2_hist > 0:
                var ps = 1 + (sub2 * p2_hist) // 15
                var pe = 1 + ((sub2 + 1) * p2_hist) // 15
                self.tier2.accum_fdl_range(ps, pe)
            elif sub2 == 15:
                self.tier2.finish_amortized_block(self.t2_in, self.t2_out)

        self.block_counter += 1

    def convolve_signal(mut self, signal: List[Float32], total_out_samples: Int = -1) -> List[Float32]:
        var b = self.base_block
        var out_len = total_out_samples if total_out_samples > 0 else (len(signal) + max(0, self.ir_len - 1))
        var out = List[Float32](length=out_len, fill=Float32(0.0))
        var in_blk = List[Float32](length=b, fill=Float32(0.0))
        var out_blk = List[Float32](length=b, fill=Float32(0.0))
        var pos = 0
        while pos < out_len:
            for k in range(b):
                var idx = pos + k
                in_blk[k] = signal[idx] if idx < len(signal) else Float32(0.0)
            self.process_block(in_blk, out_blk)
            var copy_n = min(b, out_len - pos)
            for k in range(copy_n):
                out[pos + k] = out_blk[k]
            pos += b
        return out^


struct PrebakedNupolaIr(Copyable, Movable):
    """Off-RT precomputed stereo 3-tier NUPOLA IR for lock-free RT handoff (supports 1-4+ s IRs)."""
    var base_block: Int
    var wet_mix: Float32
    var left: NupolaConvolver
    var right: NupolaConvolver

    def __init__(out self, base_block: Int = 256, wet_mix: Float32 = 0.25):
        self.base_block = base_block
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.left = NupolaConvolver(base_block)
        self.right = NupolaConvolver(base_block)

    @staticmethod
    def bake(
        ir_l: List[Float32],
        ir_r: List[Float32],
        base_block: Int = 256,
        wet_mix: Float32 = 0.25,
    ) -> Self:
        var out = Self(base_block, wet_mix)
        out.left.load_ir(ir_l)
        out.right.load_ir(ir_r)
        return out^


struct StereoNupolaConvolver(Copyable, Movable):
    """Stereo 3-tier NUPOLA FFT convolver with pre-allocated scratch buffers (zero RT allocs)."""
    var left: NupolaConvolver
    var right: NupolaConvolver
    var wet_mix: Float32
    var scratch_in_l: List[Float32]
    var scratch_in_r: List[Float32]
    var scratch_wet_l: List[Float32]
    var scratch_wet_r: List[Float32]

    def __init__(out self, base_block: Int = 256, wet_mix: Float32 = 0.35):
        self.left = NupolaConvolver(base_block)
        self.right = NupolaConvolver(base_block)
        var b = self.left.base_block
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.scratch_in_l = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_in_r = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_wet_l = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_wet_r = List[Float32](length=b, fill=Float32(0.0))

    @always_inline
    def has_ir(self) -> Bool:
        return self.left.has_ir() or self.right.has_ir()

    def load_stereo_ir(mut self, ir_l: List[Float32], ir_r: List[Float32]):
        self.left.load_ir(ir_l)
        self.right.load_ir(ir_r)

    def swap_prebaked_ir(mut self, mut pre: PrebakedNupolaIr):
        self.left.swap_from(pre.left)
        self.right.swap_from(pre.right)
        self.wet_mix = pre.wet_mix

    def process_wet_block(mut self, in_lr: List[Float32], mut wet_lr: List[Float32]):
        var b = self.left.base_block
        var frames = min(b, len(in_lr) // 2)
        for i in range(frames):
            self.scratch_in_l[i] = in_lr[i * 2 + 0]
            self.scratch_in_r[i] = in_lr[i * 2 + 1]
        for i in range(frames, b):
            self.scratch_in_l[i] = Float32(0.0)
            self.scratch_in_r[i] = Float32(0.0)
        self.left.process_block(self.scratch_in_l, self.scratch_wet_l)
        self.right.process_block(self.scratch_in_r, self.scratch_wet_r)
        if len(wet_lr) < b * 2:
            wet_lr.resize(b * 2, Float32(0.0))
        for i in range(b):
            wet_lr[i * 2 + 0] = self.scratch_wet_l[i]
            wet_lr[i * 2 + 1] = self.scratch_wet_r[i]

    def process_interleaved_block(mut self, in_lr: List[Float32], mut out_lr: List[Float32]):
        var b = self.left.base_block
        var frames = min(b, len(in_lr) // 2)
        for i in range(frames):
            self.scratch_in_l[i] = in_lr[i * 2 + 0]
            self.scratch_in_r[i] = in_lr[i * 2 + 1]
        for i in range(frames, b):
            self.scratch_in_l[i] = Float32(0.0)
            self.scratch_in_r[i] = Float32(0.0)
        self.left.process_block(self.scratch_in_l, self.scratch_wet_l)
        self.right.process_block(self.scratch_in_r, self.scratch_wet_r)
        if len(out_lr) < b * 2:
            out_lr.resize(b * 2, Float32(0.0))
        var dry = Float32(1.0) - self.wet_mix
        for i in range(b):
            out_lr[i * 2 + 0] = self.scratch_in_l[i] * dry + self.scratch_wet_l[i] * self.wet_mix
            out_lr[i * 2 + 1] = self.scratch_in_r[i] * dry + self.scratch_wet_r[i] * self.wet_mix


struct PrebakedFoaNupolaIr(Copyable, Movable):
    """Off-RT precomputed 4-channel ACN/SN3D FOA 3-tier NUPOLA IR for lock-free RT handoff."""
    var base_block: Int
    var wet_mix: Float32
    var conv_w: NupolaConvolver
    var conv_y: NupolaConvolver
    var conv_z: NupolaConvolver
    var conv_x: NupolaConvolver

    def __init__(out self, base_block: Int = 256, wet_mix: Float32 = 0.25):
        self.base_block = base_block
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.conv_w = NupolaConvolver(base_block)
        self.conv_y = NupolaConvolver(base_block)
        self.conv_z = NupolaConvolver(base_block)
        self.conv_x = NupolaConvolver(base_block)

    @staticmethod
    def bake(
        ir_w: List[Float32],
        ir_y: List[Float32],
        ir_z: List[Float32],
        ir_x: List[Float32],
        base_block: Int = 256,
        wet_mix: Float32 = 0.25,
    ) -> Self:
        var out = Self(base_block, wet_mix)
        out.conv_w.load_ir(ir_w)
        out.conv_y.load_ir(ir_y)
        out.conv_z.load_ir(ir_z)
        out.conv_x.load_ir(ir_x)
        return out^


struct FoaNupolaConvolver(Copyable, Movable):
    """4-channel ACN/SN3D FOA spatial reverb convolver using 3-tier NUPOLA (1-4 s spatial IRs)."""
    var conv_w: NupolaConvolver
    var conv_y: NupolaConvolver
    var conv_z: NupolaConvolver
    var conv_x: NupolaConvolver
    var scratch_in: List[Float32]
    var scratch_out_w: List[Float32]
    var scratch_out_y: List[Float32]
    var scratch_out_z: List[Float32]
    var scratch_out_x: List[Float32]

    def __init__(out self, base_block: Int = 256):
        self.conv_w = NupolaConvolver(base_block)
        self.conv_y = NupolaConvolver(base_block)
        self.conv_z = NupolaConvolver(base_block)
        self.conv_x = NupolaConvolver(base_block)
        var b = self.conv_w.base_block
        self.scratch_in = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_out_w = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_out_y = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_out_z = List[Float32](length=b, fill=Float32(0.0))
        self.scratch_out_x = List[Float32](length=b, fill=Float32(0.0))

    @always_inline
    def has_ir(self) -> Bool:
        return self.conv_w.has_ir() or self.conv_y.has_ir() or self.conv_z.has_ir() or self.conv_x.has_ir()

    def load_foa_ir(
        mut self,
        ir_w: List[Float32],
        ir_y: List[Float32],
        ir_z: List[Float32],
        ir_x: List[Float32],
    ):
        self.conv_w.load_ir(ir_w)
        self.conv_y.load_ir(ir_y)
        self.conv_z.load_ir(ir_z)
        self.conv_x.load_ir(ir_x)

    def swap_prebaked_ir(mut self, mut pre: PrebakedFoaNupolaIr):
        """Zero-allocation RT-safe swap of all 4 FOA NUPOLA convolver partition sets."""
        self.conv_w.swap_from(pre.conv_w)
        self.conv_y.swap_from(pre.conv_y)
        self.conv_z.swap_from(pre.conv_z)
        self.conv_x.swap_from(pre.conv_x)

    def process_block(
        mut self,
        in_w: List[Float32],
        in_y: List[Float32],
        in_z: List[Float32],
        in_x: List[Float32],
        mut out_w: List[Float32],
        mut out_y: List[Float32],
        mut out_z: List[Float32],
        mut out_x: List[Float32],
    ):
        """Convolves 4 planar FOA channels `(W, Y, Z, X)` through 4 amortized NUPOLA convolvers."""
        self.conv_w.process_block(in_w, out_w)
        self.conv_y.process_block(in_y, out_y)
        self.conv_z.process_block(in_z, out_z)
        self.conv_x.process_block(in_x, out_x)

    def process_mono_to_foa_block(mut self, mono_in: List[Float32], mut out_foa_interleaved: List[Float32]):
        """Convolves one mono `base_block` into a 4-channel interleaved ACN/SN3D FOA block."""
        var b = self.conv_w.base_block
        var n = min(b, len(mono_in))
        for i in range(n):
            self.scratch_in[i] = mono_in[i]
        for i in range(n, b):
            self.scratch_in[i] = Float32(0.0)
        self.conv_w.process_block(self.scratch_in, self.scratch_out_w)
        self.conv_y.process_block(self.scratch_in, self.scratch_out_y)
        self.conv_z.process_block(self.scratch_in, self.scratch_out_z)
        self.conv_x.process_block(self.scratch_in, self.scratch_out_x)
        if len(out_foa_interleaved) < b * 4:
            out_foa_interleaved.resize(b * 4, Float32(0.0))
        for i in range(b):
            out_foa_interleaved[i * 4 + 0] = self.scratch_out_w[i]
            out_foa_interleaved[i * 4 + 1] = self.scratch_out_y[i]
            out_foa_interleaved[i * 4 + 2] = self.scratch_out_z[i]
            out_foa_interleaved[i * 4 + 3] = self.scratch_out_x[i]


struct CrossfadingFoaConvolver(Movable):
    """Dual-slot equal-power crossfading 4-channel ACN/SN3D FOA 3-tier NUPOLA convolver (`#056`).
    Installs incoming `PrebakedFoaNupolaIr` into the inactive slot and crossfades smoothly over
    1 quantum (`xfade_len = base_block` by default) with zero RT-thread allocations or clicks."""
    var base_block: Int
    var slot_a: FoaNupolaConvolver
    var slot_b: FoaNupolaConvolver
    var active_slot: Int
    var xfade_active: Bool
    var xfade_pos: Int
    var xfade_len: Int
    var wet_mix: Float32
    var tmp_a_w: List[Float32]
    var tmp_a_y: List[Float32]
    var tmp_a_z: List[Float32]
    var tmp_a_x: List[Float32]
    var tmp_b_w: List[Float32]
    var tmp_b_y: List[Float32]
    var tmp_b_z: List[Float32]
    var tmp_b_x: List[Float32]

    def __init__(out self, base_block: Int = 256, wet_mix: Float32 = 0.25, xfade_samples: Int = 256):
        self.slot_a = FoaNupolaConvolver(base_block)
        self.slot_b = FoaNupolaConvolver(base_block)
        var b = self.slot_a.conv_w.base_block
        self.base_block = b
        self.active_slot = 0
        self.xfade_active = False
        self.xfade_pos = 0
        self.xfade_len = max(b, xfade_samples)
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), wet_mix))
        self.tmp_a_w = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_a_y = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_a_z = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_a_x = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_b_w = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_b_y = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_b_z = List[Float32](length=b, fill=Float32(0.0))
        self.tmp_b_x = List[Float32](length=b, fill=Float32(0.0))

    @always_inline
    def has_ir(self) -> Bool:
        return self.slot_a.has_ir() or self.slot_b.has_ir()

    def load_foa_ir(
        mut self,
        ir_w: List[Float32],
        ir_y: List[Float32],
        ir_z: List[Float32],
        ir_x: List[Float32],
    ):
        """Loads a new 4-channel FOA IR into the inactive slot and begins a click-free equal-power crossfade."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        if target == 0:
            self.slot_a.load_foa_ir(ir_w, ir_y, ir_z, ir_x)
        else:
            self.slot_b.load_foa_ir(ir_w, ir_y, ir_z, ir_x)
        self.active_slot = target
        self.xfade_active = had_active
        self.xfade_pos = 0

    def swap_prebaked_ir(mut self, mut pre: PrebakedFoaNupolaIr):
        """Zero-allocation RT-safe swap into the inactive slot with equal-power crossfade."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        self.wet_mix = pre.wet_mix
        if target == 0:
            self.slot_a.swap_prebaked_ir(pre)
        else:
            self.slot_b.swap_prebaked_ir(pre)
        self.active_slot = target
        self.xfade_active = had_active
        self.xfade_pos = 0

    def process_block(
        mut self,
        in_w: List[Float32],
        in_y: List[Float32],
        in_z: List[Float32],
        in_x: List[Float32],
        mut out_w: List[Float32],
        mut out_y: List[Float32],
        mut out_z: List[Float32],
        mut out_x: List[Float32],
    ):
        """Processes one `base_block` of 4-channel FOA `(W, Y, Z, X)` with click-free equal-power crossfade."""
        var b = self.base_block
        if len(out_w) < b:
            out_w.resize(b, Float32(0.0))
        if len(out_y) < b:
            out_y.resize(b, Float32(0.0))
        if len(out_z) < b:
            out_z.resize(b, Float32(0.0))
        if len(out_x) < b:
            out_x.resize(b, Float32(0.0))
        if not self.has_ir():
            for i in range(b):
                out_w[i] = Float32(0.0)
                out_y[i] = Float32(0.0)
                out_z[i] = Float32(0.0)
                out_x[i] = Float32(0.0)
            return
        if not self.xfade_active:
            if self.active_slot == 0:
                self.slot_a.process_block(in_w, in_y, in_z, in_x, out_w, out_y, out_z, out_x)
            else:
                self.slot_b.process_block(in_w, in_y, in_z, in_x, out_w, out_y, out_z, out_x)
            return

        # Dual-slot equal-power crossfade from outgoing slot -> newly installed active_slot
        self.slot_a.process_block(in_w, in_y, in_z, in_x, self.tmp_a_w, self.tmp_a_y, self.tmp_a_z, self.tmp_a_x)
        self.slot_b.process_block(in_w, in_y, in_z, in_x, self.tmp_b_w, self.tmp_b_y, self.tmp_b_z, self.tmp_b_x)
        var inv_len = Float32(1.0) / Float32(max(1, self.xfade_len))
        var half_pi = Float32(DSP_PI) * Float32(0.5)
        for i in range(b):
            var t = min(Float32(1.0), Float32(self.xfade_pos) * inv_len)
            var g_new = sin(t * half_pi)
            var g_old = cos(t * half_pi)
            if self.active_slot == 0:
                out_w[i] = self.tmp_b_w[i] * g_old + self.tmp_a_w[i] * g_new
                out_y[i] = self.tmp_b_y[i] * g_old + self.tmp_a_y[i] * g_new
                out_z[i] = self.tmp_b_z[i] * g_old + self.tmp_a_z[i] * g_new
                out_x[i] = self.tmp_b_x[i] * g_old + self.tmp_a_x[i] * g_new
            else:
                out_w[i] = self.tmp_a_w[i] * g_old + self.tmp_b_w[i] * g_new
                out_y[i] = self.tmp_a_y[i] * g_old + self.tmp_b_y[i] * g_new
                out_z[i] = self.tmp_a_z[i] * g_old + self.tmp_b_z[i] * g_new
                out_x[i] = self.tmp_a_x[i] * g_old + self.tmp_b_x[i] * g_new
            self.xfade_pos += 1
            if self.xfade_pos >= self.xfade_len:
                self.xfade_active = False


def synthesize_multiband_room_ir(
    acoustics: MultiBandRoomAcoustics,
    sample_rate: Float32 = 48000.0,
    max_len_samples: Int = 192000,
    seed: Int = 9001,
) -> Tuple[List[Float32], List[Float32]]:
    """Synthesizes a full-length (1-4 s) stereo room IR directly from `MultiBandRoomAcoustics`
    (geometry-coupled directional early reflections + 3-band low/mid/high decaying diffuse tail)."""
    var sr = max(Float32(8000.0), sample_rate if isfinite(sample_rate) else Float32(48000.0))
    var rt_lo = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_low))
    var rt_mid = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_mid))
    var rt_hi = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_high))
    var rt_max = max(rt_lo, max(rt_mid, rt_hi))
    var n = max(256, min(max_len_samples, Int(sr * min(Float32(4.0), max(Float32(0.25), rt_max)))))
    var ir_l = List[Float32](length=n, fill=Float32(0.0))
    var ir_r = List[Float32](length=n, fill=Float32(0.0))
    var rng = DetRng(UInt64(seed if seed != 0 else 9001))

    # Pure wet reverb IR: NO `ir[0]` direct-path spike (dry direct path is already rendered by emitters)

    # Geometry-coupled directional early reflections (equal-power stereo pan from arrival X)
    var n_er = len(acoustics.early_reflections)
    for k in range(n_er):
        var er = acoustics.early_reflections[k]
        var idx = Int(er.delay_sec * sr)
        if idx > 0 and idx < n:
            var pan = max(Float32(-1.0), min(Float32(1.0), er.direction.x))
            var ang = (pan + Float32(1.0)) * Float32(0.25) * Float32(DSP_PI)
            var gl = cos(ang)
            var gr = sin(ang)
            var avg_g = (er.gain_low + er.gain_mid + er.gain_high) * Float32(0.33333334)
            var sign = Float32(1.0) if (k & 1) == 0 else Float32(-1.0)
            ir_l[idx] += avg_g * gl * sign * Float32(0.45)
            ir_r[idx] += avg_g * gr * sign * Float32(0.45)

    # 3-band split diffuse tail: low (<350 Hz), mid (350-2600 Hz), high (>2600 Hz)
    var dec_lo = Float32(6.907755) / (rt_lo * sr)
    var dec_mid = Float32(6.907755) / (rt_mid * sr)
    var dec_hi = Float32(6.907755) / (rt_hi * sr)
    var svf_lo_l = CytomicSVF(350.0, 0.707, sr)
    var svf_hi_l = CytomicSVF(2600.0, 0.707, sr)
    var svf_lo_r = CytomicSVF(350.0, 0.707, sr)
    var svf_hi_r = CytomicSVF(2600.0, 0.707, sr)

    var start_tail = max(1, min(n - 1, Int(sr * Float32(0.012))))
    var diffuse_scale = Float32(0.16) + acoustics.mean_scattering * Float32(0.10)
    for i in range(start_tail, n):
        var dt = Float32(i - start_tail)
        var e_lo = exp(-dec_lo * dt)
        var e_mid = exp(-dec_mid * dt)
        var e_hi = exp(-dec_hi * dt)
        var wl = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var wr = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var lo_l = svf_lo_l.process(wl)
        _ = svf_hi_l.process(wl - lo_l)
        var mid_l = svf_hi_l.lp
        var hi_l = svf_hi_l.hp

        var lo_r = svf_lo_r.process(wr)
        _ = svf_hi_r.process(wr - lo_r)
        var mid_r = svf_hi_r.lp
        var hi_r = svf_hi_r.hp

        ir_l[i] += (lo_l * e_lo + mid_l * e_mid + hi_l * e_hi) * diffuse_scale
        ir_r[i] += (lo_r * e_lo + mid_r * e_mid + hi_r * e_hi) * diffuse_scale

    return (ir_l^, ir_r^)


def synthesize_multiband_foa_ir(
    acoustics: MultiBandRoomAcoustics,
    sample_rate: Float32 = 48000.0,
    max_len_samples: Int = 192000,
    seed: Int = 9001,
) -> Tuple[List[Float32], List[Float32], List[Float32], List[Float32]]:
    """Synthesizes a 4-channel ACN/SN3D FOA room IR `(W, Y, Z, X)` from `MultiBandRoomAcoustics`."""
    var sr = max(Float32(8000.0), sample_rate if isfinite(sample_rate) else Float32(48000.0))
    var rt_lo = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_low))
    var rt_mid = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_mid))
    var rt_hi = max(Float32(0.08), min(Float32(4.0), acoustics.rt60_high))
    var rt_max = max(rt_lo, max(rt_mid, rt_hi))
    var n = max(256, min(max_len_samples, Int(sr * min(Float32(4.0), max(Float32(0.25), rt_max)))))
    var ir_w = List[Float32](length=n, fill=Float32(0.0))
    var ir_y = List[Float32](length=n, fill=Float32(0.0))
    var ir_z = List[Float32](length=n, fill=Float32(0.0))
    var ir_x = List[Float32](length=n, fill=Float32(0.0))
    var rng = DetRng(UInt64(seed if seed != 0 else 9001))

    # Pure wet FOA IR: NO `ir_w[0]` direct-path spike (dry emitters feed FOA directly)
    for k in range(len(acoustics.early_reflections)):
        var er = acoustics.early_reflections[k]
        var idx = Int(er.delay_sec * sr)
        if idx > 0 and idx < n:
            var d = er.direction.normalized()
            var avg_g = (er.gain_low + er.gain_mid + er.gain_high) * Float32(0.33333334) * Float32(0.45)
            ir_w[idx] += avg_g
            ir_y[idx] += avg_g * (-d.x)
            ir_z[idx] += avg_g * d.y
            ir_x[idx] += avg_g * (-d.z)

    # 3-band `CytomicSVF` split FOA diffuse tail: low (<350 Hz), mid (350-2600 Hz), high (>2600 Hz)
    var dec_lo = Float32(6.907755) / (rt_lo * sr)
    var dec_mid = Float32(6.907755) / (rt_mid * sr)
    var dec_hi = Float32(6.907755) / (rt_hi * sr)
    var svf_lo_w = CytomicSVF(350.0, 0.707, sr); var svf_hi_w = CytomicSVF(2600.0, 0.707, sr)
    var svf_lo_y = CytomicSVF(350.0, 0.707, sr); var svf_hi_y = CytomicSVF(2600.0, 0.707, sr)
    var svf_lo_z = CytomicSVF(350.0, 0.707, sr); var svf_hi_z = CytomicSVF(2600.0, 0.707, sr)
    var svf_lo_x = CytomicSVF(350.0, 0.707, sr); var svf_hi_x = CytomicSVF(2600.0, 0.707, sr)

    var start_tail = max(1, min(n - 1, Int(sr * Float32(0.014))))
    var scale = Float32(0.14) + acoustics.mean_scattering * Float32(0.08)
    for i in range(start_tail, n):
        var dt = Float32(i - start_tail)
        var e_lo = exp(-dec_lo * dt)
        var e_mid = exp(-dec_mid * dt)
        var e_hi = exp(-dec_hi * dt)

        var nw = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var lo_w = svf_lo_w.process(nw); _ = svf_hi_w.process(nw - lo_w)
        ir_w[i] += (lo_w * e_lo + svf_hi_w.lp * e_mid + svf_hi_w.hp * e_hi) * scale

        var ny = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var lo_y = svf_lo_y.process(ny); _ = svf_hi_y.process(ny - lo_y)
        ir_y[i] += (lo_y * e_lo + svf_hi_y.lp * e_mid + svf_hi_y.hp * e_hi) * scale * Float32(0.577)

        var nz = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var lo_z = svf_lo_z.process(nz); _ = svf_hi_z.process(nz - lo_z)
        ir_z[i] += (lo_z * e_lo + svf_hi_z.lp * e_mid + svf_hi_z.hp * e_hi) * scale * Float32(0.577)

        var nx = rng.next_f32() * Float32(2.0) - Float32(1.0)
        var lo_x = svf_lo_x.process(nx); _ = svf_hi_x.process(nx - lo_x)
        ir_x[i] += (lo_x * e_lo + svf_hi_x.lp * e_mid + svf_hi_x.hp * e_hi) * scale * Float32(0.577)
    return (ir_w^, ir_y^, ir_z^, ir_x^)

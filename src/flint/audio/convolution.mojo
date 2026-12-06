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
from flint.platform.dsp import DSP_PI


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
        if is_power_of_two(block_size) and block_size >= 16 and block_size <= 4096:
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
    """Dual-slot equal-power crossfading UPOLA convolver with zero RT-thread allocations."""
    var block_size: Int
    var slot_a: StereoPartitionedConvolver
    var slot_b: StereoPartitionedConvolver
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
        return self.slot_a.has_ir() or self.slot_b.has_ir()

    def load_stereo_ir(mut self, ir_l: List[Float32], ir_r: List[Float32]):
        """Loads a new IR into the inactive slot and begins a click-free equal-power crossfade."""
        var had_active = self.has_ir()
        var target = 1 - self.active_slot if had_active else self.active_slot
        if target == 0:
            self.slot_a.load_stereo_ir(ir_l, ir_r)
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
            self.slot_a.swap_prebaked_ir(pre)
        else:
            self.slot_b.swap_prebaked_ir(pre)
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
                self.slot_a.process_wet_block(self.stage_in_lr, self.stage_out_lr)
            else:
                self.slot_b.process_wet_block(self.stage_in_lr, self.stage_out_lr)
            return

        # Dual-slot equal-power crossfade from old slot -> new active_slot
        self.slot_a.process_wet_block(self.stage_in_lr, self.tmp_a_lr)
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

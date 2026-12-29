# Inserted only in the benchmark's private copy of Flint's ARM64 emitter.
# The driver restricts it to the captured leaf function (no calls, no parameters).
# d0,d1 are emitter scratch. d8..15 are callee-saved and are never touched.
struct _ProfileStack:
    var mode: Int
    var cached: Int
    var ints: Int

    def __init__(out self, mode: Int):
        self.mode = mode
        self.cached = 0
        self.ints = 0

    def flush(mut self, mut e: Arm64Emitter):
        for i in range(self.ints):
            _emit_push_x(e, UInt32(3 + i))
        self.ints = 0
        for i in range(self.cached):
            self.store_top(e, UInt32(24 + i))
        self.cached = 0

    def store_top(self, mut e: Arm64Emitter, reg: UInt32):
        # str Dreg, [x24], #8
        e.emit(UInt32(0xFC008400) | (_R24 << 5) | reg)

    def pop(mut self, mut e: Arm64Emitter, scratch: UInt32) -> UInt32:
        if self.cached > 0:
            self.cached -= 1
            return UInt32(24 + self.cached)
        # ldr Dscratch, [x24, #-8]!
        e.emit(UInt32(0xFC5F8C00) | (_R24 << 5) | scratch)
        return scratch

    def reserve(mut self, mut e: Arm64Emitter) -> UInt32:
        if self.mode == 1:
            return 0
        if self.cached == 8:
            self.flush(e)
        self.cached += 1
        return UInt32(23 + self.cached)

    def local_reg(self, idx: Int) -> UInt32:
        # Probe a simple fixed assignment for this leaf's first 14 FP locals.
        if self.mode >= 4:
            if idx >= 4 and idx < 10:
                return UInt32(idx - 2)
            if idx >= 10 and idx < 18:
                return UInt32(idx + 6)
        return 0

    def int_reg(self, idx: Int) -> UInt32:
        # Only the ten i32 locals in this particular leaf. Keep x9, x12 and
        # x13 free for the emitter's own temporary values.
        if idx < 4:
            return UInt32(5 + idx)
        if idx < 24:
            return UInt32(idx - 12)
        return UInt32(idx - 10)

    def int_pop(mut self, mut e: Arm64Emitter, scratch: UInt32) -> UInt32:
        if self.ints > 0:
            self.ints -= 1
            return UInt32(3 + self.ints)
        _emit_pop_x(e, scratch)
        return scratch

    def int_slot(mut self, mut e: Arm64Emitter) -> UInt32:
        if self.ints == 2:
            self.flush(e)
        self.ints += 1
        return UInt32(2 + self.ints)

    def lower(
        mut self, mut e: Arm64Emitter, op: UInt8, code: List[UInt8], mut pc: Int,
        local_types: List[UInt8], mut depth: Int, trap_exit: Int,
    ) -> Bool:
        if self.mode >= 5:
            if op == 0x41:
                var value = UInt32(jit_read_i32_leb(code, pc))
                var dst = self.int_slot(e)
                e.mov_imm32(dst, value)
                depth += 1
                return True
            if op == 0x6A or op == 0x47 or op == 0x48 or op == 0x46:
                var rhs = self.int_pop(e, _R1)
                var lhs = self.int_pop(e, _R0)
                var dst = self.int_slot(e)
                if op == 0x6A:
                    e.add_w(dst, lhs, rhs)
                else:
                    e.cmp_w(lhs, rhs)
                    var cond = COND_LT if op == 0x48 else (COND_NE if op == 0x47 else COND_EQ)
                    e.cset_w(dst, cond)
                depth -= 1
                return True
        if self.mode >= 6 and op == 0x63 and code[pc] == 0x45:
            # f64.lt followed by i32.eqz. PL includes unordered comparisons.
            var rhs = self.pop(e, 1)
            var lhs = self.pop(e, 0)
            e.fcmp(True, lhs, rhs)
            var dst = self.int_slot(e)
            e.cset_w(dst, COND_PL)
            depth -= 1
            pc += 1
            return True
        if op == 0x99 or op == 0x9A or op == 0xA0 or op == 0xA2:
            var binary = op == 0xA0 or op == 0xA2
            var rhs = UInt32(0)
            if binary:
                rhs = self.pop(e, 1)
                depth -= 1
            var lhs = self.pop(e, 0)
            var dst = self.reserve(e)
            if binary:
                var base = UInt32(0x1E202800) if op == 0xA0 else UInt32(0x1E200800)
                e.fp_bin(base, True, dst, lhs, rhs)
            else:
                var base = UInt32(0x1E20C000) if op == 0x99 else UInt32(0x1E214000)
                e.fp_un(base, True, dst, lhs)
            if self.mode == 1:
                self.store_top(e, dst)
            return True
        if self.mode < 2:
            return False
        if op == 0x44:
            var bits = jit_read_u64_le(code, pc)
            var dst = self.reserve(e)
            e.mov_imm64(_R0, bits)
            e.fmov_d_from_x(dst, _R0)
            depth += 1
            return True
        if op < 0x20 or op > 0x22:
            return False
        var cursor = pc
        var idx = Int(jit_read_u32_leb(code, cursor))
        if idx >= len(local_types):
            return False
        if self.mode >= 3 and op == 0x20 and cursor < len(code) and code[cursor] == 0x2B:
            # Fuse i32 local.get + f64.load, retaining Flint's widened check.
            pc = cursor + 1
            _ = jit_read_u32_leb(code, pc)
            var off = jit_read_u32_leb(code, pc)
            var dst = self.reserve(e)
            if self.mode >= 5:
                e.mov_w(_R0, self.int_reg(idx))
            else:
                e.ldr_x(_R0, _R23, idx * 8)
            _emit_mem_addr_checked(e, off, 8, trap_exit)
            e.emit(UInt32(0xFD400000) | dst)  # ldr Ddst, [x0]
            depth += 1
            return True
        if self.mode >= 5 and local_types[idx] == WASM_VT_I32:
            pc = cursor
            var local = self.int_reg(idx)
            if op == 0x20:
                var dst = self.int_slot(e)
                e.mov_w(dst, local)
                depth += 1
            else:
                var src = self.int_pop(e, _R0)
                e.mov_w(local, src)
                if op == 0x22:
                    var dst = self.int_slot(e)
                    if dst != src:
                        e.mov_w(dst, src)
                else:
                    depth -= 1
            return True
        if local_types[idx] != WASM_VT_F64:
            return False
        pc = cursor
        var reg = self.local_reg(idx)
        var addr = (UInt32(idx) << 10) | (_R23 << 5)
        if op == 0x20:
            var dst = self.reserve(e)
            if reg != 0:
                e.fp_un(UInt32(0x1E204000), True, dst, reg)
            else:
                e.emit(UInt32(0xFD400000) | addr | dst)
            depth += 1
        else:
            var src = self.pop(e, 0)
            if reg != 0:
                e.fp_un(UInt32(0x1E204000), True, reg, src)
            else:
                e.emit(UInt32(0xFD000000) | addr | src)
            if op == 0x22:
                var dst = self.reserve(e)
                if dst != src:
                    e.fp_un(UInt32(0x1E204000), True, dst, src)
            else:
                depth -= 1
        return True

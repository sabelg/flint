"""Freestanding Pure-Mojo `wasm32` Shared Linear-Memory Arena Allocator (`flint.wasm.arena_alloc`).

Provides a deterministic, zero-syscall bump + coalescing free-list allocator designed to
manage a single shared `WebAssembly.Memory` (`--import-memory`) across `world_runtime.wasm`
and `pcg_runtime.wasm` so `flint_world_attach_pcg(world_ptr, pcg_ptr)` operates over one
unified address space without cross-module memory copies.
"""


comptime WASM_ARENA_MAX_BLOCKS: Int = 128
comptime WASM_ARENA_ALIGN: Int = 64
comptime WASM_ARENA_MAGIC: UInt32 = 0x464C4152  # "FLAR"


@always_inline
def _align_up(val: Int, align: Int = WASM_ARENA_ALIGN) -> Int:
    var mask = align - 1
    return (val + mask) & ~mask


@fieldwise_init
struct WasmArenaBlock(Copyable, Movable, ImplicitlyCopyable):
    var offset: Int32
    var size: Int32
    var in_use: UInt8
    var tag: UInt8
    var _pad0: UInt8
    var _pad1: UInt8

    def __init__(out self):
        self.offset = 0
        self.size = 0
        self.in_use = 0
        self.tag = 0
        self._pad0 = 0
        self._pad1 = 0


struct WasmSharedArena(Copyable, Movable):
    """Fixed-header bump + coalescing free-list allocator over a contiguous linear-memory region."""

    var magic: UInt32
    var base_addr: Int
    var capacity: Int32
    var bump_cursor: Int32
    var block_count: Int32
    var alloc_count: Int32
    var free_count: Int32
    var blocks: Array[WasmArenaBlock, WASM_ARENA_MAX_BLOCKS]

    def __init__(out self):
        self.magic = WASM_ARENA_MAGIC
        self.base_addr = 0
        self.capacity = 0
        self.bump_cursor = 0
        self.block_count = 0
        self.alloc_count = 0
        self.free_count = 0
        self.blocks = Array[WasmArenaBlock, WASM_ARENA_MAX_BLOCKS](fill=WasmArenaBlock())

    def reset(mut self, base_addr: Int, capacity_bytes: Int):
        """Initializes or resets the shared arena over `[base_addr, base_addr + capacity_bytes)`."""
        if base_addr < 0 or capacity_bytes <= 0 or base_addr > Int.MAX - (WASM_ARENA_ALIGN - 1):
            self.magic = WASM_ARENA_MAGIC
            self.base_addr = 0
            self.capacity = 0
            self.bump_cursor = 0
            self.block_count = 0
            self.alloc_count = 0
            self.free_count = 0
            for i in range(WASM_ARENA_MAX_BLOCKS):
                self.blocks[i] = WasmArenaBlock()
            return
        var aligned_base = _align_up(base_addr)
        var delta = aligned_base - base_addr
        var max_headroom = Int.MAX - aligned_base
        var usable = min(0x7FFFFFFF, min(max_headroom, max(0, capacity_bytes - delta)))
        self.magic = WASM_ARENA_MAGIC
        self.base_addr = aligned_base
        self.capacity = Int32(usable)
        self.bump_cursor = 0
        self.block_count = 0
        self.alloc_count = 0
        self.free_count = 0
        for i in range(WASM_ARENA_MAX_BLOCKS):
            self.blocks[i] = WasmArenaBlock()

    def alloc(mut self, size_bytes: Int, align: Int = WASM_ARENA_ALIGN, tag: UInt8 = 0) -> Int:
        """Allocates `size_bytes` with power-of-two `align` via best-fit free-list or bump fallback."""
        if size_bytes <= 0 or self.capacity <= 0 or size_bytes > Int(self.capacity):
            return 0
        var eff_align = WASM_ARENA_ALIGN if align <= 0 else align
        # Validate power-of-two alignment and guard 32-bit overflow before aligning
        if (eff_align & (eff_align - 1)) != 0 or eff_align > 65536:
            return 0
        if size_bytes > 0x7FFFFFFF - (eff_align - 1):
            return 0
        var req = _align_up(size_bytes, eff_align)
        if req <= 0 or req > Int(self.capacity):
            return 0

        # 1. Best-fit search in freed blocks
        var best_idx = -1
        var best_size = Int32(0x7FFFFFFF)
        for i in range(Int(self.block_count)):
            if self.blocks[i].in_use == 0 and self.blocks[i].size >= Int32(req):
                var abs_off = Int(self.base_addr) + Int(self.blocks[i].offset)
                if (abs_off & (eff_align - 1)) == 0 and self.blocks[i].size < best_size:
                    best_size = self.blocks[i].size
                    best_idx = i

        if best_idx >= 0:
            var blk_off = Int(self.blocks[best_idx].offset)
            var rem = Int(self.blocks[best_idx].size) - req
            self.blocks[best_idx].in_use = UInt8(1)
            self.blocks[best_idx].tag = tag
            # Split remainder into a new free block if large enough and slot available
            if rem >= WASM_ARENA_ALIGN and Int(self.block_count) < WASM_ARENA_MAX_BLOCKS:
                self.blocks[best_idx].size = Int32(req)
                var split_idx = Int(self.block_count)
                self.blocks[split_idx] = WasmArenaBlock(
                    Int32(blk_off + req), Int32(rem), UInt8(0), UInt8(0), UInt8(0), UInt8(0)
                )
                self.block_count += 1
            self.alloc_count += 1
            return Int(self.base_addr) + blk_off

        # 2. Bump allocation from end of cursor (fail cleanly if block metadata table is full)
        if Int(self.block_count) >= WASM_ARENA_MAX_BLOCKS:
            return 0
        var cur = Int(self.bump_cursor)
        if cur < 0 or cur > Int(self.capacity):
            return 0
        var abs_cur = Int(self.base_addr) + cur
        var rem_align = abs_cur & (eff_align - 1)
        var pad = 0 if rem_align == 0 else (eff_align - rem_align)
        if cur > 0x7FFFFFFF - pad:
            return 0
        var rel_off = cur + pad
        if rel_off < 0 or rel_off > Int(self.capacity) - req:
            return 0
        var aligned_abs = Int(self.base_addr) + rel_off
        var idx = Int(self.block_count)
        self.blocks[idx] = WasmArenaBlock(
            Int32(rel_off), Int32(req), UInt8(1), tag, UInt8(0), UInt8(0)
        )
        self.block_count += 1
        self.bump_cursor = Int32(rel_off + req)
        self.alloc_count += 1
        return aligned_abs

    def free(mut self, addr: Int) -> Bool:
        """Frees an allocated pointer and coalesces adjacent free blocks."""
        if addr < Int(self.base_addr):
            return False
        var rel_i = addr - Int(self.base_addr)
        if rel_i < 0 or rel_i >= Int(self.capacity):
            return False
        var rel = Int32(rel_i)
        var found = -1
        for i in range(Int(self.block_count)):
            if self.blocks[i].in_use != 0 and self.blocks[i].offset == rel:
                self.blocks[i].in_use = UInt8(0)
                self.blocks[i].tag = UInt8(0)
                self.free_count += 1
                found = i
                break
        if found < 0:
            return False
        self._coalesce()
        return True

    def _coalesce(mut self):
        """Coalesces adjacent freed blocks and reclaims trailing bump space."""
        var merged = True
        while merged:
            merged = False
            var n = Int(self.block_count)
            for i in range(n):
                if self.blocks[i].in_use != 0 or self.blocks[i].size <= 0:
                    continue
                var end_i = self.blocks[i].offset + self.blocks[i].size
                for j in range(n):
                    if i == j or self.blocks[j].in_use != 0 or self.blocks[j].size <= 0:
                        continue
                    if self.blocks[j].offset == end_i:
                        self.blocks[i].size += self.blocks[j].size
                        self.blocks[j].size = 0
                        merged = True
                        break
                if merged:
                    break
        # Compact zero-sized blocks and pull bump_cursor back if tail is free
        var write_i = 0
        for i in range(Int(self.block_count)):
            if self.blocks[i].size > 0:
                if write_i != i:
                    self.blocks[write_i] = self.blocks[i]
                write_i += 1
        self.block_count = Int32(write_i)

        var shrunk = True
        while shrunk:
            shrunk = False
            for i in range(Int(self.block_count)):
                if self.blocks[i].in_use == 0 and (self.blocks[i].offset + self.blocks[i].size) == self.bump_cursor:
                    self.bump_cursor = self.blocks[i].offset
                    var last = Int(self.block_count) - 1
                    if i != last:
                        self.blocks[i] = self.blocks[last]
                    self.block_count -= 1
                    shrunk = True
                    break

    def used_bytes(self) -> Int:
        var total = 0
        for i in range(Int(self.block_count)):
            if self.blocks[i].in_use != 0:
                total += Int(self.blocks[i].size)
        return total

    def free_bytes(self) -> Int:
        return max(0, Int(self.capacity) - self.used_bytes())


@export("flint_arena_size")
def flint_arena_size() abi("C") -> Int32:
    from std.sys import size_of
    return Int32(size_of[WasmSharedArena]())


@export("flint_arena_init")
def flint_arena_init(arena_ptr: Int, base_addr: Int, capacity_bytes: Int32) abi("C") -> Int32:
    if arena_ptr == 0 or capacity_bytes <= 0:
        return Int32(-1)
    var p = Pointer[WasmSharedArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    p[unsafe_offset=0].reset(base_addr, Int(capacity_bytes))
    return Int32(0)


@export("flint_arena_alloc")
def flint_arena_alloc(arena_ptr: Int, size_bytes: Int32, align: Int32) abi("C") -> Int:
    if arena_ptr == 0:
        return 0
    var p = Pointer[WasmSharedArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    return p[unsafe_offset=0].alloc(Int(size_bytes), Int(align))


@export("flint_arena_free")
def flint_arena_free(arena_ptr: Int, addr: Int) abi("C") -> Int32:
    if arena_ptr == 0:
        return Int32(0)
    var p = Pointer[WasmSharedArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    return Int32(1) if p[unsafe_offset=0].free(addr) else Int32(0)


@export("flint_arena_used_bytes")
def flint_arena_used_bytes(arena_ptr: Int) abi("C") -> Int32:
    if arena_ptr == 0:
        return Int32(0)
    var p = Pointer[WasmSharedArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    return Int32(p[unsafe_offset=0].used_bytes())

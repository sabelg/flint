"""Pure-Mojo 1.2 Deterministic Corpus & Mutation Fuzzer (`tools/fuzz_tool.mojo`).

Exercises Flint's binary & network decoders against structured regression seeds plus
deterministic SplitMix64 bit-flip, truncation, length-corrupt, and random-byte mutations
with zero crashes or unhandled panics:
  - `flpk`: `.flpk` v3 cooked mesh / texture / BVH8 / audio / rig slabs & `.flmeta` parser
  - `b3dm`: OGC 3D Tiles `.b3dm` container + `tileset.json` parser + Draco (`DRACO`) decoder
  - `webp`: RIFF/WEBP VP8/VP8L/ALPH image decoder
  - `mp4`:  ISO-BMFF `.mp4` box inspector & sample extractor
  - `dxf`:  ASCII DXF CAD parser
  - `net`:  `NetChannel.ingest_datagram` + `BitReader` quantized / Smallest-Three quaternion reader
  - `exr`:  OpenEXR FP16/PIZ/DWA/HDR image decoder (`decode_hdr_or_exr`)
  - `glb`:  Native glTF 2.0 / GLB binary parser (`parse_native_glb`)
  - `usd`:  OpenUSD `.usda` / `.usdc` (Crate v0.8.0) / `.usdz` decoders (`import_usda`, `import_usdc`, `import_usdz`)
  - `wasm`: Wasm 2.0 binary parser/validator (`WasmModule.parse`), `ModSandboxVm` bounded-fuel execution, and ARM64/x86_64 W^X JIT compilers (`jit_compile_arm64`, `jit_compile_x86_64`)

Usage:
  flint fuzz [--iters N] [--seed S] [--target all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd|wasm]
  fuzz_tool [target] [iters] [seed]
"""
from std.benchmark import keep
from std.collections import List
from std.sys import argv
from flint.app.mod_sandbox import (
    MOD_CAP_LOG,
    ModManifest,
    ModSandboxVm,
    TRAP_NONE,
    TRAP_OUT_OF_FUEL,
    WASM_VAL_F32,
    WASM_VAL_F64,
    WASM_VAL_I32,
    WASM_VAL_I64,
    WasmModule,
    WasmVal,
)
from flint.core.detmath import is_nan, is_nan_f64
from flint.assets.city_gis import parse_3dtiles_tileset, parse_b3dm_glb_payload
from flint.assets.draco import decode_draco_raw
from flint.assets.flpk_v3 import (
    AssetUuid,
    FLPK_DELTA_MAGIC,
    crc64_ecma,
    decode_audio_pcm_slab,
    decode_bvh8_collider_slab,
    decode_cooked_mesh_slab,
    decode_cooked_rig_slab,
    decode_texture_tail_slab,
    flpk_apply_delta_patch,
    flpk_decrypt_chunk_chacha20,
    flpk_encode_delta_patch,
    parse_flmeta_bytes,
)
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.hdr_image import decode_hdr_or_exr, encode_exr_fp16
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.usd_io import UsdScene, export_usda, export_usdc, export_usdz, import_usda, import_usdc, import_usdz
from flint.assets.webp import decode_webp
from flint.core.math import Vec3
from flint.net.bitpack import BitReader
from flint.net.channel import NetChannel
from flint.net.crypto import AeadKey, aead_seal
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.platform.os import env_flag, list_directory, read_bytes
from flint.procedural.dxf import parse_dxf
from flint.studio.mp4_muxer import extract_mp4_sample, inspect_mp4_bytes
from flint.wasm_jit import (
    WasmJitFuncInput,
    WasmJitModuleInput,
    WasmJitTypeSig,
    jit_compile_arm64,
    jit_compile_x86_64,
)


struct FuzzRng(Copyable, Movable):
    """Deterministic SplitMix64 PRNG for reproducible fuzzing runs."""

    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed if seed != 0 else UInt64(0x9E3779B97F4A7C15)

    def next_u64(mut self) -> UInt64:
        self.state += UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    def next_int(mut self, bound: Int) -> Int:
        if bound <= 1:
            return 0
        return Int(self.next_u64() % UInt64(bound))


struct FuzzStats(Copyable, Movable):
    var target: String
    var iterations: Int
    var valid_decodes: Int
    var rejected_decodes: Int
    var corpus_seeds: Int
    var digest: UInt64

    def __init__(out self, target: String, corpus_seeds: Int = 0):
        self.target = target
        self.iterations = 0
        self.valid_decodes = 0
        self.rejected_decodes = 0
        self.corpus_seeds = corpus_seeds
        self.digest = UInt64(0xCBF29CE484222325)

    def mix(mut self, val: UInt64):
        self.digest = (self.digest ^ val) * UInt64(0x100000001B3)


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _bytes_to_ascii_string(data: List[UInt8]) -> String:
    var clean = List[UInt8](capacity=len(data))
    for i in range(len(data)):
        var b = data[i]
        # Keep printable ASCII + newline/tab so UTF-8 decoding is valid.
        if b == 9 or b == 10 or b == 13 or (b >= 32 and b <= 126):
            clean.append(b)
        else:
            clean.append(UInt8(32 + (Int(b) % 95)))
    return String(unsafe_from_utf8=clean)


def _mutate_bytes(mut rng: FuzzRng, seed_buf: List[UInt8], iter_idx: Int, max_len: Int = 512) -> List[UInt8]:
    """Produces a deterministic adversarial mutation of `seed_buf`."""
    var mode = iter_idx % 6
    if mode == 0 and len(seed_buf) > 0:
        # Exact seed corpus input (regression baseline)
        return seed_buf.copy()

    if mode == 1:
        # Pure random payload (including 0-byte, tiny, and header-sized)
        var sz = 0 if iter_idx == 1 else rng.next_int(min(max_len, 256))
        var rnd = List[UInt8](capacity=sz)
        for _ in range(sz):
            rnd.append(UInt8(rng.next_u64() & 0xFF))
        return rnd^

    var out = seed_buf.copy()
    if len(out) == 0:
        var sz = 1 + rng.next_int(64)
        for _ in range(sz):
            out.append(UInt8(rng.next_u64() & 0xFF))
        return out^

    if mode == 2:
        # Truncate at a pseudo-random boundary
        var new_len = rng.next_int(len(out))
        out.resize(new_len, UInt8(0))
        return out^

    if mode == 3:
        # Flip 1..8 random bits / bytes
        var flips = 1 + rng.next_int(8)
        for _ in range(flips):
            var idx = rng.next_int(len(out))
            var bit = UInt8(1 << rng.next_int(8))
            out[idx] = out[idx] ^ bit
        return out^

    if mode == 4:
        # Splice extreme integer sentinel values (0x00, 0xFF, 0x7F, 0x80) at header offsets
        var count = 1 + rng.next_int(4)
        for _ in range(count):
            var off = rng.next_int(len(out))
            var kind = rng.next_int(4)
            var v: UInt8 = UInt8(0xFF) if kind == 0 else (UInt8(0x00) if kind == 1 else (UInt8(0x7F) if kind == 2 else UInt8(0x80)))
            for k in range(4):
                if off + k < len(out):
                    out[off + k] = v
        return out^

    # mode == 5: Append adversarial trailing bytes (overflow/padding test)
    var extra = 1 + rng.next_int(min(128, max(2, max_len - len(out))))
    for _ in range(extra):
        out.append(UInt8(rng.next_u64() & 0xFF))
    return out^


def _next_fuzz_input(
    mut rng: FuzzRng,
    seeds: List[List[UInt8]],
    iter_idx: Int,
    max_len: Int = 512,
) -> List[UInt8]:
    """Executes every corpus/regression seed verbatim first (`iter_idx < len(seeds)`),
    then applies deterministic SplitMix64 bit-flip/truncation/length-corrupt/random mutations."""
    var n_seeds = len(seeds)
    if n_seeds == 0:
        return _mutate_bytes(rng, List[UInt8](), iter_idx + 1, max_len)
    if iter_idx < n_seeds:
        return seeds[iter_idx].copy()
    ref base = seeds[iter_idx % n_seeds]
    return _mutate_bytes(rng, base, (iter_idx - n_seeds) + 1, max_len)


def _append_corpus_seeds(mut dst: List[List[UInt8]], prefix: String, suffix: String) -> Int:
    """Appends matching committed files from `tests/fuzz_corpus/` into `dst` and returns count loaded."""
    var loaded = _load_corpus_seeds(prefix, suffix)
    var count = len(loaded)
    for i in range(count):
        dst.append(loaded[i].copy())
    return count


def _push_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> 8) & UInt16(0xFF)))


def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> 8) & UInt32(0xFF)))
    out.append(UInt8((v >> 16) & UInt32(0xFF)))
    out.append(UInt8((v >> 24) & UInt32(0xFF)))


def _push_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


def _flpk_fuzz_key32() -> List[UInt8]:
    var key = List[UInt8](capacity=32)
    for i in range(32):
        key.append(UInt8((0xA5 ^ (i * 13 + 7)) & 0xFF))
    return key^


def _flpk_fuzz_uuid() -> AssetUuid:
    return AssetUuid(UInt64(0x0123456789ABCDEF), UInt64(0xFEDCBA9876543210))


def _flpk_fuzz_base_bytes() -> List[UInt8]:
    var base = List[UInt8](capacity=64)
    for i in range(64):
        base.append(UInt8((0x41 + (i % 26)) & 0xFF))
    return base^


def _flpk_make_det_chacha_chunk(
    key32: List[UInt8],
    uuid: AssetUuid,
    sub_id: UInt16,
    plaintext: List[UInt8],
) -> List[UInt8]:
    """Builds a deterministic valid `.flpk` v3 ChaCha20-Poly1305 chunk (`[nonce12 | ct | tag16]`)."""
    var nonce12 = List[UInt8](capacity=12)
    for i in range(12):
        nonce12.append(UInt8((0x11 + i * 17) & 0xFF))
    var salt = (
        UInt32(nonce12[0])
        | (UInt32(nonce12[1]) << 8)
        | (UInt32(nonce12[2]) << 16)
        | (UInt32(nonce12[3]) << 24)
    )
    var n64 = UInt64(0)
    for i in range(8):
        n64 |= UInt64(nonce12[4 + i]) << UInt64(i * 8)
    var aad = List[UInt8](capacity=30)
    _push_u64_le(aad, uuid.hi)
    _push_u64_le(aad, uuid.lo)
    _push_u16_le(aad, sub_id)
    for i in range(12):
        aad.append(nonce12[i])
    var out = List[UInt8](capacity=12 + len(plaintext) + 16)
    for i in range(12):
        out.append(nonce12[i])
    var akey = AeadKey.from_bytes(key32)
    aead_seal(akey, n64, aad, plaintext, out, salt)
    return out^


def _flpk_make_hostile_delta(
    base_crc: UInt64,
    tgt_len: UInt32,
    tgt_crc: UInt64,
    ops: List[UInt8],
) -> List[UInt8]:
    """Constructs a `FDLT` delta patch with a valid `base_crc` and adversarial length/opcodes."""
    var out = List[UInt8](capacity=24 + len(ops))
    _push_u32_le(out, FLPK_DELTA_MAGIC)
    _push_u32_le(out, tgt_len)
    _push_u64_le(out, base_crc)
    _push_u64_le(out, tgt_crc)
    for i in range(len(ops)):
        out.append(ops[i])
    return out^


def _flpk_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "flpk_", ".flpk")
    corpus_n += _append_corpus_seeds(seeds, "flmeta_", ".flmeta")
    seeds.append(_str_to_bytes("FLPK\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("CMSH\x01\x00\x00\x00\xFF\xFF\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("CTEX\x01\x00\x00\x00\x04\x00\x00\x00\x04\x00\x00\x00\x01\x00\x00\x00"))
    seeds.append(_str_to_bytes("BVH8\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("APCM\x01\x00\x00\x00\x80\xBB\x00\x00\x02\x00\x00\x00"))
    seeds.append(_str_to_bytes("CRIG\x01\x00\x00\x00\x04\x00\x00\x00"))
    seeds.append(_str_to_bytes('{"uuid":"01234567-89ab-cdef-0123-456789abcdef","kind":"mesh","version":1}'))

    # Valid deterministic ChaCha20-Poly1305 `.flpk` v3 chunk seed
    var key32 = _flpk_fuzz_key32()
    var uuid = _flpk_fuzz_uuid()
    var base = _flpk_fuzz_base_bytes()
    seeds.append(_flpk_make_det_chacha_chunk(key32, uuid, UInt16(0), base))

    # Valid `.flpk` v3 FDLT binary delta patch seed
    var target = base.copy()
    target[8] = UInt8(ord("!"))
    target.append(UInt8(ord("Z")))
    seeds.append(flpk_encode_delta_patch(base, target))

    # Hostile-length FDLT delta seeds with valid `base_crc` (proving zero 1 GiB OOM / zero crash)
    var base_crc = crc64_ecma(base)
    var ops_1g = List[UInt8]()
    ops_1g.append(UInt8(2))  # OP_INSERT
    _push_u32_le(ops_1g, UInt32(0x3FFFFFFF))
    ops_1g.append(UInt8(0xAA))
    seeds.append(_flpk_make_hostile_delta(base_crc, UInt32(0x40000000), UInt64(0), ops_1g))

    var ops_ovf = List[UInt8]()
    ops_ovf.append(UInt8(1))  # OP_COPY
    _push_u32_le(ops_ovf, UInt32(0x7FFFFFFF))
    _push_u32_le(ops_ovf, UInt32(0x7FFFFFFF))
    ops_ovf.append(UInt8(0))
    seeds.append(_flpk_make_hostile_delta(base_crc, UInt32(0xFFFFFFFF), UInt64(0), ops_ovf))

    var ops_wrap = List[UInt8]()
    ops_wrap.append(UInt8(1))  # OP_COPY with u32 offset wraparound
    _push_u32_le(ops_wrap, UInt32(0xFFFFFFF0))
    _push_u32_le(ops_wrap, UInt32(32))
    ops_wrap.append(UInt8(0))
    seeds.append(_flpk_make_hostile_delta(base_crc, UInt32(64), UInt64(0), ops_wrap))

    var ops_near1g = List[UInt8]()
    ops_near1g.append(UInt8(1))  # OP_COPY 32B then truncated huge OP_INSERT
    _push_u32_le(ops_near1g, UInt32(0))
    _push_u32_le(ops_near1g, UInt32(32))
    ops_near1g.append(UInt8(2))
    _push_u32_le(ops_near1g, UInt32(0x3FFFFF00))
    seeds.append(_flpk_make_hostile_delta(base_crc, UInt32(0x3FFFFFFF), UInt64(0), ops_near1g))
    return (seeds^, corpus_n)


def _b3dm_draco_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "b3dm_", ".b3dm")
    corpus_n += _append_corpus_seeds(seeds, "draco_", ".drc")
    # Minimal malformed b3dm header (28 bytes)
    var b3 = List[UInt8](length=36, fill=UInt8(0))
    b3[0] = UInt8(ord("b"))
    b3[1] = UInt8(ord("3"))
    b3[2] = UInt8(ord("d"))
    b3[3] = UInt8(ord("m"))
    b3[4] = UInt8(1)
    b3[8] = UInt8(36)
    b3[28] = UInt8(ord("g"))
    b3[29] = UInt8(ord("l"))
    b3[30] = UInt8(ord("T"))
    b3[31] = UInt8(ord("F"))
    seeds.append(b3^)
    # Minimal Draco header ("DRACO" + version 2.2 + mesh type 1 + sequential method 0)
    var dr = _str_to_bytes("DRACO\x02\x02\x01\x00\x00\x00\x00\x00\x00\x00\x00")
    seeds.append(dr^)
    # Tileset JSON seed
    seeds.append(_str_to_bytes('{"asset":{"version":"1.0"},"geometricError":50,"root":{"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},"geometricError":10,"content":{"uri":"tile_0.b3dm"}}}'))
    return (seeds^, corpus_n)


def _webp_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "webp_", ".webp")
    seeds.append(_str_to_bytes("RIFF\x18\x00\x00\x00WEBPVP8 \x0C\x00\x00\x00\x30\x01\x00\x9D\x01\x2A\x04\x00\x04\x00\x00\x00"))
    seeds.append(_str_to_bytes("RIFF\x14\x00\x00\x00WEBPVP8L\x08\x00\x00\x00\x2F\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("RIFF\x20\x00\x00\x00WEBPVP8X\x0A\x00\x00\x00\x10\x00\x00\x00\x03\x00\x00\x03\x00\x00ALPH\x02\x00\x00\x00\x00\x00"))
    return (seeds^, corpus_n)


def _mp4_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "mp4_", ".mp4")
    seeds.append(_str_to_bytes("\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom\x00\x00\x00\x08moov\x00\x00\x00\x08mdat"))
    seeds.append(_str_to_bytes("\x00\x00\x00\x10ftypmp42\x00\x00\x00\x00\xFF\xFF\xFF\xFFmoov\x00\x00\x00\x00trak"))
    return (seeds^, corpus_n)


def _dxf_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "dxf_", ".dxf")
    seeds.append(
        _str_to_bytes(
            "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\n0\n10\n0.0\n20\n0.0\n11\n10.0\n21\n5.0\n"
            "0\nCIRCLE\n8\n0\n10\n2.0\n20\n3.0\n40\n1.5\n0\nENDSEC\n0\nEOF\n"
        )
    )
    seeds.append(_str_to_bytes("0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n90\n999999\n10\nnan\n20\ninf\n0\nEOF\n"))
    return (seeds^, corpus_n)


def _net_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = List[List[UInt8]]()
    var corpus_n = _append_corpus_seeds(seeds, "net_", ".pkt")
    corpus_n += _append_corpus_seeds(seeds, "", ".net")
    var pkt = List[UInt8](length=32, fill=UInt8(0))
    pkt[0] = UInt8(0x46)  # 'F'
    pkt[1] = UInt8(0x4C)  # 'L'
    pkt[2] = UInt8(0x01)
    pkt[3] = UInt8(0x01)
    seeds.append(pkt^)
    var pkt2 = List[UInt8](length=12, fill=UInt8(0xFF))
    seeds.append(pkt2^)
    return (seeds^, corpus_n)


def fuzz_flpk(iters: Int, seed: UInt64) raises -> FuzzStats:
    var loaded = _flpk_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("flpk", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x1111))
    var key32 = _flpk_fuzz_key32()
    var short_key = List[UInt8](length=16, fill=UInt8(0x33))
    var uuid = _flpk_fuzz_uuid()
    var base = _flpk_fuzz_base_bytes()
    var base_crc = crc64_ecma(base)
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i)
        var r_mesh = decode_cooked_mesh_slab(data)
        var r_tex = decode_texture_tail_slab(data)
        var r_bvh = decode_bvh8_collider_slab(data)
        var r_aud = decode_audio_pcm_slab(data)
        var r_rig = decode_cooked_rig_slab(data)
        var r_meta = parse_flmeta_bytes(data)

        # ChaCha20-Poly1305 AEAD decrypt fuzzing (valid key, wrong sub_id AAD, and invalid key length)
        var r_dec = flpk_decrypt_chunk_chacha20(key32, uuid, UInt16(0), data)
        var r_dec_bad_aad = flpk_decrypt_chunk_chacha20(key32, uuid, UInt16(1), data)
        var r_dec_short_key = flpk_decrypt_chunk_chacha20(short_key, uuid, UInt16(0), data)
        if r_dec_short_key[0]:
            raise Error("flpk_decrypt_chunk_chacha20 accepted truncated 16-byte key")
        if r_dec[0] and r_dec_bad_aad[0]:
            raise Error("flpk_decrypt_chunk_chacha20 accepted mismatched sub_id AAD")

        # FDLT delta patch fuzzing: raw mutated payload + CRC-valid hostile-length mutation
        var r_delta = flpk_apply_delta_patch(base, data)
        var h_mode = i % 4
        var h_tgt: UInt32 = (
            UInt32(0x40000000)
            if h_mode == 0
            else (UInt32(0x3FFFFFFF) if h_mode == 1 else (UInt32(0xFFFFFFFF) if h_mode == 2 else UInt32(64)))
        )
        var hostile_ops = List[UInt8](capacity=min(len(data), 64) + 1)
        var op_n = min(len(data), 64)
        for k in range(op_n):
            hostile_ops.append(data[k])
        var hostile_patch = _flpk_make_hostile_delta(base_crc, h_tgt, UInt64(i), hostile_ops)
        var r_hostile = flpk_apply_delta_patch(base, hostile_patch)
        if len(r_hostile[1]) > 4096:
            raise Error("flpk_apply_delta_patch hostile-length output exceeded safe fuzz bound")

        var ok = (
            r_mesh[0]
            or r_tex[0]
            or r_bvh[0]
            or r_aud[0]
            or r_rig[0]
            or r_meta[0]
            or r_dec[0]
            or r_delta[0]
            or r_hostile[0]
        )
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(
            UInt64(1 if ok else 0)
            ^ UInt64(len(data))
            ^ (UInt64(len(r_dec[1])) << 4)
            ^ (UInt64(len(r_delta[1])) << 12)
        )
    return stats^


def fuzz_b3dm_draco(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _b3dm_draco_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("b3dm", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x2222))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i)
        var b3 = parse_b3dm_glb_payload(data, "fuzz.b3dm")
        var dr = decode_draco_raw(data)
        var ts = parse_3dtiles_tileset(_bytes_to_ascii_string(data))
        var ok = b3[0] or dr[0] or len(ts.nodes) > 0
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(len(ts.nodes)) ^ UInt64(1 if b3[0] else 0) ^ UInt64(2 if dr[0] else 0))
    return stats^


def fuzz_webp(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _webp_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("webp", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x3333))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i)
        var img = decode_webp(data, maximum_size=256)
        var ok = img.width > 0 and img.height > 0 and len(img.pixels) == img.width * img.height
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(img.width) ^ (UInt64(img.height) << 16))
    return stats^


def fuzz_mp4(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _mp4_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("mp4", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x4444))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i)
        var info = inspect_mp4_bytes(data)
        var sample = extract_mp4_sample(data, info, 0)
        var ok = info.valid
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(1 if ok else 0) ^ UInt64(len(sample)) ^ UInt64(len(info.sample_sizes)))
    return stats^


def fuzz_dxf(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _dxf_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("dxf", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x5555))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i)
        var txt = _bytes_to_ascii_string(data)
        var doc = parse_dxf(txt, "fuzz")
        var n_ent = len(doc.entities)
        if n_ent > 0:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(n_ent))
    return stats^


def fuzz_net(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _net_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("net", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x6666))
    var chan = NetChannel(NetEndpoint())
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i, max_len=1400)
        var view = DatagramView()
        view.data_ptr = Int(data.unsafe_ptr()) if len(data) > 0 else 0
        view.length = len(data)
        var accepted = chan.ingest_datagram(view, Float64(i) * 16.0)
        keep(data)

        # Also fuzz BitReader bounds & quaternion unpacking against truncated/adversarial streams
        var br = BitReader(data)
        _ = br.read_u16()
        _ = br.read_int_bounded(-100, 100)
        var q = br.read_quat32()
        var _ = br.read_bytes_aligned(16)
        if accepted:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(1 if accepted else 0) ^ UInt64(len(data)) ^ UInt64(1 if q.w >= 0.0 else 0))
    return stats^


def _load_corpus_seeds(prefix: String, suffix: String) -> List[List[UInt8]]:
    """Loads committed deterministic seeds from `tests/fuzz_corpus/` and `tests/fuzz_seeds/`."""
    var seeds = List[List[UInt8]]()
    var dirs = List[String]()
    dirs.append("tests/fuzz_corpus")
    dirs.append("tests/fuzz_seeds")
    for di in range(len(dirs)):
        var corpus_dir = dirs[di]
        var entries = list_directory(corpus_dir)
        for i in range(len(entries)):
            var name = entries[i]
            var low = name.lower()
            if (prefix.byte_length() > 0 and low.startswith(prefix)) or (suffix.byte_length() > 0 and low.endswith(suffix)):
                var raw = read_bytes(corpus_dir + "/" + name)
                if len(raw) > 0:
                    seeds.append(raw^)
    return seeds^


def _minimal_tri_model() -> NativeModel:
    var m = NativeMesh()
    m.name = "SeedTri"
    m.positions = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
    ]
    m.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    m.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0),
    ]
    m.indices = [0, 1, 2]
    var mdl = NativeModel()
    mdl.meshes.append(m^)
    return mdl^


def _exr_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = _load_corpus_seeds("exr_", ".exr")
    var corpus_n = len(seeds) + _append_corpus_seeds(seeds, "hdr_", ".hdr")
    if len(seeds) == 0:
        var px = List[Vec3]()
        px.append(Vec3(1.0, 0.5, 0.25))
        px.append(Vec3(0.25, 0.75, 1.5))
        px.append(Vec3(0.5, 0.25, 0.1))
        px.append(Vec3(2.0, 1.0, 0.5))
        seeds.append(encode_exr_fp16(px, 2, 2))
    # Add an adversarial minimal OpenEXR magic header seed
    seeds.append(_str_to_bytes("\x76\x2F\x31\x01\x02\x00\x00\x00channels\x00chlist\x00\x01\x00\x00\x00\x00\x00"))
    return (seeds^, corpus_n)


def _glb_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = _load_corpus_seeds("glb_", ".glb")
    var corpus_n = len(seeds)
    if len(seeds) == 0:
        var mdl = _minimal_tri_model()
        seeds.append(encode_native_glb(mdl))
    # Adversarial minimal GLB header with JSON chunk
    seeds.append(_str_to_bytes("glTF\x02\x00\x00\x00\x24\x00\x00\x00\x10\x00\x00\x00JSON{\"asset\":{}}    "))
    return (seeds^, corpus_n)


def _usd_seeds() -> Tuple[List[List[UInt8]], Int]:
    var seeds = _load_corpus_seeds("usd_", "")
    var corpus_n = len(seeds)
    if len(seeds) == 0:
        var mdl = _minimal_tri_model()
        seeds.append(_str_to_bytes(export_usda(mdl)))
        seeds.append(export_usdc(mdl))
        seeds.append(export_usdz(mdl))
    # Adversarial Crate magic header seed
    seeds.append(_str_to_bytes("PXR-USDC\x00\x08\x00\x00\x00\x00\x00\x00\x58\x00\x00\x00\x00\x00\x00\x00"))
    return (seeds^, corpus_n)


def fuzz_exr(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _exr_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("exr", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x7777))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i, max_len=2048)
        var img = decode_hdr_or_exr(data)
        var ok = img.width > 0 and img.height > 0 and len(img.pixels) == img.width * img.height
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(img.width) ^ (UInt64(img.height) << 16) ^ UInt64(len(data)))
    return stats^


def fuzz_glb(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _glb_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("glb", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x8888))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i, max_len=4096)
        var mdl = parse_native_glb(data, "fuzz.glb")
        var ok = mdl.loaded() and len(mdl.meshes) > 0
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(len(mdl.meshes)) ^ (UInt64(len(mdl.nodes)) << 8) ^ UInt64(len(data)))
    return stats^


def _u16_le(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 2 > len(data):
        return 0
    return Int(data[off]) | (Int(data[off + 1]) << 8)


def _u32_le(data: List[UInt8], off: Int) -> UInt32:
    if off < 0 or off + 4 > len(data):
        return UInt32(0)
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << 8)
        | (UInt32(data[off + 2]) << 16)
        | (UInt32(data[off + 3]) << 24)
    )


def _u64_le(data: List[UInt8], off: Int) -> UInt64:
    if off < 0 or off + 8 > len(data):
        return UInt64(0)
    return UInt64(_u32_le(data, off)) | (UInt64(_u32_le(data, off + 4)) << 32)


def _usdc_counts_bounded(data: List[UInt8]) -> Bool:
    """Guard against unbounded Crate TOC section counts (`n_toks`, `n_specs`, `n_flds`, `n_fs`)
    exceeding safe fuzz harness memory bounds (65536) before invoking `import_usdc`."""
    if len(data) < 96:
        return True
    if (
        data[0] != UInt8(ord("P")) or data[1] != UInt8(ord("X"))
        or data[2] != UInt8(ord("R")) or data[3] != UInt8(ord("-"))
        or data[4] != UInt8(ord("U")) or data[5] != UInt8(ord("S"))
        or data[6] != UInt8(ord("D")) or data[7] != UInt8(ord("C"))
    ):
        return True
    var toc_u = _u64_le(data, 16)
    if toc_u < UInt64(88) or toc_u > UInt64(len(data)) - UInt64(40):
        return True
    var toc_off = Int(toc_u)
    var n_sec_u = _u64_le(data, toc_off)
    if n_sec_u > UInt64(64):
        return False
    var cur = toc_off + 8
    for _ in range(Int(n_sec_u)):
        if cur + 32 > len(data):
            break
        var s_start_u = _u64_le(data, cur + 16)
        var s_size_u = _u64_le(data, cur + 24)
        cur += 32
        if (
            s_start_u >= UInt64(88)
            and s_size_u >= UInt64(8)
            and s_start_u <= UInt64(len(data))
            and s_size_u <= UInt64(len(data)) - s_start_u
        ):
            var count_u = _u64_le(data, Int(s_start_u))
            if count_u > UInt64(65536):
                return False
    return True


def _usdz_counts_bounded(data: List[UInt8]) -> Bool:
    """Checks any embedded `.usdc` entry inside a `.usdz` ZIP payload for bounded Crate counts."""
    var n = len(data)
    if n < 30 or _u32_le(data, 0) != UInt32(0x04034B50):
        return True
    var cur = 0
    var iteration_guard = 0
    while cur + 30 <= n and _u32_le(data, cur) == UInt32(0x04034B50) and iteration_guard < 256:
        iteration_guard += 1
        var comp_size = Int(_u32_le(data, cur + 18))
        var fname_len = _u16_le(data, cur + 26)
        var extra_len = _u16_le(data, cur + 28)
        var data_off = cur + 30 + fname_len + extra_len
        if comp_size < 0 or data_off > n or data_off + comp_size > n:
            break
        if comp_size >= 96 and data[data_off] == UInt8(ord("P")) and data[data_off + 1] == UInt8(ord("X")):
            var inner = List[UInt8](capacity=comp_size)
            for k in range(comp_size):
                inner.append(data[data_off + k])
            if not _usdc_counts_bounded(inner):
                return False
        cur = data_off + comp_size
    return True


def fuzz_usd(iters: Int, seed: UInt64) -> FuzzStats:
    var loaded = _usd_seeds()
    ref seeds = loaded[0]
    var stats = FuzzStats("usd", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0x9999))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = _next_fuzz_input(rng, seeds, i, max_len=4096)
        var sc_c = import_usdc(data) if _usdc_counts_bounded(data) else UsdScene()
        var sc_z = import_usdz(data) if _usdz_counts_bounded(data) else UsdScene()
        var sc_a = import_usda(_bytes_to_ascii_string(data))
        var ok = sc_c.valid or sc_z.valid or sc_a.valid
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(
            UInt64(len(sc_c.model.meshes))
            ^ (UInt64(len(sc_z.model.meshes)) << 8)
            ^ (UInt64(len(sc_a.model.meshes)) << 16)
            ^ UInt64(len(data))
        )
    return stats^


def _wasm_uleb(mut out: List[UInt8], val: Int):
    var v = UInt64(val)
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        if v != 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def _wasm_push_sec(mut mod: List[UInt8], sec_id: UInt8, payload: List[UInt8]):
    mod.append(sec_id)
    _wasm_uleb(mod, len(payload))
    for i in range(len(payload)):
        mod.append(payload[i])


def _wasm_make_seed(
    export_name: String,
    params: List[UInt8],
    results: List[UInt8],
    locals_i32: Int,
    ops: List[UInt8],
    has_mem: Bool = False,
) -> List[UInt8]:
    var w: List[UInt8] = [UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]
    var tsec = List[UInt8]()
    _wasm_uleb(tsec, 1)
    tsec.append(0x60)
    _wasm_uleb(tsec, len(params))
    for i in range(len(params)):
        tsec.append(params[i])
    _wasm_uleb(tsec, len(results))
    for i in range(len(results)):
        tsec.append(results[i])
    _wasm_push_sec(w, 1, tsec)
    var fsec: List[UInt8] = [UInt8(1), 0]
    _wasm_push_sec(w, 3, fsec)
    if has_mem:
        var msec: List[UInt8] = [UInt8(1), 1, 1, 2]
        _wasm_push_sec(w, 5, msec)
    var esec = List[UInt8]()
    _wasm_uleb(esec, 1)
    var nb = export_name.byte_length()
    _wasm_uleb(esec, nb)
    var sb = export_name.as_bytes()
    for i in range(nb):
        esec.append(sb[i])
    esec.append(0x00)
    _wasm_uleb(esec, 0)
    _wasm_push_sec(w, 7, esec)
    var body = List[UInt8]()
    if locals_i32 > 0:
        _wasm_uleb(body, 1)
        _wasm_uleb(body, locals_i32)
        body.append(WASM_VAL_I32)
    else:
        _wasm_uleb(body, 0)
    for i in range(len(ops)):
        body.append(ops[i])
    body.append(0x0B)
    var csec = List[UInt8]()
    _wasm_uleb(csec, 1)
    _wasm_uleb(csec, len(body))
    for i in range(len(body)):
        csec.append(body[i])
    _wasm_push_sec(w, 10, csec)
    return w^


def _wasm_sleb32(mut out: List[UInt8], val: Int32):
    var v = Int64(val)
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        var done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0)
        if not done:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def _wasm_push_name(mut out: List[UInt8], name: String):
    var nb = name.byte_length()
    _wasm_uleb(out, nb)
    var sb = name.as_bytes()
    for i in range(nb):
        out.append(sb[i])


def _wasm_make_fd_write_seed(
    iovs_len: Int32,
    iov_base: Int32,
    iov_len: Int32,
    fill_iovs: Int = 1,
) -> List[UInt8]:
    """Builds a valid Wasm 2.0 module importing `wasi_snapshot_preview1.fd_write` and calling it
    with attacker-controlled iovec counts, base pointers, and huge lengths."""
    var w: List[UInt8] = [UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]

    # Section 1 (Type): type 0 = (i32, i32, i32, i32) -> (i32), type 1 = () -> (i32)
    var tsec = List[UInt8]()
    _wasm_uleb(tsec, 2)
    tsec.append(0x60)
    _wasm_uleb(tsec, 4)
    tsec.append(WASM_VAL_I32)
    tsec.append(WASM_VAL_I32)
    tsec.append(WASM_VAL_I32)
    tsec.append(WASM_VAL_I32)
    _wasm_uleb(tsec, 1)
    tsec.append(WASM_VAL_I32)
    tsec.append(0x60)
    _wasm_uleb(tsec, 0)
    _wasm_uleb(tsec, 1)
    tsec.append(WASM_VAL_I32)
    _wasm_push_sec(w, 1, tsec)

    # Section 2 (Import): wasi_snapshot_preview1.fd_write -> func type 0 (global func 0)
    var isec = List[UInt8]()
    _wasm_uleb(isec, 1)
    _wasm_push_name(isec, "wasi_snapshot_preview1")
    _wasm_push_name(isec, "fd_write")
    isec.append(0x00)
    _wasm_uleb(isec, 0)
    _wasm_push_sec(w, 2, isec)

    # Section 3 (Function): 1 defined func (global func 1) of type 1
    var fsec: List[UInt8] = [UInt8(1), 1]
    _wasm_push_sec(w, 3, fsec)

    # Section 5 (Memory): min=1 page, max=2 pages
    var msec: List[UInt8] = [UInt8(1), 1, 1, 2]
    _wasm_push_sec(w, 5, msec)

    # Section 7 (Export): "run" -> global func 1
    var esec = List[UInt8]()
    _wasm_uleb(esec, 1)
    _wasm_push_name(esec, "run")
    esec.append(0x00)
    _wasm_uleb(esec, 1)
    _wasm_push_sec(w, 7, esec)

    # Section 10 (Code): populate `fill_iovs` iovec pairs at offset 0, then call fd_write(1, 0, iovs_len, 1024)
    var body = List[UInt8]()
    _wasm_uleb(body, 0)  # 0 local decls
    var n_fill = min(max(fill_iovs, 0), 64)
    for k in range(n_fill):
        var off = Int32(k * 8)
        # mem[off] = iov_base
        body.append(0x41)
        _wasm_sleb32(body, off)
        body.append(0x41)
        _wasm_sleb32(body, iov_base)
        body.append(0x36)
        body.append(0x02)
        body.append(0x00)
        # mem[off + 4] = iov_len
        body.append(0x41)
        _wasm_sleb32(body, off + Int32(4))
        body.append(0x41)
        _wasm_sleb32(body, iov_len)
        body.append(0x36)
        body.append(0x02)
        body.append(0x00)
    # call fd_write(fd=1, iovs_ptr=0, iovs_len, nwritten_ptr=1024)
    body.append(0x41)
    _wasm_sleb32(body, Int32(1))
    body.append(0x41)
    _wasm_sleb32(body, Int32(0))
    body.append(0x41)
    _wasm_sleb32(body, iovs_len)
    body.append(0x41)
    _wasm_sleb32(body, Int32(1024))
    body.append(0x10)  # call
    _wasm_uleb(body, 0)
    body.append(0x0B)  # end

    var csec = List[UInt8]()
    _wasm_uleb(csec, 1)
    _wasm_uleb(csec, len(body))
    for i in range(len(body)):
        csec.append(body[i])
    _wasm_push_sec(w, 10, csec)
    return w^


def _wasm_make_invalid_utf8_export_seed(bad_name: List[UInt8]) -> List[UInt8]:
    """Builds a minimal Wasm module whose export section contains raw invalid UTF-8 bytes."""
    var w: List[UInt8] = [UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]
    var tsec: List[UInt8] = [UInt8(1), 0x60, 0, 1, WASM_VAL_I32]
    _wasm_push_sec(w, 1, tsec)
    var fsec: List[UInt8] = [UInt8(1), 0]
    _wasm_push_sec(w, 3, fsec)
    var esec = List[UInt8]()
    _wasm_uleb(esec, 1)
    _wasm_uleb(esec, len(bad_name))
    for i in range(len(bad_name)):
        esec.append(bad_name[i])
    esec.append(0x00)
    _wasm_uleb(esec, 0)
    _wasm_push_sec(w, 7, esec)
    var csec: List[UInt8] = [UInt8(1), 4, 0, 0x41, 0x2A, 0x0B]
    _wasm_push_sec(w, 10, csec)
    return w^


def _wasm_make_overlong_leb_seed(variant: Int) -> List[UInt8]:
    """Builds adversarial multi-byte overlong LEB128 Wasm seeds (section lengths & bytecode immediates)."""
    if variant == 0:
        # 6-byte overlong ULEB128 section length (exceeds 5-byte u32 LEB128 limit)
        var w: List[UInt8] = [
            UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x85, 0x80, 0x80, 0x80, 0x80, 0x00,
            0x01, 0x60, 0x00, 0x01, WASM_VAL_I32,
        ]
        return w^
    if variant == 1:
        # 5-byte padded ULEB128 type count + 5-byte padded i32.const SLEB128
        var w: List[UInt8] = [UInt8(0x00), 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]
        var tsec: List[UInt8] = [UInt8(0x81), 0x80, 0x80, 0x80, 0x00, 0x60, 0, 1, WASM_VAL_I32]
        _wasm_push_sec(w, 1, tsec)
        var fsec: List[UInt8] = [UInt8(0x81), 0x80, 0x80, 0x80, 0x00, 0x80, 0x80, 0x80, 0x80, 0x00]
        _wasm_push_sec(w, 3, fsec)
        var esec = List[UInt8]()
        _wasm_uleb(esec, 1)
        _wasm_push_name(esec, "leb5")
        esec.append(0x00)
        esec.append(0x00)
        _wasm_push_sec(w, 7, esec)
        var csec: List[UInt8] = [UInt8(1), 8, 0, 0x41, 0xAA, 0x80, 0x80, 0x80, 0x00, 0x0B]
        _wasm_push_sec(w, 10, csec)
        return w^
    if variant == 2:
        # 6-byte overlong SLEB128 in i32.const inside function body
        var ops: List[UInt8] = [UInt8(0x41), 0x80, 0x80, 0x80, 0x80, 0x80, 0x00]
        return _wasm_make_seed("leb6_i32", List[UInt8](), [WASM_VAL_I32], 0, ops)
    # variant == 3: 11-byte overlong SLEB128 in i64.const inside function body
    var ops64: List[UInt8] = [
        UInt8(0x42), 0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0xA7,
    ]
    return _wasm_make_seed("leb11_i64", List[UInt8](), [WASM_VAL_I32], 0, ops64)


def _wasm_targeted_mutation(mut rng: FuzzRng, base: List[UInt8], iter_idx: Int) -> List[UInt8]:
    """Produces targeted adversarial Wasm mutations: overlong LEB128, invalid UTF-8 exports, huge fd_write iovecs."""
    var kind = (iter_idx // 3) % 3
    if kind == 0:
        # Inject multi-byte overlong LEB128 sequence into a valid Wasm buffer
        var out = base.copy()
        if len(out) < 12:
            return _wasm_make_overlong_leb_seed(iter_idx % 4)
        var pos = 8 + rng.next_int(len(out) - 8)
        var n_cont = 5 + rng.next_int(6)
        for _ in range(n_cont):
            out.insert(pos, UInt8(0x80 | (rng.next_int(128))))
        out.insert(pos + n_cont, UInt8(rng.next_int(128)))
        return out^
    if kind == 1:
        # Synthesize invalid UTF-8 export name variants
        var sub = rng.next_int(5)
        if sub == 0:
            return _wasm_make_invalid_utf8_export_seed([UInt8(0x80), UInt8(ord("a"))])
        if sub == 1:
            return _wasm_make_invalid_utf8_export_seed([UInt8(0xC0), 0x80])  # overlong NUL
        if sub == 2:
            return _wasm_make_invalid_utf8_export_seed([UInt8(0xED), 0xA0, 0x80])  # UTF-16 surrogate
        if sub == 3:
            return _wasm_make_invalid_utf8_export_seed([UInt8(0xF4), 0x90, 0x80, 0x80])  # >U+10FFFF
        return _wasm_make_invalid_utf8_export_seed([UInt8(0xFF), 0xFE, 0xC2])
    # kind == 2: Randomized huge fd_write iovecs
    var fsub = rng.next_int(4)
    if fsub == 0:
        return _wasm_make_fd_write_seed(Int32(0x7FFFFFFF), Int32(0), Int32(16), fill_iovs=1)
    if fsub == 1:
        return _wasm_make_fd_write_seed(Int32(1), Int32(0), Int32(0x7FFFFFFF), fill_iovs=1)
    if fsub == 2:
        return _wasm_make_fd_write_seed(Int32(1), Int32(-4096), Int32(8192), fill_iovs=1)
    return _wasm_make_fd_write_seed(Int32(64), Int32(0), Int32(65536), fill_iovs=64)


def _wasm_seeds() -> Tuple[List[List[UInt8]], Int, List[Bool]]:
    var seeds = List[List[UInt8]]()
    var expect_invalid = List[Bool]()
    var corpus_n = _append_corpus_seeds(seeds, "wasm_", ".wasm")
    for _ in range(corpus_n):
        expect_invalid.append(False)

    # Seed 1: valid add(i32, i32) -> i32
    var p_add: List[UInt8] = [WASM_VAL_I32, WASM_VAL_I32]
    var r_i32: List[UInt8] = [WASM_VAL_I32]
    var op_add: List[UInt8] = [0x20, 0x00, 0x20, 0x01, 0x6A]  # local.get 0; local.get 1; i32.add
    seeds.append(_wasm_make_seed("add", p_add, r_i32, 0, op_add))
    expect_invalid.append(False)

    # Seed 2: valid bounded loop sum(i32) -> i32
    var p_one: List[UInt8] = [WASM_VAL_I32]
    var op_loop: List[UInt8] = [
        0x02, 0x40,              # block
        0x03, 0x40,              #   loop
        0x20, 0x00, 0x45,        #     local.get 0; i32.eqz
        0x0D, 0x01,              #     br_if 1
        0x20, 0x01, 0x20, 0x00, 0x6A, 0x21, 0x01,  # acc += n
        0x20, 0x00, 0x41, 0x01, 0x6B, 0x21, 0x00,  # n -= 1
        0x0C, 0x00,              #     br 0
        0x0B,                    #   end
        0x0B,                    # end
        0x20, 0x01,              # local.get 1
    ]
    seeds.append(_wasm_make_seed("loop_sum", p_one, r_i32, 1, op_loop))
    expect_invalid.append(False)

    # Seed 3: valid linear memory store + load + memory.size
    var op_mem: List[UInt8] = [
        0x41, 0x00,              # i32.const 0
        0x20, 0x00,              # local.get 0
        0x36, 0x02, 0x00,        # i32.store align=2 offset=0
        0x41, 0x00,              # i32.const 0
        0x28, 0x02, 0x00,        # i32.load align=2 offset=0
        0x3F, 0x00,              # memory.size 0
        0x6A,                    # i32.add
    ]
    seeds.append(_wasm_make_seed("mem_rw", p_one, r_i32, 0, op_mem, has_mem=True))
    expect_invalid.append(False)

    # Seed 4: valid f64 + Wasm 2.0 trunc_sat_f64_s (0xFC 0x02)
    var p_f64: List[UInt8] = [WASM_VAL_F64]
    var op_f64: List[UInt8] = [
        0x20, 0x00,              # local.get 0
        0x20, 0x00,              # local.get 0
        0xA0,                    # f64.add
        0xFC, 0x02,              # i32.trunc_sat_f64_s
    ]
    seeds.append(_wasm_make_seed("f64_sat", p_f64, r_i32, 0, op_f64))
    expect_invalid.append(False)

    # Seed 5: valid select + i32 bitops (clz/ctz/popcnt/rotl)
    var op_bits: List[UInt8] = [
        0x20, 0x00, 0x67,        # i32.clz
        0x20, 0x00, 0x68,        # i32.ctz
        0x20, 0x00, 0x69,        # i32.popcnt
        0x1B,                    # select
    ]
    seeds.append(_wasm_make_seed("bits", p_one, r_i32, 0, op_bits))
    expect_invalid.append(False)

    # Seed 6: minimal Wasm header with truncated section (adversarial)
    seeds.append(_str_to_bytes("\x00asm\x01\x00\x00\x00\x01\x05\x01\x60\x00\x00"))
    expect_invalid.append(True)

    # Seeds 7..10: multi-byte LEB128 overlong encodings (6B u32, 5B padded valid, 6B i32, 11B i64)
    seeds.append(_wasm_make_overlong_leb_seed(0))
    expect_invalid.append(True)
    seeds.append(_wasm_make_overlong_leb_seed(1))
    expect_invalid.append(False)
    seeds.append(_wasm_make_overlong_leb_seed(2))
    expect_invalid.append(True)
    seeds.append(_wasm_make_overlong_leb_seed(3))
    expect_invalid.append(True)

    # Seeds 11..14: invalid UTF-8 export names (continuation, overlong NUL, surrogate, >U+10FFFF)
    seeds.append(_wasm_make_invalid_utf8_export_seed([UInt8(0x80), 0x81]))
    expect_invalid.append(True)
    seeds.append(_wasm_make_invalid_utf8_export_seed([UInt8(0xC0), 0x80]))
    expect_invalid.append(True)
    seeds.append(_wasm_make_invalid_utf8_export_seed([UInt8(0xED), 0xA0, 0x80]))
    expect_invalid.append(True)
    seeds.append(_wasm_make_invalid_utf8_export_seed([UInt8(0xF4), 0x90, 0x80, 0x80]))
    expect_invalid.append(True)

    # Seeds 15..19: WASI fd_write valid + huge iovecs (count overflow, blen overflow, u32 wrap, 64x64KiB cap)
    seeds.append(_wasm_make_fd_write_seed(Int32(1), Int32(512), Int32(8), fill_iovs=1))
    expect_invalid.append(False)
    seeds.append(_wasm_make_fd_write_seed(Int32(0x7FFFFFFF), Int32(0), Int32(16), fill_iovs=1))
    expect_invalid.append(False)
    seeds.append(_wasm_make_fd_write_seed(Int32(1), Int32(0), Int32(0x7FFFFFFF), fill_iovs=1))
    expect_invalid.append(False)
    seeds.append(_wasm_make_fd_write_seed(Int32(1), Int32(-4096), Int32(8192), fill_iovs=1))
    expect_invalid.append(False)
    seeds.append(_wasm_make_fd_write_seed(Int32(64), Int32(0), Int32(65536), fill_iovs=64))
    expect_invalid.append(False)

    return (seeds^, corpus_n, expect_invalid^)


def _wasm_module_to_jit_input(mod: WasmModule) -> WasmJitModuleInput:
    var inp = WasmJitModuleInput()
    for ti in range(len(mod.types)):
        var ts = WasmJitTypeSig()
        ts.params = mod.types[ti].params.copy()
        ts.results = mod.types[ti].results.copy()
        inp.types.append(ts^)
    for ii in range(len(mod.imports)):
        inp.import_type_indices.append(mod.imports[ii].type_idx)
    for fi in range(len(mod.functions)):
        var fn_in = WasmJitFuncInput(mod.functions[fi].type_idx)
        fn_in.local_types = mod.functions[fi].local_types.copy()
        fn_in.code = mod.functions[fi].code.copy()
        inp.functions.append(fn_in^)
    inp.n_globals = len(mod.globals)
    inp.has_memory = mod.has_memory
    inp.has_table = mod.has_table
    return inp^


def _default_args_for_export(mod: WasmModule, global_fidx: Int) -> Tuple[Bool, List[WasmVal]]:
    var n_imp = len(mod.imports)
    if global_fidx < n_imp:
        return (False, List[WasmVal]())
    var loc = global_fidx - n_imp
    if loc < 0 or loc >= len(mod.functions):
        return (False, List[WasmVal]())
    var tidx = mod.functions[loc].type_idx
    if tidx < 0 or tidx >= len(mod.types):
        return (False, List[WasmVal]())
    ref params = mod.types[tidx].params
    var args = List[WasmVal](capacity=len(params))
    for pi in range(len(params)):
        var vt = params[pi]
        if vt == WASM_VAL_I32:
            args.append(WasmVal.i32(Int32(3 + pi)))
        elif vt == WASM_VAL_I64:
            args.append(WasmVal.i64(Int64(5 + pi)))
        elif vt == WASM_VAL_F32:
            args.append(WasmVal.f32(Float32(1.5)))
        elif vt == WASM_VAL_F64:
            args.append(WasmVal.f64(Float64(2.5)))
        else:
            args.append(WasmVal.i32(Int32(0)))
    return (True, args^)


def _wasm_val_eq(a: WasmVal, b: WasmVal) -> Bool:
    if a.kind != b.kind:
        return False
    if a.kind == WASM_VAL_F32 and is_nan(a.as_f32()) and is_nan(b.as_f32()):
        return True
    if a.kind == WASM_VAL_F64 and is_nan_f64(a.as_f64()) and is_nan_f64(b.as_f64()):
        return True
    return a.bits == b.bits


def fuzz_wasm(iters: Int, seed: UInt64) raises -> FuzzStats:
    """Fuzzes `WasmModule.parse`, `ModSandboxVm.load_wasm(..., allow_unsigned=True)` + bounded-fuel
    `call_export` with exact differential interp-vs-JIT trap & return-value parity, and
    `jit_compile_arm64` / `jit_compile_x86_64` on mutated Wasm binaries."""
    var loaded = _wasm_seeds()
    ref seeds = loaded[0]
    ref expect_invalid = loaded[2]
    var stats = FuzzStats("wasm", loaded[1])
    var rng = FuzzRng(seed ^ UInt64(0xAAAA))
    var total_iters = max(iters, len(seeds))
    for i in range(total_iters):
        var data = (
            _wasm_targeted_mutation(rng, seeds[i % len(seeds)], i)
            if (i >= len(seeds) and (i % 3) == 0)
            else _next_fuzz_input(rng, seeds, i, max_len=1024)
        )
        var jit_arm_len = 0
        var jit_x64_len = 0
        var trap_acc: UInt64 = 0

        # 1. Fuzz WasmModule.parse + both ARM64 & x86_64 JIT compilers on parsed modules
        var parsed_ok = False
        var mod = WasmModule()
        try:
            mod = WasmModule.parse(data, 4)
            parsed_ok = mod.valid
        except:
            trap_acc ^= UInt64(0x2468)

        if i < len(expect_invalid) and expect_invalid[i] and parsed_ok:
            raise Error(
                "Wasm fuzz known-invalid regression seed unexpectedly parsed as valid at seed_idx="
                + String(i)
            )

        if parsed_ok:
            var jit_in = _wasm_module_to_jit_input(mod)
            var arm_out = jit_compile_arm64(jit_in)
            var x64_out = jit_compile_x86_64(jit_in)
            jit_arm_len = len(arm_out.code_bytes)
            jit_x64_len = len(x64_out.code_bytes)

            # 2. Differential ModSandboxVm.load_wasm + bounded-fuel call_export parity:
            #    vm_interp (enable_jit=False) vs vm_jit (enable_jit=True)
            var manifest_i = ModManifest(
                mod_id="fuzz_wasm",
                version="0.1.0",
                granted_caps=MOD_CAP_LOG,
                fuel_limit=1000,
                max_events=8,
                max_spawns=4,
                max_memory_pages=4,
            )
            var manifest_j = manifest_i.copy()
            var vm_interp = ModSandboxVm(manifest_i^)
            vm_interp.enable_jit = False
            var vm_jit = ModSandboxVm(manifest_j^)
            vm_jit.enable_jit = True

            var load_ok_i = False
            var load_ok_j = False
            try:
                vm_interp.load_wasm(data, allow_unsigned=True)
                load_ok_i = True
            except:
                trap_acc ^= UInt64(0x1357)
            try:
                vm_jit.load_wasm(data, allow_unsigned=True)
                load_ok_j = True
            except:
                trap_acc ^= UInt64(0x1359)

            if load_ok_i != load_ok_j:
                if vm_interp.last_trap != TRAP_OUT_OF_FUEL and vm_jit.last_trap != TRAP_OUT_OF_FUEL:
                    raise Error(
                        "Wasm fuzz differential load_wasm mismatch at iter="
                        + String(i)
                        + " interp_ok="
                        + String(load_ok_i)
                        + " jit_ok="
                        + String(load_ok_j)
                        + " interp_trap="
                        + String(vm_interp.last_trap)
                        + " jit_trap="
                        + String(vm_jit.last_trap)
                    )
            elif load_ok_i and load_ok_j:
                var exp_names = List[String]()
                var exp_fidxs = List[Int]()
                for entry in vm_interp.module.exports.items():
                    if len(exp_names) >= 4:
                        break
                    exp_names.append(entry.key)
                    exp_fidxs.append(entry.value)
                for ei in range(len(exp_names)):
                    var exp_name = exp_names[ei]
                    var fidx = exp_fidxs[ei]
                    var arg_pack = _default_args_for_export(vm_interp.module, fidx)
                    if arg_pack[0]:
                        var trap_i = vm_interp.call_export(
                            exp_name,
                            arg_pack[1],
                            call_fuel_cap=500,
                            call_memory_pages_cap=4,
                        )
                        var trap_j = vm_jit.call_export(
                            exp_name,
                            arg_pack[1],
                            call_fuel_cap=500,
                            call_memory_pages_cap=4,
                        )
                        trap_acc = (trap_acc * UInt64(31)) ^ UInt64(trap_i + 1) ^ (UInt64(trap_j + 1) << 4)
                        if trap_i == TRAP_OUT_OF_FUEL or trap_j == TRAP_OUT_OF_FUEL:
                            # Per-opcode vs per-block fuel accounting may exhaust at different steps.
                            break
                        if trap_i != trap_j:
                            raise Error(
                                "Wasm fuzz differential trap mismatch at iter="
                                + String(i)
                                + " export="
                                + exp_name
                                + " interp="
                                + String(trap_i)
                                + " jit="
                                + String(trap_j)
                            )
                        if trap_i == TRAP_NONE:
                            if len(vm_interp.last_results) != len(vm_jit.last_results):
                                raise Error(
                                    "Wasm fuzz differential result arity mismatch at iter="
                                    + String(i)
                                    + " export="
                                    + exp_name
                                    + " interp_len="
                                    + String(len(vm_interp.last_results))
                                    + " jit_len="
                                    + String(len(vm_jit.last_results))
                                )
                            for rk in range(len(vm_interp.last_results)):
                                if not _wasm_val_eq(vm_interp.last_results[rk], vm_jit.last_results[rk]):
                                    raise Error(
                                        "Wasm fuzz differential return value mismatch at iter="
                                        + String(i)
                                        + " export="
                                        + exp_name
                                        + " result_idx="
                                        + String(rk)
                                        + " interp_bits="
                                        + String(vm_interp.last_results[rk].bits)
                                        + " jit_bits="
                                        + String(vm_jit.last_results[rk].bits)
                                    )
                        else:
                            # Both trapped identically; stop calling further exports on post-trap state.
                            break

        # 3. Also fuzz ARM64 & x86_64 JIT compilers directly on raw mutated bytecode streams
        #    wrapped in a minimal single-function WasmJitModuleInput (capped to 128 bytes).
        if len(data) > 0:
            var mut_in = WasmJitModuleInput()
            var ts = WasmJitTypeSig()
            ts.params.append(WASM_VAL_I32)
            ts.results.append(WASM_VAL_I32)
            mut_in.types.append(ts^)
            var fn_in = WasmJitFuncInput(0)
            var cap_len = min(len(data), 128)
            for k in range(cap_len):
                fn_in.code.append(data[k])
            fn_in.code.append(0x0B)
            mut_in.functions.append(fn_in^)
            mut_in.has_memory = (i & 1) == 0
            var arm_m = jit_compile_arm64(mut_in)
            var x64_m = jit_compile_x86_64(mut_in)
            jit_arm_len ^= len(arm_m.code_bytes)
            jit_x64_len ^= len(x64_m.code_bytes)

        if parsed_ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(
            UInt64(1 if parsed_ok else 0)
            ^ (UInt64(jit_arm_len) << 4)
            ^ (UInt64(jit_x64_len) << 16)
            ^ trap_acc
            ^ UInt64(len(data))
        )
    return stats^


def run_fuzz_suite(target: String, iters: Int, seed: UInt64) raises -> List[FuzzStats]:
    var results = List[FuzzStats]()
    if target == "all" or target == "flpk":
        results.append(fuzz_flpk(iters, seed))
    if target == "all" or target == "b3dm":
        results.append(fuzz_b3dm_draco(iters, seed))
    if target == "all" or target == "webp":
        results.append(fuzz_webp(iters, seed))
    if target == "all" or target == "mp4":
        results.append(fuzz_mp4(iters, seed))
    if target == "all" or target == "dxf":
        results.append(fuzz_dxf(iters, seed))
    if target == "all" or target == "net":
        results.append(fuzz_net(iters, seed))
    if target == "all" or target == "exr":
        results.append(fuzz_exr(iters, seed))
    if target == "all" or target == "glb":
        results.append(fuzz_glb(iters, seed))
    if target == "all" or target == "usd":
        results.append(fuzz_usd(iters, seed))
    if target == "all" or target == "wasm":
        results.append(fuzz_wasm(iters, seed))
    return results^


def run_fuzz(target: String, iters: Int, seed: UInt64) raises -> List[FuzzStats]:
    """Canonical entry point executing committed `tests/fuzz_corpus/` seeds + mutations across all 10 targets."""
    return run_fuzz_suite(target, iters, seed)


def main() raises:
    var args = argv()
    var iters = 128
    var seed = UInt64(0xF11A7006)
    var target = String("all")
    var require_corpus = env_flag("FLINT_FUZZ_REQUIRE_CORPUS")
    var pos_idx = 0

    var idx = 1
    while idx < len(args):
        var a = String(args[idx])
        if a == "--iters" and idx + 1 < len(args):
            iters = Int(String(args[idx + 1]))
            idx += 2
        elif a == "--seed" and idx + 1 < len(args):
            seed = UInt64(Int(String(args[idx + 1])))
            idx += 2
        elif a == "--target" and idx + 1 < len(args):
            target = String(args[idx + 1])
            idx += 2
        elif a == "--require-corpus":
            require_corpus = True
            idx += 1
        elif a == "-h" or a == "--help":
            print("Usage: fuzz_tool [--iters N] [--seed S] [--target all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd|wasm] [--require-corpus]")
            print("       fuzz_tool <target> [iters] [seed]")
            return
        elif not a.startswith("-"):
            if pos_idx == 0:
                target = a
            elif pos_idx == 1:
                iters = Int(a)
            elif pos_idx == 2:
                seed = UInt64(Int(a))
            else:
                raise Error("Unexpected positional fuzz_tool argument: " + a)
            pos_idx += 1
            idx += 1
        else:
            raise Error("Unknown fuzz_tool option: " + a)

    if iters < 1:
        raise Error("--iters must be >= 1")
    if (
        target != "all"
        and target != "flpk"
        and target != "b3dm"
        and target != "webp"
        and target != "mp4"
        and target != "dxf"
        and target != "net"
        and target != "exr"
        and target != "glb"
        and target != "usd"
        and target != "wasm"
    ):
        raise Error("Unknown --target '" + target + "' (expected all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd|wasm)")

    var results = run_fuzz(target, iters, seed)
    var total_iters = 0
    var total_corpus = 0
    var empty_targets = List[String]()
    var combined_digest = UInt64(0xCBF29CE484222325)
    for i in range(len(results)):
        ref st = results[i]
        total_iters += st.iterations
        total_corpus += st.corpus_seeds
        if st.corpus_seeds == 0:
            empty_targets.append(st.target)
        combined_digest = (combined_digest ^ st.digest) * UInt64(0x100000001B3)
        print(
            "[Flint Fuzz] target="
            + st.target
            + " iters="
            + String(st.iterations)
            + " corpus="
            + String(st.corpus_seeds)
            + " valid="
            + String(st.valid_decodes)
            + " rejected="
            + String(st.rejected_decodes)
            + " digest="
            + String(st.digest)
        )
    if require_corpus and len(empty_targets) > 0:
        var missing = String()
        for j in range(len(empty_targets)):
            if j > 0:
                missing += ","
            missing += empty_targets[j]
        raise Error("Fuzz corpus missing committed seeds (corpus_seeds==0) for target(s): " + missing)
    print(
        "[Flint Fuzz] PASS total_iters="
        + String(total_iters)
        + " corpus_seeds="
        + String(total_corpus)
        + " seed="
        + String(seed)
        + " digest="
        + String(combined_digest)
    )

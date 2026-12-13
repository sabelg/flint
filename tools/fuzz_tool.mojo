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

Usage:
  flint fuzz [--iters N] [--seed S] [--target all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd]
"""
from std.benchmark import keep
from std.collections import List
from std.sys import argv
from flint.assets.city_gis import parse_3dtiles_tileset, parse_b3dm_glb_payload
from flint.assets.draco import decode_draco_raw
from flint.assets.flpk_v3 import (
    decode_audio_pcm_slab,
    decode_bvh8_collider_slab,
    decode_cooked_mesh_slab,
    decode_cooked_rig_slab,
    decode_texture_tail_slab,
    parse_flmeta_bytes,
)
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.hdr_image import decode_hdr_or_exr, encode_exr_fp16
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.usd_io import export_usda, export_usdc, export_usdz, import_usda, import_usdc, import_usdz
from flint.assets.webp import decode_webp
from flint.core.math import Vec3
from flint.net.bitpack import BitReader
from flint.net.channel import NetChannel
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.platform.os import list_directory, read_bytes
from flint.procedural.dxf import parse_dxf
from flint.studio.mp4_muxer import extract_mp4_sample, inspect_mp4_bytes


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
    var digest: UInt64

    def __init__(out self, target: String):
        self.target = target
        self.iterations = 0
        self.valid_decodes = 0
        self.rejected_decodes = 0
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


def _flpk_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
    seeds.append(_str_to_bytes("FLPK\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("CMSH\x01\x00\x00\x00\xFF\xFF\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("CTEX\x01\x00\x00\x00\x04\x00\x00\x00\x04\x00\x00\x00\x01\x00\x00\x00"))
    seeds.append(_str_to_bytes("BVH8\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("APCM\x01\x00\x00\x00\x80\xBB\x00\x00\x02\x00\x00\x00"))
    seeds.append(_str_to_bytes("CRIG\x01\x00\x00\x00\x04\x00\x00\x00"))
    seeds.append(_str_to_bytes('{"uuid":"01234567-89ab-cdef-0123-456789abcdef","kind":"mesh","version":1}'))
    return seeds^


def _b3dm_draco_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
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
    return seeds^


def _webp_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
    seeds.append(_str_to_bytes("RIFF\x18\x00\x00\x00WEBPVP8 \x0C\x00\x00\x00\x30\x01\x00\x9D\x01\x2A\x04\x00\x04\x00\x00\x00"))
    seeds.append(_str_to_bytes("RIFF\x14\x00\x00\x00WEBPVP8L\x08\x00\x00\x00\x2F\x00\x00\x00\x00\x00\x00\x00"))
    seeds.append(_str_to_bytes("RIFF\x20\x00\x00\x00WEBPVP8X\x0A\x00\x00\x00\x10\x00\x00\x00\x03\x00\x00\x03\x00\x00ALPH\x02\x00\x00\x00\x00\x00"))
    return seeds^


def _mp4_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
    seeds.append(_str_to_bytes("\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom\x00\x00\x00\x08moov\x00\x00\x00\x08mdat"))
    seeds.append(_str_to_bytes("\x00\x00\x00\x10ftypmp42\x00\x00\x00\x00\xFF\xFF\xFF\xFFmoov\x00\x00\x00\x00trak"))
    return seeds^


def _dxf_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
    seeds.append(
        _str_to_bytes(
            "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\n0\n10\n0.0\n20\n0.0\n11\n10.0\n21\n5.0\n"
            "0\nCIRCLE\n8\n0\n10\n2.0\n20\n3.0\n40\n1.5\n0\nENDSEC\n0\nEOF\n"
        )
    )
    seeds.append(_str_to_bytes("0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n90\n999999\n10\nnan\n20\ninf\n0\nEOF\n"))
    return seeds^


def _net_seeds() -> List[List[UInt8]]:
    var seeds = List[List[UInt8]]()
    var pkt = List[UInt8](length=32, fill=UInt8(0))
    pkt[0] = UInt8(0x46)  # 'F'
    pkt[1] = UInt8(0x4C)  # 'L'
    pkt[2] = UInt8(0x01)
    pkt[3] = UInt8(0x01)
    seeds.append(pkt^)
    var pkt2 = List[UInt8](length=12, fill=UInt8(0xFF))
    seeds.append(pkt2^)
    return seeds^


def fuzz_flpk(iters: Int, seed: UInt64) -> FuzzStats:
    var stats = FuzzStats("flpk")
    var rng = FuzzRng(seed ^ UInt64(0x1111))
    var seeds = _flpk_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i)
        var r_mesh = decode_cooked_mesh_slab(data)
        var r_tex = decode_texture_tail_slab(data)
        var r_bvh = decode_bvh8_collider_slab(data)
        var r_aud = decode_audio_pcm_slab(data)
        var r_rig = decode_cooked_rig_slab(data)
        var r_meta = parse_flmeta_bytes(data)
        var ok = r_mesh[0] or r_tex[0] or r_bvh[0] or r_aud[0] or r_rig[0] or r_meta[0]
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(1 if ok else 0) ^ UInt64(len(data)))
    return stats^


def fuzz_b3dm_draco(iters: Int, seed: UInt64) -> FuzzStats:
    var stats = FuzzStats("b3dm")
    var rng = FuzzRng(seed ^ UInt64(0x2222))
    var seeds = _b3dm_draco_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i)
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
    var stats = FuzzStats("webp")
    var rng = FuzzRng(seed ^ UInt64(0x3333))
    var seeds = _webp_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i)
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
    var stats = FuzzStats("mp4")
    var rng = FuzzRng(seed ^ UInt64(0x4444))
    var seeds = _mp4_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i)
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
    var stats = FuzzStats("dxf")
    var rng = FuzzRng(seed ^ UInt64(0x5555))
    var seeds = _dxf_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i)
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
    var stats = FuzzStats("net")
    var rng = FuzzRng(seed ^ UInt64(0x6666))
    var seeds = _net_seeds()
    var chan = NetChannel(NetEndpoint())
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i, max_len=1400)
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
    """Loads committed deterministic seeds from `tests/fuzz_corpus/` matching `prefix` or `suffix`."""
    var seeds = List[List[UInt8]]()
    var corpus_dir = "tests/fuzz_corpus"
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


def _exr_seeds() -> List[List[UInt8]]:
    var seeds = _load_corpus_seeds("exr_", ".exr")
    if len(seeds) == 0:
        var px = List[Vec3]()
        px.append(Vec3(1.0, 0.5, 0.25))
        px.append(Vec3(0.25, 0.75, 1.5))
        px.append(Vec3(0.5, 0.25, 0.1))
        px.append(Vec3(2.0, 1.0, 0.5))
        seeds.append(encode_exr_fp16(px, 2, 2))
    # Add an adversarial minimal OpenEXR magic header seed
    seeds.append(_str_to_bytes("\x76\x2F\x31\x01\x02\x00\x00\x00channels\x00chlist\x00\x01\x00\x00\x00\x00\x00"))
    return seeds^


def _glb_seeds() -> List[List[UInt8]]:
    var seeds = _load_corpus_seeds("glb_", ".glb")
    if len(seeds) == 0:
        var mdl = _minimal_tri_model()
        seeds.append(encode_native_glb(mdl))
    # Adversarial minimal GLB header with JSON chunk
    seeds.append(_str_to_bytes("glTF\x02\x00\x00\x00\x24\x00\x00\x00\x10\x00\x00\x00JSON{\"asset\":{}}    "))
    return seeds^


def _usd_seeds() -> List[List[UInt8]]:
    var seeds = _load_corpus_seeds("usd_", "")
    if len(seeds) == 0:
        var mdl = _minimal_tri_model()
        seeds.append(_str_to_bytes(export_usda(mdl)))
        seeds.append(export_usdc(mdl))
        seeds.append(export_usdz(mdl))
    # Adversarial Crate magic header seed
    seeds.append(_str_to_bytes("PXR-USDC\x00\x08\x00\x00\x00\x00\x00\x00\x58\x00\x00\x00\x00\x00\x00\x00"))
    return seeds^


def fuzz_exr(iters: Int, seed: UInt64) -> FuzzStats:
    var stats = FuzzStats("exr")
    var rng = FuzzRng(seed ^ UInt64(0x7777))
    var seeds = _exr_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i, max_len=2048)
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
    var stats = FuzzStats("glb")
    var rng = FuzzRng(seed ^ UInt64(0x8888))
    var seeds = _glb_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i, max_len=4096)
        var mdl = parse_native_glb(data, "fuzz.glb")
        var ok = mdl.loaded() and len(mdl.meshes) > 0
        if ok:
            stats.valid_decodes += 1
        else:
            stats.rejected_decodes += 1
        stats.iterations += 1
        stats.mix(UInt64(len(mdl.meshes)) ^ (UInt64(len(mdl.nodes)) << 8) ^ UInt64(len(data)))
    return stats^


def fuzz_usd(iters: Int, seed: UInt64) -> FuzzStats:
    var stats = FuzzStats("usd")
    var rng = FuzzRng(seed ^ UInt64(0x9999))
    var seeds = _usd_seeds()
    for i in range(iters):
        ref base = seeds[i % len(seeds)]
        var data = _mutate_bytes(rng, base, i, max_len=4096)
        var sc_c = import_usdc(data)
        var sc_z = import_usdz(data)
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


def run_fuzz_suite(target: String, iters: Int, seed: UInt64) -> List[FuzzStats]:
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
    return results^


def main() raises:
    var args = argv()
    var iters = 128
    var seed = UInt64(0xF11A7006)
    var target = String("all")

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
        elif a == "-h" or a == "--help":
            print("Usage: fuzz_tool [--iters N] [--seed S] [--target all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd]")
            return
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
    ):
        raise Error("Unknown --target '" + target + "' (expected all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd)")

    var results = run_fuzz_suite(target, iters, seed)
    var total_iters = 0
    var combined_digest = UInt64(0xCBF29CE484222325)
    for i in range(len(results)):
        ref st = results[i]
        total_iters += st.iterations
        combined_digest = (combined_digest ^ st.digest) * UInt64(0x100000001B3)
        print(
            "[Flint Fuzz] target="
            + st.target
            + " iters="
            + String(st.iterations)
            + " valid="
            + String(st.valid_decodes)
            + " rejected="
            + String(st.rejected_decodes)
            + " digest="
            + String(st.digest)
        )
    print(
        "[Flint Fuzz] PASS total_iters="
        + String(total_iters)
        + " seed="
        + String(seed)
        + " digest="
        + String(combined_digest)
    )

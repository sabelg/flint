"""V37 Stream 5 Verification & Benchmark Suite:
1. `jpeg.mojo` integer LLM butterfly IDCT + 10-bit Huffman LUT + specialized YCbCr->RGB accuracy & speed.
2. `bc_compress.mojo` zero-malloc multi-mode BC7, fast SIMD8 Mode-6 BC7, and analytical zero-sqrt BC5 quality & speed.
3. Live Khronos Sponza `.gltf` direct single-parse + parallel 20-core image decode + `sota_prepare_model` benchmark.
"""
from std.collections import List
from std.math import cos, max, min, sqrt
from std.testing import assert_equal, assert_true
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.platform.os import file_size, get_time, read_bytes
from flint.assets.jpeg import (
    _jpeg_idct_store_i32,
    decode_jpeg,
    encode_jpeg_baseline,
)
from flint.assets.bc_compress import (
    compute_argb_psnr_db,
    decode_bc5_normals,
    decode_bc7_rgba,
    downsample_argb_2x,
    encode_bc5_argb,
    encode_bc5_normals,
    encode_bc5_normals_rgba8,
    encode_bc7_rgba,
    encode_bc7_rgba_scalar_reference,
    encode_bc7_rgba_simd,
)
from flint.assets.glb_native import load_native_model_file
from flint.render.sota_perf_upload import (
    SotaPreparedModel,
    sota_prepare_model,
    sota_upload_worker_count,
)


def _ref_cosine_idct_8x8(coeff: Array[Int32, 64]) -> Array[UInt8, 64]:
    """Exact double-precision reference 2D cosine IDCT for bit-accuracy validation."""
    var ws = Array[Float64, 64](fill=0.0)
    var inv_sqrt2 = 1.0 / sqrt(2.0)
    comptime PI = 3.14159265358979323846
    for y in range(8):
        for x in range(8):
            var acc = 0.0
            for u in range(8):
                var w = cos(Float64((2 * x + 1) * u) * PI / 16.0)
                if u == 0:
                    w *= inv_sqrt2
                acc += Float64(coeff[y * 8 + u]) * w
            ws[y * 8 + x] = acc
    var out = Array[UInt8, 64](fill=0)
    for y in range(8):
        for x in range(8):
            var acc = 0.0
            for v in range(8):
                var w = cos(Float64((2 * y + 1) * v) * PI / 16.0)
                if v == 0:
                    w *= inv_sqrt2
                acc += ws[v * 8 + x] * w
            var val = acc * 0.25 + 128.0
            if val <= 0.0:
                out[y * 8 + x] = UInt8(0)
            elif val >= 255.0:
                out[y * 8 + x] = UInt8(255)
            else:
                out[y * 8 + x] = UInt8(Int(val + 0.5))
    return out^


def test_jpeg_idct_and_roundtrip() raises:
    # 1. Verify integer LLM butterfly IDCT vs exact Float64 cosine reference over 200 diverse 8x8 blocks
    var max_delta = 0
    var sq_err_sum = 0.0
    var total_samples = 0
    var seed = UInt64(0x9E3779B97F4A7C15)
    var fast_buf = List[UInt8](length=64, fill=0)

    for blk in range(200):
        var coeff = Array[Int32, 64](fill=0)
        seed = seed * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        coeff[0] = Int32(Int((seed >> 33) % 1200) - 600)
        var ac_count = 0
        if blk > 0:  # blk 0 tests DC-only fast path
            for k in range(1, 64):
                seed = seed * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                if ((seed >> 40) & 3) == 0:
                    var amp = max(4, 160 - k * 2)
                    coeff[k] = Int32(Int((seed >> 16) % UInt64(amp * 2)) - amp)
                    ac_count += 1
        var ref_out = _ref_cosine_idct_8x8(coeff)
        _jpeg_idct_store_i32(coeff, fast_buf, 8, 0, 0, ac_count)
        for i in range(64):
            var d = abs(Int(ref_out[i]) - Int(fast_buf[i]))
            if d > max_delta:
                max_delta = d
            sq_err_sum += Float64(d * d)
            total_samples += 1

    var mse = sq_err_sum / Float64(total_samples)
    var psnr = 99.0 if mse < 1e-9 else (3.01029995664 * Float64(sqrt(1.0)) * (10.0 * 0.301029995664 * 0.0))
    # Compute exact PSNR via log2: 10*log10(255^2 / mse)
    var ref_px = List[UInt32](length=64, fill=0)
    var cmp_px = List[UInt32](length=64, fill=0)
    var test_c = Array[Int32, 64](fill=0)
    test_c[0] = 240; test_c[1] = -95; test_c[8] = 72; test_c[9] = -40; test_c[16] = 25; test_c[2] = -33
    var ref_b = _ref_cosine_idct_8x8(test_c)
    _jpeg_idct_store_i32(test_c, fast_buf, 8, 0, 0, 5)
    for i in range(64):
        var rv = UInt32(ref_b[i])
        var fv = UInt32(fast_buf[i])
        ref_px[i] = UInt32(0xFF000000) | (rv << 16) | (rv << 8) | rv
        cmp_px[i] = UInt32(0xFF000000) | (fv << 16) | (fv << 8) | fv
    var blk_psnr = compute_argb_psnr_db(ref_px, cmp_px)
    _ = psnr
    print(
        "[JPEG IDCT] 200 blocks (12,800 samples): max |delta| =",
        max_delta,
        "MSE =",
        mse,
        "sample block PSNR =",
        blk_psnr,
        "dB",
    )
    assert_true(max_delta <= 2)
    assert_true(blk_psnr > Float32(45.0))

    # 2. Baseline encode + decode roundtrip (4:4:4 fast path)
    var w = 128
    var h = 128
    var src = List[UInt32](length=w * h, fill=0xFF000000)
    for y in range(h):
        for x in range(w):
            var r = (x * 2) & 255
            var g = (y * 2) & 255
            var b = ((x + y) * 3 // 2) & 255
            src[y * w + x] = UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
    var jpg = encode_jpeg_baseline(src, w, h, quality=95)
    assert_true(len(jpg) > 200)
    var dec = decode_jpeg(jpg, 1024)
    assert_true(dec.valid)
    assert_equal(dec.width, w)
    assert_equal(dec.height, h)
    var rt_psnr = compute_argb_psnr_db(src, dec.pixels)
    print("[JPEG Roundtrip 128x128 Q95] PSNR =", rt_psnr, "dB")
    assert_true(rt_psnr > Float32(36.0))

    # 3. Real Sponza JPEG decode benchmark
    var sponza_jpg = "/home/user/flint-models/_scenes/sponza_khronos/8773302468495022225.jpg"
    if file_size(sponza_jpg) > 0:
        var raw = read_bytes(sponza_jpg)
        var t0 = get_time()
        var img = decode_jpeg(raw, 4096)
        var dt_ms = (get_time() - t0) * 1000.0
        assert_true(img.valid)
        assert_true(img.width > 0 and img.height > 0)
        assert_equal(len(img.pixels), img.width * img.height)
        print(
            "[JPEG Sponza Real File]",
            img.width,
            "x",
            img.height,
            "decoded in",
            dt_ms,
            "ms",
        )


def test_bc7_and_bc5_quality_and_speed() raises:
    # Load a real Sponza texture (resize/crop to 1024x1024) or synthesize a rich 1024x1024 texture
    var w = 1024
    var h = 1024
    var tex_px = List[UInt32]()
    var sponza_jpg = "/home/user/flint-models/_scenes/sponza_khronos/8773302468495022225.jpg"
    if file_size(sponza_jpg) > 0:
        var img = decode_jpeg(read_bytes(sponza_jpg), 1024)
        if img.valid and img.width == 1024 and img.height == 1024:
            tex_px = img.pixels.copy()
    if len(tex_px) != w * h:
        tex_px = List[UInt32](length=w * h, fill=0xFF000000)
        for y in range(h):
            for x in range(w):
                var r = (x * 255 // w) ^ ((y >> 3) & 31)
                var g = (y * 255 // h) ^ ((x >> 4) & 31)
                var b = ((x + y) * 127 // w) & 255
                tex_px[y * w + x] = UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)

    # 1. Scalar reference baseline timing (1024x1024)
    var t0 = get_time()
    var bc7_ref = encode_bc7_rgba_scalar_reference(tex_px, w, h)
    var ref_ms = (get_time() - t0) * 1000.0
    var dec_ref = decode_bc7_rgba(bc7_ref, w, h)
    var psnr_ref = compute_argb_psnr_db(tex_px, dec_ref)

    # 2. Zero-malloc Multi-Mode BC7 (1 thread)
    t0 = get_time()
    var bc7_mm = encode_bc7_rgba(tex_px, w, h, multi_mode=True)
    var mm_ms = (get_time() - t0) * 1000.0
    var dec_mm = decode_bc7_rgba(bc7_mm, w, h)
    var psnr_mm = compute_argb_psnr_db(tex_px, dec_mm)

    # 3. Fast Mode-6-only BC7 (1 thread)
    t0 = get_time()
    var bc7_m6 = encode_bc7_rgba(tex_px, w, h, fast_mode6_only=True)
    var m6_ms = (get_time() - t0) * 1000.0
    var dec_m6 = decode_bc7_rgba(bc7_m6, w, h)
    var psnr_m6 = compute_argb_psnr_db(tex_px, dec_m6)

    # 4. Fast Mode-6-only & Zero-Malloc Multi-Mode BC7 on JobPool (warm pool)
    var pool = JobPool()
    var nw = min(16, max(1, sota_upload_worker_count()))
    _ = pool.start(nw)
    _ = encode_bc7_rgba_simd(tex_px, 64, 64, pool, fast_mode6_only=True)  # warm worker threads
    t0 = get_time()
    var bc7_mt = encode_bc7_rgba_simd(tex_px, w, h, pool, fast_mode6_only=True)
    var mt_ms = (get_time() - t0) * 1000.0
    t0 = get_time()
    var bc7_mm_mt = encode_bc7_rgba_simd(tex_px, w, h, pool, multi_mode=True)
    var mm_mt_ms = (get_time() - t0) * 1000.0
    pool.stop()
    var dec_mt = decode_bc7_rgba(bc7_mt, w, h)
    var psnr_mt = compute_argb_psnr_db(tex_px, dec_mt)
    var dec_mm_mt = decode_bc7_rgba(bc7_mm_mt, w, h)
    var psnr_mm_mt = compute_argb_psnr_db(tex_px, dec_mm_mt)

    print("[BC7 1024x1024] scalar_ref (1T):", ref_ms, "ms, PSNR =", psnr_ref, "dB")
    print("[BC7 1024x1024] zero-malloc multi_mode (1T):", mm_ms, "ms, PSNR =", psnr_mm, "dB")
    print("[BC7 1024x1024] zero-malloc multi_mode (", nw, "T):", mm_mt_ms, "ms, PSNR =", psnr_mm_mt, "dB")
    print("[BC7 1024x1024] fast_mode6_only (1T):", m6_ms, "ms, PSNR =", psnr_m6, "dB, speedup vs ref =", ref_ms / max(0.01, m6_ms), "x")
    print("[BC7 1024x1024] fast_mode6_only (", nw, "T):", mt_ms, "ms, PSNR =", psnr_mt, "dB, speedup vs ref =", ref_ms / max(0.01, mt_ms), "x")
    assert_true(psnr_mm > Float32(36.0))
    assert_true(psnr_mm_mt > Float32(36.0))
    assert_true(psnr_m6 > Float32(36.0))
    assert_true(psnr_mt > Float32(36.0))
    assert_equal(len(bc7_m6), len(bc7_mt))

    # 5. Fast analytical BC5 (Vec3 + direct RGBA8 mip chain)
    var norm_px = List[UInt32](length=w * h, fill=0xFF8080FF)
    var norm_v = List[Vec3](capacity=w * h)
    for y in range(h):
        for x in range(w):
            var nx = Float32(((x * 7 + y * 3) & 255) - 128) / Float32(256.0)
            var ny = Float32(((y * 5 - x * 2) & 255) - 128) / Float32(256.0)
            var nz = sqrt(max(Float32(0.05), Float32(1.0) - nx * nx - ny * ny))
            var v = Vec3(nx, ny, nz).normalized()
            norm_v.append(v)
            var rx = max(0, min(255, Int((v.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
            var ry = max(0, min(255, Int((v.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
            var rz = max(0, min(255, Int((v.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
            norm_px[y * w + x] = UInt32(0xFF000000) | (UInt32(rx) << 16) | (UInt32(ry) << 8) | UInt32(rz)

    t0 = get_time()
    var bc5_v = encode_bc5_normals(norm_v, w, h)
    var bc5_v_ms = (get_time() - t0) * 1000.0

    t0 = get_time()
    var bc5_mips = encode_bc5_normals_rgba8(norm_px, w, h, 8)
    var bc5_rgba_ms = (get_time() - t0) * 1000.0

    assert_equal(len(bc5_mips), 8)
    var dec_n = decode_bc5_normals(bc5_mips[0], w, h)
    assert_equal(len(dec_n), w * h)
    var max_ang_err = Float32(0.0)
    var sq_n = Float64(0.0)
    for i in range(0, w * h, 17):
        var a = norm_v[i]
        var b = dec_n[i]
        var d = a.dot(b)
        var err = max(Float32(0.0), Float32(1.0) - d)
        if err > max_ang_err:
            max_ang_err = err
        sq_n += Float64((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z))
    var n_rmse = sqrt(sq_n / Float64((w * h + 16) // 17))
    print(
        "[BC5 1024x1024] Vec3 (1 mip):",
        bc5_v_ms,
        "ms | direct RGBA8 (8 mips):",
        bc5_rgba_ms,
        "ms | normal RMSE =",
        n_rmse,
        "max(1-dot) =",
        max_ang_err,
    )
    assert_true(n_rmse < 0.02)
    assert_equal(len(bc5_v), (w // 4) * (h // 4) * 16)


def test_live_sponza_load_and_prepare() raises:
    var sponza_path = "/home/user/flint-models/_scenes/sponza_khronos/Sponza.gltf"
    if file_size(sponza_path) <= 0:
        print("[SKIP] Sponza.gltf not present at", sponza_path)
        return

    var t0 = get_time()
    var model = load_native_model_file(sponza_path)
    var load_ms = (get_time() - t0) * 1000.0

    var total_tris = 0
    for m in range(len(model.meshes)):
        total_tris += len(model.meshes[m].indices) // 3

    var valid_tex = 0
    for t in range(len(model.textures)):
        ref tx = model.textures[t]
        if tx.width > 0 and tx.height > 0 and len(tx.pixels) == tx.width * tx.height:
            valid_tex += 1

    print(
        "[SPONZA LOAD] meshes =",
        len(model.meshes),
        "| tris =",
        total_tris,
        "| textures =",
        len(model.textures),
        "(valid:",
        valid_tex,
        ") | load_ms =",
        load_ms,
        "ms",
    )
    assert_equal(len(model.meshes), 103)
    assert_equal(total_tris, 262267)
    assert_equal(len(model.textures), 69)
    assert_equal(valid_tex, 69)

    # Benchmark `sota_prepare_model` (all 69 textures BC7/BC5 mip chains on JobPool)
    var n_tex = len(model.textures)
    var n_mesh = len(model.meshes)
    var want_albedo = List[Bool](length=n_tex, fill=False)
    var want_normal = List[Bool](length=n_tex, fill=False)
    var want_orm = List[Bool](length=n_tex, fill=False)
    var want_dag = List[Bool](length=n_mesh, fill=False)
    for m in range(n_mesh):
        ref ms = model.meshes[m]
        if ms.texture >= 0 and ms.texture < n_tex:
            want_albedo[ms.texture] = True
        if ms.normal_orm_texture >= 0 and ms.normal_orm_texture < n_tex:
            want_normal[ms.normal_orm_texture] = True
        if ms.orm_texture >= 0 and ms.orm_texture < n_tex:
            want_orm[ms.orm_texture] = True

    var pool = JobPool()
    var nw = sota_upload_worker_count()
    _ = pool.start(nw)
    var prep = SotaPreparedModel()
    var t1 = get_time()
    _ = sota_prepare_model(
        model,
        prep,
        pool,
        want_albedo,
        want_normal,
        want_orm,
        want_dag,
        1024,
        "",
        0,
        True,
    )
    var prep_ms = (get_time() - t1) * 1000.0
    pool.stop()

    var ready_albedo = 0
    var ready_normal = 0
    var ready_orm = 0
    for t in range(n_tex):
        if prep.has_texture(0, t):
            ready_albedo += 1
        if prep.has_texture(1, t):
            ready_normal += 1
        if prep.has_texture(2, t):
            ready_orm += 1

    print(
        "[SPONZA PREPARE] jobs =",
        prep.jobs,
        "on",
        prep.workers,
        "workers (albedo:",
        ready_albedo,
        "normal:",
        ready_normal,
        "orm:",
        ready_orm,
        ") | tex_prep_ms =",
        prep_ms,
        "ms | total load+tex_prep =",
        load_ms + prep_ms,
        "ms",
    )
    assert_true(ready_albedo > 0 and ready_normal > 0 and ready_orm > 0)


def main() raises:
    test_jpeg_idct_and_roundtrip()
    test_bc7_and_bc5_quality_and_speed()
    test_live_sponza_load_and_prepare()
    print("[PASS] test_v37_fast_load_bc7")

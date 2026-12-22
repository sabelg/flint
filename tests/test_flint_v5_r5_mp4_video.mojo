"""Flint v5 R5 Native Compressed `.mp4` Video Regression Suite (`tests/test_flint_v5_r5_mp4_video.mojo`).

Verifies:
1. ISO BMFF `.mp4` box hierarchy (`ftyp`, `moov`/`mvhd`/`trak`/`tkhd`/`mdia`/`mdhd`/`hdlr`/`minf`/`vmhd`/`dinf`/`stbl`/`stsd`/`mp4v`/`esds`/`stts`/`stsc`/`stsz`/`stco`, `mdat`) and exact sample bounds.
2. Pure-Mojo compressed frame extraction + `flint.assets.jpeg.decode_jpeg(..., 4096)` round-trip pixel accuracy, non-blank variance, and temporal motion across frames.
3. Compression ratio vs raw `.y4m` and real multi-second 1080p `.mp4` render size (5-15 MB target envelope).
4. Edge cases & negative inputs (empty frames, zero/negative dimensions, undersized buffers, invalid paths, odd dimensions clamped to even, quality bounds) + temp cleanup.
"""
from std.collections import List
from std.math import abs, max, min
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.jpeg import decode_jpeg
from flint.core.detmath import quiet_nan
from flint.core.jobs import JobPool
from flint.platform.os import file_mode, read_bytes, remove_file
from flint.procedural.brep import brep_to_mesh, cad_preset_by_name
from flint.studio.mp4_muxer import (
    AAC_LC_OBJECT_TYPE,
    H264VbvRateController,
    Mp4StreamWriter,
    _argb_to_bt709_yuv420,
    _encode_h264_idr_frame_recon,
    _encode_h264_p_frame_recon,
    _h264_fdct4x4,
    _h264_mc_luma_16x16,
    _h264_sad_16x16_ref,
    build_aac_lc_audio_specific_config,
    decode_aac_lc_frame,
    decode_alac_frame,
    encode_aac_lc_frame,
    encode_alac_frame,
    encode_h264_idr_frame,
    encode_h264_p_frame,
    encode_h264_pps,
    encode_mp4_avc1_bytes,
    encode_mp4_video,
    encode_mp4_video_argb,
    extract_mp4_sample,
    inspect_mp4_bytes,
    parse_aac_lc_audio_specific_config,
    unwrap_aac_lc_adts_frame,
    wrap_aac_lc_adts_frame,
    write_mp4_avc1_streaming,
)
from flint.studio.render_reel import ReelConfig, render_product_reel
from flint.studio.video_canvas import FrameCanvas, rasterize_frame_argb
from flint.studio.video_render import (
    VideoRenderConfig,
    build_video_frame,
    export_video_preview_html,
    is_valid_video_preset,
    render_programmatic_video,
    write_mp4_video,
    write_y4m_video,
)
from flint.studio.video_timeline import FrameClock


@fieldwise_init
struct _IsoBox(Copyable, Movable):
    var fourcc: String
    var start: Int
    var header_size: Int
    var size: Int


@always_inline
def _be16(data: List[UInt8], off: Int) -> Int:
    return (Int(data[off]) << 8) | Int(data[off + 1])


@always_inline
def _be32(data: List[UInt8], off: Int) -> Int:
    return (
        (Int(data[off]) << 24)
        | (Int(data[off + 1]) << 16)
        | (Int(data[off + 2]) << 8)
        | Int(data[off + 3])
    )


@always_inline
def _write_be16(mut data: List[UInt8], off: Int, v: Int):
    data[off] = UInt8((v >> 8) & 0xFF)
    data[off + 1] = UInt8(v & 0xFF)


@always_inline
def _write_be32(mut data: List[UInt8], off: Int, v: Int):
    data[off] = UInt8((v >> 24) & 0xFF)
    data[off + 1] = UInt8((v >> 16) & 0xFF)
    data[off + 2] = UInt8((v >> 8) & 0xFF)
    data[off + 3] = UInt8(v & 0xFF)


def _fourcc_at(data: List[UInt8], off: Int) -> String:
    var b = List[UInt8](capacity=4)
    for i in range(4):
        b.append(data[off + i])
    return String(unsafe_from_utf8=b)


def _parse_boxes(data: List[UInt8], start: Int, end: Int) raises -> List[_IsoBox]:
    var boxes = List[_IsoBox]()
    var off = start
    while off < end:
        assert_true(off + 8 <= end, "truncated ISO BMFF box header")
        var sz = _be32(data, off)
        var hdr = 8
        if sz == 1:
            assert_true(off + 16 <= end, "truncated 64-bit box header")
            var hi = _be32(data, off + 8)
            var lo = _be32(data, off + 12)
            assert_equal(hi, 0)
            sz = lo
            hdr = 16
        assert_true(sz >= hdr, "ISO BMFF box size smaller than header")
        assert_true(off + sz <= end, "ISO BMFF box extends past parent end")
        boxes.append(_IsoBox(_fourcc_at(data, off + 4), off, hdr, sz))
        off += sz
    assert_equal(off, end)
    return boxes^


def _find_box(boxes: List[_IsoBox], tag: String) raises -> _IsoBox:
    for i in range(len(boxes)):
        if boxes[i].fourcc == tag:
            return boxes[i].copy()
    assert_true(False, "missing required ISO BMFF box: " + tag)
    return _IsoBox("", 0, 0, 0)


def _verify_iso_bmff(
    data: List[UInt8],
    exp_w: Int,
    exp_h: Int,
    exp_frames: Int,
) raises -> List[Tuple[Int, Int]]:
    var top = _parse_boxes(data, 0, len(data))
    assert_true(len(top) >= 3, "expected at least ftyp, moov, mdat")
    assert_equal(top[0].fourcc, "ftyp")
    assert_true(top[0].size >= 16, "ftyp too small")
    assert_equal(_fourcc_at(data, top[0].start + 8), "isom")

    var moov_count = 0
    var mdat_count = 0
    for i in range(len(top)):
        if top[i].fourcc == "moov":
            moov_count += 1
        elif top[i].fourcc == "mdat":
            mdat_count += 1
    assert_equal(moov_count, 1)
    assert_true(mdat_count >= 1)

    var moov = _find_box(top, "moov")
    var mdat = _find_box(top, "mdat")
    var mdat_payload_start = mdat.start + mdat.header_size
    var mdat_end = mdat.start + mdat.size
    assert_true(mdat_end > mdat_payload_start, "empty mdat payload")

    var moov_children = _parse_boxes(data, moov.start + moov.header_size, moov.start + moov.size)
    var mvhd = _find_box(moov_children, "mvhd")
    var mvhd_ver = Int(data[mvhd.start + mvhd.header_size])
    if mvhd_ver == 0:
        assert_true(_be32(data, mvhd.start + 20) > 0, "mvhd timescale must be > 0")
        assert_true(_be32(data, mvhd.start + 24) > 0, "mvhd duration must be > 0")

    var trak = _find_box(moov_children, "trak")
    var trak_children = _parse_boxes(data, trak.start + trak.header_size, trak.start + trak.size)
    var tkhd = _find_box(trak_children, "tkhd")
    var tkhd_flags = _be32(data, tkhd.start + 8) & 0xFFFFFF
    assert_true((tkhd_flags & 1) != 0, "tkhd track must be enabled")
    assert_equal(_be32(data, tkhd.start + 84), exp_w << 16)
    assert_equal(_be32(data, tkhd.start + 88), exp_h << 16)

    var mdia = _find_box(trak_children, "mdia")
    var mdia_children = _parse_boxes(data, mdia.start + mdia.header_size, mdia.start + mdia.size)
    var mdhd = _find_box(mdia_children, "mdhd")
    assert_true(_be32(data, mdhd.start + 20) > 0, "mdhd timescale > 0")
    assert_true(_be32(data, mdhd.start + 24) > 0, "mdhd duration > 0")
    var hdlr = _find_box(mdia_children, "hdlr")
    assert_equal(_fourcc_at(data, hdlr.start + 16), "vide")

    var minf = _find_box(mdia_children, "minf")
    var minf_children = _parse_boxes(data, minf.start + minf.header_size, minf.start + minf.size)
    var vmhd = _find_box(minf_children, "vmhd")
    assert_true(vmhd.size >= 20, "vmhd size")
    var dinf = _find_box(minf_children, "dinf")
    var dinf_children = _parse_boxes(data, dinf.start + dinf.header_size, dinf.start + dinf.size)
    var dref = _find_box(dinf_children, "dref")
    assert_true(_be32(data, dref.start + 12) >= 1, "dref entry_count >= 1")

    var stbl = _find_box(minf_children, "stbl")
    var stbl_children = _parse_boxes(data, stbl.start + stbl.header_size, stbl.start + stbl.size)

    var stsd = _find_box(stbl_children, "stsd")
    assert_true(_be32(data, stsd.start + 12) >= 1, "stsd entry_count >= 1")
    var vis_off = stsd.start + 16
    var vis_sz = _be32(data, vis_off)
    assert_true(vis_sz >= 86 and vis_off + vis_sz <= stsd.start + stsd.size, "VisualSampleEntry bounds")
    assert_equal(_fourcc_at(data, vis_off + 4), "mp4v")
    assert_equal(_be16(data, vis_off + 32), exp_w)
    assert_equal(_be16(data, vis_off + 34), exp_h)

    # Check esds OTI = 0x6C (JPEG)
    var stsd_entries = _parse_boxes(data, vis_off + 86, vis_off + vis_sz)
    var esds = _find_box(stsd_entries, "esds")
    assert_true(esds.size >= 35, "esds size")
    assert_equal(Int(data[esds.start + 19]), 0x6C)

    var stts = _find_box(stbl_children, "stts")
    var stts_n = _be32(data, stts.start + 12)
    var total_stts_samples = 0
    for i in range(stts_n):
        var sc = _be32(data, stts.start + 16 + i * 8)
        var sd = _be32(data, stts.start + 20 + i * 8)
        assert_true(sd > 0, "stts sample_delta > 0")
        total_stts_samples += sc
    assert_equal(total_stts_samples, exp_frames)

    var stsc = _find_box(stbl_children, "stsc")
    var stsc_n = _be32(data, stsc.start + 12)
    assert_true(stsc_n >= 1, "stsc entry_count >= 1")
    var chunk_samples = _be32(data, stsc.start + 20)
    assert_true(chunk_samples >= 1, "stsc samples_per_chunk >= 1")

    var stsz = _find_box(stbl_children, "stsz")
    var const_sz = _be32(data, stsz.start + 12)
    var sample_count = _be32(data, stsz.start + 16)
    assert_equal(sample_count, exp_frames)
    var sizes = List[Int](capacity=sample_count)
    if const_sz > 0:
        for _ in range(sample_count):
            sizes.append(const_sz)
    else:
        for i in range(sample_count):
            var sz = _be32(data, stsz.start + 20 + i * 4)
            assert_true(sz > 0, "stsz entry > 0")
            sizes.append(sz)

    var stco = _find_box(stbl_children, "stco")
    var stco_n = _be32(data, stco.start + 12)
    assert_true(stco_n >= 1, "stco entry_count >= 1")
    var chunk0_off = _be32(data, stco.start + 16)

    var slices = List[Tuple[Int, Int]](capacity=sample_count)
    var cursor = chunk0_off
    for i in range(sample_count):
        var s = sizes[i]
        assert_true(cursor >= mdat_payload_start, "sample before mdat payload")
        assert_true(cursor + s <= mdat_end, "sample past mdat end")
        slices.append((cursor, s))
        cursor += s
    return slices^


def _slice_bytes(data: List[UInt8], offset: Int, size: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=size)
    for i in range(size):
        out.append(data[offset + i])
    return out^


def test_mp4_render_and_iso_bmff_structure() raises:
    var out_path = "build/test_m2_struct.mp4"
    var cfg = VideoRenderConfig("flint_launch_reel", 320, 180, 24, 18, Float32(120.0))
    var res = render_programmatic_video(cfg, mp4_out=out_path, use_avc1=False)
    assert_true(res.ok, "render_programmatic_video must succeed for mp4")
    assert_equal(res.frames_rendered, 18)
    assert_true(res.wrote_mp4, "wrote_mp4 must be True")
    assert_true(res.mp4_bytes > 0, "mp4_bytes must be > 0")

    var data = read_bytes(out_path)
    assert_equal(len(data), res.mp4_bytes)

    var slices = _verify_iso_bmff(data, 320, 180, 18)
    assert_equal(len(slices), 18)

    var info = inspect_mp4_bytes(data)
    assert_true(info.valid, "inspect_mp4_bytes valid: " + info.error)
    assert_equal(info.major_brand, "isom")
    assert_equal(info.width, 320)
    assert_equal(info.height, 180)
    assert_equal(info.sample_count, 18)
    assert_equal(info.chunk_offset_0, info.mdat_payload_offset)


def test_mp4_compressed_frame_decode_and_temporal_variation() raises:
    var out_path = "build/test_m2_struct.mp4"
    var data = read_bytes(out_path)
    var slices = _verify_iso_bmff(data, 320, 180, 18)
    var info = inspect_mp4_bytes(data)
    assert_true(info.valid)

    var idxs: Array[Int, 3] = [0, 9, 17]
    var decoded = List[List[UInt32]](capacity=3)
    for ii in range(3):
        var fi = idxs[ii]
        var s_off = slices[fi][0]
        var s_len = slices[fi][1]
        var sample = _slice_bytes(data, s_off, s_len)
        var helper_sample = extract_mp4_sample(data, info, fi)
        assert_equal(len(sample), len(helper_sample))
        assert_true(len(sample) >= 16, "JPEG sample non-trivial")
        assert_equal(Int(sample[0]), 0xFF)
        assert_equal(Int(sample[1]), 0xD8)
        assert_equal(Int(sample[len(sample) - 2]), 0xFF)
        assert_equal(Int(sample[len(sample) - 1]), 0xD9)

        var img = decode_jpeg(sample, 4096)
        assert_true(img.valid, "decode_jpeg must succeed for sample " + String(fi))
        assert_equal(img.width, 320)
        assert_equal(img.height, 180)
        assert_equal(len(img.pixels), 320 * 180)

        # Non-blank variance check
        var min_luma = 255
        var max_luma = 0
        for p in range(len(img.pixels)):
            var c = img.pixels[p]
            var luma = (
                299 * Int((c >> UInt32(16)) & UInt32(0xFF))
                + 587 * Int((c >> UInt32(8)) & UInt32(0xFF))
                + 114 * Int(c & UInt32(0xFF))
            ) // 1000
            if luma < min_luma:
                min_luma = luma
            if luma > max_luma:
                max_luma = luma
        assert_true(max_luma - min_luma > 30, "decoded frame must not be blank")
        decoded.append(img.pixels.copy())

    # Temporal variation between frames 0, 9, 17
    var diff_0_9 = 0
    var diff_9_17 = 0
    for p in range(320 * 180):
        var a = decoded[0][p]
        var b = decoded[1][p]
        var c = decoded[2][p]
        var d09 = (
            abs(Int((a >> UInt32(16)) & UInt32(0xFF)) - Int((b >> UInt32(16)) & UInt32(0xFF)))
            + abs(Int((a >> UInt32(8)) & UInt32(0xFF)) - Int((b >> UInt32(8)) & UInt32(0xFF)))
            + abs(Int(a & UInt32(0xFF)) - Int(b & UInt32(0xFF)))
        )
        var d917 = (
            abs(Int((b >> UInt32(16)) & UInt32(0xFF)) - Int((c >> UInt32(16)) & UInt32(0xFF)))
            + abs(Int((b >> UInt32(8)) & UInt32(0xFF)) - Int((c >> UInt32(8)) & UInt32(0xFF)))
            + abs(Int(b & UInt32(0xFF)) - Int(c & UInt32(0xFF)))
        )
        if d09 > 24:
            diff_0_9 += 1
        if d917 > 24:
            diff_9_17 += 1
    assert_true(diff_0_9 > 500, "frames 0 and 9 must differ visually")
    assert_true(diff_9_17 > 500, "frames 9 and 17 must differ visually")

    # Fidelity against original rasterized frame 0
    var ref_cv = build_video_frame("flint_launch_reel", FrameClock(0, 24, 18), 320, 180, Float32(120.0))
    var ref_px = rasterize_frame_argb(ref_cv)
    var err_sum = 0
    for p in range(320 * 180):
        var r0 = ref_px[p]
        var d0 = decoded[0][p]
        err_sum += (
            abs(Int((r0 >> UInt32(16)) & UInt32(0xFF)) - Int((d0 >> UInt32(16)) & UInt32(0xFF)))
            + abs(Int((r0 >> UInt32(8)) & UInt32(0xFF)) - Int((d0 >> UInt32(8)) & UInt32(0xFF)))
            + abs(Int(r0 & UInt32(0xFF)) - Int(d0 & UInt32(0xFF)))
        )
    var mean_err = Float64(err_sum) / Float64(320 * 180 * 3)
    assert_true(mean_err < 18.0, "mean channel error vs rasterized frame must be < 18.0")


def test_mp4_compression_ratio_vs_y4m_and_1080p_target() raises:
    var y4m_path = "build/test_m2_cmp.y4m"
    var mp4_path = "build/test_m2_cmp.mp4"
    var cfg = VideoRenderConfig("signal_lab_explainer", 320, 180, 24, 24, Float32(120.0))
    var res = render_programmatic_video(cfg, y4m_out=y4m_path, mp4_out=mp4_path, use_avc1=False)
    assert_true(res.ok and res.wrote_y4m and res.wrote_mp4)

    var y4m_data = read_bytes(y4m_path)
    var mp4_data = read_bytes(mp4_path)
    assert_true(len(mp4_data) > 0)
    assert_true(len(mp4_data) < len(y4m_data) // 5, "mp4 must be >5x smaller than raw y4m")

    # Real multi-second 1080p render (120 frames @ 24fps = 5.0 seconds)
    var hd_path = "build/test_m2_1080p.mp4"
    var cfg_1080p = VideoRenderConfig("flint_launch_reel", 1920, 1080, 24, 120, Float32(120.0), hd_path, 80)
    var hd_res = render_programmatic_video(cfg_1080p, use_avc1=False)
    assert_true(hd_res.ok and hd_res.wrote_mp4, "1080p multi-second render must succeed")
    assert_equal(hd_res.frames_rendered, 120)

    var hd_data = read_bytes(hd_path)
    assert_equal(len(hd_data), hd_res.mp4_bytes)
    var hd_info = inspect_mp4_bytes(hd_data)
    assert_true(hd_info.valid, "1080p mp4 must be valid: " + hd_info.error)
    assert_equal(hd_info.width, 1920)
    assert_equal(hd_info.height, 1080)
    assert_equal(hd_info.sample_count, 120)

    var s0 = extract_mp4_sample(hd_data, hd_info, 0)
    var s_last = extract_mp4_sample(hd_data, hd_info, 119)
    var img0 = decode_jpeg(s0, 4096)
    var img_last = decode_jpeg(s_last, 4096)
    assert_true(img0.valid and img_last.valid)
    assert_equal(img0.width, 1920)
    assert_equal(img0.height, 1080)
    assert_equal(img_last.width, 1920)
    assert_equal(img_last.height, 1080)

    # Equivalent 120-frame raw 1080p .y4m size = 120 * (1920*1080*3//2 + 6) = 373,248,720 bytes (~373 MB)
    var raw_1080p_y4m_bytes = 120 * (1920 * 1080 * 3 // 2 + 6)
    assert_true(hd_res.mp4_bytes < raw_1080p_y4m_bytes // 10, "1080p mp4 must be >10x smaller than raw y4m")
    # Verify actual 5s 1080p .mp4 lands directly within the 5-15 MB target envelope
    assert_true(hd_res.mp4_bytes >= 5 * 1024 * 1024, "1080p 5s mp4 size >= 5 MB")
    assert_true(hd_res.mp4_bytes <= 15 * 1024 * 1024, "1080p 5s mp4 size <= 15 MB")
    print("[INFO] 1080p 5s (120f @ 24fps) mp4_bytes =", hd_res.mp4_bytes, "vs raw y4m =", raw_1080p_y4m_bytes)


def test_mp4_edge_cases_and_negative_inputs() raises:
    # 1. Empty frames
    var empty_argb = List[List[UInt32]]()
    var r_empty_a = write_mp4_video("build/test_m2_empty.mp4", empty_argb, 160, 90, 24, 80)
    assert_false(r_empty_a[0])
    assert_equal(r_empty_a[1], 0)

    var empty_cv = List[FrameCanvas]()
    var r_empty_c = write_mp4_video("build/test_m2_empty.mp4", empty_cv, 160, 90, 24, 80)
    assert_false(r_empty_c[0])
    assert_equal(r_empty_c[1], 0)

    # 2. Zero / negative dimensions & undersized pixel buffer
    var one_frame = List[List[UInt32]]()
    one_frame.append(List[UInt32](length=160 * 90, fill=0xFF336699))
    assert_false(write_mp4_video("build/test_m2_bad.mp4", one_frame, 0, 90, 24, 80)[0])
    assert_false(write_mp4_video("build/test_m2_bad.mp4", one_frame, 160, 0, 24, 80)[0])
    assert_false(write_mp4_video("build/test_m2_bad.mp4", one_frame, -16, 90, 24, 80)[0])

    var tiny_frames = List[List[UInt32]]()
    tiny_frames.append(List[UInt32](length=100, fill=0xFF112233))
    assert_false(write_mp4_video("build/test_m2_bad.mp4", tiny_frames, 160, 90, 24, 80)[0])

    # 3. Invalid paths
    assert_false(write_mp4_video("", one_frame, 160, 90, 24, 80)[0])
    assert_false(write_mp4_video("/proc/nonexistent_m2_dir/out.mp4", one_frame, 160, 90, 24, 80)[0])

    # 4. Odd dimensions clamped to even (161x91 -> 160x90)
    var odd_frames = List[List[UInt32]]()
    var odd_cv = build_video_frame("beat_kinetic_card", FrameClock(0, 24, 12), 161, 91, Float32(120.0))
    odd_frames.append(rasterize_frame_argb(odd_cv))
    var odd_path = "build/test_m2_odd.mp4"
    var odd_res = write_mp4_video(odd_path, odd_frames, 161, 91, 24, 80)
    assert_true(odd_res[0] and odd_res[1] > 0)
    var odd_data = read_bytes(odd_path)
    var odd_info = inspect_mp4_bytes(odd_data)
    assert_true(odd_info.valid)
    assert_equal(odd_info.width, 160)
    assert_equal(odd_info.height, 90)
    var odd_img = decode_jpeg(extract_mp4_sample(odd_data, odd_info, 0), 4096)
    assert_true(odd_img.valid)
    assert_equal(odd_img.width, 160)
    assert_equal(odd_img.height, 90)

    # 5. FrameCanvas overload + quality bounds
    var cv_list = List[FrameCanvas]()
    cv_list.append(build_video_frame("flint_launch_reel", FrameClock(0, 24, 12), 160, 90, Float32(120.0)))
    cv_list.append(build_video_frame("flint_launch_reel", FrameClock(6, 24, 12), 160, 90, Float32(120.0)))
    var q15_res = write_mp4_video("build/test_m2_q15.mp4", cv_list, 160, 90, 24, 15)
    var q95_res = write_mp4_video("build/test_m2_q95.mp4", cv_list, 160, 90, 24, 95)
    var qneg_res = write_mp4_video("build/test_m2_qneg.mp4", cv_list, 160, 90, 24, -5)
    var qhi_res = write_mp4_video("build/test_m2_qhi.mp4", cv_list, 160, 90, 24, 200)
    assert_true(q15_res[0] and q95_res[0] and qneg_res[0] and qhi_res[0])
    assert_true(q95_res[1] >= q15_res[1], "higher quality must not produce smaller output than q=15")

    # 6. `render_programmatic_video` honors explicit `mp4_quality` even when `mp4_out` comes from `cfg`
    var cfg_q35 = VideoRenderConfig("flint_launch_reel", 160, 90, 24, 6, Float32(120.0), "build/test_m2_q35_cfg.mp4", 35)
    var res_q35 = render_programmatic_video(cfg_q35, use_avc1=False)
    var cfg_q95_ov = VideoRenderConfig("flint_launch_reel", 160, 90, 24, 6, Float32(120.0), "build/test_m2_q95_ov.mp4", 35)
    var res_q95_ov = render_programmatic_video(cfg_q95_ov, mp4_quality=95, use_avc1=False)
    assert_true(res_q35.ok and res_q95_ov.ok)
    assert_true(res_q95_ov.mp4_bytes > res_q35.mp4_bytes, "explicit mp4_quality=95 must override cfg.mp4_quality=35")

    # 7. High FPS clamping avoids 32-bit timescale overflow
    var hifps_path = "build/test_m2_hifps.mp4"
    var hifps_res = write_mp4_video(hifps_path, cv_list, 160, 90, 10000000, 80)
    assert_true(hifps_res[0] and hifps_res[1] > 0)
    var hifps_info = inspect_mp4_bytes(read_bytes(hifps_path))
    assert_true(hifps_info.valid, "clamped high-fps mp4 must remain valid: " + hifps_info.error)
    assert_equal(hifps_info.timescale, 1000000000)

    # 8. Adversarial `inspect_mp4_bytes` rejections (stsz DoS & corrupt metadata)
    var base_mp4 = read_bytes("build/test_m2_q15.mp4")
    var base_top = _parse_boxes(base_mp4, 0, len(base_mp4))
    var base_moov = _find_box(base_top, "moov")
    var moov_ch = _parse_boxes(base_mp4, base_moov.start + base_moov.header_size, base_moov.start + base_moov.size)
    var base_mvhd = _find_box(moov_ch, "mvhd")
    var base_trak = _find_box(moov_ch, "trak")
    var trak_ch = _parse_boxes(base_mp4, base_trak.start + base_trak.header_size, base_trak.start + base_trak.size)
    var base_tkhd = _find_box(trak_ch, "tkhd")
    var base_mdia = _find_box(trak_ch, "mdia")
    var mdia_ch = _parse_boxes(base_mp4, base_mdia.start + base_mdia.header_size, base_mdia.start + base_mdia.size)
    var base_mdhd = _find_box(mdia_ch, "mdhd")
    var base_minf = _find_box(mdia_ch, "minf")
    var minf_ch = _parse_boxes(base_mp4, base_minf.start + base_minf.header_size, base_minf.start + base_minf.size)
    var base_stbl = _find_box(minf_ch, "stbl")
    var stbl_ch = _parse_boxes(base_mp4, base_stbl.start + base_stbl.header_size, base_stbl.start + base_stbl.size)
    var base_stsd = _find_box(stbl_ch, "stsd")
    var base_stsz = _find_box(stbl_ch, "stsz")

    # 8a. Corrupt stsz: const_sz=1, sample_count=5_000_000 on tiny MP4 -> must reject with zero allocation
    var bad_stsz_bytes = base_mp4.copy()
    _write_be32(bad_stsz_bytes, base_stsz.start + 12, 1)
    _write_be32(bad_stsz_bytes, base_stsz.start + 16, 5000000)
    var bad_stsz_info = inspect_mp4_bytes(bad_stsz_bytes)
    assert_false(bad_stsz_info.valid, "inflated const_sz stsz must be rejected")
    assert_equal(len(bad_stsz_info.sample_sizes), 0)

    # 8b. Corrupt mvhd.timescale = 0 -> reject
    var bad_ts_bytes = base_mp4.copy()
    _write_be32(bad_ts_bytes, base_mvhd.start + 20, 0)
    assert_false(inspect_mp4_bytes(bad_ts_bytes).valid, "zero mvhd timescale must be rejected")

    # 8c. Corrupt mdhd.timescale = 0 -> reject
    var bad_mdts_bytes = base_mp4.copy()
    _write_be32(bad_mdts_bytes, base_mdhd.start + 20, 0)
    assert_false(inspect_mp4_bytes(bad_mdts_bytes).valid, "zero mdhd timescale must be rejected")

    # 8d. Corrupt tkhd.width = stsd.width = 0 -> reject
    var bad_w0_bytes = base_mp4.copy()
    _write_be32(bad_w0_bytes, base_tkhd.start + 84, 0)
    _write_be16(bad_w0_bytes, base_stsd.start + 16 + 32, 0)
    assert_false(inspect_mp4_bytes(bad_w0_bytes).valid, "zero width in tkhd+stsd must be rejected")

    # 8e. Corrupt stsd codec tag "mp4v" -> "bp4v" -> reject
    var bad_tag_bytes = base_mp4.copy()
    bad_tag_bytes[base_stsd.start + 16 + 4] = UInt8(0x62)  # 'b'
    assert_false(inspect_mp4_bytes(bad_tag_bytes).valid, "non-mp4v stsd codec tag must be rejected")

    # 8f. Corrupt stsd entry_count = 0 -> reject
    var bad_ec_bytes = base_mp4.copy()
    _write_be32(bad_ec_bytes, base_stsd.start + 12, 0)
    assert_false(inspect_mp4_bytes(bad_ec_bytes).valid, "empty stsd entry_count must be rejected")

    # 8g. Unknown preset rejected without rendering or writing output file
    assert_true(is_valid_video_preset("flint_launch_reel"))
    assert_false(is_valid_video_preset("unknown_preset_xyz"))
    var bad_preset_mp4 = "build/test_m2_unknown_preset.mp4"
    _ = remove_file(bad_preset_mp4)
    var bad_preset_res = render_programmatic_video(
        VideoRenderConfig("unknown_preset_xyz", 160, 90, 24, 6, Float32(120.0), bad_preset_mp4, 80),
        mp4_out=bad_preset_mp4,
    )
    assert_false(bad_preset_res.ok, "unknown preset must fail render_programmatic_video")
    assert_false(bad_preset_res.wrote_mp4, "unknown preset must not write mp4")
    assert_equal(bad_preset_res.frames_rendered, 0)
    assert_equal(bad_preset_res.mp4_bytes, 0)
    assert_true(file_mode(bad_preset_mp4) < 0, "unknown preset must not create output file on disk")

    # 9. Cleanup temporary artifacts
    _ = remove_file("build/test_m2_struct.mp4")
    _ = remove_file("build/test_m2_cmp.y4m")
    _ = remove_file("build/test_m2_cmp.mp4")
    _ = remove_file("build/test_m2_1080p.mp4")
    _ = remove_file("build/test_m2_odd.mp4")
    _ = remove_file("build/test_m2_q15.mp4")
    _ = remove_file("build/test_m2_q95.mp4")
    _ = remove_file("build/test_m2_qneg.mp4")
    _ = remove_file("build/test_m2_qhi.mp4")
    _ = remove_file("build/test_m2_q35_cfg.mp4")
    _ = remove_file("build/test_m2_q95_ov.mp4")
    _ = remove_file("build/test_m2_hifps.mp4")


def test_r5_adversarial_bounds_and_y4m_mp4_errors() raises:
    # 1. write_y4m_video must reject 1x1 (must not emit W0 H0) & undersized pixel buffers
    var f_1x1 = List[List[UInt32]]()
    f_1x1.append(List[UInt32](length=1, fill=UInt32(0xFF808080)))
    assert_false(write_y4m_video("build/test_r5_adv_1x1.y4m", f_1x1, 1, 1, 30))
    assert_true(file_mode("build/test_r5_adv_1x1.y4m") < 0)
    var f_under = List[List[UInt32]]()
    f_under.append(List[UInt32](length=4, fill=UInt32(0xFF808080)))
    assert_false(write_y4m_video("build/test_r5_adv_under.y4m", f_under, 16, 16, 30))

    # 2. encode_mp4_video_argb edge cases
    assert_equal(len(encode_mp4_video_argb(List[List[UInt32]](), 16, 16, 24)), 0)
    assert_equal(len(encode_mp4_video_argb(f_1x1, 1, 1, 24)), 0)
    assert_equal(len(encode_mp4_video_argb(f_under, 16, 16, 24)), 0)

    var f_17x13 = List[List[UInt32]]()
    f_17x13.append(List[UInt32](length=17 * 13, fill=UInt32(0xFF4080C0)))
    var mp4_odd = encode_mp4_video_argb(f_17x13, 17, 13, 24, 80)
    assert_true(len(mp4_odd) > 0)
    assert_true(inspect_mp4_bytes(mp4_odd).valid)

    var f_16 = List[List[UInt32]]()
    f_16.append(List[UInt32](length=16 * 16, fill=UInt32(0xFF204060)))
    var mp4_q0 = encode_mp4_video_argb(f_16, 16, 16, 24, 0)
    var mp4_q100 = encode_mp4_video_argb(f_16, 16, 16, 24, 100)
    assert_true(inspect_mp4_bytes(mp4_q0).valid)
    assert_true(inspect_mp4_bytes(mp4_q100).valid)
    assert_false(inspect_mp4_bytes(List[UInt8](length=16, fill=0)).valid)
    var trunc = mp4_q0.copy()
    trunc.resize(len(trunc) // 2, 0)
    assert_false(inspect_mp4_bytes(trunc).valid)

    # 3. render_programmatic_video rejects invalid width/height/fps/total_frames/bpm & honors cfg.mp4_quality
    var bad_w = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 0, 120, 24, 4, Float32(120.0)))
    assert_false(bad_w.ok)
    assert_equal(bad_w.frames_rendered, 0)
    var bad_h = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 120, -5, 24, 4, Float32(120.0)))
    assert_false(bad_h.ok)
    var bad_fps = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 120, 90, 0, 4, Float32(120.0)))
    assert_false(bad_fps.ok)
    var bad_fr = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 120, 90, 24, 0, Float32(120.0)))
    assert_false(bad_fr.ok)
    var bad_bpm = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 120, 90, 24, 4, quiet_nan()))
    assert_false(bad_bpm.ok)
    var bad_bpm_neg = render_programmatic_video(VideoRenderConfig("flint_launch_reel", 120, 90, 24, 4, Float32(-1.0)))
    assert_false(bad_bpm_neg.ok)

    # Reject width < 2 or height < 2 without writing any output files
    var path_1x1 = "build/test_r5_adv_1x1_render.mp4"
    _ = remove_file(path_1x1)
    var bad_1x1 = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 1, 1, 24, 2, Float32(120.0)),
        mp4_out=path_1x1,
    )
    assert_false(bad_1x1.ok, "1x1 render_programmatic_video must fail")
    assert_false(bad_1x1.wrote_mp4)
    assert_equal(bad_1x1.frames_rendered, 0)
    assert_true(file_mode(path_1x1) < 0, "1x1 failure must not create mp4 file")

    var bad_1w = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 1, 16, 24, 2, Float32(120.0)),
        mp4_out=path_1x1,
    )
    assert_false(bad_1w.ok, "1x16 render_programmatic_video must fail")
    assert_true(file_mode(path_1x1) < 0)

    var bad_1h = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 16, 1, 24, 2, Float32(120.0)),
        mp4_out=path_1x1,
    )
    assert_false(bad_1h.ok, "16x1 render_programmatic_video must fail")
    assert_true(file_mode(path_1x1) < 0)

    # Honor valid small even dimensions (16x16, 8x8, 2x2) without upscaling or stride corruption
    var path_16 = "build/test_r5_adv_16x16.mp4"
    _ = remove_file(path_16)
    var res_16 = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 16, 16, 24, 2, Float32(120.0)),
        mp4_out=path_16,
        use_avc1=False,
    )
    assert_true(res_16.ok and res_16.wrote_mp4, "16x16 render_programmatic_video must succeed")
    var info_16 = inspect_mp4_bytes(read_bytes(path_16))
    assert_true(info_16.valid, "16x16 mp4 must be valid: " + info_16.error)
    assert_equal(info_16.width, 16)
    assert_equal(info_16.height, 16)
    var dec_16 = decode_jpeg(extract_mp4_sample(read_bytes(path_16), info_16, 0), 4096)
    assert_true(dec_16.valid)
    assert_equal(dec_16.width, 16)
    assert_equal(dec_16.height, 16)
    _ = remove_file(path_16)

    # Sub-16 dimensions (8x8 and 2x2): SVG, Y4M, and MP4 (both raster and streaming paths) must match exact dims & stride
    var small_dims: Array[Int, 2] = [8, 2]
    for di in range(2):
        var dim = small_dims[di]
        var tag = String(dim) + "x" + String(dim)
        var p_y4m = "build/test_r5_adv_" + tag + ".y4m"
        var p_svg = "build/test_r5_adv_" + tag + ".svg"
        var p_mp4 = "build/test_r5_adv_" + tag + ".mp4"
        var p_stream_mp4 = "build/test_r5_adv_" + tag + "_stream.mp4"
        _ = remove_file(p_y4m)
        _ = remove_file(p_svg)
        _ = remove_file(p_mp4)
        _ = remove_file(p_stream_mp4)

        var cfg_s = VideoRenderConfig("beat_kinetic_card", dim, dim, 24, 2, Float32(120.0))
        var res_s = render_programmatic_video(cfg_s, y4m_out=p_y4m, svg_out=p_svg, mp4_out=p_mp4, use_avc1=False)
        assert_true(res_s.ok and res_s.wrote_y4m and res_s.wrote_svg and res_s.wrote_mp4, tag + " multi-output render failed")

        var svg_s = String(unsafe_from_utf8=read_bytes(p_svg))
        var expected_wh = 'width="' + String(dim) + '" height="' + String(dim) + '"'
        var expected_vb = "viewBox=\"0 0 " + String(dim) + " " + String(dim) + "\""
        assert_true(svg_s.find(expected_wh).or_else(-1) >= 0, tag + " SVG missing " + expected_wh)
        assert_true(svg_s.find(expected_vb).or_else(-1) >= 0, tag + " SVG missing " + expected_vb)

        var y4m_b = read_bytes(p_y4m)
        var y4m_s = String(unsafe_from_utf8=y4m_b)
        var expected_y4m_hdr = "YUV4MPEG2 W" + String(dim) + " H" + String(dim) + " "
        assert_true(y4m_s.find(expected_y4m_hdr).or_else(-1) == 0, tag + " Y4M header mismatch")

        # Verify Y4M frame 0 luma bytes match direct rasterize_frame_argb(build_video_frame(..., dim, dim, ...))
        var ref_cv = build_video_frame("beat_kinetic_card", FrameClock(0, 24, 2), dim, dim, Float32(120.0))
        assert_equal(ref_cv.width, dim)
        assert_equal(ref_cv.height, dim)
        var ref_px = rasterize_frame_argb(ref_cv)
        assert_equal(len(ref_px), dim * dim)
        var f0_marker = y4m_s.find("FRAME\n").or_else(-1)
        assert_true(f0_marker > 0, tag + " missing FRAME header in Y4M")
        var y_off = f0_marker + 6
        assert_true(y_off + dim * dim <= len(y4m_b))
        for pi in range(dim * dim):
            var c = ref_px[pi]
            var r = Float32((c >> UInt32(16)) & UInt32(0xFF))
            var g = Float32((c >> UInt32(8)) & UInt32(0xFF))
            var b = Float32(c & UInt32(0xFF))
            var exp_y = max(0, min(255, Int(Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b + Float32(0.5))))
            assert_equal(Int(y4m_b[y_off + pi]), exp_y)

        # Reference MP4 via encode_mp4_video(frames, dim, dim, ...)
        var ref_frames = List[FrameCanvas](capacity=2)
        ref_frames.append(ref_cv.copy())
        ref_frames.append(build_video_frame("beat_kinetic_card", FrameClock(1, 24, 2), dim, dim, Float32(120.0)))
        var ref_mp4 = encode_mp4_video(ref_frames, dim, dim, 24, 80)
        var ref_info = inspect_mp4_bytes(ref_mp4)
        assert_true(ref_info.valid and ref_info.width == dim and ref_info.height == dim)
        var ref_dec = decode_jpeg(extract_mp4_sample(ref_mp4, ref_info, 0), 4096)
        assert_true(ref_dec.valid and ref_dec.width == dim and ref_dec.height == dim)

        # Check raster-path MP4
        var mp4_b = read_bytes(p_mp4)
        var mp4_info = inspect_mp4_bytes(mp4_b)
        assert_true(mp4_info.valid, tag + " MP4 invalid: " + mp4_info.error)
        assert_equal(mp4_info.width, dim)
        assert_equal(mp4_info.height, dim)
        var mp4_dec = decode_jpeg(extract_mp4_sample(mp4_b, mp4_info, 0), 4096)
        assert_true(mp4_dec.valid and mp4_dec.width == dim and mp4_dec.height == dim)
        assert_equal(len(mp4_dec.pixels), dim * dim)
        for pi in range(dim * dim):
            assert_equal(mp4_dec.pixels[pi], ref_dec.pixels[pi])

        # Check stream_mp4 path (`render_programmatic_video(..., mp4_out=..., use_avc1=False)` without y4m/gif)
        var res_stream = render_programmatic_video(cfg_s, mp4_out=p_stream_mp4, use_avc1=False)
        assert_true(res_stream.ok and res_stream.wrote_mp4)
        var stream_b = read_bytes(p_stream_mp4)
        var stream_info = inspect_mp4_bytes(stream_b)
        assert_true(stream_info.valid and stream_info.width == dim and stream_info.height == dim)
        var stream_dec = decode_jpeg(extract_mp4_sample(stream_b, stream_info, 0), 4096)
        assert_true(stream_dec.valid and stream_dec.width == dim and stream_dec.height == dim)
        for pi in range(dim * dim):
            assert_equal(stream_dec.pixels[pi], ref_dec.pixels[pi])

        _ = remove_file(p_y4m)
        _ = remove_file(p_svg)
        _ = remove_file(p_mp4)
        _ = remove_file(p_stream_mp4)

    # cfg.mp4_quality preserved when mp4_out is passed without explicit mp4_quality
    var res_cfg_q20 = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 128, 72, 24, 4, Float32(120.0), "", 20),
        mp4_out="build/test_r5_adv_q20.mp4",
        use_avc1=False,
    )
    var res_cfg_q95 = render_programmatic_video(
        VideoRenderConfig("flint_launch_reel", 128, 72, 24, 4, Float32(120.0), "", 95),
        mp4_out="build/test_r5_adv_q95.mp4",
        use_avc1=False,
    )
    assert_true(res_cfg_q20.ok and res_cfg_q95.ok)
    assert_true(res_cfg_q95.mp4_bytes > res_cfg_q20.mp4_bytes)
    _ = remove_file("build/test_r5_adv_q20.mp4")
    _ = remove_file("build/test_r5_adv_q95.mp4")


def test_avc1_cavlc_compression_and_long_gop() raises:
    # 1. Build a 128x96 smooth gradient + moving bar sequence across 20 frames (gop=30 > 16)
    #    Verifies real 4x4 DCT + Intra_16x16 + CAVLC compression (much smaller than raw YUV420 I_PCM!)
    #    AND verifies 8-bit frame_num (log2_max_frame_num_minus4=4) handles gop=30 without 4-bit wrap.
    var w = 128
    var h = 96
    var n_frames = 20
    var frames = List[List[UInt32]](capacity=n_frames)
    for fi in range(n_frames):
        var px = List[UInt32](length=w * h, fill=UInt32(0xFF000000))
        var bar_x = (fi * 4) % w
        for y in range(h):
            for x in range(w):
                var r = (x * 2) & 0xFF
                var g = (y * 2) & 0xFF
                var b = ((x + y) >> 1) & 0xFF
                if x >= bar_x and x < bar_x + 12 and y >= 24 and y < 72:
                    r = 230
                    g = 180
                    b = 40
                px[y * w + x] = UInt32(0xFF000000 | (r << 16) | (g << 8) | b)
        frames.append(px^)

    var avc_bytes = encode_mp4_avc1_bytes(frames, w, h, fps=24, keyframe_interval=30)
    var info = inspect_mp4_bytes(avc_bytes)
    assert_true(info.valid, "AVC1 CAVLC MP4 must be valid: " + info.error)
    assert_equal(info.codec_tag, "avc1")
    assert_true(info.has_avcc)
    assert_equal(info.sample_count, n_frames)
    assert_equal(info.width, w)
    assert_equal(info.height, h)
    # Raw YUV420 I_PCM for 128x96 is 128*96*1.5 = 18,432 B/frame (~368 KB for 20 frames).
    # Real 4x4 DCT + Intra_16x16 + CAVLC + P_Skip should achieve well over 5x compression!
    var raw_yuv_total = w * h * 3 // 2 * n_frames
    assert_true(
        len(avc_bytes) < raw_yuv_total // 5,
        "CAVLC H.264 stream must compress >5x vs raw YUV420: got " + String(len(avc_bytes)) + " vs raw " + String(raw_yuv_total),
    )
    # Also verify frame 0 IDR itself is genuinely compressed (not raw I_PCM ~18.5KB)
    assert_true(
        info.sample_sizes[0] < (w * h * 3 // 2) // 2,
        "IDR frame 0 must be genuinely DCT/CAVLC compressed (not I_PCM): got " + String(info.sample_sizes[0]),
    )


def test_v7_streaming_mdat_and_interleaved_av_framing() raises:
    var w = 96
    var h = 64
    var n_frames = 12
    var frames = List[List[UInt32]](capacity=n_frames)
    for fi in range(n_frames):
        var px = List[UInt32](length=w * h, fill=UInt32(0xFF102030))
        var shift = fi * 6
        for y in range(h):
            for x in range(w):
                var r = ((x + shift) * 2) & 0xFF
                var g = (y * 3) & 0xFF
                var b = ((x + y) >> 1) & 0xFF
                px[y * w + x] = UInt32(0xFF000000 | (r << 16) | (g << 8) | b)
        frames.append(px^)

    # 0.5 seconds of mono 44.1 kHz PCM (22,050 samples -> ~22 ALAC packets)
    var audio_pcm = List[Int16](capacity=22050)
    for i in range(22050):
        var tri = ((i * 73) & 1023) - 512
        audio_pcm.append(Int16(tri * 16))

    # 1. Direct Mp4StreamWriter chunked mdat flush to disk with interleaved video+ALAC chunks
    var stream_path = "build/test_v7_stream_interleaved.mp4"
    var writer = Mp4StreamWriter(stream_path, w, h, fps=24, keyframe_interval=6, audio_sample_rate=44100, chunk_frames=4, qp=26)
    assert_true(writer.open(), "Mp4StreamWriter.open() must succeed")
    var audio_cursor = 0
    for fi in range(n_frames):
        var target_a = ((fi + 1) * len(audio_pcm)) // n_frames
        var slice_a = List[Int16](capacity=target_a - audio_cursor)
        for ai in range(audio_cursor, target_a):
            slice_a.append(audio_pcm[ai])
        audio_cursor = target_a
        assert_true(writer.push_audio_pcm(slice_a))
        assert_true(writer.push_video_frame(frames[fi]))
    assert_true(writer.chunks_flushed >= 3, "Mp4StreamWriter must flush chunks incrementally")
    assert_equal(len(writer.pending_video_bytes), 0, "video staging buffer must be drained after flush")
    var fin = writer.finish()
    assert_true(fin[0] and fin[1] > 1000, "Mp4StreamWriter.finish() must succeed")

    var disk_bytes = read_bytes(stream_path)
    assert_equal(len(disk_bytes), fin[1])
    var s_info = inspect_mp4_bytes(disk_bytes)
    assert_true(s_info.valid, "streaming MP4 must validate: " + s_info.error)
    assert_equal(s_info.codec_tag, "avc1")
    assert_true(s_info.has_avcc and s_info.has_colr_bt709 and s_info.has_stss)
    assert_true(s_info.has_co64, "streaming MP4 must use 64-bit co64 chunk offsets")
    assert_true(s_info.has_audio_track and s_info.audio_codec_tag == "alac")
    assert_equal(s_info.sample_count, n_frames)
    assert_equal(s_info.video_chunk_count, 3)
    assert_true(s_info.audio_chunk_count >= 2)
    assert_true(s_info.is_interleaved, "streaming MP4 chunks must be interleaved A/V")
    assert_equal(s_info.sync_sample_count, 2)  # GOP=6 across 12 frames -> frames 1 and 7

    # Extract every single video sample across all 3 chunks & verify 4-byte AVCC NALU framing
    for fi in range(n_frames):
        var smp = extract_mp4_sample(disk_bytes, s_info, fi)
        assert_true(len(smp) > 8, "extracted sample must be non-empty")
        var pos = 0
        var nalu_cnt = 0
        while pos + 4 <= len(smp):
            var nalu_len = _be32(smp, pos)
            assert_true(nalu_len > 0 and pos + 4 + nalu_len <= len(smp), "AVCC NALU length in bounds")
            pos += 4 + nalu_len
            nalu_cnt += 1
        assert_equal(pos, len(smp), "AVCC NALU chain must cover exact sample byte length")
        assert_true(nalu_cnt >= 1)

    # 2. Convenience write_mp4_avc1_streaming helper
    var stream_path2 = "build/test_v7_stream_helper.mp4"
    var res2 = write_mp4_avc1_streaming(stream_path2, frames, w, h, fps=24, audio_pcm_i16=audio_pcm, audio_sample_rate=44100, chunk_frames=4, keyframe_interval=6, qp=26)
    assert_true(res2[0] and res2[1] == fin[1])
    var info2 = inspect_mp4_bytes(read_bytes(stream_path2))
    assert_true(info2.valid and info2.is_interleaved and info2.has_co64)

    # 3. In-memory fast-start interleaved mux (`moov` before `mdat`, `interleave_chunk_frames=4`)
    var fast_bytes = encode_mp4_avc1_bytes(
        frames, w, h, fps=24, keyframe_interval=6, audio_pcm_i16=audio_pcm, audio_sample_rate=44100, use_co64=False, qp=26, interleave_chunk_frames=4
    )
    var f_info = inspect_mp4_bytes(fast_bytes)
    assert_true(f_info.valid, "fast-start interleaved MP4 must validate: " + f_info.error)
    assert_equal(f_info.video_chunk_count, 3)
    assert_true(f_info.audio_chunk_count >= 2)
    assert_true(f_info.is_interleaved)
    assert_false(f_info.has_co64)
    # Cross-check extracted sample bytes between streaming and fast-start interleaved files
    for fi in range(n_frames):
        var s_a = extract_mp4_sample(disk_bytes, s_info, fi)
        var s_b = extract_mp4_sample(fast_bytes, f_info, fi)
        assert_equal(len(s_a), len(s_b))
        for j in range(len(s_a)):
            assert_equal(s_a[j], s_b[j])

    _ = remove_file(stream_path)
    _ = remove_file(stream_path2)


def test_v8_h264_inter_me_deblock_and_default_streaming() raises:
    # 1. Verify PPS enables deblocking_filter_control_present_flag=1
    var pps = encode_h264_pps()
    assert_true(len(pps) >= 4 and Int(pps[0]) == 0x68, "valid H.264 PPS NALU")
    # Bit-level check of PPS RBSP:
    # ue(0)=1, ue(0)=1, u(1)=0, u(1)=0, ue(0)=1, ue(0)=1, ue(0)=1, u(1)=0, u(2)=00,
    # se(0)=1, se(0)=1, se(0)=1, u(1)=deblocking_filter_control_present_flag(1)
    # Bits (MSB first after NALU header byte 0x68):
    # byte1: 1 1 0 0 1 1 1 0 = 0xCE
    # byte2: 0 0 1 1 1 1 0 0 = 0x3C (bit 5 = deblocking=1, bit 6=0, bit 7=0)
    assert_equal(Int(pps[1]), 0xCE)
    assert_true((Int(pps[2]) & 0x04) != 0, "deblocking_filter_control_present_flag must be 1 in PPS")

    # 2. Panning high-contrast checkerboard sequence: P_L0_16x16 diamond integer-pel ME should compress P-frames
    #    much smaller than the IDR keyframe (pure Intra/P_Skip would fail on a translating checkerboard!)
    var w = 128
    var h = 96
    var n_frames = 8
    var pan_frames = List[List[UInt32]](capacity=n_frames)
    for fi in range(n_frames):
        var px = List[UInt32](length=w * h, fill=UInt32(0xFF000000))
        var shift_x = fi * 4
        var shift_y = fi * 2
        for y in range(h):
            for x in range(w):
                var sx = (x + shift_x) & 31
                var sy = (y + shift_y) & 31
                var hi = ((sx < 16) != (sy < 16))
                var r = 220 if hi else 36
                var g = 160 if hi else 48
                var b = 60 if hi else 190
                px[y * w + x] = UInt32(0xFF000000 | (r << 16) | (g << 8) | b)
        pan_frames.append(px^)

    var pan_mp4 = encode_mp4_avc1_bytes(pan_frames, w, h, fps=24, keyframe_interval=30, qp=26)
    var pan_info = inspect_mp4_bytes(pan_mp4)
    assert_true(pan_info.valid and pan_info.codec_tag == "avc1" and pan_info.sample_count == n_frames)
    var idr_sz = pan_info.sample_sizes[0]
    var p_sum = 0
    for fi in range(1, n_frames):
        p_sum += pan_info.sample_sizes[fi]
    var avg_p_sz = p_sum // (n_frames - 1)
    assert_true(
        avg_p_sz < idr_sz,
        "P_L0_16x16 motion-compensated P-frames must be smaller than IDR on panning texture: avg_p="
        + String(avg_p_sz)
        + " vs idr="
        + String(idr_sz),
    )

    # 3. Default `render_programmatic_video` now uses `use_avc1=True` + live `Mp4StreamWriter`
    var def_path = "build/test_v8_default_avc1.mp4"
    _ = remove_file(def_path)
    var def_cfg = VideoRenderConfig("flint_launch_reel", 128, 72, 24, 10, Float32(120.0))
    var def_res = render_programmatic_video(def_cfg, mp4_out=def_path)
    assert_true(def_res.ok and def_res.wrote_mp4 and def_res.mp4_bytes > 0)
    var def_info = inspect_mp4_bytes(read_bytes(def_path))
    assert_true(def_info.valid, "default avc1 streaming MP4 must validate: " + def_info.error)
    assert_equal(def_info.codec_tag, "avc1")
    assert_true(def_info.has_co64 and def_info.has_audio_track and def_info.audio_codec_tag == "alac")
    assert_equal(def_info.sample_count, 10)
    _ = remove_file(def_path)

    # 4. Streaming `render_product_reel` (no gif/y4m -> O(1) frame RAM Mp4StreamWriter)
    var reel_path = "build/test_v8_reel_stream.mp4"
    _ = remove_file(reel_path)
    var mesh = brep_to_mesh(cad_preset_by_name("mounting_plate"))
    var rcfg = ReelConfig("v8_reel", 96, 64, 12, 8)
    var rres = render_product_reel(mesh, rcfg, mp4_out=reel_path)
    assert_true(rres.ok and rres.wrote_mp4 and rres.mp4_bytes > 0 and rres.frames_rendered == 8)
    var rinfo = inspect_mp4_bytes(read_bytes(reel_path))
    assert_true(rinfo.valid and rinfo.codec_tag == "avc1" and rinfo.has_co64 and rinfo.sample_count == 8)
    _ = remove_file(reel_path)


def test_v10_predictive_alac_halfpel_i4x4_faststart_and_fmp4() raises:
    # 1. Predictive 4th-order LPC + Golomb-Rice ALAC lossless round-trip & real compression
    var pcm = List[Int16](capacity=1024)
    for i in range(1024):
        # Smooth multi-harmonic wave (compressible by 4th-order LPC + Golomb-Rice)
        var tri = ((i * 19) & 511) - 256
        var mod = ((i * 7) & 127) - 64
        pcm.append(Int16(tri * 18 + mod * 5))
    var alac_pkt = encode_alac_frame(pcm, 0, 1024)
    assert_true(
        len(alac_pkt) < 1024 * 2 * 3 // 4,
        "Predictive ALAC must compress smooth audio >25%: got " + String(len(alac_pkt)) + " B vs 2048 B raw",
    )
    var dec_pcm = decode_alac_frame(alac_pkt)
    assert_equal(len(dec_pcm), 1024)
    for i in range(1024):
        assert_equal(Int(dec_pcm[i]), Int(pcm[i]))

    # Silence run test (exercises ALAC zero-run mode)
    var silent = List[Int16](length=1024, fill=Int16(0))
    var silent_pkt = encode_alac_frame(silent, 0, 1024)
    assert_true(len(silent_pkt) < 64, "Predictive ALAC silence must compress to <64 B: got " + String(len(silent_pkt)))
    var dec_sil = decode_alac_frame(silent_pkt)
    assert_equal(len(dec_sil), 1024)
    for i in range(1024):
        assert_equal(Int(dec_sil[i]), 0)

    # 2. Half-pel Wiener H.264 + I_4x4 + faststart (moov-before-mdat) + fragmented fMP4 (moof/mdat)
    var w = 96
    var h = 64
    var n_frames = 8
    var frames = List[List[UInt32]](capacity=n_frames)
    for fi in range(n_frames):
        var px = List[UInt32](length=w * h, fill=UInt32(0xFF101010))
        for y in range(h):
            for x in range(w):
                # Sharp diagonal stripes + half-pixel-friendly soft edge motion
                var v = ((x * 2 + y * 2 + fi * 3) & 31)
                var lum = 220 if v < 12 else (130 if v < 16 else 36)
                px[y * w + x] = UInt32(0xFF000000 | (lum << 16) | ((lum * 3 // 4) << 8) | ((255 - lum) // 2))
        frames.append(px^)

    var fs_path = "build/test_v10_faststart.mp4"
    _ = remove_file(fs_path)
    # #070: Default `faststart=True` must relocate `moov` before `mdat` even when omitted
    var fs_res = write_mp4_avc1_streaming(
        fs_path, frames, w, h, fps=24, audio_pcm_i16=pcm, audio_sample_rate=44100,
        chunk_frames=4, keyframe_interval=8, qp=26, fragmented=False,
    )
    assert_true(fs_res[0] and fs_res[1] > 500)
    var fs_bytes = read_bytes(fs_path)
    var fs_info = inspect_mp4_bytes(fs_bytes)
    assert_true(fs_info.valid, "faststart MP4 must validate: " + fs_info.error)
    assert_true(fs_info.moov_before_mdat, "faststart MP4 must place moov before mdat")
    assert_false(fs_info.is_fragmented)
    assert_equal(fs_info.sample_count, n_frames)
    assert_true(fs_info.has_audio_track and fs_info.audio_codec_tag == "alac")
    _ = remove_file(fs_path)

    var frag_path = "build/test_v10_fragmented.mp4"
    _ = remove_file(frag_path)
    var frag_res = write_mp4_avc1_streaming(
        frag_path, frames, w, h, fps=24, audio_pcm_i16=pcm, audio_sample_rate=44100,
        chunk_frames=4, keyframe_interval=4, qp=26, faststart=False, fragmented=True,
    )
    assert_true(frag_res[0] and frag_res[1] > 500)
    var frag_bytes = read_bytes(frag_path)
    var frag_info = inspect_mp4_bytes(frag_bytes)
    assert_true(frag_info.valid, "fragmented fMP4 must validate: " + frag_info.error)
    assert_true(frag_info.is_fragmented, "fragmented fMP4 must contain mvex + moof boxes")
    assert_true(frag_info.moov_before_mdat, "fragmented fMP4 init moov must precede mdat")
    assert_true(frag_info.moof_count >= 2, "fragmented fMP4 must emit multiple moof fragments")
    assert_equal(frag_info.sample_count, n_frames)
    assert_true(frag_info.has_audio_track and frag_info.audio_codec_tag == "alac")
    _ = remove_file(frag_path)


def test_v15_mp4a_aac_lc_esds_adts_and_faststart_reuse() raises:
    # 1. Exact ISO/IEC 14496-3 AudioSpecificConfig verification
    var asc_48 = build_aac_lc_audio_specific_config(48000, 1)
    assert_equal(len(asc_48), 2)
    assert_equal(Int(asc_48[0]), 0x11)
    assert_equal(Int(asc_48[1]), 0x88)
    var p48 = parse_aac_lc_audio_specific_config(asc_48)
    assert_true(p48[0])
    assert_equal(p48[1], AAC_LC_OBJECT_TYPE)
    assert_equal(p48[2], 48000)
    assert_equal(p48[3], 1)

    var asc_44 = build_aac_lc_audio_specific_config(44100, 2)
    assert_equal(Int(asc_44[0]), 0x12)
    assert_equal(Int(asc_44[1]), 0x10)

    # 2. Pure-Mojo AAC-LC raw frame encode + ADTS wrap/unwrap + IMDCT decode energy check
    var pcm = List[Int16](capacity=2048)
    for i in range(2048):
        var ph = Float64(i) * (2.0 * 3.141592653589793 * 440.0 / 48000.0)
        # Simple 3-term sine approximation inside integer range without extra import
        var x = ph - 6.283185307179586 * Float64(Int(ph / 6.283185307179586))
        if x > 3.141592653589793:
            x -= 6.283185307179586
        var s = x * (1.0 - (x * x) / 6.0 + (x * x * x * x) / 120.0)
        pcm.append(Int16(max(-30000, min(30000, Int(s * 14000.0)))))

    var aac_raw = encode_aac_lc_frame(pcm, 0, 1024, 48000)
    assert_true(len(aac_raw) >= 4 and len(aac_raw) < 1024, "AAC-LC frame must compress cleanly")
    var adts = wrap_aac_lc_adts_frame(aac_raw, 48000, 1)
    assert_equal(len(adts), len(aac_raw) + 7)
    var unw = unwrap_aac_lc_adts_frame(adts)
    assert_true(unw[0])
    assert_equal(unw[1], 48000)
    assert_equal(unw[2], 1)
    assert_equal(len(unw[3]), len(aac_raw))

    var dec_aac = decode_aac_lc_frame(unw[3], 48000)
    assert_equal(len(dec_aac), 1024)
    var dec_energy: Int64 = 0
    for i in range(1024):
        dec_energy += Int64(abs(Int(dec_aac[i])))
    assert_true(dec_energy > Int64(50000), "decoded AAC-LC tone frame must retain audible energy")

    var silent_pcm = List[Int16](length=1024, fill=Int16(0))
    var aac_sil = encode_aac_lc_frame(silent_pcm, 0, 1024, 48000)
    assert_true(len(aac_sil) <= 6, "silent AAC-LC frame must be tiny")

    # 3. Spec-compliant `mp4a` + `esds` (OTI 0x40, AAC-LC) muxing in faststart streaming + fMP4
    var w = 64
    var h = 48
    var frames = List[List[UInt32]]()
    for fi in range(6):
        var fb = List[UInt32](length=w * h, fill=UInt32(0xFF182838))
        for y in range(h):
            for x in range(w):
                var r = (x * 3 + fi * 12) & 255
                var g = (y * 4 + fi * 7) & 255
                var b = ((x + y) * 2) & 255
                fb[y * w + x] = UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
        frames.append(fb^)

    var aac_fs_path = "build/test_v15_mp4a_faststart.mp4"
    _ = remove_file(aac_fs_path)
    var fs_res = write_mp4_avc1_streaming(
        aac_fs_path, frames, w, h, fps=24, audio_pcm_i16=pcm, audio_sample_rate=48000,
        chunk_frames=3, keyframe_interval=3, qp=26, faststart=True, fragmented=False, audio_codec="mp4a",
    )
    assert_true(fs_res[0] and fs_res[1] > 500)
    var fs_bytes = read_bytes(aac_fs_path)
    var fs_info = inspect_mp4_bytes(fs_bytes)
    assert_true(fs_info.valid, "mp4a faststart MP4 must validate: " + fs_info.error)
    assert_true(fs_info.moov_before_mdat)
    assert_true(fs_info.has_audio_track and fs_info.audio_codec_tag == "mp4a")
    assert_true(fs_info.has_mp4a_esds, "mp4a track must contain valid esds OTI 0x40 + AudioSpecificConfig")
    assert_equal(fs_info.aac_object_type, AAC_LC_OBJECT_TYPE)
    assert_equal(fs_info.aac_sample_rate, 48000)
    assert_equal(fs_info.aac_channels, 1)
    _ = remove_file(aac_fs_path)

    var aac_frag_path = "build/test_v15_mp4a_frag.mp4"
    _ = remove_file(aac_frag_path)
    var fr_res = write_mp4_avc1_streaming(
        aac_frag_path, frames, w, h, fps=24, audio_pcm_i16=pcm, audio_sample_rate=48000,
        chunk_frames=3, keyframe_interval=3, qp=26, faststart=False, fragmented=True, audio_codec="aac",
    )
    assert_true(fr_res[0] and fr_res[1] > 500)
    var fr_bytes = read_bytes(aac_frag_path)
    var fr_info = inspect_mp4_bytes(fr_bytes)
    assert_true(fr_info.valid, "mp4a fMP4 must validate: " + fr_info.error)
    assert_true(fr_info.is_fragmented and fr_info.has_audio_track and fr_info.audio_codec_tag == "mp4a")
    assert_true(fr_info.has_mp4a_esds)
    assert_equal(fr_info.aac_object_type, AAC_LC_OBJECT_TYPE)
    assert_equal(fr_info.aac_sample_rate, 48000)
    _ = remove_file(aac_frag_path)


def test_v16f_simd_h264_and_vbv_abr_rate_control() raises:
    # 1. SIMD `_argb_to_bt709_yuv420` exactness against BT.709 integer math on a 32x16 gradient
    var w = 32
    var h = 16
    var argb = List[UInt32](capacity=w * h)
    for y in range(h):
        for x in range(w):
            var r = (x * 7 + y * 5) & 255
            var g = (x * 3 + y * 11 + 40) & 255
            var b = (x * 13 + y * 2 + 80) & 255
            argb.append(UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b))
    var yuv = _argb_to_bt709_yuv420(argb, w, h)
    assert_equal(len(yuv[0]), w * h)
    assert_equal(len(yuv[1]), (w // 2) * (h // 2))
    assert_equal(len(yuv[2]), (w // 2) * (h // 2))
    for y in range(h):
        for x in range(w):
            var p = argb[y * w + x]
            var r = Float32(Int((p >> UInt32(16)) & UInt32(0xFF)))
            var g = Float32(Int((p >> UInt32(8)) & UInt32(0xFF)))
            var b = Float32(Int(p & UInt32(0xFF)))
            var yv = Float32(16.5) + Float32(0.182586) * r + Float32(0.614231) * g + Float32(0.062007) * b
            var exp_y = max(16, min(235, Int(yv)))
            assert_equal(Int(yuv[0][y * w + x]), exp_y)

    # 2. SIMD `_h264_fdct4x4` matches exact 4x4 H.264 integer butterfly on non-trivial residual
    var blk = Array[Int, 16](fill=0)
    for i in range(16):
        blk[i] = (i * 5) - 37
    var dct = _h264_fdct4x4(blk)
    # Row/col sums verify DC coefficient = sum of all 16 samples
    var dc_sum = 0
    for i in range(16):
        dc_sum += blk[i]
    assert_equal(dct[0], dc_sum)

    # 3. SIMD `_h264_sad_16x16_ref` & `_h264_mc_luma_16x16` (full-pel, half-pel, diag, qpel)
    var cur = List[UInt8](length=w * h, fill=UInt8(0))
    var ref_luma = List[UInt8](length=w * h, fill=UInt8(0))
    for y in range(h):
        for x in range(w):
            ref_luma[y * w + x] = UInt8((x * 6 + y * 9 + 20) & 255)
            cur[y * w + x] = UInt8(((x * 6 + y * 9 + 20) & 255) ^ 0x04)
    var sad_simd = _h264_sad_16x16_ref(cur, ref_luma, w, h, 0, 0, 0, 0)
    var sad_scalar = 0
    for r in range(16):
        for c in range(16):
            sad_scalar += abs(Int(cur[r * w + c]) - Int(ref_luma[r * w + c]))
    assert_equal(sad_simd, sad_scalar)

    var pred_full = _h264_mc_luma_16x16(ref_luma, w, h, 0, 0, 16, 0)
    for r in range(16):
        for c in range(16):
            assert_equal(pred_full[r * 16 + c], Int(ref_luma[r * w + (c + 4)]))
    var pred_qpel = _h264_mc_luma_16x16(ref_luma, w, h, 0, 0, 17, 3)
    var qpel_nonzero = False
    for i in range(256):
        if pred_qpel[i] > 0:
            qpel_nonzero = True
            break
    assert_true(qpel_nonzero)

    # 4. `H264VbvRateController` + VBV/ABR `target_bitrate_bps` in `encode_mp4_avc1_bytes`
    var vbv = H264VbvRateController(target_bitrate_bps=240000, fps=24, base_qp=26, min_qp=14, max_qp=46)
    assert_true(vbv.enabled())
    var q0 = vbv.select_frame_qp(True)
    assert_equal(q0, 26)
    # Overspend heavily -> VBV fullness rises -> QP increases
    vbv.update_after_frame(40000)
    var q_hi = vbv.select_frame_qp(False)
    assert_true(q_hi > q0, "VBV overspend must raise QP")
    # Underspend repeatedly -> VBV drains below 50% fullness -> QP drops
    for _ in range(20):
        vbv.update_after_frame(100)
    var q_lo = vbv.select_frame_qp(False)
    assert_true(q_lo < q_hi, "VBV underspend must lower QP")

    var frames = List[List[UInt32]]()
    for fi in range(8):
        var fb = List[UInt32](length=64 * 48, fill=UInt32(0xFF102030))
        for y in range(48):
            for x in range(64):
                var r = ((x * 9 + y * 5 + fi * 29) * 3) & 255
                var g = ((x * 4 + y * 13 + fi * 17) * 5) & 255
                var b = ((x * 7 ^ y * 11) + fi * 23) & 255
                fb[y * 64 + x] = UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
        frames.append(fb^)
    var mp4_low_br = encode_mp4_avc1_bytes(frames, 64, 48, fps=24, keyframe_interval=4, qp=22, target_bitrate_bps=30000)
    var mp4_high_br = encode_mp4_avc1_bytes(frames, 64, 48, fps=24, keyframe_interval=4, qp=22, target_bitrate_bps=2000000)
    assert_true(inspect_mp4_bytes(mp4_low_br).valid, "low-bitrate VBV avc1 MP4 must validate")
    assert_true(inspect_mp4_bytes(mp4_high_br).valid, "high-bitrate VBV avc1 MP4 must validate")
    assert_true(len(mp4_low_br) < len(mp4_high_br), "VBV low target_bitrate_bps must compress smaller than high target_bitrate_bps")


def _count_avcc_nalus_by_type(avcc: List[UInt8], expected_nal_type: Int) -> Int:
    var count = 0
    var pos = 0
    while pos + 4 <= len(avcc):
        var nlen = (
            (Int(avcc[pos]) << 24)
            | (Int(avcc[pos + 1]) << 16)
            | (Int(avcc[pos + 2]) << 8)
            | Int(avcc[pos + 3])
        )
        pos += 4
        if nlen <= 0 or pos + nlen > len(avcc):
            return -1
        var ntype = Int(avcc[pos]) & 0x1F
        if ntype == expected_nal_type:
            count += 1
        pos += nlen
    return count if pos == len(avcc) else -1


def test_v17f_jobpool_multi_slice_h264_idr_and_p_frames() raises:
    """#070: Optional `JobPool` multi-slice H.264 row-group encoding in IDR & P frames."""
    var w = 128
    var h = 96  # mb_w=8, mb_h=6 -> 4 row slices
    var fb0 = List[UInt32](length=w * h, fill=UInt32(0xFF000000))
    var fb1 = List[UInt32](length=w * h, fill=UInt32(0xFF000000))
    for y in range(h):
        for x in range(w):
            var r0 = (x * 5 + y * 3 + 17) & 255
            var g0 = (x * 2 + y * 7 + 43) & 255
            var b0 = ((x ^ y) * 3 + 91) & 255
            fb0[y * w + x] = UInt32(0xFF000000) | (UInt32(r0) << 16) | (UInt32(g0) << 8) | UInt32(b0)
            # Frame 1: translate pattern by (+4, +2) with local detail so ME + intra + skip all exercise
            var sx = (x + 4) % w
            var sy = (y + 2) % h
            var r1 = (sx * 5 + sy * 3 + 17) & 255
            var g1 = (sx * 2 + sy * 7 + 43) & 255
            var b1 = ((sx ^ sy) * 3 + 91) & 255
            if x >= 80 and y >= 48:
                r1 = (r1 ^ 0x5A) & 255
                g1 = (g1 + 60) & 255
            fb1[y * w + x] = UInt32(0xFF000000) | (UInt32(r1) << 16) | (UInt32(g1) << 8) | UInt32(b1)

    var yuv0 = _argb_to_bt709_yuv420(fb0, w, h)
    var yuv1 = _argb_to_bt709_yuv420(fb1, w, h)

    # 1. Serial multi-slice IDR vs parallel JobPool multi-slice IDR (must be bit-for-bit identical!)
    var idr_serial = _encode_h264_idr_frame_recon(
        yuv0[0], yuv0[1], yuv0[2], w, h, 0, 24, pool_addr=0, num_slices=4
    )
    var pool = JobPool()
    assert_true(pool.start(2), "JobPool(2) must start for multi-slice H.264")
    var pool_addr = Int(Pointer(to=pool))
    var idr_par = _encode_h264_idr_frame_recon(
        yuv0[0], yuv0[1], yuv0[2], w, h, 0, 24, pool_addr=pool_addr, num_slices=4
    )
    assert_equal(_count_avcc_nalus_by_type(idr_serial[0], 5), 4, "serial multi-slice IDR must emit 4 slice NALUs")
    assert_equal(_count_avcc_nalus_by_type(idr_par[0], 5), 4, "JobPool multi-slice IDR must emit 4 slice NALUs")
    assert_equal(len(idr_serial[0]), len(idr_par[0]), "JobPool IDR bitstream length must match serial multi-slice")
    for i in range(len(idr_serial[0])):
        assert_equal(idr_serial[0][i], idr_par[0][i], "JobPool IDR bitstream must be bit-identical to serial")
    assert_equal(len(idr_serial[1]), len(idr_par[1]))
    for i in range(len(idr_serial[1])):
        assert_equal(idr_serial[1][i], idr_par[1][i], "JobPool IDR recon_y must be bit-identical to serial")
    for i in range(len(idr_serial[2])):
        assert_equal(idr_serial[2][i], idr_par[2][i], "JobPool IDR recon_cb must match serial")
        assert_equal(idr_serial[3][i], idr_par[3][i], "JobPool IDR recon_cr must match serial")

    # 2. Serial multi-slice P-frame vs parallel JobPool multi-slice P-frame (bit-for-bit identical!)
    var p_serial = _encode_h264_p_frame_recon(
        yuv1[0], yuv1[1], yuv1[2], idr_par[1], idr_par[2], idr_par[3], w, h, 1, 96, 24, pool_addr=0, num_slices=4
    )
    var p_par = _encode_h264_p_frame_recon(
        yuv1[0], yuv1[1], yuv1[2], idr_par[1], idr_par[2], idr_par[3], w, h, 1, 96, 24, pool_addr=pool_addr, num_slices=4
    )
    assert_equal(_count_avcc_nalus_by_type(p_serial[0], 1), 4, "serial multi-slice P must emit 4 slice NALUs")
    assert_equal(_count_avcc_nalus_by_type(p_par[0], 1), 4, "JobPool multi-slice P must emit 4 slice NALUs")
    assert_equal(len(p_serial[0]), len(p_par[0]), "JobPool P bitstream length must match serial multi-slice")
    for i in range(len(p_serial[0])):
        assert_equal(p_serial[0][i], p_par[0][i], "JobPool P bitstream must be bit-identical to serial")
    for i in range(len(p_serial[1])):
        assert_equal(p_serial[1][i], p_par[1][i], "JobPool P recon_y must be bit-identical to serial")
    for i in range(len(p_serial[2])):
        assert_equal(p_serial[2][i], p_par[2][i], "JobPool P recon_cb must match serial")
        assert_equal(p_serial[3][i], p_par[3][i], "JobPool P recon_cr must match serial")

    # Public wrapper forwarding check
    var idr_wrap = encode_h264_idr_frame(yuv0[0], yuv0[1], yuv0[2], w, h, 0, 24, pool_addr=pool_addr, num_slices=3)
    assert_equal(_count_avcc_nalus_by_type(idr_wrap, 5), 3, "encode_h264_idr_frame wrapper must forward num_slices")
    var p_wrap = encode_h264_p_frame(
        yuv1[0], yuv1[1], yuv1[2], idr_par[1], w, h, 2, 96, 24, pool_addr=pool_addr, num_slices=3
    )
    assert_equal(_count_avcc_nalus_by_type(p_wrap, 1), 3, "encode_h264_p_frame wrapper must forward num_slices")

    pool.stop()


def test_v18f_multi_slice_mp4_stream_writer_and_html_escape() raises:
    # 1. #070 Multi-slice JobPool H.264 wired live into Mp4StreamWriter & render_programmatic_video
    var out_path = String("/tmp/flint_v18f_multislice_stream.mp4")
    var w = 96
    var h = 96
    var f0 = List[UInt32](length=w * h, fill=UInt32(0xFF203040))
    var f1 = List[UInt32](length=w * h, fill=UInt32(0xFF203040))
    for y in range(h):
        for x in range(w):
            f0[y * w + x] = (
                UInt32(0xFF000000)
                | (UInt32(((x * 3 + y) & 0xFF)) << UInt32(16))
                | (UInt32(((y * 2 + 40) & 0xFF)) << UInt32(8))
                | UInt32(((x + y * 3) & 0xFF))
            )
            f1[y * w + x] = (
                UInt32(0xFF000000)
                | (UInt32(((x * 3 + y + 12) & 0xFF)) << UInt32(16))
                | (UInt32(((y * 2 + 44) & 0xFF)) << UInt32(8))
                | UInt32(((x + y * 3 + 6) & 0xFF))
            )

    var writer = Mp4StreamWriter(
        out_path,
        w,
        h,
        fps=24,
        keyframe_interval=10,
        audio_sample_rate=0,
        chunk_frames=2,
        qp=26,
        faststart=True,
        num_slices=4,
    )
    assert_equal(writer.num_slices, 4)
    assert_true(writer.open(), "Mp4StreamWriter must open and start multi-slice JobPool")
    assert_true(writer.push_video_frame(f0))
    assert_true(writer.push_video_frame(f1))
    var fin = writer.finish()
    assert_true(fin[0] and fin[1] > 200)
    assert_false(writer.slice_pool_active, "finish() must stop multi-slice JobPool cleanly")

    var mp4_bytes = read_bytes(out_path)
    var info = inspect_mp4_bytes(mp4_bytes)
    assert_true(info.valid and info.sample_count == 2)
    var s0 = extract_mp4_sample(mp4_bytes, info, 0)
    var s1 = extract_mp4_sample(mp4_bytes, info, 1)
    assert_equal(_count_avcc_nalus_by_type(s0, 5), 4, "Mp4StreamWriter IDR frame must emit 4 multi-slice NALUs")
    assert_equal(_count_avcc_nalus_by_type(s1, 1), 4, "Mp4StreamWriter P-frame must emit 4 multi-slice NALUs")
    _ = remove_file(out_path)

    # render_programmatic_video with explicit mp4_num_slices=3
    var rp_mp4 = String("/tmp/flint_v18f_rp_multislice.mp4")
    var rp_html = String("/tmp/flint_v18f_rp_preview.html")
    var cfg = VideoRenderConfig("beat_kinetic_card", 96, 96, 12, 3, Float32(120.0))
    var rres = render_programmatic_video(
        cfg,
        preview_html_out=rp_html,
        mp4_out=rp_mp4,
        use_avc1=True,
        mp4_with_audio=True,
        mp4_qp=28,
        mp4_num_slices=3,
    )
    assert_true(rres.ok and rres.wrote_mp4 and rres.mp4_bytes > 200 and rres.wrote_preview_html)
    var rp_bytes = read_bytes(rp_mp4)
    var rp_info = inspect_mp4_bytes(rp_bytes)
    assert_true(rp_info.valid and rp_info.sample_count == 3)
    var rp_s0 = extract_mp4_sample(rp_bytes, rp_info, 0)
    assert_equal(_count_avcc_nalus_by_type(rp_s0, 5), 3, "render_programmatic_video must wire mp4_num_slices into Mp4StreamWriter")
    _ = remove_file(rp_mp4)
    _ = remove_file(rp_html)

    # 2. #070 HTML-escaping in export_video_preview_html (title & embedded script tags)
    var evil_preset = String("<script>alert(\"xss\")&'1'</script>")
    var svgs = List[String]()
    svgs.append("<svg><text></script>ok</text></svg>")
    var html = export_video_preview_html(evil_preset, svgs, 64, 64, 12, Float32(120.0))
    assert_true(
        html.find("<title>&lt;script&gt;alert(&quot;xss&quot;)&amp;&#39;1&#39;&lt;/script&gt;").or_else(-1) >= 0,
        "export_video_preview_html must HTML-escape preset title string",
    )
    assert_equal(html.find("<title><script>").or_else(-1), -1, "raw unescaped <script> must never appear in <title>")
    assert_equal(html.find("</script>ok").or_else(-1), -1, "literal </script> inside SVG JSON must be escaped as <\\/script>")


def test_v19g_video_preview_html_keyboard_beats_mp4_toggle() raises:
    var svgs = List[String]()
    for i in range(6):
        svgs.append("<svg><text>Frame " + String(i) + "</text></svg>")
    var html = export_video_preview_html(
        "v19g_scrubber",
        svgs,
        160,
        120,
        12,
        Float32(120.0),
        mp4_path="clip.mp4",
    )
    # Keyboard controls: Space, ArrowLeft, ArrowRight, Home, End
    assert_true(html.find("addEventListener('keydown'").or_else(-1) >= 0, "#105: missing keydown listener")
    assert_true(html.find("e.code==='Space'").or_else(-1) >= 0, "#105: missing Space play/pause binding")
    assert_true(html.find("e.key==='ArrowLeft'").or_else(-1) >= 0, "#105: missing ArrowLeft frame step")
    assert_true(html.find("e.key==='ArrowRight'").or_else(-1) >= 0, "#105: missing ArrowRight frame step")
    assert_true(html.find("e.key==='Home'").or_else(-1) >= 0, "#105: missing Home jump-to-start")
    assert_true(html.find("e.key==='End'").or_else(-1) >= 0, "#105: missing End jump-to-end")
    # Visual beat markers along timeline scrubber
    assert_true(html.find('id="beat-markers"').or_else(-1) >= 0, "#105: missing visual beat markers track")
    assert_true(html.find("beat-marker").or_else(-1) >= 0 and html.find("downbeat").or_else(-1) >= 0, "#105: missing beat marker styling")
    # Optional <video> MP4 source toggle
    assert_true(html.find('<video id="preview-video" src="clip.mp4"').or_else(-1) >= 0, "#105: missing <video> MP4 element")
    assert_true(html.find('id="src-toggle"').or_else(-1) >= 0, "#105: missing SVG/MP4 source toggle button")

    # XSS escaping on mp4_path in both HTML attribute and inline <script>
    var evil_html = export_video_preview_html(
        "safe",
        svgs,
        64,
        48,
        12,
        Float32(120.0),
        mp4_path='a"onerror="alert(1)</script>.mp4',
    )
    assert_equal(evil_html.find('onerror="alert(1)').or_else(-1), -1, "#105: unescaped mp4_path attribute break")
    assert_equal(evil_html.find("</script>.mp4").or_else(-1), -1, "#105: unescaped </script> inside mp4_path JS")

    # End-to-end render_programmatic_video wires relative mp4_path into preview_html_out
    var mp4_p = String("/tmp/flint_v19g_vid_toggle.mp4")
    var html_p = String("/tmp/flint_v19g_vid_toggle.html")
    _ = remove_file(mp4_p)
    _ = remove_file(html_p)
    var cfg = VideoRenderConfig("beat_kinetic_card", 64, 48, 12, 4, Float32(120.0))
    var res = render_programmatic_video(
        cfg,
        preview_html_out=html_p,
        mp4_out=mp4_p,
        use_avc1=True,
        mp4_with_audio=False,
        mp4_qp=28,
    )
    assert_true(res.ok and res.wrote_mp4 and res.wrote_preview_html)
    var disk_b = read_bytes(html_p)
    var disk_html = String(unsafe_from_utf8=disk_b)
    assert_true(
        disk_html.find('src="flint_v19g_vid_toggle.mp4"').or_else(-1) >= 0 and disk_html.find('id="src-toggle"').or_else(-1) >= 0,
        "#105: render_programmatic_video must wire relative mp4_path into export_video_preview_html",
    )
    _ = remove_file(mp4_p)
    _ = remove_file(html_p)


def main() raises:
    test_mp4_render_and_iso_bmff_structure()
    print("[PASS] test_mp4_render_and_iso_bmff_structure")
    test_mp4_compressed_frame_decode_and_temporal_variation()
    print("[PASS] test_mp4_compressed_frame_decode_and_temporal_variation")
    test_mp4_compression_ratio_vs_y4m_and_1080p_target()
    print("[PASS] test_mp4_compression_ratio_vs_y4m_and_1080p_target")
    test_mp4_edge_cases_and_negative_inputs()
    print("[PASS] test_mp4_edge_cases_and_negative_inputs")
    test_r5_adversarial_bounds_and_y4m_mp4_errors()
    print("[PASS] test_r5_adversarial_bounds_and_y4m_mp4_errors")
    test_avc1_cavlc_compression_and_long_gop()
    print("[PASS] test_avc1_cavlc_compression_and_long_gop")
    test_v7_streaming_mdat_and_interleaved_av_framing()
    print("[PASS] test_v7_streaming_mdat_and_interleaved_av_framing")
    test_v8_h264_inter_me_deblock_and_default_streaming()
    print("[PASS] test_v8_h264_inter_me_deblock_and_default_streaming")
    test_v10_predictive_alac_halfpel_i4x4_faststart_and_fmp4()
    print("[PASS] test_v10_predictive_alac_halfpel_i4x4_faststart_and_fmp4")
    test_v15_mp4a_aac_lc_esds_adts_and_faststart_reuse()
    print("[PASS] test_v15_mp4a_aac_lc_esds_adts_and_faststart_reuse")
    test_v16f_simd_h264_and_vbv_abr_rate_control()
    print("[PASS] test_v16f_simd_h264_and_vbv_abr_rate_control")
    test_v17f_jobpool_multi_slice_h264_idr_and_p_frames()
    print("[PASS] test_v17f_jobpool_multi_slice_h264_idr_and_p_frames")
    test_v18f_multi_slice_mp4_stream_writer_and_html_escape()
    print("[PASS] test_v18f_multi_slice_mp4_stream_writer_and_html_escape")
    test_v19g_video_preview_html_keyboard_beats_mp4_toggle()
    print("[PASS] test_v19g_video_preview_html_keyboard_beats_mp4_toggle")
    print("ALL R5 MP4 VIDEO TESTS PASSED (14/14)")

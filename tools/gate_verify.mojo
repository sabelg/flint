"""Flint Engine v5 Pure-Mojo Gate Verifier (`tools/gate_verify.mojo`).

Verifies:
  1. Golden-frame perceptual FLIP + pixel spread across all 5 `build/shots/*.png`
     (plus `flint_studio_smoke.png`) against unstamped `tests/golden/shots/*.png`.
  2. Subsystem lab p50/p99 regression & absolute budget gating via
     `flint.core.perf_history` against `docs/PERF_HISTORY.csv` and `docs/PERF_HISTORY.md`.
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite
from std.sys import argv
from flint.assets.image import decode_png, write_png
from flint.core.perf_history import (
    BASELINE_ROWS,
    PerfTable,
    accept_lines,
    append_candidate_row,
    drift,
    judge_lab_row,
    merge_lab_csvs,
    parse_table,
    perf_metrics,
    settle,
    value_at,
)
from flint.lab.bench_suite import (
    EngineBenchSuite,
    resolve_lab_date,
    resolve_lab_package,
)
from flint.platform.os import (
    env_value,
    file_size,
    make_dirs,
    read_bytes,
    remove_file,
    write_bytes,
)


def _read_text(path: String) -> String:
    if file_size(path) <= 0:
        return String()
    var raw = read_bytes(path)
    if len(raw) == 0:
        return String()
    return String(unsafe_from_utf8=raw)


def _write_text(path: String, text: String) -> Bool:
    var out_bytes = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        out_bytes.append(b)
    return write_bytes(path, out_bytes)


def _fmt_3(val: Float64) -> String:
    if not isfinite(val):
        if val > 0.0:
            return String("inf")
        if val < 0.0:
            return String("-inf")
        return String("nan")
    var neg = val < 0.0
    var a = -val if neg else val
    var scaled = Int(min(a * 1000.0 + 0.5, Float64(1e15)))
    var whole = scaled // 1000
    var frac = scaled % 1000
    var frac_s = String(frac)
    if frac < 10:
        var prefixed = "00" + frac_s
        frac_s = prefixed^
    elif frac < 100:
        var prefixed = "0" + frac_s
        frac_s = prefixed^
    return ("-" if neg else "") + String(whole) + "." + frac_s


def _lab_binary_for_source(lab_bin_dir: String, source: String) -> String:
    if not source.startswith("lab_") or source.byte_length() <= 4:
        return String()
    var suffix = String(source[byte=4:source.byte_length()])
    return lab_bin_dir + "/flint-lab-" + suffix


def _rerun_lab_csv(lab_bin: String, source: String) -> Tuple[Int, String]:
    """Re-runs a lab binary once into a temporary CSV.
    Status: 1 = passed rerun, 0 = binary missing (skipped), -1 = rerun failed."""
    if lab_bin.byte_length() == 0 or file_size(lab_bin) <= 0:
        return (0, String())
    var pid = Int(external_call["getpid", Int32]())
    var tmp_csv = "/tmp/flint_gate_rerun_" + String(pid) + "_" + source + ".csv"
    var cmd = "\"" + lab_bin + "\" --csv \"" + tmp_csv + "\""
    var rc = Int(external_call["system", Int32](cmd.as_c_string_span()))
    var txt = _read_text(tmp_csv)
    _ = remove_file(tmp_csv)
    if rc != 0 or txt.byte_length() == 0:
        return (-1, String())
    return (1, txt)


def _bootstrap_unstamped_golden(src_png: String, dst_png: String) -> Bool:
    var raw = read_bytes(src_png)
    if len(raw) == 0:
        print("[GateVerify] ERROR: missing source shot:", src_png)
        return False
    var img = decode_png(raw, 16384)
    if img.width != 1280 or img.height != 720 or len(img.pixels) != 1280 * 720:
        print(
            "[GateVerify] ERROR: invalid shot dimensions for",
            src_png,
            img.width,
            "x",
            img.height,
        )
        return False
    var px = img.pixels.copy()
    if not write_png(dst_png, px, img.width, img.height, stamped=False):
        print("[GateVerify] ERROR: failed to write golden PNG:", dst_png)
        return False
    print("[GateVerify] Bootstrapped unstamped golden PNG ->", dst_png)
    return True


def _verify_shot(
    mut suite: EngineBenchSuite,
    name: String,
    actual_png: String,
    golden_png: String,
    tolerance: Int,
    spread_per_million: Int,
    flip_limit: Float64,
) -> Bool:
    var raw = read_bytes(actual_png)
    if len(raw) == 0:
        return suite.verify_golden_frame(
            name,
            List[UInt32](),
            0,
            0,
            golden_png,
            heatmap_out_path=actual_png + ".flip_heat.png",
            tolerance=tolerance,
            spread_per_million=spread_per_million,
            flip_limit=flip_limit,
            bootstrap_if_missing=False,
        )
    var img = decode_png(raw, 16384)
    return suite.verify_golden_frame(
        name,
        img.pixels,
        img.width,
        img.height,
        golden_png,
        heatmap_out_path=actual_png + ".flip_heat.png",
        tolerance=tolerance,
        spread_per_million=spread_per_million,
        flip_limit=flip_limit,
        bootstrap_if_missing=False,
    )


def _trim_ascii(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9 or b[lo] == 10 or b[lo] == 13):
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9 or b[hi - 1] == 10 or b[hi - 1] == 13):
        hi -= 1
    return String(s[byte=lo:hi])


def _parse_impacted_lab_tokens(csv: String) -> List[String]:
    var out = List[String]()
    for part in csv.split(","):
        var tok = _trim_ascii(String(part))
        if tok.byte_length() == 0:
            continue
        if tok.startswith("lab_") and tok.byte_length() > 4:
            var stripped = String(tok[byte=4:tok.byte_length()])
            tok = stripped
        var dup = False
        for existing in out:
            if existing == tok:
                dup = True
                break
        if not dup:
            out.append(tok)
    return out^


def _resolve_expected_commit() -> String:
    var env_c = _trim_ascii(env_value("FLINT_EXPECTED_COMMIT"))
    if env_c.byte_length() > 0:
        return env_c
    var gh = _trim_ascii(env_value("GITHUB_SHA"))
    if gh.byte_length() >= 7:
        return String(gh[byte=0:7])
    var stamp_txt = _read_text("src/flint/core/build_stamp.mojo")
    if stamp_txt.byte_length() > 0:
        var marker = String('BUILD_COMMIT: String = "')
        var idx = stamp_txt.find(marker).or_else(-1)
        if idx >= 0:
            var start = idx + marker.byte_length()
            var end = stamp_txt.find('"', start).or_else(-1)
            if end > start:
                return _trim_ascii(String(stamp_txt[byte=start:end]))
    return String()


def _impacted_lab_spec(lab_name: String) -> Tuple[Bool, String, String]:
    """Maps a normalized lab name to `(valid, csv_path, perf_history_source)`."""
    if lab_name == "physics":
        return (True, String("build/labs/lab_physics_perf.csv"), String("lab_physics"))
    if lab_name == "anim":
        return (True, String("build/labs/lab_anim_perf.csv"), String("lab_anim"))
    if lab_name == "render":
        return (True, String("build/labs/lab_render_perf.csv"), String("lab_render"))
    if lab_name == "audio_ui":
        return (True, String("build/labs/lab_audio_ui_perf.csv"), String("lab_audio_ui"))
    if lab_name == "net":
        return (True, String("build/labs/lab_net_perf.csv"), String("lab_net"))
    if lab_name == "bench":
        return (True, String("build/labs/lab_bench_perf.csv"), String("lab_bench"))
    if lab_name == "world_stream":
        return (True, String("build/labs/lab_world_stream_perf.csv"), String("lab_world_stream"))
    if lab_name == "build_runtime":
        return (True, String("build/labs/build_runtime_perf.csv"), String("build_runtime"))
    return (False, String(), String())


def main() raises:
    var bootstrap_mode = False
    var no_rerun = env_value("FLINT_GATE_NO_RERUN") == "1"
    var allow_stale = env_value("FLINT_GATE_ALLOW_STALE") == "1"
    var perf_only = False
    var impacted_labs = False
    var impacted_csv = String()
    var args = argv()
    var arg_i = 1
    while arg_i < len(args):
        var a = String(args[arg_i])
        if a == "--bootstrap-golden":
            bootstrap_mode = True
        elif a == "--no-rerun":
            no_rerun = True
        elif a == "--perf-only":
            perf_only = True
        elif a == "--impacted-labs":
            impacted_labs = True
            if arg_i + 1 < len(args):
                var nxt = String(args[arg_i + 1])
                if not nxt.startswith("--"):
                    impacted_csv = nxt
                    arg_i += 1
        elif a.startswith("--impacted-labs="):
            impacted_labs = True
            impacted_csv = String(a[byte=16:a.byte_length()])
        arg_i += 1

    if impacted_csv.byte_length() == 0:
        var env_imp = _trim_ascii(env_value("FLINT_IMPACTED_LABS"))
        if env_imp.byte_length() > 0:
            impacted_csv = env_imp
            impacted_labs = True

    var shot_names: List[String] = [
        "flint_spark",
        "open_world_noon_vista",
        "open_world_golden_citadel",
        "open_world_night_ltc_bokeh",
        "flint_studio",
    ]

    if bootstrap_mode:
        _ = make_dirs("tests/golden/shots")
        for i in range(len(shot_names)):
            var sname = shot_names[i]
            if not _bootstrap_unstamped_golden(
                "build/shots/" + sname + ".png",
                "tests/golden/shots/" + sname + ".png",
            ):
                raise Error("failed bootstrapping golden PNG: " + sname)
        return

    print("============================================================")
    if perf_only:
        print(" FLINT GATE VERIFIER (perf_history p50/p99" + (" --impacted-labs" if impacted_labs else "") + ")")
    else:
        print(" FLINT GATE VERIFIER (Golden FLIP + perf_history p99)")
    print("============================================================")

    # 1. Golden-frame FLIP verification (skipped in --perf-only mode)
    var flip_ok = True
    if not perf_only:
        var flip_suite = EngineBenchSuite("flint_v5_golden_flip")
        _ = _verify_shot(
            flip_suite,
            "flint_spark",
            "build/shots/flint_spark.png",
            "tests/golden/shots/flint_spark.png",
            tolerance=1,
            spread_per_million=250,
            flip_limit=0.01,
        )
        _ = _verify_shot(
            flip_suite,
            "open_world_noon_vista",
            "build/shots/open_world_noon_vista.png",
            "tests/golden/shots/open_world_noon_vista.png",
            tolerance=4,
            spread_per_million=1000,
            flip_limit=0.02,
        )
        _ = _verify_shot(
            flip_suite,
            "open_world_golden_citadel",
            "build/shots/open_world_golden_citadel.png",
            "tests/golden/shots/open_world_golden_citadel.png",
            tolerance=4,
            spread_per_million=1000,
            flip_limit=0.02,
        )
        _ = _verify_shot(
            flip_suite,
            "open_world_night_ltc_bokeh",
            "build/shots/open_world_night_ltc_bokeh.png",
            "tests/golden/shots/open_world_night_ltc_bokeh.png",
            tolerance=4,
            spread_per_million=1000,
            flip_limit=0.02,
        )
        _ = _verify_shot(
            flip_suite,
            "flint_studio",
            "build/shots/flint_studio.png",
            "tests/golden/shots/flint_studio.png",
            tolerance=4,
            spread_per_million=1000,
            flip_limit=0.02,
        )
        _ = _verify_shot(
            flip_suite,
            "flint_studio_smoke",
            "build/shots/flint_studio_smoke.png",
            "tests/golden/shots/flint_studio.png",
            tolerance=4,
            spread_per_million=1000,
            flip_limit=0.02,
        )
        flip_ok = flip_suite.print_summary()

    # 2. Merge lab CSVs and judge against docs/PERF_HISTORY.csv + docs/PERF_HISTORY.md
    var lab_csv_paths = List[String]()
    var requested_sources = List[String]()
    if impacted_labs:
        var tokens = _parse_impacted_lab_tokens(impacted_csv)
        if len(tokens) == 0:
            raise Error(
                "[GateVerify] FAIL: --impacted-labs requested with empty lab list "
                "(checked == 0; pass --impacted-labs <csv> or set FLINT_IMPACTED_LABS)"
            )
        for ti in range(len(tokens)):
            var spec = _impacted_lab_spec(tokens[ti])
            if not spec[0]:
                raise Error("[GateVerify] FAIL: unknown impacted lab '" + tokens[ti] + "'")
            lab_csv_paths.append(spec[1])
            requested_sources.append(spec[2])
    else:
        lab_csv_paths = [
            "build/labs/lab_physics_perf.csv",
            "build/labs/lab_anim_perf.csv",
            "build/labs/lab_render_perf.csv",
            "build/labs/lab_audio_ui_perf.csv",
            "build/labs/lab_net_perf.csv",
        ]

    var lab_texts = List[String](capacity=len(lab_csv_paths) + 3)
    var expected_commit = _resolve_expected_commit()
    for i in range(len(lab_csv_paths)):
        var path = lab_csv_paths[i]
        var txt = _read_text(path)
        if txt.byte_length() == 0:
            raise Error("[GateVerify] FAIL: missing or empty lab CSV: " + path)
        var parsed_lab = parse_table(txt)
        if len(parsed_lab.rows) == 0:
            raise Error("[GateVerify] FAIL: lab CSV has 0 data rows: " + path)
        if impacted_labs and not allow_stale and expected_commit.byte_length() > 0 and expected_commit != "dev":
            var c_col = parsed_lab.column("commit")
            if c_col >= 0:
                var last_row_commit = _trim_ascii(parsed_lab.cell(len(parsed_lab.rows) - 1, c_col))
                if last_row_commit.byte_length() > 0 and last_row_commit != expected_commit:
                    raise Error(
                        "[GateVerify] FAIL: stale impacted lab CSV "
                        + path
                        + " (commit="
                        + last_row_commit
                        + ", expected="
                        + expected_commit
                        + ")"
                    )
        lab_texts.append(txt)
    # Include optional v6 extended perf CSVs only in full-gate mode (never leak unrequested CSVs into --impacted-labs).
    if not impacted_labs:
        var optional_csv_paths: List[String] = [
            "build/labs/lab_bench_perf.csv",
            "build/labs/lab_world_stream_perf.csv",
            "build/labs/build_runtime_perf.csv",
        ]
        for i in range(len(optional_csv_paths)):
            var otxt = _read_text(optional_csv_paths[i])
            if otxt.byte_length() > 0:
                lab_texts.append(otxt)
    if len(lab_texts) == 0:
        raise Error("[GateVerify] FAIL: checked == 0 lab CSVs in build/labs/ (refusing silent pass)")

    var pkg = resolve_lab_package("v5-gate")
    var date_s = resolve_lab_date("2026-11-20")
    var commit_tag = expected_commit if expected_commit.byte_length() > 0 else String("gate")
    var candidate = merge_lab_csvs(lab_texts, pkg, date_s, commit_tag)

    var res_col = candidate.column("result")
    var cand_result = (
        candidate.cell(0, res_col)
        if (len(candidate.rows) > 0 and res_col >= 0)
        else String("fail")
    )
    var csv_results_ok = cand_result == "pass"

    var hist_text = _read_text("docs/PERF_HISTORY.csv")
    if hist_text.byte_length() == 0:
        raise Error("missing docs/PERF_HISTORY.csv")
    var history = parse_table(hist_text)
    if len(history.rows) < BASELINE_ROWS:
        raise Error("docs/PERF_HISTORY.csv has fewer than BASELINE_ROWS baseline rows")

    var notes_text = _read_text("docs/PERF_HISTORY.md")
    var accepts = accept_lines(notes_text)
    var metrics = perf_metrics()
    var findings = judge_lab_row(metrics, candidate, 0, history, accepts)

    # Settle any noisy finding over its limit by re-running the affected lab binary once.
    var lab_bin_dir = env_value("FLINT_LAB_BIN_DIR")
    if lab_bin_dir.byte_length() == 0:
        lab_bin_dir = "build/labs"
    var rerun_sources = List[String]()
    var rerun_statuses = List[Int]()
    var rerun_tables = List[PerfTable]()
    var rerun_failed = False

    if csv_results_ok and not no_rerun:
        for i in range(len(findings)):
            if not findings[i].needs_again():
                continue
            var m_idx = -1
            for k in range(len(metrics)):
                if metrics[k].name == findings[i].metric:
                    m_idx = k
                    break
            if m_idx < 0:
                continue
            var src_name = metrics[m_idx].source
            var cache_idx = -1
            for c in range(len(rerun_sources)):
                if rerun_sources[c] == src_name:
                    cache_idx = c
                    break
            if cache_idx < 0:
                var lab_bin = _lab_binary_for_source(lab_bin_dir, src_name)
                print(
                    "[GateVerify] settle() re-running",
                    lab_bin,
                    "for",
                    findings[i].metric,
                    "...",
                )
                var rr = _rerun_lab_csv(lab_bin, src_name)
                var status = rr[0]
                var tbl = PerfTable()
                if status == 1:
                    tbl = parse_table(rr[1])
                    var rr_res_col = tbl.column("result")
                    if len(tbl.rows) == 0 or (
                        rr_res_col >= 0
                        and tbl.cell(len(tbl.rows) - 1, rr_res_col) != "pass"
                    ):
                        status = -1
                if status == 0:
                    print(
                        "[GateVerify] Note: lab binary unavailable for settle() rerun:",
                        lab_bin,
                    )
                elif status < 0:
                    print(
                        "[GateVerify] ERROR: settle() rerun failed for",
                        lab_bin,
                    )
                    rerun_failed = True
                cache_idx = len(rerun_sources)
                rerun_sources.append(src_name)
                rerun_statuses.append(status)
                rerun_tables.append(tbl^)

            if rerun_statuses[cache_idx] == 1:
                ref rtbl = rerun_tables[cache_idx]
                var r_row = len(rtbl.rows) - 1
                var r_col = rtbl.column(findings[i].metric)
                var parsed2 = value_at(rtbl, r_row, r_col)
                if parsed2[0]:
                    var settled = settle(
                        metrics[m_idx],
                        findings[i],
                        parsed2[1],
                        history,
                        accepts,
                        len(history.rows),
                    )
                    settled.accepted = findings[i].accepted
                    print(
                        "[GateVerify] settle()",
                        findings[i].metric,
                        "first=",
                        settled.first,
                        "second=",
                        settled.second,
                        "-> settled=",
                        settled.value,
                    )
                    findings[i] = settled^
                    var c_col = candidate.column(findings[i].metric)
                    if c_col >= 0 and len(candidate.rows) > 0:
                        candidate.rows[0][c_col] = _fmt_3(findings[i].value)

    var perf_suite = EngineBenchSuite("flint_v5_perf_regression_gate")
    var missing_core = List[String]()
    for k in range(len(metrics)):
        var src = metrics[k].source
        var required = False
        if impacted_labs:
            for rs in requested_sources:
                if src == rs:
                    required = True
                    break
        else:
            required = (
                src == "lab_physics"
                or src == "lab_anim"
                or src == "lab_render"
                or src == "lab_audio_ui"
                or src == "lab_net"
            )
        if not required:
            continue
        var seen = False
        for i in range(len(findings)):
            if findings[i].metric == metrics[k].name:
                seen = True
                break
        if not seen:
            missing_core.append(metrics[k].name)

    if len(findings) == 0:
        raise Error("[GateVerify] FAIL: checked == 0 perf metrics against docs/PERF_HISTORY.csv (refusing silent pass)")

    var perf_ok = csv_results_ok and (not rerun_failed) and (len(missing_core) == 0)
    if not csv_results_ok:
        print(
            "[PerfGate] ERROR: merged lab CSV result is '"
            + cand_result
            + "' (expected 'pass')"
        )
        _ = perf_suite.record_single(
            "lab_csv_determinism_result",
            0.0,
            passed=False,
            detail="merged_result=" + cand_result,
        )
    if len(missing_core) > 0:
        print(
            "[PerfGate] ERROR: missing",
            len(missing_core),
            "core lab metric(s) in merged CSVs (first:",
            missing_core[0],
            ")",
        )

    var any_accepted_cost = False
    for i in range(len(findings)):
        ref f = findings[i]
        var m_budget = Float64(0.0)
        var m_idx = -1
        for k in range(len(metrics)):
            if metrics[k].name == f.metric:
                m_budget = metrics[k].budget
                m_idx = k
                break
        if f.worse and f.accepted:
            any_accepted_cost = True
        var case_ok = (not f.over_budget) and ((not f.worse) or f.accepted)
        if not case_ok:
            perf_ok = False
        var detail = (
            "base="
            + String(f.baseline)
            + " rows="
            + String(f.rows)
            + (" ACCEPTED" if f.accepted else "")
            + (" REMEASURED(" + _fmt_3(f.first) + "->" + _fmt_3(f.second) + ")" if f.remeasured else "")
        )
        _ = perf_suite.record_single(
            f.metric,
            f.value,
            passed=case_ok,
            budget_ms=m_budget,
            detail=detail,
        )
        if m_idx >= 0:
            var d = drift(
                history,
                accepts,
                metrics[m_idx],
                f.value,
                pkg,
                f.accepted,
                len(history.rows),
            )
            if d.warns():
                print("  [DRIFT WARN]", d.line())

    var suite_ok = perf_suite.print_summary()
    perf_ok = perf_ok and suite_ok

    if perf_ok and any_accepted_cost and len(candidate.rows) > 0 and res_col >= 0:
        candidate.rows[0][res_col] = "accepted"

    _ = make_dirs("build/labs")
    _ = _write_text("build/labs/perf_latest.csv", candidate.text())

    if env_value("FLINT_PERF_RECORD") == "1" and flip_ok and perf_ok:
        append_candidate_row(history, candidate, 0)
        if not _write_text("docs/PERF_HISTORY.csv", history.text()):
            raise Error("failed to append recorded row to docs/PERF_HISTORY.csv")
        print("[GateVerify] Appended recorded row to docs/PERF_HISTORY.csv")

    if not flip_ok or not perf_ok:
        raise Error("Flint gate verification failed")
    if perf_only:
        print(
            "[GateVerify] PASS: Verified "
            + String(len(findings))
            + " p50/p99 perf metric(s) against docs/PERF_HISTORY.csv"
            + (" (--impacted-labs)." if impacted_labs else ".")
        )
    else:
        print("[GateVerify] PASS: All 6 golden FLIP checks and " + String(len(findings)) + " p50/p99 perf gates passed.")

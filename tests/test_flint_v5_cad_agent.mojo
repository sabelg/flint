"""Flint v5 Test — Pure-Mojo CADIO Co-Edit Agent Session & E1-E4 Verification (`flint.procedural.cad_agent_session`)."""

from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.core.json import parse_json
from flint.platform.os import read_bytes, remove_file
from flint.procedural.cad_agent_session import (
    CAD_PI,
    REFUSAL_INVALID_PARAMS,
    REFUSAL_PATH_REFUSED,
    REFUSAL_REFUSED,
    REFUSAL_STALE_REVISION,
    REFUSAL_STOPPED,
    REFUSAL_UNKNOWN_COMMAND,
    REFUSAL_UNKNOWN_PARAMETER,
    CadAgentSession,
    PlanStep,
    compute_analytic_volume,
    compute_e4_rules_ok,
    compute_min_wall_mm,
    compute_radial_clearance_mm,
    compute_topology_counts,
    format_agent_response_json,
    run_cadio_agent_demo,
    run_e1_e4_evidence_suite,
    run_motor_plate_fit_suite,
    validate_allowed_path,
)


def _str_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def test_1_strict_allow_paths_sandbox() raises:
    var empty_allow = List[String]()
    var r_empty = validate_allowed_path("/tmp/foo.stl", empty_allow)
    assert_false(r_empty[0])
    assert_true(_contains(r_empty[2], "No allow_paths configured"))

    var allow = List[String]()
    allow.append("/tmp/flint_allow")

    # Relative and empty paths refused
    var r_rel = validate_allowed_path("out.stl", allow)
    assert_false(r_rel[0])
    var r_dot = validate_allowed_path("./out.stl", allow)
    assert_false(r_dot[0])
    var r_blank = validate_allowed_path("", allow)
    assert_false(r_blank[0])

    # Traversal escapes refused
    var r_esc1 = validate_allowed_path("/tmp/flint_allow/../etc/passwd", allow)
    assert_false(r_esc1[0])
    var r_esc2 = validate_allowed_path("/tmp/flint_allow/a/b/../../../etc/shadow", allow)
    assert_false(r_esc2[0])

    # Directory-boundary prefix spoof refused (/tmp/flint_allow2 != /tmp/flint_allow)
    var r_spoof = validate_allowed_path("/tmp/flint_allow2/part.stl", allow)
    assert_false(r_spoof[0])

    # Valid normalized path inside allow_paths accepted
    var r_ok = validate_allowed_path("/tmp/flint_allow/./sub/../part.stl", allow)
    assert_true(r_ok[0])
    assert_equal(r_ok[1], "/tmp/flint_allow/part.stl")
    print("[Test 1] Strict allow_paths sandbox & normalization PASS")


def test_2_typed_refusals_and_levenshtein_remediation() raises:
    var s = CadAgentSession()

    # Unknown command + suggestion
    var r_cmd = s.call("doc.cut_hol", "{}")
    assert_false(r_cmd.ok)
    assert_equal(r_cmd.error_kind, REFUSAL_UNKNOWN_COMMAND)
    assert_equal(r_cmd.remediation.suggested_parameter, "doc.cut_hole")

    # Malformed JSON -> invalid_params
    var r_bad = s.call("doc.create_body", "{not-json")
    assert_false(r_bad.ok)
    assert_equal(r_bad.error_kind, REFUSAL_INVALID_PARAMS)

    # Unknown parameter -> Levenshtein suggestions across multiple verbs
    var r_w = s.call("doc.create_body", '{"widht":20.0,"height":10.0,"thickness":10.0}')
    assert_false(r_w.ok)
    assert_equal(r_w.error_kind, REFUSAL_UNKNOWN_PARAMETER)
    assert_equal(r_w.remediation.suggested_parameter, "width")

    var r_body = s.call("doc.create_body", '{"width":20.0,"height":10.0,"below":0.0,"above":10.0}')
    assert_true(r_body.ok)

    var r_rad = s.call("doc.cut_hole", '{"id":"h1","radiu":3.0}')
    assert_false(r_rad.ok)
    assert_equal(r_rad.error_kind, REFUSAL_UNKNOWN_PARAMETER)
    assert_equal(r_rad.remediation.suggested_parameter, "radius")

    # Refused oversized hole -> remediation.reduce_50 = radius * 0.5
    var r_big = s.call("doc.cut_hole", '{"id":"h1","radius":8.0}')
    assert_false(r_big.ok)
    assert_equal(r_big.error_kind, REFUSAL_REFUSED)
    assert_true(abs(r_big.remediation.reduce_50 - 4.0) < 1e-9)

    # Refused oversized fillet -> remediation.reduce_50 = radius * 0.5
    var r_fil = s.call("doc.add_fillet", '{"edge":"e1","radius":6.0}')
    assert_false(r_fil.ok)
    assert_equal(r_fil.error_kind, REFUSAL_REFUSED)
    assert_true(abs(r_fil.remediation.reduce_50 - 3.0) < 1e-9)

    # format_agent_response_json produces valid JSON for ok and error responses
    var ok_json = format_agent_response_json(r_body)
    var err_json = format_agent_response_json(r_rad)
    var j_ok = parse_json(_str_bytes(ok_json))
    var j_err = parse_json(_str_bytes(err_json))
    assert_true(j_ok.valid)
    assert_true(j_err.valid)
    assert_true(_contains(err_json, '"suggested_parameter": "radius"') or _contains(err_json, '"suggested_parameter":"radius"'))
    print("[Test 2] Typed refusals, Levenshtein remediation & JSON formatter PASS")


def test_3_revision_guards_rollback_floor_and_kill_switch() raises:
    var s = CadAgentSession()
    var r1 = s.call("doc.create_body", '{"width":30.0,"height":20.0,"thickness":8.0}')
    assert_true(r1.ok)
    assert_equal(s.doc.revision, 1)

    # Stale if_revision rejected without mutation
    var r_stale = s.call("doc.cut_hole", '{"id":"h1","diameter":6.0}', if_revision=0)
    assert_false(r_stale.ok)
    assert_equal(r_stale.error_kind, REFUSAL_STALE_REVISION)
    assert_equal(s.doc.revision, 1)
    assert_equal(len(s.doc.bores), 0)

    # Human edit wins: bumps revision & raises rollback_floor
    s.apply_human_edit(45.0, 35.0, 10.0)
    assert_equal(s.doc.revision, 2)
    assert_equal(s.rollback_floor, 2)
    assert_true(abs(s.doc.width - 45.0) < 1e-9)

    # Agent edit on top -> rev 3
    var r3 = s.call("doc.cut_hole", '{"id":"h1","diameter":8.0}', if_revision=2)
    assert_true(r3.ok)
    assert_equal(s.doc.revision, 3)

    # Attempting to roll back to rev 1 stops at rollback_floor (rev 2, human edit preserved!)
    var landed = s.rollback_to(1)
    assert_equal(landed, 2)
    assert_equal(s.doc.revision, 2)
    assert_true(abs(s.doc.width - 45.0) < 1e-9)
    assert_equal(len(s.doc.bores), 0)

    # Operator kill switch blocks all mutating commands while allowing reads
    s.set_operator_stopped(True)
    var r_stop1 = s.call("doc.cut_hole", '{"id":"h1","diameter":6.0}')
    assert_false(r_stop1.ok)
    assert_equal(r_stop1.error_kind, REFUSAL_STOPPED)
    assert_equal(s.doc.revision, 2)

    var r_stop2 = s.call("doc.add_fillet", '{"edge":"e1","radius":1.0}')
    assert_false(r_stop2.ok)
    assert_equal(r_stop2.error_kind, REFUSAL_STOPPED)

    var r_read = s.call("observe.document", "{}")
    assert_true(r_read.ok)

    s.set_operator_stopped(False)
    var r_resume = s.call("doc.cut_hole", '{"id":"h1","diameter":6.0}')
    assert_true(r_resume.ok)
    assert_equal(s.doc.revision, 3)
    print("[Test 3] Revision guards, human rollback floor & operator kill switch PASS")


def test_4_transactional_plan_run_and_atomic_rollback() raises:
    var s = CadAgentSession()
    _ = s.call("doc.create_body", '{"width":40.0,"height":30.0,"thickness":10.0}')
    assert_equal(s.doc.revision, 1)

    # Successful JSON plan.run with matching if_revision
    var ok_plan = (
        '{"if_revision":1,"steps":['
        + '{"command":"doc.cut_hole","params":{"id":"h1","diameter":10.0}},'
        + '{"command":"doc.add_fillet","params":{"edge":"e1","radius":1.5}}'
        + "]}"
    )
    var rp_ok = s.call("plan.run", ok_plan)
    assert_true(rp_ok.ok)
    assert_false(rp_ok.rolled_back)
    assert_equal(rp_ok.revision_before, 1)
    assert_equal(rp_ok.revision_after, 3)
    assert_equal(len(s.doc.bores), 1)
    assert_equal(len(s.doc.fillets), 1)

    # Snapshot state before failing plan
    var rev_snap = s.doc.revision
    var dig_snap = s.doc.digest
    var vol_snap = compute_analytic_volume(s.doc)

    # Failing plan: step 0 succeeds (cut hole -> rev 4), step 1 fails (oversized fillet) -> rolls back to rev 3!
    var fail_steps = List[PlanStep]()
    fail_steps.append(PlanStep("doc.cut_hole", '{"id":"h2","diameter":4.0,"cx":12.0,"cy":0.0}'))
    fail_steps.append(PlanStep("doc.add_fillet", '{"edge":"e2","radius":99.0}'))
    var rp_fail = s.run_plan(fail_steps, if_revision=3)
    assert_false(rp_fail.ok)
    assert_true(rp_fail.rolled_back)
    assert_equal(rp_fail.error_kind, REFUSAL_REFUSED)
    assert_equal(s.doc.revision, rev_snap)
    assert_equal(s.doc.digest, dig_snap)
    assert_equal(len(s.doc.bores), 1)
    assert_true(abs(compute_analytic_volume(s.doc) - vol_snap) < 1e-9)

    # Human edit followed by failing plan preserves human edit
    s.apply_human_edit(50.0, 40.0, 12.0)
    assert_equal(s.doc.revision, 4)
    assert_equal(s.rollback_floor, 4)
    var fail_after_human = List[PlanStep]()
    fail_after_human.append(PlanStep("doc.add_fillet", '{"edge":"top","radius":2.0}'))
    fail_after_human.append(PlanStep("doc.add_fillet", '{"edge":"z0","radius":1.0}'))
    var rp_h = s.run_plan(fail_after_human, if_revision=4)
    assert_false(rp_h.ok)
    assert_true(rp_h.rolled_back)
    assert_equal(s.doc.revision, 4)
    assert_true(abs(s.doc.width - 50.0) < 1e-9)
    print("[Test 4] Transactional plan.run & atomic rollback floor PASS")


def test_5_topology_digest_and_e1_volume_accuracy() raises:
    var s = CadAgentSession()
    _ = s.call("doc.create_body", '{"id":"f1","width":20.0,"height":10.0,"below":0.0,"above":10.0}')
    var t0 = compute_topology_counts(s.doc)
    assert_equal(t0[0], 6)
    assert_equal(t0[1], 12)
    assert_true(abs(compute_analytic_volume(s.doc) - 2000.0) < 1e-9)

    _ = s.call("doc.cut_hole", '{"id":"h1","diameter":6.0}')
    var t1 = compute_topology_counts(s.doc)
    assert_equal(t1[0], 7)
    assert_equal(t1[1], 15)
    var expected_vol = 2000.0 - 90.0 * CAD_PI
    var r_obs = s.call("observe.document", "{}")
    assert_true(r_obs.ok)
    var j_obs = parse_json(_str_bytes(r_obs.result_json))
    assert_true(j_obs.valid)
    var obs_vol = j_obs.number(j_obs.object_get(j_obs.root, "volume"))
    var obs_err = j_obs.number(j_obs.object_get(j_obs.root, "volume_err_mm3"))
    assert_true(abs(obs_vol - expected_vol) < 1e-4)
    assert_true(obs_err < 1e-4)
    assert_equal(s.doc.digest.byte_length(), 16)

    # Determinism check: identical geometry in fresh session -> exact same 16-hex digest
    var s_clone = CadAgentSession()
    _ = s_clone.call("doc.create_body", '{"id":"f1","width":20.0,"height":10.0,"below":0.0,"above":10.0}')
    _ = s_clone.call("doc.cut_hole", '{"id":"h1","diameter":6.0}')
    assert_equal(s.doc.digest, s_clone.doc.digest)

    # Add edge fillet and verify topology + volume error < 1e-4 mm^3
    var r_fil = s.call("doc.add_fillet", '{"edge":"e1","radius":1.5}')
    assert_true(r_fil.ok)
    var t2 = compute_topology_counts(s.doc)
    assert_equal(t2[0], 8)
    assert_equal(t2[1], 17)
    var r_obs2 = s.call("observe.report", "{}")
    var j_obs2 = parse_json(_str_bytes(r_obs2.result_json))
    var err2 = j_obs2.number(j_obs2.object_get(j_obs2.root, "volume_err_mm3"))
    assert_true(err2 < 1e-4)
    print(
        "[Test 5] Topology (6/12 -> 7/15 -> 8/17), digest="
        + s.doc.digest
        + ", vol="
        + String(obs_vol)
        + " mm^3 (err="
        + String(obs_err)
        + ") PASS"
    )


def test_6_cadio_8step_demo_stl_save_and_journal() raises:
    var work_dir = "/tmp/flint_cad_agent_test_demo"
    var report_json = run_cadio_agent_demo(work_dir)
    var j = parse_json(_str_bytes(report_json))
    assert_true(j.valid)
    assert_true(j.nodes[j.object_get(j.root, "all_ok")].boolean)
    assert_equal(Int(j.number(j.object_get(j.root, "faces"))), 7)
    assert_equal(Int(j.number(j.object_get(j.root, "edges"))), 15)
    var vol = j.number(j.object_get(j.root, "volume_mm3"))
    var err = j.number(j.object_get(j.root, "volume_err_mm3"))
    assert_true(abs(vol - 1717.2566611769186) < 1e-4)
    assert_true(err < 1e-4)
    assert_equal(j.text(j.object_get(j.root, "escape_refused_kind")), REFUSAL_PATH_REFUSED)
    assert_equal(Int(j.number(j.object_get(j.root, "journal_count"))), 7)
    assert_false(j.nodes[j.object_get(j.root, "journal_self_recorded")].boolean)

    # Verify exported STL & .cadio snapshot files on disk, then clean up
    var stl_path = j.text(j.object_get(j.root, "stl_path"))
    var save_path = j.text(j.object_get(j.root, "save_path"))
    var stl_bytes = read_bytes(stl_path)
    var save_bytes = read_bytes(save_path)
    assert_true(len(stl_bytes) > 1000)
    assert_true(len(save_bytes) > 100)
    var stl_str = String(unsafe_from_utf8=stl_bytes)
    assert_true(_contains(stl_str, "solid f1"))
    assert_true(_contains(stl_str, "facet normal"))
    assert_true(_contains(stl_str, "endsolid f1"))
    var j_save = parse_json(save_bytes)
    assert_true(j_save.valid)
    assert_equal(Int(j_save.number(j_save.object_get(j_save.root, "revision"))), 3)

    # Verify agent.journal newest-first ordering and non-self-recording across repeated reads
    var s = CadAgentSession()
    _ = s.call("tools.list", "{}")
    _ = s.call("doc.create_body", '{"width":20.0,"height":10.0,"thickness":10.0}')
    var j1 = s.call("agent.journal", "{}")
    var j2 = s.call("agent.journal", "{}")
    assert_true(j1.ok and j2.ok)
    assert_equal(len(s.journal), 2)
    var jd = parse_json(_str_bytes(j2.result_json))
    assert_true(jd.valid)
    assert_equal(jd.array_size(jd.root), 2)
    var newest = jd.at(jd.root, 0)
    var oldest = jd.at(jd.root, 1)
    assert_equal(jd.text(jd.object_get(newest, "command")), "doc.create_body")
    assert_equal(jd.text(jd.object_get(oldest, "command")), "tools.list")

    # Clean up temp files
    _ = remove_file(stl_path)
    _ = remove_file(save_path)
    print(
        "[Test 6] CADIO 8-step demo vol="
        + String(vol)
        + " mm^3, faces=7, edges=15, stl_bytes="
        + String(len(stl_bytes))
        + ", journal_count=7 PASS"
    )


def test_7_motor_plate_fit_and_pilot_sweep() raises:
    var report_json = run_motor_plate_fit_suite()
    var j = parse_json(_str_bytes(report_json))
    assert_true(j.valid)
    assert_true(j.nodes[j.object_get(j.root, "all_ok")].boolean)

    var orig_bore = j.number(j.object_get(j.root, "original_bore_mm"))
    var appl_bore = j.number(j.object_get(j.root, "applied_bore_mm"))
    var rc_before = j.number(j.object_get(j.root, "radial_clearance_before_mm"))
    var rc_after = j.number(j.object_get(j.root, "radial_clearance_after_mm"))
    var dvol = j.number(j.object_get(j.root, "delta_volume_mm3"))
    var max_err = j.number(j.object_get(j.root, "max_sweep_volume_err_mm3"))

    assert_true(abs(orig_bore - 21.0) < 1e-9)
    assert_true(abs(appl_bore - 22.4) < 1e-9)
    assert_true(abs(rc_before - (-0.50)) < 1e-9)
    assert_true(abs(rc_after - 0.20) < 1e-9)
    assert_true(abs(dvol - (-286.3247544425128)) < 1e-4)
    assert_true(max_err < 1e-4)

    var sweep = j.object_get(j.root, "sweep")
    assert_equal(j.array_size(sweep), 3)
    for i in range(3):
        var entry = j.at(sweep, i)
        assert_true(j.nodes[j.object_get(entry, "e4_ok")].boolean)
        assert_true(j.number(j.object_get(entry, "volume_err_mm3")) < 1e-4)

    print(
        "[Test 7] Motor plate fit 21.0->22.4 mm, clearance -0.50->+0.20 mm, delta_vol="
        + String(dvol)
        + " mm^3, max_sweep_err="
        + String(max_err)
        + " PASS"
    )


def test_8_e1_e4_evidence_suite_and_tools_registry() raises:
    var report_json = run_e1_e4_evidence_suite()
    var j = parse_json(_str_bytes(report_json))
    assert_true(j.valid)
    assert_true(j.nodes[j.object_get(j.root, "all_ok")].boolean)

    var e1 = j.object_get(j.root, "E1")
    var e2 = j.object_get(j.root, "E2")
    var e3 = j.object_get(j.root, "E3")
    var e4 = j.object_get(j.root, "E4")

    assert_true(j.nodes[j.object_get(e1, "ok")].boolean)
    var e1_err = j.number(j.object_get(e1, "max_volume_err_mm3"))
    assert_true(e1_err < 1e-4)

    assert_true(j.nodes[j.object_get(e2, "ok")].boolean)
    var e2_fa = Int(j.number(j.object_get(e2, "false_acceptances")))
    var e2_inf_ref = Int(j.number(j.object_get(e2, "infeasible_refused")))
    var e2_inf_tot = Int(j.number(j.object_get(e2, "infeasible_total")))
    var e2_tot = Int(j.number(j.object_get(e2, "total_cases")))
    assert_equal(e2_fa, 0)
    assert_equal(e2_inf_ref, e2_inf_tot)
    assert_true(e2_inf_tot >= 10)

    assert_true(j.nodes[j.object_get(e3, "ok")].boolean)
    var e3_pass = Int(j.number(j.object_get(e3, "families_passed")))
    var e3_tot = Int(j.number(j.object_get(e3, "families_total")))
    var e3_err = j.number(j.object_get(e3, "max_volume_err_mm3"))
    assert_equal(e3_pass, e3_tot)
    assert_equal(e3_tot, 4)
    assert_true(e3_err < 1e-4)

    assert_true(j.nodes[j.object_get(e4, "ok")].boolean)
    assert_true(j.nodes[j.object_get(e4, "protected_z0_ok")].boolean)
    assert_true(j.nodes[j.object_get(e4, "coaxial_ok")].boolean)
    assert_true(j.nodes[j.object_get(e4, "z0_fillet_refused")].boolean)
    assert_true(j.nodes[j.object_get(e4, "wall_rule_refused")].boolean)
    assert_true(j.nodes[j.object_get(e4, "neg_clearance_refused")].boolean)

    # Verify tools.list schema registry exposes all verbs cleanly
    var s = CadAgentSession()
    var r_tl = s.call("tools.list", "{}")
    assert_true(r_tl.ok)
    var j_tl = parse_json(_str_bytes(r_tl.result_json))
    assert_true(j_tl.valid)
    var vcount = Int(j_tl.number(j_tl.object_get(j_tl.root, "count")))
    assert_equal(vcount, 12)
    assert_true(_contains(r_tl.result_json, '"doc.create_body"'))
    assert_true(_contains(r_tl.result_json, '"plan.run"'))
    assert_true(_contains(r_tl.result_json, '"agent.journal"'))
    assert_true(_contains(r_tl.result_json, '"tools.list"'))

    print(
        "[Test 8] E1-E4 Suite PASS | E1_err="
        + String(e1_err)
        + " | E2="
        + String(e2_inf_ref)
        + "/"
        + String(e2_inf_tot)
        + " infeasible refused (0 false accept, total="
        + String(e2_tot)
        + ") | E3="
        + String(e3_pass)
        + "/"
        + String(e3_tot)
        + " (err="
        + String(e3_err)
        + ") | E4=PASS | verbs="
        + String(vcount)
    )


def main() raises:
    test_1_strict_allow_paths_sandbox()
    test_2_typed_refusals_and_levenshtein_remediation()
    test_3_revision_guards_rollback_floor_and_kill_switch()
    test_4_transactional_plan_run_and_atomic_rollback()
    test_5_topology_digest_and_e1_volume_accuracy()
    test_6_cadio_8step_demo_stl_save_and_journal()
    test_7_motor_plate_fit_and_pilot_sweep()
    test_8_e1_e4_evidence_suite_and_tools_registry()
    print("[CADIO Co-Edit Agent Session] ALL 8 TESTS PASSED")

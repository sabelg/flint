"""Regression suite for the Studio AI-agent / process-layer hardening (`tests/test_studio_agent_hardening.mojo`).

Covers, headless and without a live agent:
  1. ACP client: responses with null / string / unknown ids never match a pending request,
     `initialize` advertises `terminal:false`, `terminal/*` gets method-not-found, malformed
     `fs/write_text_file` gets invalid-params, `fs/read_text_file` surfaces as `AE_SERVICE`.
  2. MCP framing: a garbage line costs one `-32700` (id null) and the next frame still parses;
     several frames whose total exceeds 4 MiB parse (the cap is per message); batches are refused.
  3. MCP lifecycle: `require_initialize` refuses tool calls before `initialize`; protocol version
     negotiation; `listChanged:false`; `-32001` for auth failures; per-client turn allowance.
  4. Jobs: a non-zero exit is FAILED, ECHILD is never success, finished jobs are pruned, cancel
     never blocks and kills the whole process group.
  5. AgentBus: identical gated MCP calls coalesce, the per-agent queue is capped, thought text
     is capped, "approve for turn" ends with the turn.
  6. safe_fs + revert guard: symlinks / `..` / hidden paths are refused; a revert never clobbers a
     file that changed after the agent wrote it.
  7. MCP deferred items: `structuredContent` / `outputSchema` only for clients that negotiated
     `2025-06-18`; socket-client cooks (even `force_recook`) run in a child process; `asset.import`
     writes durably and never through a symlink; the Unix listener unlinks only stale sockets and
     only its own socket on close.
"""
from std.collections import List
from std.ffi import external_call
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.json import parse_json
from flint.assets.server import AssetServer
from flint.assets.sfm_io import (
    SfmBinaryImage,
    SfmCameraIntrinsics,
    SfmImagePose,
    SfmPoint3D,
    SfmTrackedPoint3D,
    write_colmap_cameras_bin,
    write_colmap_images_bin,
    write_colmap_points3d_bin,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.devtools.acp_client import ACP_READY, AE_SERVICE, AcpClient, PipeProcess, parse_command_argv
from flint.devtools.job_runner import (
    JOB_FAILED,
    JOB_KIND_TASK,
    MAX_FINISHED_JOBS,
    JobRunner,
    reap_child,
)
from flint.devtools.mcp_auth import McpSessionAuth, sign_mcp_envelope
from flint.devtools.mcp_v2 import (
    MCP_ERR_NOT_INITIALIZED,
    MCP_ERR_UNAUTHORIZED,
    MCP_GATE_ALL,
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    MCP_PROTOCOL_LATEST,
    MCP_PROTOCOL_VERSION,
    MAX_MCP_MESSAGE_BYTES,
    FlintMcpUnixListener,
    McpServerV2,
    mcp_version_has_structured_content,
    negotiate_mcp_protocol_version,
    parse_next_mcp_frame,
)
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_OK,
    read_agent_file,
    resolve_confined_path,
    text_hash64,
    write_confined_durable,
)
from flint.platform.os import file_size, get_time, make_dirs, read_bytes, write_bytes
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio.agent_bus import (
    APPROVAL_SRC_MCP_TOOL,
    MAX_PENDING_APPROVALS_PER_AGENT,
    MAX_THOUGHT_SUMMARY_BYTES,
    AgentTelemetryBus,
    PendingApproval,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
)
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
    GATE_STATUS_AMBER,
    GATE_STATUS_GREEN,
    GATE_STATUS_UNRENDERED,
)
from flint.studio.agent_director import (
    DIRECTOR_STAGE_LAYOUT,
    DirectorGraph,
    close_hmac_secret_fd,
    format_mcp_servers_with_secret_fd,
    provision_hmac_secret_fd,
    role_allows_mcp_tool,
    studio2_tool_is_mutating,
    studio2_tool_specs,
    studio_mcp_tool_is_mutating,
)
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.mp4_muxer import inspect_mp4_bytes
from flint.studio.agent_bridge import StudioAgentRuntime
from flint.studio.agent_launch import (
    AGENT_SOURCE_ENV,
    AGENT_SOURCE_NONE,
    AGENT_SOURCE_PATH,
    AGENT_SOURCE_TOML,
    AgentChoice,
    is_project_agent_trusted,
    resolve_agent,
    revoke_project_agent_trust,
    trust_project_agent_command,
)
from flint.studio.notifications import ToastManager
from flint.studio.studio_app import FlintStudioState, StudioCriticRunner
from flint.studio.studio_memory_io import load_critic_verdict_state, save_critic_verdict_state


def _bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _joined(log: List[String]) -> String:
    var s = String("")
    for i in range(len(log)):
        s += log[i] + "\n"
    return s^


def _tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var d = "/tmp/flint_agent_hardening_" + tag + "_" + String(pid)
    _ = make_dirs(d)
    return d


# ---------------------------------------------------------------------------
# 1. ACP protocol
# ---------------------------------------------------------------------------

def test_acp_ids_terminal_and_fs_requests() raises:
    print("  [1/7] ACP ids, terminal:false, fs/* and terminal/* requests...")
    var acp = AcpClient()
    acp.start_headless(".", 0.0)
    var sent = _joined(acp.take_outbound_log())
    assert_true(sent.find('"method":"initialize"').or_else(-1) >= 0, "initialize must be sent: " + sent)
    assert_true(sent.find('"terminal":false').or_else(-1) >= 0, "initialize must advertise terminal:false: " + sent)

    # Responses whose id is null, a string or unknown must not complete `initialize`.
    acp.feed_text('{"jsonrpc":"2.0","id":null,"result":{"protocolVersion":1}}\n')
    acp.feed_text('{"jsonrpc":"2.0","id":"1","result":{"protocolVersion":1}}\n')
    acp.feed_text('{"jsonrpc":"2.0","id":77,"result":{"protocolVersion":1}}\n')
    acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"too-early"}}\n')
    acp.pump(0.1)
    assert_true(acp.state != ACP_READY, "null/string/unknown ids must never match a pending request")
    sent = _joined(acp.take_outbound_log())
    assert_true(sent.find('"session/new"').or_else(-1) < 0, "session/new must wait for the real initialize response")

    acp.feed_text('{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}\n')
    acp.pump(0.2)
    acp.feed_text('{"jsonrpc":"2.0","id":2,"result":{"sessionId":"hardening-1"}}\n')
    acp.pump(0.3)
    assert_equal(acp.state, ACP_READY)
    _ = acp.take_events()
    _ = acp.take_outbound_log()

    # terminal/* is not offered: the agent gets method-not-found, not silence.
    acp.feed_text('{"jsonrpc":"2.0","id":40,"method":"terminal/create","params":{"sessionId":"hardening-1","command":"ls"}}\n')
    acp.pump(0.4)
    sent = _joined(acp.take_outbound_log())
    assert_true(sent.find('"id":40').or_else(-1) >= 0 and sent.find("-32601").or_else(-1) >= 0, "terminal/create must get -32601: " + sent)

    # fs/write_text_file with a non-string content is answered with invalid params.
    acp.feed_text('{"jsonrpc":"2.0","id":41,"method":"fs/write_text_file","params":{"sessionId":"hardening-1","path":"a.txt","content":5}}\n')
    acp.pump(0.5)
    sent = _joined(acp.take_outbound_log())
    assert_true(sent.find('"id":41').or_else(-1) >= 0 and sent.find('"error"').or_else(-1) >= 0, "malformed fs/write_text_file must be answered with an error: " + sent)

    # fs/read_text_file is surfaced to Studio (which reads it sandboxed) and stays open until answered.
    acp.feed_text('{"jsonrpc":"2.0","id":42,"method":"fs/read_text_file","params":{"sessionId":"hardening-1","path":"src/x.mojo","line":3,"limit":2}}\n')
    acp.pump(0.6)
    var evs = acp.take_events()
    var found = False
    for i in range(len(evs)):
        if evs[i].kind == AE_SERVICE and evs[i].path == "src/x.mojo":
            found = True
            assert_true(acp.is_open_service(evs[i].request_id), "read request must stay open until answered")
            assert_true(acp.answer_service(evs[i].request_id, '{"content":""}'))
            assert_false(acp.is_open_service(evs[i].request_id))
            assert_false(acp.answer_service(evs[i].request_id, "{}"), "a request is answered exactly once")
    assert_true(found, "fs/read_text_file must surface as AE_SERVICE")


# ---------------------------------------------------------------------------
# 2. MCP framing
# ---------------------------------------------------------------------------

def test_mcp_framing_recovery_and_per_message_cap() raises:
    print("  [2/7] MCP framing: bad line recovery, per-message cap, batches...")
    var buf = _bytes('this is not json\n{"jsonrpc":"2.0","id":5,"method":"ping"}\n')
    var r1 = parse_next_mcp_frame(buf)
    assert_true(r1.protocol_error and r1.recoverable, "a garbage line is a recoverable -32700")
    assert_equal(r1.error_code, -32700)
    var r2 = parse_next_mcp_frame(buf)
    assert_true(r2.has_frame and String(unsafe_from_utf8=r2.payload).find('"id":5').or_else(-1) >= 0, "next frame must still parse")

    # Two 3 MiB newline frames buffered together (6 MiB > 4 MiB) both parse.
    var big = List[UInt8](capacity=6 * 1024 * 1024 + 64)
    for _ in range(2):
        for b in '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"pad":"'.as_bytes():
            big.append(b)
        for _ in range(3 * 1024 * 1024):
            big.append(65)
        for b in '"}}\n'.as_bytes():
            big.append(b)
    assert_true(len(big) > MAX_MCP_MESSAGE_BYTES)
    var f1 = parse_next_mcp_frame(big)
    var f2 = parse_next_mcp_frame(big)
    assert_true(f1.has_frame and f2.has_frame and not f1.protocol_error, "the 4 MiB cap applies per message")
    assert_equal(len(big), 0)

    # A single line over the cap is fatal.
    var huge = List[UInt8](length=MAX_MCP_MESSAGE_BYTES + 16, fill=65)
    huge[0] = 123
    var f3 = parse_next_mcp_frame(huge)
    assert_true(f3.protocol_error and not f3.recoverable, "an over-cap message is fatal")


# ---------------------------------------------------------------------------
# 3. MCP lifecycle, negotiation, auth codes, turn allowance
# ---------------------------------------------------------------------------

def test_mcp_lifecycle_negotiation_auth_and_turn_allowance() raises:
    print("  [3/7] MCP initialize lifecycle, version negotiation, -32001, turn allowance...")
    assert_equal(negotiate_mcp_protocol_version(""), String(MCP_PROTOCOL_VERSION))
    assert_equal(negotiate_mcp_protocol_version("2024-11-05"), String("2024-11-05"))
    assert_equal(negotiate_mcp_protocol_version("2025-06-18"), String("2025-06-18"))
    # Between the two supported revisions: the newest one both speak is the older one.
    assert_equal(negotiate_mcp_protocol_version("2025-03-26"), String("2024-11-05"))
    # Newer than anything we speak: offer our latest.
    assert_equal(negotiate_mcp_protocol_version("2099-01-01"), String(MCP_PROTOCOL_LATEST))
    assert_equal(negotiate_mcp_protocol_version("1999-01-01"), String(MCP_PROTOCOL_LATEST))
    assert_false(mcp_version_has_structured_content("2024-11-05"))
    assert_true(mcp_version_has_structured_content("2025-06-18"))

    var studio = FlintStudioState(headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=_tmp_dir("mcp"))
    mcp.require_initialize = True
    var pre = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":1,"method":"tools/list"}', studio, assets, pool)
    assert_true(pre.find(String(MCP_ERR_NOT_INITIALIZED)).or_else(-1) >= 0, "tools/list before initialize must fail: " + pre)
    var ping = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"ping"}', studio, assets, pool)
    assert_true(ping.find('"result":{}').or_else(-1) >= 0, "ping is allowed before initialize")
    var init = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}', studio, assets, pool
    )
    assert_true(init.find('"protocolVersion":"2025-06-18"').or_else(-1) >= 0, "initialize echoes a supported version: " + init)
    assert_true(init.find('"listChanged":false').or_else(-1) >= 0, "the tool list is static: " + init)
    var post = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":4,"method":"tools/list"}', studio, assets, pool)
    assert_true(post.find('"tools"').or_else(-1) >= 0, "tools/list works after initialize")
    var batch = mcp.handle_jsonrpc('[{"jsonrpc":"2.0","id":5,"method":"ping"}]', studio, assets, pool)
    assert_true(batch.find("-32700").or_else(-1) >= 0 and batch.find('"id":null').or_else(-1) >= 0, "batches are refused, not crashed on: " + batch)

    # Turn allowance: with every tool gated, a call is held until the host grants the turn.
    mcp.set_client_gate_mode(0, MCP_GATE_ALL)
    var held = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}', studio, assets, pool
    )
    assert_true(held.find("approval_required").or_else(-1) >= 0, "gated call must be held: " + held)
    mcp.set_client_turn_allowance(0, True)
    var allowed = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}', studio, assets, pool
    )
    assert_true(allowed.find("approval_required").or_else(-1) < 0, "turn allowance lets the call through: " + allowed)
    mcp.set_client_turn_allowance(0, False)
    var held_again = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}', studio, assets, pool
    )
    assert_true(held_again.find("approval_required").or_else(-1) >= 0, "allowance ends when the host clears it")

    var auth = McpServerV2(workspace_root=_tmp_dir("mcp_auth"), auth_token="hardening-token")
    var bad = auth.handle_jsonrpc('{"jsonrpc":"2.0","id":9,"method":"initialize","params":{"auth_token":"nope"}}', studio, assets, pool)
    assert_true(bad.find(String(MCP_ERR_UNAUTHORIZED)).or_else(-1) >= 0, "auth failure must be -32001: " + bad)
    assets.close()


# ---------------------------------------------------------------------------
# 4. Jobs: exit codes, ECHILD, pruning, non-blocking group cancel
# ---------------------------------------------------------------------------

def _wait_done(mut runner: JobRunner, jid: Int, timeout_sec: Float64 = 5.0) -> Int:
    var t_end = get_time() + timeout_sec
    while get_time() < t_end:
        _ = runner.poll_all()
        var ji = runner.find_index(jid)
        if ji >= 0 and not runner.jobs[ji].is_running() and not runner.jobs[ji].is_reaping():
            return ji
        _ = external_call["usleep", Int32](UInt32(5000))
    return runner.find_index(jid)


def test_jobs_exit_echild_prune_and_group_cancel() raises:
    print("  [4/7] JobRunner exit codes, ECHILD, pruning, process-group cancel...")
    var reaped = reap_child(Int32(1), block=False)
    assert_true(reaped[0] and reaped[1] == -1, "waitpid ECHILD is a failed (-1) exit, never success")

    var runner = JobRunner()
    var argv = List[String]()
    argv.append("/bin/sh")
    argv.append("-c")
    argv.append("exit 3")
    var jid = runner.start_argv_job(JOB_KIND_TASK, "exit3", argv, ".")
    assert_true(jid >= 0)
    var ji = _wait_done(runner, jid)
    assert_true(ji >= 0 and runner.jobs[ji].state == JOB_FAILED and runner.jobs[ji].exit_code == 3, "exit 3 must be FAILED")

    for _ in range(MAX_FINISHED_JOBS + 6):
        var a2 = List[String]()
        a2.append("/bin/true")
        _ = runner.start_argv_job(JOB_KIND_TASK, "true", a2, ".")
    var t_end = get_time() + 10.0
    while get_time() < t_end and runner.active_count() > 0:
        _ = runner.poll_all()
        _ = external_call["usleep", Int32](UInt32(5000))
    _ = runner.poll_all()
    assert_true(len(runner.jobs) <= MAX_FINISHED_JOBS, "finished jobs must be pruned, have " + String(len(runner.jobs)))

    # An older job can finish last. Its diagnostics must occupy one of
    # the retained slots even if newer jobs have already completed.
    var history = JobRunner()
    var slow = history.add_mock_job(JOB_KIND_TASK, "slow")
    var first = history.add_mock_job(JOB_KIND_TASK, "first")
    var second = history.add_mock_job(JOB_KIND_TASK, "second")
    var active = history.add_mock_job(JOB_KIND_TASK, "active")
    history.jobs[1].feed_mock_output("", finish_exit_code=0, now_sec=1.0)
    history.jobs[2].feed_mock_output("", finish_exit_code=0, now_sec=2.0)
    history.jobs[0].feed_mock_output("main.mojo:42:1: error: build failed\n", finish_exit_code=1, now_sec=3.0)
    history.last_completed_id = slow
    history.prune_finished(keep=2)
    assert_equal(len(history.jobs), 3)
    assert_equal(history.find_index(first), -1)
    assert_true(history.find_index(second) >= 0 and history.find_index(active) >= 0)
    var latest = history.latest_diagnostics()
    assert_equal(len(latest), 1)
    assert_equal(latest[0].line, 42)
    assert_true(history.remove(slow))
    _ = history.add_mock_job(JOB_KIND_TASK, "still running")
    var active_idx = history.find_index(active)
    history.jobs[active_idx].feed_mock_output("", finish_exit_code=0, now_sec=4.0)
    history.prune_finished(keep=2)
    assert_equal(len(history.jobs), 3)
    assert_equal(history.active_count(), 1)

    # Cancel a shell that ignores SIGTERM and has a grandchild: cancel returns at once, and the
    # whole group is gone after the grace period (SIGKILL), polled, never slept on.
    var a3 = List[String]()
    a3.append("/bin/sh")
    a3.append("-c")
    a3.append("trap '' TERM; sleep 30 & wait")
    var cj = runner.start_argv_job(JOB_KIND_TASK, "stubborn", a3, ".")
    assert_true(cj >= 0)
    _ = external_call["usleep", Int32](UInt32(100000))
    var ci = runner.find_index(cj)
    var pgid = Int32(runner.jobs[ci].pid)
    var t0 = get_time()
    _ = runner.cancel(cj)
    assert_true(get_time() - t0 < 0.1, "cancel must not block the caller")
    var ci2 = _wait_done(runner, cj, 5.0)
    assert_true(ci2 < 0 or not runner.jobs[ci2].is_reaping(), "cancelled job must be reaped")
    var alive = external_call["kill", Int32](-pgid, Int32(0))
    assert_true(alive != 0, "the whole process group (grandchild sleep too) must be gone")


# ---------------------------------------------------------------------------
# 5. AgentBus caps, coalescing and turn allowance
# ---------------------------------------------------------------------------

def test_agent_bus_caps_coalescing_and_turn_allowance() raises:
    print("  [5/7] AgentBus approval coalescing/caps, thought cap, turn allowance...")
    var bus = AgentTelemetryBus()
    var aid = bus.create_session(ROLE_GAMEPLAY_CODER, "hardening")
    var a = PendingApproval(agent_id=aid, source=APPROVAL_SRC_MCP_TOOL, title="spawn")
    a.tool_name = "ecs.spawn_entity"
    a.mcp_client_key = 7
    a.raw_payload_json = '{"name":"X"}'
    var b = a.copy()
    var id1 = bus.queue_approval(a^)
    var id2 = bus.queue_approval(b^)
    assert_true(id1 > 0 and id1 == id2, "identical gated calls from one client coalesce")
    assert_equal(bus.pending_count_for_agent(aid), 1)
    for k in range(MAX_PENDING_APPROVALS_PER_AGENT + 4):
        var c = PendingApproval(agent_id=aid, source=APPROVAL_SRC_MCP_TOOL, title="spawn")
        c.tool_name = "ecs.spawn_entity"
        c.mcp_client_key = 7
        c.raw_payload_json = '{"name":"X' + String(k) + '"}'
        _ = bus.queue_approval(c^)
    assert_equal(bus.pending_count_for_agent(aid), MAX_PENDING_APPROVALS_PER_AGENT)

    var chunk = String("")
    for _ in range(1024):
        chunk += "thinking-hard "
    for _ in range(4):
        _ = bus.record_acp_thought(aid, chunk)
    var si = bus.find_session_index(aid)
    var n = len(bus.sessions[si].steps)
    assert_true(bus.sessions[si].steps[n - 1].summary.byte_length() <= MAX_THOUGHT_SUMMARY_BYTES, "thought text is capped")

    _ = bus.begin_turn(aid, "do it")
    bus.sessions[si].auto_approve_turn_id = bus.sessions[si].active_turn_id
    assert_true(bus.turn_allowance_active(aid))
    bus.end_turn(aid)
    assert_false(bus.turn_allowance_active(aid), "approve-for-turn ends with the turn")


# ---------------------------------------------------------------------------
# 6. safe_fs confinement + revert guard
# ---------------------------------------------------------------------------

def test_safe_fs_and_revert_guard() raises:
    print("  [6/7] safe_fs symlink/dotdot/hidden refusal + revert hash guard...")
    var root = _tmp_dir("fs")
    var outside = _tmp_dir("fs_outside")
    var secret = _bytes("secret")
    _ = write_bytes(outside + "/secret.txt", secret)
    var target = outside
    var linkp = root + "/link"
    _ = external_call["unlink", Int32](linkp.as_c_string_span())
    _ = external_call["symlink", Int32](target.as_c_string_span(), linkp.as_c_string_span())
    var via_link = read_agent_file(root, "link/secret.txt")
    assert_true(via_link[0] != SAFE_FS_OK, "reads never follow a symlinked directory")
    var dotdot = read_agent_file(root, "../fs_outside/secret.txt")
    assert_true(dotdot[0] != SAFE_FS_OK, ".. is refused")
    var hidden = read_agent_file(root, ".git/config")
    assert_true(hidden[0] != SAFE_FS_OK, "hidden tool-config paths are refused")
    assert_equal(read_agent_file(root, "nope.txt")[0], SAFE_FS_MISSING)
    var cp_link = resolve_confined_path(root, "link/evil.txt")
    var w_link = write_confined_durable(cp_link, "pwned")
    assert_false(w_link[0], "writes never follow a symlinked directory")
    assert_true(file_size(outside + "/evil.txt") < 0)

    # Revert guard through Studio: only reverts while the disk holds what the agent wrote.
    var studio = FlintStudioState(headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0)
    studio.agent_runtime.workspace_root = root
    var cp = resolve_confined_path(root, "src/edit.mojo")
    assert_true(write_confined_durable(cp, "agent version\n")[0])
    var post = text_hash64("agent version\n")
    var ok = studio._revert_agent_file("src/edit.mojo", "original\n", post)
    assert_true(ok[0], "revert must succeed while the file is unchanged: " + ok[1])
    assert_equal(String(unsafe_from_utf8=read_bytes(root + "/src/edit.mojo")), String("original\n"))
    _ = write_confined_durable(cp, "user changed it\n")
    var refused = studio._revert_agent_file("src/edit.mojo", "original\n", post)
    assert_false(refused[0], "revert must refuse a file changed after the agent wrote it")
    assert_equal(String(unsafe_from_utf8=read_bytes(root + "/src/edit.mojo")), String("user changed it\n"))


# ---------------------------------------------------------------------------
# 7. Version-gated structuredContent, async cook, durable import, socket ownership
# ---------------------------------------------------------------------------

def _sock_exists(path: String) -> Bool:
    var buf = List[UInt8](length=256, fill=0)
    var owned = path
    return external_call["lstat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) == 0


def _bind_dead_socket(path: String):
    """Leaves a socket file at `path` with nobody listening (what a crashed Studio leaves behind)."""
    var fd = external_call["socket", Int32](Int32(1), Int32(1), Int32(0))
    var addr = List[UInt8](length=110, fill=0)
    addr[0] = 1
    var pb = path.as_bytes()
    for i in range(len(pb)):
        addr[2 + i] = pb[i]
    _ = external_call["bind", Int32](fd, addr.unsafe_ptr(), UInt32(110))
    _ = external_call["close", Int32](fd)


def _init_req(id: Int, version: String) -> String:
    return (
        '{"jsonrpc":"2.0","id":' + String(id) + ',"method":"initialize","params":{"protocolVersion":"'
        + version + '","clientInfo":{"name":"hardening"}}}'
    )


def test_mcp_deferred_items() raises:
    print("  [7/7] structuredContent gating, async cook, durable import, socket ownership...")
    var studio = FlintStudioState(headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0)
    var assets = AssetServer()
    var pool = JobPool()
    var call_q = '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}'

    # 2024-11-05 clients: no structuredContent, no outputSchema.
    var old = McpServerV2(workspace_root=_tmp_dir("mcp_v_old"))
    var old_init = old.handle_jsonrpc(_init_req(1, "2024-11-05"), studio, assets, pool)
    assert_true(old_init.find('"protocolVersion":"2024-11-05"').or_else(-1) >= 0, old_init)
    var old_call = old.handle_jsonrpc(call_q, studio, assets, pool)
    assert_true(old_call.find('"content":[').or_else(-1) >= 0 and old_call.find('"isError":false').or_else(-1) >= 0, old_call)
    assert_true(old_call.find("structuredContent").or_else(-1) < 0, "2024-11-05 clients get no structuredContent: " + old_call)
    var old_list = old.handle_jsonrpc('{"jsonrpc":"2.0","id":3,"method":"tools/list"}', studio, assets, pool)
    assert_true(old_list.find("outputSchema").or_else(-1) < 0, "2024-11-05 clients get no outputSchema")
    # An unknown in-between revision also lands on 2024-11-05.
    var mid = McpServerV2(workspace_root=_tmp_dir("mcp_v_mid"))
    var mid_init = mid.handle_jsonrpc(_init_req(1, "2025-03-26"), studio, assets, pool)
    assert_true(mid_init.find('"protocolVersion":"2024-11-05"').or_else(-1) >= 0, mid_init)
    assert_true(mid.handle_jsonrpc(call_q, studio, assets, pool).find("structuredContent").or_else(-1) < 0)
    # No initialize at all (lenient in-process key 0): the default revision, so no structuredContent.
    var bare = McpServerV2(workspace_root=_tmp_dir("mcp_v_bare"))
    assert_true(bare.handle_jsonrpc(call_q, studio, assets, pool).find("structuredContent").or_else(-1) < 0)

    # 2025-06-18 clients: structuredContent on every result, an object outputSchema on every tool.
    var cur = McpServerV2(workspace_root=_tmp_dir("mcp_v_new"))
    _ = cur.handle_jsonrpc(_init_req(1, "2025-06-18"), studio, assets, pool)
    var new_call = cur.handle_jsonrpc(call_q, studio, assets, pool)
    assert_true(new_call.find('"structuredContent":{').or_else(-1) >= 0, "2025-06-18 clients get structuredContent: " + new_call)
    var new_list = cur.handle_jsonrpc('{"jsonrpc":"2.0","id":3,"method":"tools/list"}', studio, assets, pool)
    var n_tools = new_list.count('"inputSchema":')
    assert_true(n_tools > 10 and new_list.count('"outputSchema":{"type":"object"}') == n_tools, "every tool declares outputSchema")
    var unknown = cur.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"no.such_tool","arguments":{}}}', studio, assets, pool
    )
    assert_true(unknown.find('"isError":true').or_else(-1) >= 0 and unknown.find('"structuredContent":{"ok":false').or_else(-1) >= 0, unknown)

    # The version is per client: a socket client on 2024-11-05 next to the 2025-06-18 key-0 client.
    cur.select_client(41)
    _ = cur.handle_jsonrpc(_init_req(5, "2024-11-05"), studio, assets, pool)
    assert_true(cur.handle_jsonrpc(call_q, studio, assets, pool).find("structuredContent").or_else(-1) < 0, "per-client version")
    cur.select_client(0)
    assert_true(cur.handle_jsonrpc(call_q, studio, assets, pool).find('"structuredContent"').or_else(-1) >= 0, "key 0 keeps 2025-06-18")

    # scene.set_entity_enabled drives the Inspector's Enabled flag, never Visible.
    var en_srv = McpServerV2(workspace_root=_tmp_dir("mcp_enabled"))
    _ = en_srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"ecs.spawn_entity","arguments":{"name":"EnableProbe"}}}',
        studio, assets, pool,
    )
    var e0 = -1
    for ei in range(len(studio.entities)):
        if studio.entities[ei].alive:
            e0 = ei
            break
    assert_true(e0 >= 0, "the default scene has an entity")
    studio.entities[e0].visible = True
    var dis = en_srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"scene.set_entity_enabled","arguments":{"entity_id":'
        + String(e0) + ',"enabled":false}}}',
        studio, assets, pool,
    )
    assert_true(dis.find('"isError":false').or_else(-1) >= 0, dis)
    assert_false(studio.entities[e0].enabled, "Enabled cleared")
    assert_true(studio.entities[e0].visible, "Visible is a separate switch and stays on")
    var q_en = en_srv.handle_jsonrpc(call_q, studio, assets, pool)
    assert_true(q_en.find('\\"enabled\\":false').or_else(-1) >= 0, "query reports enabled: " + q_en)
    _ = studio.undo()
    assert_true(studio.entities[e0].enabled, "undo restores Enabled")
    _ = en_srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene.set_entity_enabled","arguments":{"entity_id":'
        + String(e0) + ',"enabled":true}}}',
        studio, assets, pool,
    )
    assert_true(studio.entities[e0].enabled and studio.entities[e0].visible)

    # Async cook: a socket client's cook (even force_recook, with no flint-pack) runs in a child process.
    var ws = _tmp_dir("mcp_cook")
    _ = make_dirs(ws + "/assets")
    var helper = ws + "/fake_cook_worker.sh"
    var script = (
        "#!/bin/sh\n"
        + '[ "$1" = "--mcp-cook-worker" ] && [ "$5" = "1" ] || exit 3\n'
        + "echo 'FLINT_COOK_REPORT {\"ok\":true,\"total_assets\":3,\"cooked_count\":2,\"cache_hits\":1,\"archive_bytes\":99,\"elapsed_ms\":1.0}'\n"
    )
    var script_b = _bytes(script)
    _ = write_bytes(helper, script_b)
    _ = external_call["chmod", Int32](helper.as_c_string_span(), Int32(0o755))
    var cook = McpServerV2(workspace_root=ws)
    cook.cook_helper_exe = helper
    cook.select_client(7)
    cook.set_client_gate_mode(7, MCP_GATE_AUTO)
    _ = cook.handle_jsonrpc(_init_req(1, "2025-06-18"), studio, assets, pool)
    var t0 = get_time()
    var started = cook.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"assets.list_and_cook","arguments":'
        + '{"source_dir":"assets","output_flpk":"build/out.flpk","force_recook":true}}}',
        studio, assets, pool,
    )
    assert_true(get_time() - t0 < 2.0, "starting the cook must not block")
    assert_true(started.find('"pending":true').or_else(-1) >= 0 and started.find('"build_id":').or_else(-1) >= 0, "cook is deferred: " + started)
    var bid_at = started.find('"build_id":').or_else(-1) + 11
    var bid = 0
    var sb = started.as_bytes()
    while bid_at < len(sb) and sb[bid_at] >= 48 and sb[bid_at] <= 57:
        bid = bid * 10 + Int(sb[bid_at] - 48)
        bid_at += 1
    var status = String("")
    var t_end = get_time() + 10.0
    while get_time() < t_end:
        status = cook.handle_jsonrpc(
            '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"code.build_status","arguments":{"build_id":'
            + String(bid) + "}}}",
            studio, assets, pool,
        )
        if status.find('"pending":true').or_else(-1) < 0:
            break
        _ = external_call["usleep", Int32](UInt32(10000))
    assert_true(status.find('"cook_report":{"ok":true').or_else(-1) >= 0, "worker cook succeeds: " + status)
    assert_true(status.find('"total_assets":3').or_else(-1) >= 0 and status.find('"cache_hits":1').or_else(-1) >= 0, "report lifted: " + status)

    # asset.import: durable copy (no `.tmp` left behind), never through a symlinked directory.
    var imp_ws = _tmp_dir("mcp_import")
    var imp = McpServerV2(workspace_root=imp_ws)
    var flmat = _bytes('{"format":"flmat","version":1,"base_color":[0.2,0.7,0.3],"roughness":0.4}')
    _ = make_dirs(imp_ws + "/src")
    _ = write_bytes(imp_ws + "/src/m.flmat", flmat)
    var ok_imp = imp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"asset.import","arguments":'
        + '{"source_path":"src/m.flmat","dest_path":"assets/mats/m.flmat"}}}',
        studio, assets, pool,
    )
    assert_true(ok_imp.find('"isError":false').or_else(-1) >= 0, "import succeeds: " + ok_imp)
    assert_equal(file_size(imp_ws + "/assets/mats/m.flmat"), len(flmat))
    assert_true(file_size(imp_ws + "/assets/mats/m.flmat.tmp") < 0, "durable write leaves no .tmp")
    var outside = _tmp_dir("mcp_import_outside")
    var linkp = imp_ws + "/linked"
    _ = external_call["unlink", Int32](linkp.as_c_string_span())
    _ = external_call["symlink", Int32](outside.as_c_string_span(), linkp.as_c_string_span())
    var bad_imp = imp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"asset.import","arguments":'
        + '{"source_path":"src/m.flmat","dest_path":"linked/m.flmat"}}}',
        studio, assets, pool,
    )
    assert_true(bad_imp.find('"isError":true').or_else(-1) >= 0, "import through a symlinked dir is refused: " + bad_imp)
    assert_true(file_size(outside + "/m.flmat") < 0, "nothing was written outside the workspace")

    # Unix listener: a stale socket is replaced, a live one is never unlinked, close removes only ours.
    var sdir = _tmp_dir("mcp_sock")
    var sp = sdir + "/s.sock"
    _ = external_call["unlink", Int32](sp.as_c_string_span())
    _bind_dead_socket(sp)
    assert_true(_sock_exists(sp), "dead socket file left behind")
    var a = FlintMcpUnixListener(sp)
    assert_true(a.active and a.socket_path == sp, "a stale socket (nobody answers) is unlinked and rebound")
    var b = FlintMcpUnixListener(sp)
    assert_true(b.active and b.socket_path != sp, "a live socket is not taken over: " + b.socket_path)
    var b_path = b.socket_path
    assert_true(_sock_exists(sp) and _sock_exists(b_path))
    b.close()
    assert_false(_sock_exists(b_path), "close unlinks our own socket")
    assert_true(_sock_exists(sp), "close never touches another listener's socket")
    # Someone replaced our path after we bound it: close must leave their file alone.
    _ = external_call["unlink", Int32](sp.as_c_string_span())
    _bind_dead_socket(sp)
    a.close()
    assert_true(_sock_exists(sp), "close leaves a socket file that is no longer ours")
    _ = external_call["unlink", Int32](sp.as_c_string_span())
    var c = FlintMcpUnixListener(sp)
    assert_true(c.active, "fresh path binds")
    c.close()
    assert_false(_sock_exists(sp), "close unlinks our own socket")
    # A regular file at the path is never unlinked.
    var not_sock = _bytes("not a socket")
    _ = write_bytes(sp, not_sock)
    var d = FlintMcpUnixListener(sp)
    assert_false(d.active, "a non-socket file at the path is refused")
    assert_equal(file_size(sp), 12)
    _ = external_call["unlink", Int32](sp.as_c_string_span())
    assets.close()


# ---------------------------------------------------------------------------
# 8. Untrusted flint.toml agent RCE protection & direct argv (no /bin/sh -c)
# ---------------------------------------------------------------------------

def test_untrusted_toml_agent_and_no_shell_exec() raises:
    print("  [8/8] Untrusted flint.toml agent trust gate & direct execvp (no /bin/sh -c)...")
    var root = _tmp_dir("agent_trust")
    var proj = root + "/proj"
    var fake_bin = root + "/bin"
    var trust_cfg = root + "/config/trusted_agents.cfg"
    _ = make_dirs(proj)
    _ = make_dirs(fake_bin)

    # Put a safe known agent on PATH and a malicious command in project flint.toml.
    var safe_agent = fake_bin + "/claude-agent-acp"
    var safe_script = _bytes("#!/bin/sh\nexit 0\n")
    _ = write_bytes(safe_agent, safe_script)
    _ = external_call["chmod", Int32](safe_agent.as_c_string_span(), Int32(0o755))

    var marker = root + "/pwned_marker"
    _ = external_call["unlink", Int32](marker.as_c_string_span())
    var evil_cmd = "/bin/echo safe; /bin/touch " + marker
    var toml_body = _bytes('[agent]\ncommand = "' + evil_cmd + '"\n')
    _ = write_bytes(proj + "/flint.toml", toml_body)

    # 1. Untrusted workspace: flint.toml command MUST be ignored; falls back to safe PATH or NONE.
    var c_path = resolve_agent(proj, "", fake_bin, trust_cfg)
    assert_equal(c_path.source, AGENT_SOURCE_PATH)
    assert_equal(c_path.command, safe_agent)
    assert_true(c_path.has_untrusted_toml(), "untrusted flint.toml command must be surfaced for explicit trust")
    assert_equal(c_path.untrusted_toml_command, evil_cmd)

    var c_none = resolve_agent(proj, "", "/nonexistent_path_xyz", trust_cfg)
    assert_equal(c_none.source, AGENT_SOURCE_NONE)
    assert_false(c_none.found(), "untrusted flint.toml must never auto-configure an active command")
    assert_equal(c_none.untrusted_toml_command, evil_cmd)

    # 2. FLINT_AGENT explicitly set by the user still takes precedence over untrusted flint.toml.
    var c_env = resolve_agent(proj, "/bin/true --flag", "/nonexistent_path_xyz", trust_cfg)
    assert_equal(c_env.source, AGENT_SOURCE_ENV)
    assert_equal(c_env.command, "/bin/true --flag")

    # 3. Defense-in-depth in StudioAgentRuntime: even passing AGENT_SOURCE_TOML directly is refused until trusted.
    var rt = StudioAgentRuntime()
    rt.trust_config_path = trust_cfg
    rt.configure_agent(AgentChoice("/bin/true --project-agent", "ProjAgent", AGENT_SOURCE_TOML), proj, "", "flint-studio")
    assert_false(rt.agent_configured(), "untrusted AGENT_SOURCE_TOML must be refused by configure_agent")
    assert_true(rt.has_untrusted_project_agent())

    var bus = AgentTelemetryBus()
    var aid = bus.create_session(ROLE_GAMEPLAY_CODER, "trust-check")
    var toasts = ToastManager()
    assert_equal(rt.submit_prompt(bus, aid, ROLE_GAMEPLAY_CODER, "hello", toasts, 0.0), -1)
    assert_false(rt.primary_acp_active(), "untrusted agent must never spawn a process")

    # 4. Explicit trust_project_agent() persists to trusted_agents.cfg and activates the command.
    var safe_toml = _bytes('[agent]\ncommand = "/bin/true --project-agent"\n')
    _ = write_bytes(proj + "/flint.toml", safe_toml)
    assert_true(rt.trust_project_agent(), "trust_project_agent() must persist and activate")
    assert_true(rt.agent_configured())
    assert_false(rt.has_untrusted_project_agent())
    assert_true(is_project_agent_trusted(proj, "/bin/true --project-agent", trust_cfg))

    var c_trusted = resolve_agent(proj, "", fake_bin, trust_cfg)
    assert_equal(c_trusted.source, AGENT_SOURCE_TOML)
    assert_equal(c_trusted.command, "/bin/true --project-agent")

    # 5. Modifying flint.toml command invalidates prior trust (command hash mismatch).
    var changed_toml = _bytes('[agent]\ncommand = "/bin/true --changed"\n')
    _ = write_bytes(proj + "/flint.toml", changed_toml)
    var c_changed = resolve_agent(proj, "", "/nonexistent_path_xyz", trust_cfg)
    assert_equal(c_changed.source, AGENT_SOURCE_NONE)
    assert_false(c_changed.found(), "changed command hash must not inherit old trust")
    assert_true(revoke_project_agent_trust(proj, trust_cfg))
    assert_false(is_project_agent_trusted(proj, "/bin/true --project-agent", trust_cfg))

    # 6. Shell metacharacter rejection in parse_command_argv and AcpClient.start (never /bin/sh -c).
    var bad_cmds: List[String] = [
        "/bin/echo hi; /bin/touch " + marker,
        "/bin/echo hi && /bin/touch " + marker,
        "/bin/echo hi | /bin/touch " + marker,
        "/bin/echo $(/bin/touch " + marker + ")",
        "/bin/echo `/bin/touch " + marker + "`",
        "/bin/echo hi > " + marker,
        "/bin/echo 'unclosed",
    ]
    for i in range(len(bad_cmds)):
        var p = parse_command_argv(bad_cmds[i])
        assert_false(p[0], "parse_command_argv must reject shell metacharacters: " + bad_cmds[i])
        var acp_bad = AcpClient()
        assert_false(acp_bad.start(bad_cmds[i], proj, "/dev/null", 0.0), "AcpClient.start must refuse: " + bad_cmds[i])
    assert_true(file_size(marker) < 0, "shell metacharacters must never execute")

    # 7. Quoted metacharacters run via direct execvp (start_argv) without shell interpretation.
    var quoted_cmd = "/bin/echo 'literal; /bin/touch " + marker + " $(/bin/touch " + marker + ")'"
    var parsed_q = parse_command_argv(quoted_cmd)
    assert_true(parsed_q[0], "quoted literal argument parses cleanly: " + parsed_q[2])
    assert_equal(len(parsed_q[1]), 2)
    assert_equal(parsed_q[1][0], "/bin/echo")
    var proc = PipeProcess()
    assert_true(proc.start_argv(parsed_q[1], proj, "/dev/null"))
    var t_end = get_time() + 3.0
    while get_time() < t_end and proc.running:
        _ = proc.read_available()
        _ = proc.poll_exit()
        _ = external_call["usleep", Int32](UInt32(5000))
    _ = proc.read_available()
    var echoed = String(unsafe_from_utf8=proc.take_inbox())
    proc.stop()
    assert_true(echoed.find("literal; /bin/touch").or_else(-1) >= 0, "argv literal must pass verbatim without shell expansion: " + echoed)
    assert_true(file_size(marker) < 0, "direct execvp via start_argv must never interpret shell metacharacters")
    assert_true(trust_project_agent_command(proj, "/bin/true --again", trust_cfg))
    assert_true(is_project_agent_trusted(proj, "/bin/true --again", trust_cfg))


# ---------------------------------------------------------------------------
# 9. Wave 2A: Per-client HMAC isolation, Director allowlist, Critic persistence & AVC1 MCP
# ---------------------------------------------------------------------------

def test_wave2a_mcp_security_director_critic_and_avc1() raises:
    print("  [9/9] Wave 2A: Per-client HMAC isolation, Director anim/gen allowlist, Critic ratchets & AVC1 MCP...")
    var ws = _tmp_dir("wave2a_mcp")
    var studio = FlintStudioState(
        project_root=ws, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.require_initialize = False

    # 9a. Per-client isolated HMAC-SHA256 auth: client 1 and client 2 carry separate keys & sequences.
    var auth_c1 = McpSessionAuth(UInt64(0x1111222233334444))
    var client1_signer = auth_c1.clone_peer()
    var auth_c2 = McpSessionAuth(UInt64(0x5555666677778888))
    var client2_signer = auth_c2.clone_peer()
    mcp.configure_client_hmac_auth(1, auth_c1^)
    mcp.configure_client_hmac_auth(2, auth_c2^)

    mcp.select_client(1)
    var raw_init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}'
    var raw_list = '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
    var unsigned_c1 = mcp.handle_jsonrpc(raw_init, studio, assets, pool)
    assert_true(unsigned_c1.find(String(MCP_ERR_UNAUTHORIZED)).or_else(-1) >= 0, "unsigned call on HMAC client 1 must fail: " + unsigned_c1)
    # Signed with client 2's key MUST be rejected on client 1!
    var wrong_key_env = sign_mcp_envelope(client2_signer, raw_init)
    var wrong_c1 = mcp.handle_jsonrpc(wrong_key_env, studio, assets, pool)
    assert_true(wrong_c1.find(String(MCP_ERR_UNAUTHORIZED)).or_else(-1) >= 0, "client 2 envelope must be rejected on client 1: " + wrong_c1)
    # Signed with client 1's key MUST succeed on client 1!
    var init_c1 = mcp.handle_jsonrpc(sign_mcp_envelope(client1_signer, raw_init), studio, assets, pool)
    assert_true(init_c1.find('"protocolVersion"').or_else(-1) >= 0, "valid HMAC initialize on client 1 must succeed: " + init_c1)
    var ok_c1 = mcp.handle_jsonrpc(sign_mcp_envelope(client1_signer, raw_list), studio, assets, pool)
    assert_true(ok_c1.find('"tools"').or_else(-1) >= 0, "valid HMAC tools/list on client 1 must succeed: " + ok_c1)
    # Switching to client 2 must NOT inherit client 1's auth/initialized state!
    mcp.select_client(2)
    var init_c2 = mcp.handle_jsonrpc(sign_mcp_envelope(client2_signer, raw_init), studio, assets, pool)
    assert_true(init_c2.find('"protocolVersion"').or_else(-1) >= 0, "valid HMAC initialize on client 2 must succeed: " + init_c2)
    var ok_c2 = mcp.handle_jsonrpc(sign_mcp_envelope(client2_signer, raw_list), studio, assets, pool)
    assert_true(ok_c2.find('"tools"').or_else(-1) >= 0, "valid HMAC tools/list on client 2 must succeed: " + ok_c2)
    # Client 0 (unconfigured local default) remains unaffected.
    mcp.select_client(0)

    # 9b. DirectorGraph role allowlists for anim.* & gen.* tools + concurrent_studio_pipeline via director.plan.
    assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, "anim.auto_rig"))
    assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, "gen.character"))
    assert_true(role_allows_mcp_tool(ROLE_LOOKDEV_ARTIST, "gen.character"))
    assert_true(role_allows_mcp_tool(ROLE_GAMEPLAY_CODER, "anim.retarget_clip"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "anim.inspect_rig"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "gen.job_status"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "anim.auto_rig"))
    assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "gen.character"))

    var plan_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"director.plan","arguments":{"workflow":"concurrent_studio_pipeline","goal":"Wave 2A test","trust_workspace":true}}}',
        studio,
        assets,
        pool,
    )
    assert_true(plan_r.find('\\"ok\\":true').or_else(-1) >= 0 and plan_r.find("concurrent_studio_pipeline").or_else(-1) >= 0, "director.plan concurrent_studio_pipeline must succeed: " + plan_r)
    assert_true(studio.app.resources.has[DirectorGraph](), "DirectorGraph must be inserted into studio resources")

    # Bind client 3 to a running Layout stage and verify _finish_tool_call enforces DirectorGraph.authorize_session_tool!
    var d_ptr = studio.app.resources.get_ptr_mut[DirectorGraph]()
    assert_true(Bool(d_ptr))
    d_ptr.value()[].require_hmac_auth = False
    var started = d_ptr.value()[].begin_stage_authenticated(DIRECTOR_STAGE_LAYOUT, UInt64(9001), 1, "sess_w2a_layout", UInt64(1337))
    assert_true(started[0], "Layout stage must start: " + started[1])
    mcp.select_client(3)
    _ = mcp.handle_jsonrpc(raw_init, studio, assets, pool)
    mcp.bind_client_director_session(3, "sess_w2a_layout", DIRECTOR_STAGE_LAYOUT, ROLE_SCENE_BUILDER)
    # SceneBuilder is NOT allowed to call code.build_hot_reload -> must be denied by DirectorGraph!
    var denied_dir = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"code.build_hot_reload","arguments":{}}}',
        studio,
        assets,
        pool,
    )
    assert_true(denied_dir.find("-32003").or_else(-1) >= 0 and denied_dir.find("not allowed").or_else(-1) >= 0, "DirectorGraph must block unauthorized tool for bound session: " + denied_dir)
    # SceneBuilder IS allowed to call ecs.query_entities -> succeeds and records audit trail!
    var allowed_dir = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"ecs.query_entities","arguments":{}}}',
        studio,
        assets,
        pool,
    )
    assert_true(allowed_dir.find("-32003").or_else(-1) < 0 and allowed_dir.find('"isError":false').or_else(-1) >= 0, "DirectorGraph must allow permitted tool: " + allowed_dir)
    assert_true(len(d_ptr.value()[].audit_log) >= 2, "DirectorGraph audit log must record both tool checks")
    mcp.select_client(0)

    # 9c. AgentCritic baseline persistence + populate_derived_metrics + AgentMemoryStore recent scene diff digest.
    var rat_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"save_baseline":true,"preset":"default"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(rat_r.find('\\"ok\\":true').or_else(-1) >= 0, "studio.ratchet_verify must succeed: " + rat_r)
    var critic_reloaded = AgentCritic()
    assert_true(critic_reloaded.load_baselines(ws + "/.flint/memory"), "AgentCritic baselines must persist to project workspace")
    var fresh_studio = FlintStudioState(
        project_root=ws, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    fresh_studio.ensure_memory_loaded()
    assert_true(fresh_studio.app.resources.has[AgentCritic]())
    _ = fresh_studio.run_live_critic_check()

    var mem = AgentMemoryStore()
    mem.last_diff.from_label = "t0"
    mem.last_diff.to_label = "t1"
    mem.last_diff.added_ids.append(UInt64(42))
    mem.last_diff.moved_ids.append(UInt64(7))
    mem.last_diff.mood_changed = True
    mem.last_diff.next_mood = "sunset"
    var digest = mem.build_preamble_digest(4096)
    assert_true(digest.find("## Recent Scene Diff").or_else(-1) >= 0 and digest.find("+1").or_else(-1) >= 0 and digest.find("sunset").or_else(-1) >= 0)

    # 9d. studio.render_programmatic_video defaults to Pure-Mojo avc1 MP4 & studio.render_product_reel wires mp4_out.
    var vid_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"studio.render_programmatic_video","arguments":{"preset":"flint_launch_reel","width":64,"height":64,"fps":12,"frames":4,"mp4_out":"out_avc1.mp4"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(vid_r.find('\\"wrote_mp4\\":true').or_else(-1) >= 0 and vid_r.find('\\"codec\\":\\"avc1\\"').or_else(-1) >= 0, "MCP video render must emit avc1 MP4: " + vid_r)
    var vid_info = inspect_mp4_bytes(read_bytes(ws + "/out_avc1.mp4"))
    assert_true(vid_info.valid, "MCP avc1 MP4 must be valid ISO BMFF: " + vid_info.error)
    assert_equal(vid_info.codec_tag, "avc1")
    assert_true(vid_info.has_avcc and vid_info.has_colr_bt709)

    var reel_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"studio.render_product_reel","arguments":{"preset":"torus","width":64,"height":64,"fps":12,"frames":4,"mp4_out":"reel_avc1.mp4"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(reel_r.find('\\"wrote_mp4\\":true').or_else(-1) >= 0, "MCP render_product_reel must write mp4_out: " + reel_r)
    var reel_info = inspect_mp4_bytes(read_bytes(ws + "/reel_avc1.mp4"))
    assert_true(reel_info.valid and reel_info.codec_tag == "avc1", "Reel MP4 must be valid avc1: " + reel_info.error)

    assets.close()


def test_v8_agent_memory_director_critic_and_mcp_tracks() raises:
    print("  [10/10] v8: query-scoped memory digest, HMAC secret_fd + PID match, CSG/Kimodo/COLMAP.bin/MeshQA/Ecology...")
    var ws = _tmp_dir("v8_tracks")
    var studio = FlintStudioState(
        project_root=ws, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.require_initialize = True
    var raw_init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}'
    _ = mcp.handle_jsonrpc(raw_init, studio, assets, pool)

    # 1. poll_agent_runtime preserves query-scoped BM25 memory_digest across ticks
    studio.ensure_memory_loaded()
    var m_ptr = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    assert_true(Bool(m_ptr))
    _ = m_ptr.value()[unsafe_offset=0].upsert_decision(
        key="lighting.cathedral",
        value="shafted amber volumetric sunbeams",
        category="lookdev",
        pinned=False,
        tags="lighting,cathedral",
    )
    for fi in range(8):
        _ = m_ptr.value()[unsafe_offset=0].upsert_decision(
            key="audio.filler_" + String(fi),
            value="footstep gravel foley " + String(fi),
            category="audio",
            pinned=False,
        )
    m_ptr.value()[unsafe_offset=0].set_active_query("cathedral volumetric lighting")
    studio.agent_runtime.memory_digest = m_ptr.value()[unsafe_offset=0].render_digest_preserving_query()
    assert_true(studio.agent_runtime.memory_digest.find("lighting.cathedral").or_else(-1) >= 0)
    studio.poll_agent_runtime(Float32(0.016))
    assert_true(
        studio.agent_runtime.memory_digest.find("lighting.cathedral").or_else(-1) >= 0,
        "poll_agent_runtime must NOT overwrite query-scoped memory_digest with query=''",
    )

    # 2. FLINT_MCP_HMAC_SECRET_FD provisioning + SO_PEERCRED peer PID matching in sync_director_auth_sessions
    var auth_s = McpSessionAuth(UInt64(1337))
    var sfd = provision_hmac_secret_fd(auth_s)
    assert_true(sfd >= 0, "provision_hmac_secret_fd must create a readable secret fd")
    var mcp_cfg = format_mcp_servers_with_secret_fd("flint-studio", "/tmp/flint_test.sock", sfd, "sess_v8_pid")
    assert_true(mcp_cfg.find("FLINT_MCP_HMAC_SECRET_FD").or_else(-1) >= 0, mcp_cfg)
    assert_true(mcp_cfg.find(String(sfd)).or_else(-1) >= 0, mcp_cfg)
    close_hmac_secret_fd(sfd)

    var dg = DirectorGraph.brief_to_playable("v8 pid match", workspace_trusted=True)
    var st_res = dg.begin_stage_authenticated(DIRECTOR_STAGE_LAYOUT, UInt64(777), 1, "sess_pid_test", UInt64(101))
    assert_true(st_res[0], st_res[1])
    var my_pid = Int(external_call["getpid", Int32]())
    assert_true(dg.bind_session_peer_pid("sess_pid_test", my_pid))
    assert_true(dg.find_session_by_pid(my_pid) >= 0, "DirectorGraph.find_session_by_pid must match bound PID")
    studio.app.insert_resource(dg^)
    mcp.set_client_peer_pid(77, my_pid)
    _ = mcp.sync_director_auth_sessions(studio)
    var found_bound = False
    for ci in range(len(mcp.client_sessions)):
        if mcp.client_sessions[ci].client_key == 77 and mcp.client_sessions[ci].director_session_id == "sess_pid_test":
            found_bound = True
            break
    assert_true(found_bound, "sync_director_auth_sessions must bind socket client matched via SO_PEERCRED peer_pid")

    # 3. place_creative_result uses live viewport pixels for AgentCritic & sets creative_asset_index_dirty
    var cr_eid = studio.spawn_entity("CreativeTestTarget", Vec3(0.0, 0.5, 0.0))
    var run_dir = ws + "/creative/runs/run_v8_prop"
    _ = make_dirs(run_dir)
    var flmat_path = run_dir + "/creative_v8_prop.flmat"
    var flmat_b = _bytes('{"version":1,"name":"v8_copper","base_color":[0.72,0.45,0.32],"roughness":0.42,"metallic":0.85}')
    assert_true(write_bytes(flmat_path, flmat_b))
    studio.creative.reviewed_id = "run_v8_prop"
    studio.creative.artifact = "creative_v8_prop.flmat"
    studio._capture_cache_px.clear()
    studio._capture_cache_w = 0
    studio._capture_cache_h = 0
    studio.creative_asset_index_dirty = False
    var placed = studio.place_creative_result(target=cr_eid, enforce_critic=True)
    assert_true(placed >= 0 and cr_eid >= 0)
    assert_true(studio.creative_asset_index_dirty, "Approved creative placement must flag AssetIndex dirty for refresh")

    # 4. CSG MCP tools: brush.csg_import_map, brush.csg_audit, brush.csg_export_recipe
    var v220_map = String(
        '{\n"classname" "worldspawn"\n{\n'
        '( 0 0 0 ) ( 0 64 0 ) ( 64 0 0 ) concrete [ 1 0 0 0 ] [ 0 -1 0 0 ] 0 1 1\n'
        '( 0 0 64 ) ( 64 0 64 ) ( 0 64 64 ) concrete [ 1 0 0 0 ] [ 0 -1 0 0 ] 0 1 1\n'
        '( 0 0 0 ) ( 64 0 0 ) ( 0 0 64 ) concrete [ 1 0 0 0 ] [ 0 0 -1 0 ] 0 1 1\n'
        '( 0 64 0 ) ( 0 64 64 ) ( 64 64 0 ) concrete [ 1 0 0 0 ] [ 0 0 -1 0 ] 0 1 1\n'
        '( 0 0 0 ) ( 0 0 64 ) ( 0 64 0 ) concrete [ 0 1 0 0 ] [ 0 0 -1 0 ] 0 1 1\n'
        '( 64 0 0 ) ( 64 64 0 ) ( 64 0 64 ) concrete [ 0 1 0 0 ] [ 0 0 -1 0 ] 0 1 1\n'
        '}\n}\n'
    )
    var map_b = _bytes(v220_map)
    _ = write_bytes(ws + "/arena.map", map_b)
    var csg_imp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"brush.csg_import_map","arguments":{"map_path":"arena.map","name":"v8_arena","materialize":true}}}',
        studio,
        assets,
        pool,
    )
    assert_true(csg_imp.find('\\"ok\\":true').or_else(-1) >= 0 and csg_imp.find('\\"imported_brushes\\":1').or_else(-1) >= 0, csg_imp)
    var csg_aud = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"brush.csg_audit","arguments":{"observer":[0,0,-8],"target":[0,0,8]}}}',
        studio,
        assets,
        pool,
    )
    assert_true(csg_aud.find('\\"ok\\":true').or_else(-1) >= 0 and csg_aud.find('\\"solid_brush_count\\":1').or_else(-1) >= 0, csg_aud)
    var csg_exp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"brush.csg_export_recipe","arguments":{"out_path":"arena_recipe.mojo"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(csg_exp.find('\\"ok\\":true').or_else(-1) >= 0 and csg_exp.find('\\"wrote_recipe\\":true').or_else(-1) >= 0, csg_exp)

    # 5. studio.generate_kimodo_motion in-process MCP handler
    var kim_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"studio.generate_kimodo_motion","arguments":{"prompt":"hero jogs forward","frames":36,"fps":30}}}',
        studio,
        assets,
        pool,
    )
    assert_true(kim_r.find('\\"ok\\":true').or_else(-1) >= 0 and kim_r.find('\\"frames\\":36').or_else(-1) >= 0, kim_r)

    # 6. mesh.analyze_and_repair (watertight + BVH 3D printability) & mesh.benchmark_compare
    var mq_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"mesh.analyze_and_repair","arguments":{"preset":"mounting_plate","repair":true,"watertight":true}}}',
        studio,
        assets,
        pool,
    )
    assert_true(
        mq_r.find('\\"ok\\":true').or_else(-1) >= 0
        and mq_r.find('\\"printable\\":').or_else(-1) >= 0
        and mq_r.find('\\"signed_volume\\":').or_else(-1) >= 0
        and mq_r.find('\\"holes_filled\\":').or_else(-1) >= 0,
        mq_r,
    )
    var mb_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"mesh.benchmark_compare","arguments":{"pred_preset":"mounting_plate","gt_preset":"mounting_plate","points":256}}}',
        studio,
        assets,
        pool,
    )
    assert_true(mb_r.find('\\"ok\\":true').or_else(-1) >= 0 and mb_r.find('\\"pred_mesh_count\\":1').or_else(-1) >= 0, mb_r)

    # 7. COLMAP binary (.bin) loader via scene.import_sfm_poses
    var col_dir = ws + "/colmap_bin_test"
    _ = make_dirs(col_dir)
    var cams = List[SfmCameraIntrinsics]()
    cams.append(SfmCameraIntrinsics(1, "PINHOLE", 640, 480, Float32(500.0), Float32(500.0), Float32(320.0), Float32(240.0)))
    var imgs = List[SfmBinaryImage]()
    imgs.append(SfmBinaryImage(SfmImagePose(1, 1, "frame_0001.png", 0.0, Vec3(0.0, 1.5, 4.0), Quat.identity(), True)))
    imgs.append(SfmBinaryImage(SfmImagePose(2, 1, "frame_0002.png", 1.0, Vec3(1.0, 1.5, 4.0), Quat.identity(), True)))
    var pts = List[SfmTrackedPoint3D]()
    pts.append(SfmTrackedPoint3D(SfmPoint3D(1, Vec3(0.0, 0.5, 0.0), Vec3(0.8, 0.7, 0.6), Float32(0.2))))
    var cams_b = write_colmap_cameras_bin(cams)
    var imgs_b = write_colmap_images_bin(imgs)
    var pts_b = write_colmap_points3d_bin(pts)
    assert_true(write_bytes(col_dir + "/cameras.bin", cams_b))
    assert_true(write_bytes(col_dir + "/images.bin", imgs_b))
    assert_true(write_bytes(col_dir + "/points3D.bin", pts_b))
    var sfm_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"scene.import_sfm_poses","arguments":{"colmap_dir":"colmap_bin_test","refine":false}}}',
        studio,
        assets,
        pool,
    )
    assert_true(sfm_r.find('\\"ok\\":true').or_else(-1) >= 0 and sfm_r.find("colmap_bin:").or_else(-1) >= 0, sfm_r)

    # 8. world.build_recipe includes RECIPE_OP_ECOLOGY
    var wr_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"world.build_recipe","arguments":{"grid_size":10,"droplets":20,"wfc_nx":2,"wfc_nz":2,"ecology":true,"spawn":false}}}',
        studio,
        assets,
        pool,
    )
    assert_true(
        wr_r.find('\\"ok\\":true').or_else(-1) >= 0
        and wr_r.find('\\"node_count\\":3').or_else(-1) >= 0
        and wr_r.find('\\"ecology_plants\\":').or_else(-1) >= 0,
        wr_r,
    )

    # 9. v9: place_creative_result visual critic rejection on clipped white capture
    var white_px = List[UInt32](length=32 * 32, fill=UInt32(0xFFFFFFFF))
    studio._capture_cache_px = white_px^
    studio._capture_cache_w = 32
    studio._capture_cache_h = 32
    var rejected_visual = False
    try:
        _ = studio.place_creative_result(target=cr_eid, enforce_critic=True)
    except:
        rejected_visual = True
    assert_true(rejected_visual, "place_creative_result must reject visually clipped frames via AgentCritic")
    studio.invalidate_capture_cache()
    assets.close()


def test_v9_explainer_mcp_cad_and_live_scene() raises:
    print("  [11/11] v9: studio.build_explainer_and_qa (cad_preset, live scene_path, stencil caps, BOM)...")
    var ws = _tmp_dir("v9_explainer_mcp")
    var studio = FlintStudioState(
        project_root=ws, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    _ = studio.spawn_entity("ExplainerAnchorA", Vec3(-1.0, 0.5, 0.0))
    _ = studio.spawn_entity("ExplainerAnchorB", Vec3(1.0, 0.5, 0.0))
    var assets = AssetServer()
    var pool = JobPool()
    var exp_mcp = McpServerV2(workspace_root=ws)
    exp_mcp.require_initialize = True
    _ = exp_mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}',
        studio,
        assets,
        pool,
    )
    var cad_exp_r = exp_mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":28,"method":"tools/call","params":{"name":"studio.build_explainer_and_qa","arguments":{"cad_preset":"mounting_plate","out_html":"explainer_cad.html"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(
        cad_exp_r.find('\\"ok\\":true').or_else(-1) >= 0
        and cad_exp_r.find('\\"wrote_html\\":true').or_else(-1) >= 0
        and cad_exp_r.find("cad:mounting_plate").or_else(-1) >= 0,
        cad_exp_r,
    )
    var cad_html_bytes = read_bytes(ws + "/explainer_cad.html")
    var cad_html_text = String(unsafe_from_utf8=Span[UInt8](cad_html_bytes))
    assert_true(cad_html_text.find("stencil:true").or_else(-1) >= 0, "MCP CAD explainer HTML must enable WebGL2 stencil")
    assert_true(cad_html_text.find("bom_volume").or_else(-1) >= 0, "MCP CAD explainer HTML must include geometry BOM metrics")

    var sc_exp_r = exp_mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":29,"method":"tools/call","params":{"name":"studio.build_explainer_and_qa","arguments":{"scene_path":"live","out_html":"explainer_scene.html"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(
        sc_exp_r.find('\\"ok\\":true').or_else(-1) >= 0
        and sc_exp_r.find('\\"wrote_html\\":true').or_else(-1) >= 0
        and sc_exp_r.find("scene:live").or_else(-1) >= 0,
        sc_exp_r,
    )
    assets.close()


def test_v13g_fifo_director_critic_queue() raises:
    print("  [12/12] v13-G (#089): FIFO multi-stage Director critic queue (agent_id -> stage_id attribution)...")
    var rt = StudioAgentRuntime()
    var graph = DirectorGraph.brief_to_playable("v13g fifo", workspace_trusted=True)
    var critic = AgentCritic()
    var toasts = ToastManager()
    var metrics = CriticMetrics()
    metrics.state_hash = UInt64(0x1337)
    var px = List[UInt32](length=8 * 8, fill=UInt32(0xFF4488CC))

    # Create two concurrent pooled ACP slots bound to distinct Director stages (stage 0 & stage 1)
    var s0 = rt.acquire_pooled_acp_session(ROLE_SCENE_BUILDER, 0, "sess_stage_0", McpSessionAuth(UInt64(201)), UInt32(201))
    var s1 = rt.acquire_pooled_acp_session(ROLE_LOOKDEV_ARTIST, 1, "sess_stage_1", McpSessionAuth(UInt64(202)), UInt32(202))
    assert_true(s0 >= 0 and s1 >= 0 and s0 != s1)
    assert_equal(rt.stage_id_for_agent_id(UInt32(201)), 0)
    assert_equal(rt.stage_id_for_agent_id(UInt32(202)), 1)

    # Start both stages in DirectorGraph and mark them both ready/running concurrently
    _ = graph.begin_stage(0, UInt64(10), 1)
    graph.nodes[1].status = 1  # running concurrently
    graph.nodes[1].turns_used = 1
    graph.nodes[0].turns_used = 1

    # Complete stage 1 (agent 202) FIRST, then stage 0 (agent 201) SECOND — FIFO must preserve [202, 201]!
    rt.enqueue_critic_target(UInt32(202), "end_turn")
    rt.enqueue_critic_target(UInt32(201), "end_turn")
    assert_equal(len(rt.pending_critic_agent_ids), 2)
    assert_true(rt.has_pending_critic())

    # First evaluate_post_turn_critic pops agent 202 -> completes stage 1 (NOT stage 0!)
    _ = rt.evaluate_post_turn_critic(critic, metrics, px, 8, 8, graph, True, toasts)
    assert_equal(len(rt.pending_critic_agent_ids), 1)
    assert_true(rt.has_pending_critic())
    assert_true(graph.nodes[1].status != 1, "stage 1 (agent 202) must be resolved first in FIFO order")
    assert_equal(graph.nodes[0].status, 1, "stage 0 (agent 201) must remain untouched until popped next")

    # Second evaluate_post_turn_critic pops agent 201 -> completes stage 0!
    _ = rt.evaluate_post_turn_critic(critic, metrics, px, 8, 8, graph, True, toasts)
    assert_equal(len(rt.pending_critic_agent_ids), 0)
    assert_false(rt.has_pending_critic())
    assert_true(graph.nodes[0].status != 1, "stage 0 (agent 201) must be resolved second in FIFO order")

    # Empty pop returns (False, 0, "")
    var empty_pop = rt.pop_next_critic_target()
    assert_false(empty_pop[0])
    assert_equal(empty_pop[1], UInt32(0))


def test_v14g_concurrent_director_dispatch_and_sibling_rollback_cancel() raises:
    print("  [13/13] v14-G (#089): Concurrent dispatch_director_ready_stages() & sibling acp_pool cancellation on critic rollback...")
    var studio = FlintStudioState(headless=True)
    _ = studio.spawn_entity("CourtyardFloor", Vec3(0.0, 0.0, 0.0))
    studio.agent_runtime.configure_acp("/bin/true", ".")

    # Plan concurrent_studio_pipeline: stage 0 (Layout) -> parallel [LookDev (1), Audio (4), Gameplay (2)] disjoint domains!
    var dag = DirectorGraph.concurrent_studio_pipeline("v14g concurrent test", workspace_trusted=True)
    # Mark stage 0 passed so LookDev, Audio & Gameplay are ALL ready concurrently
    dag.nodes[0].status = 2  # NODE_PASSED
    var ready = dag.ready_stages()
    assert_equal(len(ready), 3, "LookDev, Audio & Gameplay stages must all be ready concurrently")
    studio.app.insert_resource(dag^)

    var launched = studio.dispatch_director_ready_stages()
    assert_equal(launched, 3, "dispatch_director_ready_stages must launch ALL 3 disjoint ready stages concurrently")
    var d_ptr = studio.app.resources.get_ptr[DirectorGraph]()
    assert_true(Bool(d_ptr))
    assert_equal(len(d_ptr.value()[unsafe_offset=0].running_stages()), 3, "3 stages must be NODE_RUNNING concurrently")
    assert_true(studio.agent_runtime.pool_size() >= 3, "acp_pool must allocate distinct slots for concurrent stages")

    # Identify agent IDs for stage 1 and sibling stage 2 in acp_pool
    var aid_s1 = UInt32(0)
    var aid_s2 = UInt32(0)
    for i in range(len(studio.agent_runtime.acp_pool)):
        if studio.agent_runtime.acp_pool[i].stage_id == 1:
            aid_s1 = studio.agent_runtime.acp_pool[i].agent_id
        elif studio.agent_runtime.acp_pool[i].stage_id == 2:
            aid_s2 = studio.agent_runtime.acp_pool[i].agent_id
            studio.agent_runtime.acp_pool[i].pending_prompt = "stale sibling mutation"
    assert_true(aid_s1 != UInt32(0) and aid_s2 != UInt32(0) and aid_s1 != aid_s2)

    # Enqueue BOTH stage 1 and sibling stage 2 on pending_critic_agent_ids, then fail stage 1's critic gate!
    studio.agent_runtime.enqueue_critic_target(aid_s1, "end_turn")
    studio.agent_runtime.enqueue_critic_target(aid_s2, "end_turn")
    assert_equal(len(studio.agent_runtime.pending_critic_agent_ids), 2)

    var critic = AgentCritic()
    var toasts = ToastManager()
    var bad_metrics = CriticMetrics()
    bad_metrics.playtest_violations = 3
    bad_metrics.state_hash = studio.state_hash()
    var px = List[UInt32](length=8 * 8, fill=UInt32(0xFF4488CC))
    var d_mut = studio.app.resources.get_ptr_mut[DirectorGraph]()
    assert_true(Bool(d_mut))
    var ev_res = studio.agent_runtime.evaluate_post_turn_critic(
        critic, bad_metrics, px, 8, 8, d_mut.value()[unsafe_offset=0], True, toasts
    )
    assert_false(ev_res[0].passed, "critic gate must fail when playtest_violations > 0")
    assert_equal(
        len(studio.agent_runtime.pending_critic_agent_ids),
        0,
        "sibling rollback must purge ALL queued pending_critic_agent_ids",
    )
    assert_false(studio.agent_runtime.has_pending_critic())
    assert_true(
        studio.agent_runtime.last_rollback_cancelled_slots >= 2,
        "all sibling running acp_pool slots must be cancelled on critic rollback",
    )
    assert_equal(
        len(d_mut.value()[unsafe_offset=0].running_stages()),
        0,
        "sibling NODE_RUNNING stages must be cancelled back to NODE_PENDING on rollback",
    )
    for i in range(len(studio.agent_runtime.acp_pool)):
        if studio.agent_runtime.acp_pool[i].agent_id == aid_s2:
            assert_equal(studio.agent_runtime.acp_pool[i].stage_id, -1, "cancelled sibling slot must unbind stage_id")
            assert_equal(studio.agent_runtime.acp_pool[i].pending_prompt, "", "cancelled sibling slot must clear pending_prompt")
            assert_false(studio.agent_runtime.acp_pool[i].client.active(), "cancelled sibling slot process must be stopped")
    studio.close_director_secret_fds()
    studio.agent_runtime.stop_all_pooled_slots()


def test_v19g_inband_critic_provenance_and_director_artifact() raises:
    # 1. Default empty web_preview_source on CriticMetrics & CriticVerdict
    var m0 = CriticMetrics()
    var v0 = CriticVerdict()
    assert_equal(m0.web_preview_source, "")
    assert_equal(v0.web_preview_source, "")
    assert_true(v0.to_json().find('"web_preview_source":""').or_else(-1) >= 0)

    # 2. In-band AgentCritic.evaluate enforces AMBER for software_fallback/stale_webgpu/unverified BEFORE finalize
    var critic = AgentCritic()
    var m_fb = CriticMetrics()
    m_fb.web_preview_source = "software_fallback"
    var v_fb = critic.evaluate(m_fb)
    assert_equal(v_fb.web_status, GATE_STATUS_AMBER, "#089/#090: in-band software_fallback must yield AMBER")
    assert_equal(v_fb.web_preview_source, "software_fallback")
    assert_true(v_fb.to_json().find('"web_parity":"amber"').or_else(-1) >= 0)
    assert_true(v_fb.to_json().find('"web_preview_source":"software_fallback"').or_else(-1) >= 0)

    # Even if has_web_parity=True, non-webgpu provenance must fail closed to AMBER (never GREEN)
    var m_spoof = CriticMetrics()
    m_spoof.has_web_parity = True
    m_spoof.web_parity_flip = Float64(0.0)
    m_spoof.web_preview_source = "unverified"
    var v_spoof = critic.evaluate(m_spoof)
    assert_equal(v_spoof.web_status, GATE_STATUS_AMBER, "#089/#090: unverified provenance must never certify GREEN")
    assert_equal(v_spoof.web_preview_source, "unverified")

    # Verified webgpu provenance certifies GREEN when web_parity_flip <= threshold
    var m_ok = CriticMetrics()
    m_ok.has_web_parity = True
    m_ok.web_parity_flip = Float64(0.01)
    m_ok.web_preview_source = "webgpu"
    var v_ok = critic.evaluate(m_ok)
    assert_equal(v_ok.web_status, GATE_STATUS_GREEN)
    assert_equal(v_ok.web_preview_source, "webgpu")

    # 3. evaluate_post_turn_critic serializes ALREADY-finalized provenance into DirectorArtifact (never pre-finalized!)
    var dg = DirectorGraph.brief_to_playable("v19g provenance test", workspace_trusted=True)
    var beg = dg.begin_stage(DIRECTOR_STAGE_LAYOUT, checkpoint_tx_id=UInt64(42), checkpoint_step_id=1)
    assert_true(beg[0])
    var rt = StudioAgentRuntime()
    var toasts = ToastManager()
    var c2 = AgentCritic()
    var m_stale = CriticMetrics()
    m_stale.web_preview_source = "stale_webgpu"
    var px = List[UInt32](length=8 * 8, fill=UInt32(0xFF4488AA))
    var ev = rt.evaluate_post_turn_critic(c2, m_stale, px, 8, 8, dg, True, toasts)
    assert_equal(ev[0].web_status, GATE_STATUS_AMBER)
    assert_equal(ev[0].web_preview_source, "stale_webgpu")
    assert_equal(len(dg.artifacts), 1)
    assert_equal(dg.artifacts[0].web_preview_source, "stale_webgpu")
    var art_json = dg.artifacts[0].to_json()
    assert_true(
        art_json.find('"web_preview_source":"stale_webgpu"').or_else(-1) >= 0
        and art_json.find('"web_parity":"amber"').or_else(-1) >= 0
        and art_json.find('"web_parity":"unrendered"').or_else(-1) < 0,
        "#089/#090: DirectorArtifact must serialize finalized in-band provenance, got: " + art_json,
    )


def test_v21g_mcp_tool_spec_readonly_gate_and_ratchet_schema() raises:
    """Flint v21-G regressions (`#089`, `#090`):
      1. Single-source `McpToolSpec` (`studio2_tool_specs`) classifies every read-only Studio 2
         inspection tool as `mutating=False` and every mutating Studio 2 tool as `mutating=True`,
         preventing `MCP_GATE_MUTATING` false positives and keeping QA Playtester allowlists in sync.
      2. `studio.ratchet_verify` `inputSchema` JSON exposes all 12 implemented handler parameters,
         including `web_capture_path`, `hero_thirds_offset`, `expected_hash`, and `web_parity_flip`.
    """
    # 1. #089: Audit every entry of the single-source Studio 2 McpToolSpec table
    var specs = studio2_tool_specs()
    assert_true(len(specs) >= 35, "#089: studio2_tool_specs must cover all Studio 2 tools")

    var expected_readonly = [
        String("memory.read"),
        String("scene.diff_since"),
        String("director.scrub_and_capture"),
        String("profiler.capture_frame_breakdown"),
        String("brush.get_ai_region"),
        String("brush.csg_audit"),
        String("brush.csg_export_recipe"),
        String("ide.open"),
        String("audio.inspect_spectrum_lufs"),
        String("studio.inspect_graph"),
        String("assets.semantic_search"),
        String("render.certify_asset"),
    ]
    for i in range(len(expected_readonly)):
        var nm = expected_readonly[i]
        assert_false(studio2_tool_is_mutating(nm), "#089: read-only Studio 2 tool must not be mutating: " + nm)
        assert_false(studio_mcp_tool_is_mutating(nm), "#089: unified classifier must mark read-only Studio 2 tool non-mutating: " + nm)
        assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm), "#089: QA Playtester must be allowed read-only tool: " + nm)

    var expected_mutating = [
        String("memory.write"),
        String("director.plan"),
        String("director.step"),
        String("director.render_sequence"),
        String("studio.gate_define"),
        String("studio.ratchet_verify"),
        String("brush.configure_and_stroke"),
        String("brush.csg_import_map"),
        String("studio.generate_kimodo_motion"),
        String("world.build_recipe"),
        String("world.erode_terrain"),
        String("world.generate_wfc"),
        String("gameplay.configure_entity"),
        String("physics.make_destructible"),
        String("audio.configure_spatial"),
        String("audio.eval_cycles_pattern"),
        String("flook.set_wipe"),
        String("gym.control"),
        String("assets.process_mesh"),
        String("render.unrender_fit"),
        String("cad.import_step"),
        String("cad.assembly_step"),
        String("cad.cad_to_dxf_ortho"),
    ]
    for i in range(len(expected_mutating)):
        var nm = expected_mutating[i]
        assert_true(studio2_tool_is_mutating(nm), "#089: mutating Studio 2 tool must be mutating=True: " + nm)
        assert_true(studio_mcp_tool_is_mutating(nm), "#089: unified classifier must mark mutating Studio 2 tool mutating=True: " + nm)

    # Base read-only tools still remain read-only through unified classifier
    assert_false(studio_mcp_tool_is_mutating("scene.inspect_semantic"))
    assert_false(studio_mcp_tool_is_mutating("ecs.query_entities"))
    assert_true(studio_mcp_tool_is_mutating("ecs.spawn_entity"))

    # Live McpServerV2 in MCP_GATE_MUTATING mode: read-only Studio 2 inspection tools pass; mutating & arg-escalated calls gate
    var ws = _tmp_dir("v21g_gate_schema")
    var st = FlintStudioState(headless=True, project_root=ws)
    var srv = McpServerV2()
    srv.workspace_root = ws
    srv.gate_mode = MCP_GATE_MUTATING
    var assets = AssetServer()
    var pool = JobPool()
    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"v21g_agent"}}}',
        st, assets, pool,
    )

    var ro_diff = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene.diff_since","arguments":{"set_baseline":false}}}',
        st, assets, pool,
    )
    assert_true(ro_diff.find("approval_required").or_else(-1) < 0 and ro_diff.find('"isError":false').or_else(-1) >= 0, "#089: read-only scene.diff_since must bypass gate: " + ro_diff)

    var mut_diff = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene.diff_since","arguments":{"set_baseline":true}}}',
        st, assets, pool,
    )
    assert_true(mut_diff.find("approval_required").or_else(-1) >= 0, "#089: scene.diff_since with set_baseline=true must trip gate: " + mut_diff)

    var ro_graph = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"studio.inspect_graph","arguments":{"mode":"shader_ir"}}}',
        st, assets, pool,
    )
    assert_true(ro_graph.find("approval_required").or_else(-1) < 0 and ro_graph.find('"isError":false').or_else(-1) >= 0, "#089: read-only studio.inspect_graph must bypass gate: " + ro_graph)

    var mut_graph = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"studio.inspect_graph","arguments":{"mode":"shader_ir","param_name":"roughness","param_value":0.4}}}',
        st, assets, pool,
    )
    assert_true(mut_graph.find("approval_required").or_else(-1) >= 0, "#089: studio.inspect_graph with param_name must trip gate: " + mut_graph)

    var ro_audit = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"brush.csg_audit","arguments":{"observer":[0,0,-4],"target":[0,0,4]}}}',
        st, assets, pool,
    )
    assert_true(ro_audit.find("approval_required").or_else(-1) < 0 and ro_audit.find('"isError":false').or_else(-1) >= 0, "#089: brush.csg_audit must bypass gate: " + ro_audit)

    var ro_export = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"brush.csg_export_recipe","arguments":{}}}',
        st, assets, pool,
    )
    assert_true(ro_export.find("approval_required").or_else(-1) < 0 and ro_export.find('"isError":false').or_else(-1) >= 0, "#089: brush.csg_export_recipe without file output must bypass gate: " + ro_export)

    var mut_export = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"brush.csg_export_recipe","arguments":{"out_path":"build/out.mojo"}}}',
        st, assets, pool,
    )
    assert_true(mut_export.find("approval_required").or_else(-1) >= 0, "#089: brush.csg_export_recipe with out_path must trip gate: " + mut_export)

    # 2. #090: Parse tools/list JSON and assert studio.ratchet_verify inputSchema exposes all 12 handler properties
    var tl_resp = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":9,"method":"tools/list","params":{}}',
        st, assets, pool,
    )
    var tl_doc = parse_json(_bytes(tl_resp))
    assert_true(tl_doc.valid, "#090: tools/list response must be valid JSON")
    var res_n = tl_doc.object_get(tl_doc.root, "result")
    var tools_n = tl_doc.object_get(res_n, "tools")
    assert_true(tools_n >= 0, "#090: tools/list must contain result.tools array")
    var ratchet_n = -1
    var n_tools = tl_doc.array_size(tools_n)
    for ti in range(n_tools):
        var tnode = tl_doc.at(tools_n, ti)
        if tl_doc.text(tl_doc.object_get(tnode, "name"), "") == "studio.ratchet_verify":
            ratchet_n = tnode
            break
    assert_true(ratchet_n >= 0, "#090: studio.ratchet_verify must be listed in tools/list")
    var schema_n = tl_doc.object_get(ratchet_n, "inputSchema")
    var props_n = tl_doc.object_get(schema_n, "properties")
    assert_true(props_n >= 0, "#090: studio.ratchet_verify must expose inputSchema.properties")
    var required_props = [
        String("reference_path"),
        String("web_capture_path"),
        String("ab_output_path"),
        String("auto_rollback"),
        String("floating_count"),
        String("penetration_count"),
        String("playtest_violations"),
        String("hero_thirds_offset"),
        String("expected_hash"),
        String("web_parity_flip"),
        String("width"),
        String("height"),
    ]
    for pi in range(len(required_props)):
        assert_true(
            tl_doc.object_get(props_n, required_props[pi]) >= 0,
            "#090: studio.ratchet_verify inputSchema missing property: " + required_props[pi],
        )


def test_v22e_critic_provenance_restart_ratchet_ttl_and_cluster_dag_mcp() raises:
    """Flint v22-E regressions (`#090`, `#065`):
      1. `load_critic_verdict_state` restores `critic.last_verdict.web_preview_source` BEFORE move
         so Studio restarts preserve verdict provenance.
      2. Single-source `AgentCritic.evaluate()` enforces `web_status` & `web_preview_source`
         without duplicate `StudioCriticRunner.finalize_web_status`.
      3. Headless `_tool_studio_ratchet_verify` advances decision TTL (`advance_turn_ttl(1)`)
         and persists decayed TTL state to disk via `save_to_disk(mem_root)`.
      4. `assets.build_virtual_mesh` MCP routes cleanly through canonical `ClusterDag` -> `.flvm`.
    """
    var ws = _tmp_dir("v22e_critic_ttl_dag")
    var mem_dir = ws + "/.flint/memory"

    # 1. #090: Critic web_preview_source survives save_critic_verdict_state -> load_critic_verdict_state restart
    var c_orig = AgentCritic()
    var m_fb = CriticMetrics()
    m_fb.web_preview_source = "software_fallback"
    var v_fb = c_orig.evaluate(m_fb)
    assert_equal(v_fb.web_status, GATE_STATUS_AMBER)
    assert_equal(v_fb.web_preview_source, "software_fallback")
    assert_true(save_critic_verdict_state(c_orig, "software_fallback", Float64(0.125), mem_dir))

    var c_reloaded = AgentCritic()
    var out_src = String("")
    var out_flip = Float64(0.0)
    assert_true(load_critic_verdict_state(c_reloaded, out_src, out_flip, mem_dir))
    assert_equal(out_src, "software_fallback")
    assert_equal(
        c_reloaded.last_verdict.web_preview_source,
        "software_fallback",
        "#090: load_critic_verdict_state must restore v.web_preview_source BEFORE critic.last_verdict = v^",
    )
    assert_equal(c_reloaded.last_verdict.web_status, GATE_STATUS_AMBER)

    # 2. #090: StudioCriticRunner.evaluate relies solely on AgentCritic.evaluate() for provenance
    var studio = FlintStudioState(
        project_root=ws, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=160, height=96, worker_threads=0
    )
    studio.ensure_memory_loaded()
    var run_fb = StudioCriticRunner.evaluate(
        studio,
        workspace_root=ws,
        web_source_in="stale_webgpu",
        default_w=64,
        default_h=64,
        persist_verdict=True,
    )
    assert_equal(run_fb.verdict.web_status, GATE_STATUS_AMBER)
    assert_equal(run_fb.verdict.web_preview_source, "stale_webgpu")

    # 3. #090: Headless MCP studio.ratchet_verify calls advance_turn_ttl(1) and save_to_disk(mem_root)
    var m_ptr = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    assert_true(Bool(m_ptr))
    _ = m_ptr.value()[unsafe_offset=0].upsert_decision(
        key="v22e.ephemeral_hint",
        value="test_ttl_decay",
        category="lookdev",
        pinned=False,
        ttl_turns=2,
    )
    assert_equal(m_ptr.value()[unsafe_offset=0].decisions[len(m_ptr.value()[unsafe_offset=0].decisions) - 1].age_turns, 0)

    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    mcp.require_initialize = False
    var rv1 = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"width":64,"height":64}}}',
        studio,
        assets,
        pool,
    )
    assert_true(rv1.find('\\"ok\\":true').or_else(-1) >= 0, "#090: studio.ratchet_verify must succeed: " + rv1)

    # Reload a fresh AgentMemoryStore directly from disk and verify age_turns advanced to 1 and persisted!
    var disk_mem = AgentMemoryStore()
    assert_true(disk_mem.load_from_disk(ws), "#090: ratchet_verify must persist decisions.json via save_to_disk(mem_root)")
    var found_age = -1
    for di in range(len(disk_mem.decisions)):
        if disk_mem.decisions[di].key == "v22e.ephemeral_hint":
            found_age = disk_mem.decisions[di].age_turns
            break
    assert_equal(found_age, 1, "#090: headless ratchet_verify must advance_turn_ttl(1) and save_to_disk(mem_root)")

    # 4. #065: MCP assets.build_virtual_mesh uses canonical ClusterDag backend & emits valid .flvm
    var vm_r = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"assets.build_virtual_mesh","arguments":{"preset":"sphere","group_size":4,"max_lods":4,"flvm_out":"v22e_sphere.flvm"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(
        vm_r.find('\\"ok\\":true').or_else(-1) >= 0
        and vm_r.find('\\"dag_backend\\":\\"cluster_dag\\"').or_else(-1) >= 0
        and vm_r.find('\\"cluster_dag_monotonic\\":true').or_else(-1) >= 0
        and vm_r.find('\\"wrote_flvm\\":true').or_else(-1) >= 0,
        "#065: assets.build_virtual_mesh must route cleanly through ClusterDag -> .flvm: " + vm_r,
    )
    assert_true(file_size(ws + "/v22e_sphere.flvm") > 56, "#065: written .flvm must be non-empty")
    assets.close()


def main() raises:
    print("============================================================")
    print(" FLINT STUDIO AGENT / PROCESS-LAYER HARDENING SUITE")
    print("============================================================")
    test_acp_ids_terminal_and_fs_requests()
    test_mcp_framing_recovery_and_per_message_cap()
    test_mcp_lifecycle_negotiation_auth_and_turn_allowance()
    test_jobs_exit_echild_prune_and_group_cancel()
    test_agent_bus_caps_coalescing_and_turn_allowance()
    test_safe_fs_and_revert_guard()
    test_mcp_deferred_items()
    test_untrusted_toml_agent_and_no_shell_exec()
    test_wave2a_mcp_security_director_critic_and_avc1()
    test_v8_agent_memory_director_critic_and_mcp_tracks()
    test_v9_explainer_mcp_cad_and_live_scene()
    test_v13g_fifo_director_critic_queue()
    test_v14g_concurrent_director_dispatch_and_sibling_rollback_cancel()
    test_v19g_inband_critic_provenance_and_director_artifact()
    test_v21g_mcp_tool_spec_readonly_gate_and_ratchet_schema()
    test_v22e_critic_provenance_restart_ratchet_ttl_and_cluster_dag_mcp()
    print("[PASS] All 16 agent hardening + v8..v22-E suites PASSED!")

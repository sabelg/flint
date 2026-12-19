"""Live and offline Studio critic checks, capture provenance and semantic health."""

from std.math import max, min
from flint.nav.navmesh import NavMesh
from flint.studio.studio_ecs_sync import StudioSemanticHealth, ecs_compute_semantic_health
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
    GATE_STATUS_AMBER,
    compute_hero_thirds_offset,
    compute_image_exposure_ratios,
    resample_argb_bilinear,
)
from flint.studio.agent_director import DirectorGraph
from flint.studio.studio_memory_io import save_critic_verdict_state, save_memory_scene_state
from flint.studio.agent_memory import AgentMemoryStore, SemanticSceneDiff
from flint.render.flip import hdr_flip_error
from flint.studio.studio_app import FlintStudioState


@no_inline
def compute_studio_semantic_health(studio: FlintStudioState) -> StudioSemanticHealth:
    """Computes live floating, penetration, buried, and NavMesh walkability counts directly from Studio entities."""
    return ecs_compute_semantic_health(
        studio.app.world,
        studio.app.resources,
        studio.entities,
        studio.has_ground_plane,
        studio.ground_plane_y,
    )


struct StudioCriticRunResult(Copyable, Movable):
    """Unified output produced by `StudioCriticRunner` across live checks, creative placement, and MCP ratchet verify."""
    var verdict: CriticVerdict
    var metrics: CriticMetrics
    var health: StudioSemanticHealth
    var web_preview_source: String
    var webgpu_preview_validated: Bool
    var web_parity_flip: Float64
    var cap_pixels: List[UInt32]
    var cap_w: Int
    var cap_h: Int
    var prev_baseline_pixels: List[UInt32]
    var prev_baseline_w: Int
    var prev_baseline_h: Int
    var prev_baseline_tx_id: UInt64
    var prev_baseline_step_id: Int
    var used_hdr_flip: Bool

    def __init__(out self):
        self.verdict = CriticVerdict()
        self.metrics = CriticMetrics()
        self.health = StudioSemanticHealth()
        self.web_preview_source = String("missing")
        self.webgpu_preview_validated = False
        self.web_parity_flip = Float64(0.0)
        self.cap_pixels = List[UInt32]()
        self.cap_w = 0
        self.cap_h = 0
        self.prev_baseline_pixels = List[UInt32]()
        self.prev_baseline_w = 0
        self.prev_baseline_h = 0
        self.prev_baseline_tx_id = UInt64(0)
        self.prev_baseline_step_id = -1
        self.used_hdr_flip = False

    def __init__(out self, *, copy: Self):
        self.verdict = copy.verdict.copy()
        self.metrics = copy.metrics.copy()
        self.health = copy.health.copy()
        self.web_preview_source = copy.web_preview_source
        self.webgpu_preview_validated = copy.webgpu_preview_validated
        self.web_parity_flip = copy.web_parity_flip
        self.cap_pixels = copy.cap_pixels.copy()
        self.cap_w = copy.cap_w
        self.cap_h = copy.cap_h
        self.prev_baseline_pixels = copy.prev_baseline_pixels.copy()
        self.prev_baseline_w = copy.prev_baseline_w
        self.prev_baseline_h = copy.prev_baseline_h
        self.prev_baseline_tx_id = copy.prev_baseline_tx_id
        self.prev_baseline_step_id = copy.prev_baseline_step_id
        self.used_hdr_flip = copy.used_hdr_flip


struct StudioCriticRunner:
    """Single shared critic evaluation pipeline consolidating `run_live_critic_check`,
    `place_creative_result`, and `_tool_studio_ratchet_verify` (`#089`/`#090`):
      - Linear HDR-FLIP (`hdr_flip_error`) against reference or baseline pixels
      - Strict `source == "webgpu"` validation with `GATE_STATUS_AMBER` on `software_fallback`
      - Deterministic live semantic health, exposure, hero-thirds, and state-hash verification
      - Persistence of `last_verdict.json` under `.flint/memory/`."""

    @staticmethod
    def prepare(
        mut studio: FlintStudioState,
        workspace_root: String = "",
        pixels_in: List[UInt32] = List[UInt32](),
        w_in: Int = 0,
        h_in: Int = 0,
        ref_pixels: List[UInt32] = List[UInt32](),
        ref_w: Int = 0,
        ref_h: Int = 0,
        web_pixels_in: List[UInt32] = List[UInt32](),
        web_w_in: Int = 0,
        web_h_in: Int = 0,
        web_source_in: String = "",
        web_meta_path: String = "",
        min_floating: Int = 0,
        min_penetration: Int = 0,
        min_playtest_violations: Int = 0,
        min_hero_thirds: Float32 = Float32(0.0),
        caller_expected_hash: UInt64 = UInt64(0),
        caller_has_web_parity: Bool = False,
        caller_web_parity_flip: Float64 = Float64(0.0),
        default_w: Int = 160,
        default_h: Int = 90,
    ) -> StudioCriticRunResult:
        var out = StudioCriticRunResult()
        var eff_root = (
            workspace_root
            if workspace_root.byte_length() > 0
            else (studio.project_root if studio.project_root.byte_length() > 0 else studio.agent_runtime.workspace_root)
        )
        studio.ensure_memory_loaded(eff_root)
        if not studio.app.resources.has[AgentCritic]():
            studio.app.insert_resource(AgentCritic())

        # 1. Resolve viewport pixels
        if len(pixels_in) >= w_in * h_in and w_in > 0 and h_in > 0:
            out.cap_pixels = pixels_in.copy()
            out.cap_w = w_in
            out.cap_h = h_in
        elif len(studio._capture_cache_px) > 0 and studio._capture_cache_w > 0 and studio._capture_cache_h > 0:
            out.cap_pixels = studio._capture_cache_px.copy()
            out.cap_w = studio._capture_cache_w
            out.cap_h = studio._capture_cache_h
        else:
            var prev_lazy = studio.allow_lazy_headless_vulkan
            studio.allow_lazy_headless_vulkan = False
            var cap = studio.render_viewport_capture(default_w, default_h, suppress_stdio=True)
            studio.allow_lazy_headless_vulkan = prev_lazy
            out.cap_w = cap[0]
            out.cap_h = cap[1]
            out.cap_pixels = cap[2].copy()

        # 2. Live semantic health + visual exposure + hero thirds (never lowered by caller!)
        out.health = compute_studio_semantic_health(studio)
        var metrics = CriticMetrics()
        metrics.floating_count = max(out.health.floating_count, max(0, min_floating))
        metrics.penetration_count = max(out.health.penetration_count, max(0, min_penetration))
        metrics.nav_walkable_ratio = out.health.nav_walkable_ratio
        metrics.playtest_violations = max(studio.last_playtest_violations, max(0, min_playtest_violations))
        metrics.state_hash = studio.state_hash()
        for oi in range(min(len(out.health.offending_editor_ids), len(out.health.offending_reasons))):
            metrics.add_offender(out.health.offending_editor_ids[oi], out.health.offending_reasons[oi])
        if len(out.cap_pixels) >= out.cap_w * out.cap_h and out.cap_w > 0 and out.cap_h > 0:
            var exp = compute_image_exposure_ratios(out.cap_pixels)
            metrics.clipped_white_ratio = exp[0]
            metrics.crushed_black_ratio = exp[1]
            metrics.hero_thirds_offset = max(
                compute_hero_thirds_offset(out.cap_pixels, out.cap_w, out.cap_h),
                max(Float32(0.0), min_hero_thirds),
            )
        else:
            metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, max(Float32(0.0), min_hero_thirds))

        # 3. Resolve expected_hash (caller -> pinned regression -> critic baseline_state_hash)
        var exp_hash = caller_expected_hash
        if exp_hash == UInt64(0):
            var m_peek = studio.app.resources.get_ptr[AgentMemoryStore]()
            if m_peek:
                ref regs = m_peek.value()[unsafe_offset=0].regressions
                for ri in range(len(regs)):
                    if regs[ri].expected_hash.byte_length() > 0:
                        var parsed_h = FlintStudioState._parse_u64_hash_str(regs[ri].expected_hash)
                        if parsed_h != UInt64(0):
                            exp_hash = parsed_h
                            break

        # 4. Strict fail-closed WebGPU preview resolution (`source == "webgpu"` + matching state hash)
        var eff_web_px = List[UInt32]()
        var eff_web_w = 0
        var eff_web_h = 0
        var resolved_src = String(web_source_in.strip()).lower()
        var expected_web_hash = studio.compute_web_preview_state_hash(
            max(1, out.cap_w) if out.cap_w > 0 else default_w,
            max(1, out.cap_h) if out.cap_h > 0 else default_h,
        )
        if len(web_pixels_in) >= web_w_in * web_h_in and web_w_in > 0 and web_h_in > 0:
            if resolved_src == "webgpu":
                var disk_provenance_ok: Bool
                if web_meta_path.byte_length() > 0:
                    var whash_sidecar = (
                        String(web_meta_path[byte=0 : web_meta_path.byte_length() - 5]) + ".hash"
                        if web_meta_path.endswith(".meta")
                        else String("")
                    )
                    disk_provenance_ok = FlintStudioState.verify_webgpu_capture_meta(
                        web_meta_path, expected_web_hash, whash_sidecar
                    )
                elif eff_root.byte_length() > 0:
                    disk_provenance_ok = FlintStudioState.has_real_webgpu_preview(
                        eff_root, expected_state_hash=expected_web_hash
                    )
                else:
                    disk_provenance_ok = (
                        studio.last_web_preview_is_webgpu
                        and studio.last_web_preview_state_hash == expected_web_hash
                    )
                if disk_provenance_ok:
                    studio.set_web_preview_pixels(
                        web_pixels_in, web_w_in, web_h_in, expected_web_hash, is_webgpu=True
                    )
                    eff_web_px = web_pixels_in.copy()
                    eff_web_w = web_w_in
                    eff_web_h = web_h_in
                else:
                    studio.last_web_preview_is_webgpu = False
                    studio.last_web_preview_source = String("unverified")
                    resolved_src = String("unverified")
            else:
                if resolved_src.byte_length() == 0:
                    resolved_src = String("unverified")
                studio.last_web_preview_is_webgpu = False
                studio.last_web_preview_source = resolved_src
        elif (
            resolved_src == "software_fallback"
            or resolved_src == "stale_webgpu"
            or resolved_src == "unverified"
        ):
            studio.last_web_preview_is_webgpu = False
            studio.last_web_preview_source = resolved_src
        else:
            var prev_root = studio.project_root
            if prev_root.byte_length() == 0 and eff_root.byte_length() > 0:
                studio.project_root = eff_root
            var has_wg = studio._auto_populate_web_preview_if_rendered(
                max(1, out.cap_w) if out.cap_w > 0 else default_w,
                max(1, out.cap_h) if out.cap_h > 0 else default_h,
            )
            studio.project_root = prev_root
            if has_wg and studio.last_web_preview_is_webgpu and studio.last_web_preview_state_hash == expected_web_hash:
                resolved_src = String("webgpu")
                eff_web_px = studio.last_web_preview_pixels.copy()
                eff_web_w = studio.last_web_preview_w
                eff_web_h = studio.last_web_preview_h
            elif studio.last_web_preview_source == "software_fallback":
                resolved_src = String("software_fallback")
            else:
                resolved_src = String("missing")
        if resolved_src.byte_length() == 0:
            resolved_src = String("missing")

        # 5. Linear HDR-FLIP against explicit ref_pixels OR critic.baseline_pixels + derived metrics
        var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_opt:
            ref critic = c_opt.value()[unsafe_offset=0]
            out.prev_baseline_pixels = critic.baseline_pixels.copy()
            out.prev_baseline_w = critic.baseline_w
            out.prev_baseline_h = critic.baseline_h
            out.prev_baseline_tx_id = critic.baseline_tx_id
            out.prev_baseline_step_id = critic.baseline_step_id
            if exp_hash == UInt64(0) and critic.contract.require_deterministic_hash and critic.baseline_state_hash != UInt64(0):
                exp_hash = critic.baseline_state_hash

            if len(out.cap_pixels) >= out.cap_w * out.cap_h and out.cap_w > 0 and out.cap_h > 0:
                var cmp_ref = List[UInt32]()
                if len(ref_pixels) >= ref_w * ref_h and ref_w > 0 and ref_h > 0:
                    cmp_ref = (
                        ref_pixels.copy()
                        if (ref_w == out.cap_w and ref_h == out.cap_h and len(ref_pixels) == out.cap_w * out.cap_h)
                        else resample_argb_bilinear(ref_pixels, ref_w, ref_h, out.cap_w, out.cap_h)
                    )
                elif (
                    critic.has_baseline
                    and len(critic.baseline_pixels) >= critic.baseline_w * critic.baseline_h
                    and critic.baseline_w > 0
                    and critic.baseline_h > 0
                ):
                    cmp_ref = (
                        critic.baseline_pixels.copy()
                        if (critic.baseline_w == out.cap_w and critic.baseline_h == out.cap_h and len(critic.baseline_pixels) == out.cap_w * out.cap_h)
                        else resample_argb_bilinear(critic.baseline_pixels, critic.baseline_w, critic.baseline_h, out.cap_w, out.cap_h)
                    )
                if len(cmp_ref) == out.cap_w * out.cap_h:
                    var ref_hdr = FlintStudioState._argb_to_linear_hdr_rgb(cmp_ref)
                    var cur_hdr = FlintStudioState._argb_to_linear_hdr_rgb(out.cap_pixels)
                    metrics.flip_mean = Float64(hdr_flip_error(ref_hdr, cur_hdr, out.cap_w, out.cap_h, num_exposures=3))
                    metrics.has_flip = True
                    out.used_hdr_flip = True

            var prev_ht = metrics.hero_thirds_offset
            critic.populate_derived_metrics(
                metrics,
                out.cap_pixels,
                out.cap_w,
                out.cap_h,
                web_pixels=eff_web_px,
                web_w=eff_web_w,
                web_h=eff_web_h,
                expected_hash=exp_hash,
            )
            metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, prev_ht)
            if caller_has_web_parity:
                if metrics.has_web_parity and resolved_src == "webgpu":
                    metrics.web_parity_flip = max(metrics.web_parity_flip, max(0.0, caller_web_parity_flip))
                # Fail-closed (#089/#090): caller-supplied `web_parity_flip` can NEVER
                # self-certify `metrics.has_web_parity` or promote `resolved_src` to `"webgpu"`
                # without verified `.flint/web_preview.meta` (`source == "webgpu"`) + matching state hash.

        metrics.web_preview_source = resolved_src
        out.web_preview_source = resolved_src
        out.webgpu_preview_validated = (resolved_src == "webgpu" and metrics.has_web_parity)
        out.web_parity_flip = metrics.web_parity_flip
        out.metrics = metrics^
        return out^

    @staticmethod
    def evaluate(
        mut studio: FlintStudioState,
        workspace_root: String = "",
        pixels_in: List[UInt32] = List[UInt32](),
        w_in: Int = 0,
        h_in: Int = 0,
        ref_pixels: List[UInt32] = List[UInt32](),
        ref_w: Int = 0,
        ref_h: Int = 0,
        web_pixels_in: List[UInt32] = List[UInt32](),
        web_w_in: Int = 0,
        web_h_in: Int = 0,
        web_source_in: String = "",
        web_meta_path: String = "",
        min_floating: Int = 0,
        min_penetration: Int = 0,
        min_playtest_violations: Int = 0,
        min_hero_thirds: Float32 = Float32(0.0),
        caller_expected_hash: UInt64 = UInt64(0),
        caller_has_web_parity: Bool = False,
        caller_web_parity_flip: Float64 = Float64(0.0),
        default_w: Int = 160,
        default_h: Int = 90,
        persist_verdict: Bool = True,
    ) -> StudioCriticRunResult:
        var res = Self.prepare(
            studio,
            workspace_root=workspace_root,
            pixels_in=pixels_in,
            w_in=w_in,
            h_in=h_in,
            ref_pixels=ref_pixels,
            ref_w=ref_w,
            ref_h=ref_h,
            web_pixels_in=web_pixels_in,
            web_w_in=web_w_in,
            web_h_in=web_h_in,
            web_source_in=web_source_in,
            web_meta_path=web_meta_path,
            min_floating=min_floating,
            min_penetration=min_penetration,
            min_playtest_violations=min_playtest_violations,
            min_hero_thirds=min_hero_thirds,
            caller_expected_hash=caller_expected_hash,
            caller_has_web_parity=caller_has_web_parity,
            caller_web_parity_flip=caller_web_parity_flip,
            default_w=default_w,
            default_h=default_h,
        )
        var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_opt:
            ref critic = c_opt.value()[unsafe_offset=0]
            var v = critic.evaluate(
                res.metrics,
                res.cap_pixels,
                res.cap_w,
                res.cap_h,
                ref_pixels,
                ref_w,
                ref_h,
            )
            res.verdict = v^
            studio.last_web_preview_source = res.web_preview_source
            studio.last_web_parity_flip = res.metrics.web_parity_flip
            studio.last_web_preview_has_parity = res.metrics.has_web_parity
            var eff_root = (
                workspace_root
                if workspace_root.byte_length() > 0
                else (studio.project_root if studio.project_root.byte_length() > 0 else studio.agent_runtime.workspace_root)
            )
            if persist_verdict and eff_root.byte_length() > 0:
                _ = save_critic_verdict_state(
                    critic, res.web_preview_source, res.metrics.web_parity_flip, eff_root + "/.flint/memory"
                )
        return res^


def run_studio_critic_check(
    mut studio: FlintStudioState,
    auto_rollback: Bool = True,
    web_pixels: List[UInt32] = List[UInt32](),
    web_w: Int = 0,
    web_h: Int = 0,
) -> Bool:
    """Runs live `AgentCritic.evaluate()` via the unified `StudioCriticRunner` (HDR-FLIP + strict
    WebGPU `source == "webgpu"` validation with `GATE_STATUS_AMBER` on `software_fallback`),
    persisting ratchet baselines, `last_diff`, `baseline_snap`, and `last_verdict` to `.flint/memory/` (`#089`/`#090`)."""
    studio.ensure_memory_loaded()
    var mem_root = studio.project_root if studio.project_root.byte_length() > 0 else studio.agent_runtime.workspace_root
    var mem_dir = (mem_root + "/.flint/memory") if mem_root.byte_length() > 0 else String("")
    var stage_query = String("")
    var has_dir = studio.app.resources.has[DirectorGraph]()
    var tmp_dir = DirectorGraph()
    if has_dir:
        var d_ptr = studio.app.resources.get_ptr[DirectorGraph]()
        if d_ptr:
            tmp_dir = d_ptr.value()[unsafe_offset=0].copy()
            var act_sid = tmp_dir.active_running_stage()
            if act_sid >= 0 and act_sid < len(tmp_dir.nodes):
                stage_query = tmp_dir.nodes[act_sid].name + " " + tmp_dir.nodes[act_sid].prompt_template

    var web_src_hint = String("webgpu") if (len(web_pixels) >= web_w * web_h and web_w > 0 and web_h > 0) else String("")
    var prep = StudioCriticRunner.prepare(
        studio,
        workspace_root=mem_root,
        web_pixels_in=web_pixels,
        web_w_in=web_w,
        web_h_in=web_h,
        web_source_in=web_src_hint,
    )
    var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
    if not c_opt:
        return False
    var res = studio.agent_runtime.evaluate_post_turn_critic(
        c_opt.value()[unsafe_offset=0],
        prep.metrics,
        prep.cap_pixels,
        prep.cap_w,
        prep.cap_h,
        tmp_dir,
        has_dir,
        studio.toast_mgr,
    )
    if has_dir:
        var d_mut = studio.app.resources.get_ptr_mut[DirectorGraph]()
        if d_mut:
            d_mut.value()[unsafe_offset=0] = tmp_dir^
    var verdict = res[0].copy()
    var next_stage = res[1]
    var rb_tx = res[2]
    var rb_step = res[3]

    var c_fin = studio.app.resources.get_ptr_mut[AgentCritic]()
    if c_fin:
        studio.last_web_preview_source = prep.web_preview_source
        studio.last_web_parity_flip = prep.metrics.web_parity_flip
        studio.last_web_preview_has_parity = prep.metrics.has_web_parity

    # Compute & persist deterministic SemanticSceneDiff + baseline_snap and advance TTL memory (`#090`)
    var live_snap = studio.capture_scene_snapshot_digest(
        "critic_turn", prep.health.floating_count, prep.health.penetration_count
    )
    var mem_diff_opt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    if mem_diff_opt:
        _ = mem_diff_opt.value()[unsafe_offset=0].compute_and_store_diff(
            live_snap, flip_delta=verdict.flip_mean
        )
        _ = mem_diff_opt.value()[unsafe_offset=0].advance_turn_ttl(1)
        studio.agent_runtime.memory_digest = mem_diff_opt.value()[unsafe_offset=0].build_preamble_digest(
            1400, stage_query
        )
        if mem_dir.byte_length() > 0:
            _ = save_memory_scene_state(mem_diff_opt.value()[unsafe_offset=0], mem_dir)
            _ = mem_diff_opt.value()[unsafe_offset=0].save_to_disk(mem_root)
        elif mem_diff_opt.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
            _ = mem_diff_opt.value()[unsafe_offset=0].save_to_disk()

    if verdict.passed:
        var cp = studio._capture_director_checkpoint("Critic ratchet pass")
        var c_upd = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_upd:
            c_upd.value()[unsafe_offset=0].baseline_tx_id = cp[0]
            c_upd.value()[unsafe_offset=0].baseline_step_id = cp[1]
            if mem_dir.byte_length() > 0:
                _ = c_upd.value()[unsafe_offset=0].save_baselines(mem_dir)
                _ = save_critic_verdict_state(
                    c_upd.value()[unsafe_offset=0],
                    studio.last_web_preview_source,
                    studio.last_web_parity_flip,
                    mem_dir,
                )
        if has_dir and studio.agent_runtime.agent_configured():
            _ = studio.dispatch_director_ready_stages()
        return True

    # End telemetry turns for any sibling ACP slots cancelled during critic rollback (`#089`)
    for ci in range(len(studio.agent_runtime.last_rollback_cancelled_agents)):
        studio.agent_bus.end_turn(
            studio.agent_runtime.last_rollback_cancelled_agents[ci],
            "cancelled_rollback",
            Float64(studio.ui_time_sec),
        )

    if auto_rollback and verdict.should_rollback:
        # Ensure all sibling running acp_pool slots & queued critic targets are purged before rollback
        if len(studio.agent_runtime.pending_critic_agent_ids) > 0:
            var dummy_dir = DirectorGraph()
            var extra_c = studio.agent_runtime.cancel_and_purge_sibling_slots(
                dummy_dir, False, -1, UInt32(0)
            )
            for ei in range(len(extra_c)):
                studio.agent_bus.end_turn(extra_c[ei], "cancelled_rollback", Float64(studio.ui_time_sec))
        var rolled = studio.rollback_to_checkpoint(rb_tx, rb_step)
        if rolled > 0:
            var c_upd = studio.app.resources.get_ptr_mut[AgentCritic]()
            if c_upd:
                c_upd.value()[unsafe_offset=0].last_verdict.rolled_back = True
        studio.ensure_memory_loaded()
        var mem_opt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_opt:
            var rem = String("")
            for ri in range(len(verdict.remediation)):
                if ri > 0:
                    rem += "; "
                rem += verdict.remediation[ri]
            if rem.byte_length() == 0:
                rem = String("critic regression")
            _ = mem_opt.value()[unsafe_offset=0].record_approval_decision(False, "critic.ratchet", rem)
            if mem_opt.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
                _ = mem_opt.value()[unsafe_offset=0].save_to_disk()
            if mem_dir.byte_length() > 0:
                _ = save_memory_scene_state(mem_opt.value()[unsafe_offset=0], mem_dir)
            studio.agent_runtime.memory_digest = mem_opt.value()[unsafe_offset=0].build_preamble_digest(
                1400, stage_query + " " + rem
            )
    if mem_dir.byte_length() > 0:
        var c_save = studio.app.resources.get_ptr[AgentCritic]()
        if c_save:
            _ = save_critic_verdict_state(
                c_save.value()[unsafe_offset=0],
                studio.last_web_preview_source,
                studio.last_web_parity_flip,
                mem_dir,
            )
    if has_dir and next_stage >= 0 and studio.agent_runtime.agent_configured():
        _ = studio.dispatch_director_ready_stages()
    return False

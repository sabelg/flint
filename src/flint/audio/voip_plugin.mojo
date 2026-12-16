"""End-to-End Pure-Mojo Spatial VOIP ECS Plugin (`flint.audio.voip_plugin`).

Connects the full real-time voice communication pipeline into `AudioServer` (`BUS_VOICE`):
  1. Pure-Mojo microphone capture (`AudioCaptureBackend`: PulseAudio/PipeWire record stream,
     Linux ALSA `/dev/snd/pcmC*D*c`, or deterministic headless loopback ring).
  2. Adaptive NLMS acoustic echo cancellation (`NlmsEchoCanceller`) + hangover VAD (`HangoverVad`).
  3. 4:1 IMA-ADPCM encoding wrapped in AOI proximity/team/radio `VoipChannelPacket` datagrams.
  4. Per-talker adaptive `VoipJitterBuffer` with pitch-synchronous 4th-order LPC packet-loss concealment.
  5. Lock-free SPSC `live_pcm_push` directly into `AudioServer` (`ASSET_KIND_LIVE_PCM` on `BUS_VOICE`),
     inheriting full 3D Woodworth HRTF, BVH8 wall occlusion, portal diffraction, RT60 reverb,
     and automatic `BUS_MUSIC` ducking while voice channels are active.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_SHUTDOWN,
    STAGE_STARTUP,
)
from flint.audio.acoustics import (
    AcousticPortal,
    CLEAR_CUTOFF_HZ,
    evaluate_emitter_acoustics,
    evaluate_portal_diffraction,
)
from flint.audio.plugin import (
    AcousticPortalComponent,
    AudioListenerComponent,
    AudioSyncStateResource,
)
from flint.audio.server import (
    AudioServer,
    BUS_MUSIC,
    BUS_VOICE,
    SoundHandle,
    live_pcm_available,
    live_pcm_push,
    live_pcm_ring_free,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.ecs.world import (
    Component,
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.audio.opus import OPUS_MODE_CELT, OpusDecoder, OpusEncoder
from flint.net.crypto import AeadKey
from flint.net.voip import (
    FarEndReferenceFifo,
    HangoverVad,
    NlmsEchoCanceller,
    VOIP_CH_PROXIMITY,
    VOIP_CH_RADIO,
    VOIP_CH_TEAM,
    VOIP_FRAME_SAMPLES,
    VOIP_SAMPLE_RATE,
    VOIP_WIDEBAND_FRAME_SAMPLES,
    VOIP_WIDEBAND_SAMPLE_RATE,
    VoipChannelPacket,
    VoipJitterBuffer,
    VoipPeerAoi,
    encode_voice_frame,
    encode_voice_frame_opus,
    encode_voice_frame_opus_with,
    filter_voip_aoi_recipients,
    voice_frame_rms,
)
from flint.platform.audio import AudioCaptureBackend
from flint.platform.dsp import CytomicSVF, soft_clip_tanh
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform


@always_inline
def voip_talker_nonce_salt(session_salt: UInt32, talker_id: UInt32) -> UInt32:
    """Derives a distinct per-talker 32-bit AEAD nonce salt under a shared session `AeadKey`."""
    return session_salt ^ (talker_id * UInt32(0x9E3779B1))


# ---------------------------------------------------------------------------
# ECS Component: Remote/Local Spatial VOIP Talker
# ---------------------------------------------------------------------------

struct VoipTalkerComponent(Component, Copyable, Movable):
    """Per-entity spatial/team/radio VOIP receiver wired to a lock-free SPSC live-PCM stream
    on `AudioServer` (`BUS_VOICE`)."""

    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.VoipTalkerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var talker_id: UInt32
    var channel: UInt8
    var team_id: UInt16
    var spatial: Bool
    var volume: Float32
    var ref_dist: Float32
    var max_dist: Float32
    var radio_bandpass: Bool
    var enable_occlusion: Bool
    var sample_rate: Int
    var registered_sample_rate: Int
    var live_ring_addr: Int
    var asset_id: Int
    var handle: SoundHandle
    var jitter: VoipJitterBuffer
    var radio_bp: CytomicSVF
    var speaking: Bool
    var voice_rms: Float32
    var frames_pushed: Int
    var packets_received: Int
    var occlusion_gain: Float32
    var cutoff_hz: Float32
    var obstruction: Float32
    var prev_pos: Vec3
    var has_prev_pos: Bool
    var silence_frames: Int
    var wsola_compress_count: Int
    var wsola_expand_count: Int
    var wsola_last_delta_samples: Int

    def __init__(
        out self,
        talker_id: UInt32 = 1,
        channel: UInt8 = VOIP_CH_PROXIMITY,
        team_id: UInt16 = 0,
        spatial: Bool = True,
        volume: Float32 = 1.0,
        ref_dist: Float32 = 3.0,
        max_dist: Float32 = 35.0,
        radio_bandpass: Bool = False,
        enable_occlusion: Bool = True,
        sample_rate: Int = VOIP_WIDEBAND_SAMPLE_RATE,
    ):
        self.talker_id = talker_id
        self.channel = channel
        self.team_id = team_id
        self.spatial = spatial and (channel == VOIP_CH_PROXIMITY)
        self.volume = max(Float32(0.0), min(Float32(4.0), volume))
        self.ref_dist = max(Float32(0.25), ref_dist)
        self.max_dist = max(self.ref_dist + Float32(1.0), max_dist)
        self.radio_bandpass = radio_bandpass or (channel == VOIP_CH_RADIO)
        self.enable_occlusion = enable_occlusion
        self.sample_rate = max(8000, min(48000, sample_rate))
        self.registered_sample_rate = 0
        self.live_ring_addr = 0
        self.asset_id = -1
        self.handle = SoundHandle()
        self.jitter = VoipJitterBuffer(16, 2, self.sample_rate)
        self.radio_bp = CytomicSVF()
        self.radio_bp.set_params(Float32(1450.0), Float32(1.35), Float32(self.sample_rate))
        self.speaking = False
        self.voice_rms = Float32(0.0)
        self.frames_pushed = 0
        self.packets_received = 0
        self.occlusion_gain = Float32(1.0)
        self.cutoff_hz = CLEAR_CUTOFF_HZ
        self.obstruction = Float32(0.0)
        self.prev_pos = Vec3()
        self.has_prev_pos = False
        self.silence_frames = 0
        self.wsola_compress_count = 0
        self.wsola_expand_count = 0
        self.wsola_last_delta_samples = 0


# ---------------------------------------------------------------------------
# ECS Resource: Capture, AEC/VAD, AOI Framing & Live SPSC Sync
# ---------------------------------------------------------------------------

struct VoipRuntimeResource(Resource, Movable):
    """Engine-wide Pure-Mojo VOIP capture/AEC/VAD/framing & `AudioServer` sync runtime."""

    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.audio.VoipRuntimeResource")

    var capture: AudioCaptureBackend
    var aec: NlmsEchoCanceller
    var vad: HangoverVad
    var local_talker_id: UInt32
    var local_team_id: UInt16
    var local_channel: UInt8
    var local_seq: UInt16
    var sample_rate: Int
    var frame_samples: Int
    var aec_enabled: Bool
    var vad_enabled: Bool
    var duck_music_when_speaking: Bool
    var music_duck_gain: Float32
    var music_normal_gain: Float32
    var current_music_gain: Float32
    var outbound_queue: List[List[UInt8]]
    var inbound_queue: List[List[UInt8]]
    var far_ref_fifo: FarEndReferenceFifo
    var far_ref_scratch: List[Int16]
    var aec_out_scratch: List[Int16]
    var capture_scratch: List[Int16]
    var push_scratch: List[Float32]
    var packets_tx: Int
    var packets_rx: Int
    var frames_suppressed_vad: Int
    var active_talkers: Int
    var auto_capture: Bool
    var use_opus_codec: Bool
    var opus_encoder: OpusEncoder
    var voip_aead_enabled: Bool
    var voip_aead_key: AeadKey
    var voip_aead_salt: UInt32
    var voip_per_talker_salt: Bool
    var auto_spawn_talkers: Bool
    var auto_spawned_talkers: Int
    var ring_reregistrations: Int
    var rings_freed: Int
    var retired_live_rings: List[Tuple[Int, Int]]
    var wsola_compress_total: Int
    var wsola_expand_total: Int

    def __init__(
        out self,
        local_talker_id: UInt32 = 1,
        sample_rate: Int = VOIP_WIDEBAND_SAMPLE_RATE,
        frame_samples: Int = VOIP_WIDEBAND_FRAME_SAMPLES,
    ):
        var sr = max(8000, min(48000, sample_rate))
        var fs = max(64, min(2048, frame_samples))
        self.capture = AudioCaptureBackend(sr, 1, fs)
        self.aec = NlmsEchoCanceller(1024, Float32(0.35), Float32(1.0e-4))
        self.vad = HangoverVad(Float32(0.015), Float32(2.2), 8)
        self.local_talker_id = local_talker_id
        self.local_team_id = UInt16(1)
        self.local_channel = VOIP_CH_PROXIMITY
        self.local_seq = UInt16(0)
        self.sample_rate = sr
        self.frame_samples = fs
        self.aec_enabled = True
        self.vad_enabled = True
        self.duck_music_when_speaking = True
        self.music_duck_gain = Float32(0.35)
        self.music_normal_gain = Float32(1.0)
        self.current_music_gain = Float32(1.0)
        self.outbound_queue = List[List[UInt8]]()
        self.inbound_queue = List[List[UInt8]]()
        self.far_ref_fifo = FarEndReferenceFifo(max(4096, fs * 16))
        self.far_ref_scratch = List[Int16](length=fs, fill=Int16(0))
        self.aec_out_scratch = List[Int16](length=fs, fill=Int16(0))
        self.capture_scratch = List[Int16](length=fs, fill=Int16(0))
        self.push_scratch = List[Float32](capacity=fs + fs // 2)
        self.packets_tx = 0
        self.packets_rx = 0
        self.frames_suppressed_vad = 0
        self.active_talkers = 0
        self.auto_capture = True
        self.use_opus_codec = True
        self.opus_encoder = OpusEncoder(sr, 1, fs, 48000, OPUS_MODE_CELT)
        self.voip_aead_enabled = False
        self.voip_aead_key = AeadKey()
        self.voip_aead_salt = UInt32(0)
        self.voip_per_talker_salt = False
        self.auto_spawn_talkers = True
        self.auto_spawned_talkers = 0
        self.ring_reregistrations = 0
        self.rings_freed = 0
        self.retired_live_rings = List[Tuple[Int, Int]]()
        self.wsola_compress_total = 0
        self.wsola_expand_total = 0

    def __deinit__(deinit self):
        for i in range(len(self.retired_live_rings)):
            var addr = self.retired_live_rings[i][0]
            if addr != 0:
                live_pcm_ring_free(addr)

    def _drain_retired_rings(mut self, force: Bool = False):
        """Frees retired native live-PCM rings once safe (immediately offline or after RT ticks)."""
        if len(self.retired_live_rings) == 0:
            return
        var keep = List[Tuple[Int, Int]]()
        for i in range(len(self.retired_live_rings)):
            var addr = self.retired_live_rings[i][0]
            var rem = self.retired_live_rings[i][1] - 1
            if addr == 0:
                continue
            if force or rem <= 0:
                live_pcm_ring_free(addr)
                self.rings_freed += 1
            else:
                keep.append((addr, rem))
        self.retired_live_rings = keep^

    def _retire_live_ring(mut self, mut server: AudioServer, old_ring_addr: Int):
        """Unregisters `old_ring_addr` from `server.live_pcm_rings` and frees it cleanly without leaking or double-freeing (`#062`)."""
        if old_ring_addr == 0:
            return
        var idx = -1
        for i in range(len(server.live_pcm_rings)):
            if server.live_pcm_rings[i] == old_ring_addr:
                idx = i
                break
        if idx >= 0:
            var last = len(server.live_pcm_rings) - 1
            if idx != last:
                server.live_pcm_rings[idx] = server.live_pcm_rings[last]
            _ = server.live_pcm_rings.pop()
        if not server.rt_running:
            live_pcm_ring_free(old_ring_addr)
            self.rings_freed += 1
        else:
            # Defer native free by 2 ticks while RT audio thread drains ACMD_STOP.
            self.retired_live_rings.append((old_ring_addr, 2))

    def set_voice_aead_key(
        mut self,
        key: AeadKey,
        nonce_salt: UInt32 = 0,
        per_talker_salt: Bool = False,
    ):
        """Enables ChaCha20-Poly1305 AEAD encryption on wideband Opus VOIP frames.
        When `per_talker_salt=True`, derives a unique per-talker salt via `voip_talker_nonce_salt`."""
        self.voip_aead_key = key
        self.voip_aead_salt = nonce_salt
        self.voip_per_talker_salt = per_talker_salt
        self.voip_aead_enabled = True

    @always_inline
    def _effective_salt(self, talker_id: UInt32) -> UInt32:
        if self.voip_per_talker_salt:
            return voip_talker_nonce_salt(self.voip_aead_salt, talker_id)
        return self.voip_aead_salt

    def set_local_talker_id(mut self, talker_id: UInt32):
        """Syncs server-assigned authoritative `talker_id` so per-talker AEAD nonce salts match."""
        if talker_id != UInt32(0):
            self.local_talker_id = talker_id

    def open_loopback_mic(mut self):
        self.capture.open_loopback(self.sample_rate, 1, self.frame_samples)

    def open_system_mic(mut self, source: String = "") -> Bool:
        return self.capture.open_system(self.sample_rate, 1, self.frame_samples, source)

    def set_far_end_reference(mut self, ref_pcm: List[Int16]):
        """Pushes loudspeaker playback reference samples into the persistent zero-alloc far-end FIFO (`#062`)."""
        _ = self.far_ref_fifo.push(ref_pcm)

    def far_end_reference_buffered(self) -> Int:
        """Returns number of far-end speaker reference samples currently queued in `far_ref_fifo`."""
        return self.far_ref_fifo.available()

    def pull_far_end_reference(mut self, mut server: AudioServer) -> Int:
        """Auto-syncs `AudioServer`'s far-end reference tap rate to `self.sample_rate` and taps
        mixed stereo output (anti-aliased mono far-end ring) into `far_ref_fifo` with zero heap
        allocation (`#062`)."""
        if server.far_end_reference_rate() != self.sample_rate:
            server.set_far_end_reference_rate(self.sample_rate)
        var avail = server.far_end_reference_available()
        if avail <= 0:
            return 0
        var total = 0
        var remaining = min(avail, self.far_ref_fifo.capacity())
        while remaining > 0:
            var want = min(remaining, self.frame_samples)
            var got = server.read_far_end_reference(self.far_ref_scratch, want)
            if got <= 0:
                break
            _ = self.far_ref_fifo.push(self.far_ref_scratch, got)
            total += got
            remaining -= got
        return total

    def capture_and_encode(
        mut self,
        local_pos: Vec3 = Vec3(),
        max_range: Float32 = 35.0,
        max_frames: Int = 4,
    ) -> Int:
        """Captures mic frames, drains persistent far-end FIFO 1:1 per frame into zero-alloc
        `NlmsEchoCanceller.process_frame_into` + Hangover VAD, encodes Opus/IMA-ADPCM into
        `VoipChannelPacket` datagrams, and appends them to `outbound_queue` (`#062`)."""
        if not self.capture.is_open():
            return 0
        var produced = 0
        for _ in range(max(1, max_frames)):
            if self.capture.available_samples() < self.frame_samples:
                break
            var got = self.capture.read_frame(self.capture_scratch, self.frame_samples)
            if got < self.frame_samples:
                break
            var use_aec_out = False
            if self.aec_enabled and self.far_ref_fifo.available() >= self.frame_samples:
                _ = self.far_ref_fifo.pop_into(self.far_ref_scratch, self.frame_samples)
                self.aec.process_frame_into(
                    self.capture_scratch, self.far_ref_scratch, self.aec_out_scratch
                )
                use_aec_out = True
            var vad_pass = True
            if self.vad_enabled:
                vad_pass = (
                    self.vad.process_frame(self.aec_out_scratch)
                    if use_aec_out
                    else self.vad.process_frame(self.capture_scratch)
                )
            if not vad_pass:
                self.frames_suppressed_vad += 1
                continue
            var key_opt: Optional[AeadKey] = self.voip_aead_key if self.voip_aead_enabled else None
            var tx_salt = self._effective_salt(self.local_talker_id)
            var encoded_voice: List[UInt8]
            if use_aec_out:
                encoded_voice = (
                    encode_voice_frame_opus_with(
                        self.opus_encoder,
                        self.aec_out_scratch,
                        self.local_seq,
                        key_opt,
                        tx_salt,
                    )
                    if self.use_opus_codec
                    else encode_voice_frame(self.aec_out_scratch, self.local_seq)
                )
            else:
                encoded_voice = (
                    encode_voice_frame_opus_with(
                        self.opus_encoder,
                        self.capture_scratch,
                        self.local_seq,
                        key_opt,
                        tx_salt,
                    )
                    if self.use_opus_codec
                    else encode_voice_frame(self.capture_scratch, self.local_seq)
                )
            var pkt = VoipChannelPacket(
                self.local_talker_id,
                self.local_channel,
                self.local_team_id,
                self.local_seq,
                local_pos,
                max_range,
                encoded_voice^,
            )
            self.outbound_queue.append(pkt.encode())
            self.local_seq = UInt16((Int(self.local_seq) + 1) & 0xFFFF)
            self.packets_tx += 1
            produced += 1
        return produced

    def take_outbound_packets(mut self) -> List[List[UInt8]]:
        """Drains encoded outbound `VoipChannelPacket` datagrams for network transport."""
        var out = self.outbound_queue^
        self.outbound_queue = List[List[UInt8]]()
        return out^

    def receive_packet(mut self, pkt_bytes: List[UInt8]):
        """Queues one inbound `VoipChannelPacket` datagram from the network."""
        if len(pkt_bytes) > 0:
            self.inbound_queue.append(pkt_bytes.copy())

    def deliver_loopback_aoi(mut self, peers: List[VoipPeerAoi], receiver_peer_id: UInt32) -> Int:
        """Filters `outbound_queue` with `filter_voip_aoi_recipients` and delivers packets
        addressed to `receiver_peer_id` into `inbound_queue` (for single-process/headless tests)."""
        var delivered = 0
        var q = self.take_outbound_packets()
        for i in range(len(q)):
            var dec = VoipChannelPacket.decode(q[i])
            if not dec[0]:
                continue
            var recips = filter_voip_aoi_recipients(dec[1], peers)
            for r in range(len(recips)):
                if recips[r] == receiver_peer_id:
                    self.inbound_queue.append(q[i].copy())
                    delivered += 1
                    break
        return delivered

    def sync_talkers(
        mut self,
        mut world: World,
        mut server: AudioServer,
        dt: Float32,
        sync_opt: Optional[Pointer[AudioSyncStateResource, MutAnyOrigin]] = None,
    ) -> Int:
        """Routes inbound VOIP packets to matching `VoipTalkerComponent`s, runs adaptive LPC
        jitter concealment, pushes live PCM via lock-free SPSC into `AudioServer` (`BUS_VOICE`),
        updates 3D spatial/occlusion/portal state, and ducks `BUS_MUSIC` while talkers speak."""
        var step_dt = max(Float32(0.001), min(Float32(0.25), dt)) if isfinite(dt) else Float32(0.016)
        var inv_dt = Float32(1.0) / step_dt
        self._drain_retired_rings(force=not server.rt_running)

        # Gather listener position & portals if AudioSyncStateResource is available
        var has_listener = False
        var listener_pos = Vec3()
        var l_mask = world.bit_for[AudioListenerComponent]().union(world.bit_for[GlobalTransform]())
        var l_entities = world.query_entities(l_mask)
        for li in range(len(l_entities)):
            var lc_opt = world.get_ptr[AudioListenerComponent](l_entities[li])
            var lgt_opt = world.get_ptr[GlobalTransform](l_entities[li])
            if lc_opt and lgt_opt and lc_opt.value()[unsafe_offset=0].active:
                listener_pos = lgt_opt.value()[unsafe_offset=0].translation
                has_listener = True
                break

        var active_portals = List[AcousticPortal]()
        var p_mask = world.bit_for[AcousticPortalComponent]().union(world.bit_for[GlobalTransform]())
        var p_entities = world.query_entities(p_mask)
        for pi in range(len(p_entities)):
            var pc_opt = world.get_ptr[AcousticPortalComponent](p_entities[pi])
            var pgt_opt = world.get_ptr[GlobalTransform](p_entities[pi])
            if pc_opt and pgt_opt and pc_opt.value()[unsafe_offset=0].enabled:
                ref pc = pc_opt.value()[unsafe_offset=0]
                ref pgt = pgt_opt.value()[unsafe_offset=0]
                var p_normal = pgt.rotation.rotate(Vec3(0.0, 0.0, 1.0))
                active_portals.append(
                    AcousticPortal(pgt.translation, p_normal, pc.half_width, pc.half_height, pc.openness)
                )

        # 1. Decode & dispatch inbound VOIP packets into matching talker jitter buffers
        #    Auto-spawn a `VoipTalkerComponent` entity when an authenticated server-relayed packet arrives for an unknown talker.
        var t_mask = world.bit_for[VoipTalkerComponent]()
        var t_entities = world.query_entities(t_mask)
        var inbound = self.inbound_queue^
        self.inbound_queue = List[List[UInt8]]()
        for pi in range(len(inbound)):
            var dec = VoipChannelPacket.decode(inbound[pi])
            if not dec[0]:
                continue
            var tid = dec[1].talker_id
            var matched = False
            for ei in range(len(t_entities)):
                var tc_opt = world.get_ptr_mut[VoipTalkerComponent](t_entities[ei])
                if not tc_opt:
                    continue
                ref tc = tc_opt.value()[unsafe_offset=0]
                if tc.talker_id == tid:
                    var key_opt: Optional[AeadKey] = self.voip_aead_key if self.voip_aead_enabled else None
                    var rx_salt = self._effective_salt(tid)
                    tc.jitter.push_packet(dec[1].adpcm_payload, key_opt, rx_salt)
                    if tc.jitter.opus_decoder.sample_rate > 0:
                        tc.sample_rate = tc.jitter.opus_decoder.sample_rate
                    tc.packets_received += 1
                    tc.channel = dec[1].channel
                    tc.spatial = dec[1].channel == VOIP_CH_PROXIMITY
                    tc.radio_bandpass = dec[1].channel == VOIP_CH_RADIO
                    self.packets_rx += 1
                    matched = True
                    break
            if not matched and self.auto_spawn_talkers and tid != self.local_talker_id:
                var new_e = world.spawn()
                var lt = LocalTransform()
                lt.translation = dec[1].pos
                var gt = GlobalTransform()
                gt.translation = dec[1].pos
                _ = world.insert[LocalTransform](new_e, lt)
                _ = world.insert[GlobalTransform](new_e, gt^)
                var new_tc = VoipTalkerComponent(
                    talker_id=tid,
                    channel=dec[1].channel,
                    team_id=dec[1].team_id,
                    spatial=dec[1].channel == VOIP_CH_PROXIMITY,
                    max_dist=max(Float32(4.0), dec[1].max_range),
                    sample_rate=self.sample_rate,
                )
                var key_opt: Optional[AeadKey] = self.voip_aead_key if self.voip_aead_enabled else None
                var rx_salt = self._effective_salt(tid)
                new_tc.jitter.push_packet(dec[1].adpcm_payload, key_opt, rx_salt)
                if new_tc.jitter.opus_decoder.sample_rate > 0:
                    new_tc.sample_rate = new_tc.jitter.opus_decoder.sample_rate
                new_tc.packets_received = 1
                _ = world.insert[VoipTalkerComponent](new_e, new_tc^)
                t_entities.append(new_e)
                self.auto_spawned_talkers += 1
                self.packets_rx += 1

        # 2. Pump each talker's jitter buffer -> lock-free SPSC live PCM -> AudioServer BUS_VOICE
        var total_pushed = 0
        var speaking_count = 0
        for ei in range(len(t_entities)):
            var e = t_entities[ei]
            var tc_opt = world.get_ptr_mut[VoipTalkerComponent](e)
            if not tc_opt:
                continue
            ref tc = tc_opt.value()[unsafe_offset=0]

            # Lazy-register or dynamically re-register lock-free SPSC live-PCM asset when sample_rate changes
            var sr_clamped = max(8000, min(48000, tc.sample_rate))
            if tc.asset_id < 0 or tc.live_ring_addr == 0 or tc.registered_sample_rate != sr_clamped:
                var old_ring_addr = tc.live_ring_addr
                if tc.handle.is_valid():
                    _ = server.stop_sound(tc.handle)
                    tc.handle = SoundHandle()
                var had_prev = tc.registered_sample_rate != 0 and tc.registered_sample_rate != sr_clamped
                var reg = server.register_live_pcm_ring(sr_clamped)
                tc.asset_id = reg[0]
                tc.live_ring_addr = reg[1]
                tc.registered_sample_rate = sr_clamped
                tc.sample_rate = sr_clamped
                tc.radio_bp.set_params(Float32(1450.0), Float32(1.35), Float32(sr_clamped))
                if old_ring_addr != 0 and old_ring_addr != tc.live_ring_addr:
                    self._retire_live_ring(server, old_ring_addr)
                if had_prev:
                    self.ring_reregistrations += 1
            if tc.asset_id < 0 or tc.live_ring_addr == 0:
                continue

            var pos = Vec3()
            var vel = Vec3()
            var gt_opt = world.get_ptr[GlobalTransform](e)
            if gt_opt:
                pos = gt_opt.value()[unsafe_offset=0].translation
                if tc.has_prev_pos:
                    vel = (pos - tc.prev_pos) * inv_dt
                tc.prev_pos = pos
                tc.has_prev_pos = True

            # Launch voice on BUS_VOICE once jitter buffer is primed
            if tc.jitter.primed and not tc.handle.is_valid():
                if tc.spatial:
                    tc.handle = server.play_3d(
                        tc.asset_id,
                        pos,
                        vel,
                        tc.volume,
                        Float32(1.0),
                        BUS_VOICE,
                        True,
                        0,
                        tc.ref_dist,
                        tc.max_dist,
                    )
                else:
                    tc.handle = server.play_2d(
                        tc.asset_id,
                        tc.volume,
                        Float32(1.0),
                        Float32(0.0),
                        BUS_VOICE,
                        True,
                        False,
                    )

            # Pop up to 2 frames per tick while keeping SPSC ring fed without overfilling
            var frames_this_tick = 0
            while tc.jitter.primed and frames_this_tick < 2 and live_pcm_available(tc.live_ring_addr) < tc.sample_rate // 4:
                var has_real = tc.jitter.buffered_count() > 0
                if not has_real and tc.jitter.plc_streak >= 6:
                    tc.silence_frames += 1
                    break
                var prev_wc = tc.jitter.wsola_compress_count
                var prev_we = tc.jitter.wsola_expand_count
                var talker_frame_samples = max(1, tc.sample_rate // 50) if tc.sample_rate > 0 else self.frame_samples
                var pcm = tc.jitter.pop_frame(talker_frame_samples)
                tc.wsola_compress_count = tc.jitter.wsola_compress_count
                tc.wsola_expand_count = tc.jitter.wsola_expand_count
                tc.wsola_last_delta_samples = tc.jitter.wsola_last_delta_samples
                self.wsola_compress_total += tc.jitter.wsola_compress_count - prev_wc
                self.wsola_expand_total += tc.jitter.wsola_expand_count - prev_we
                var rms = voice_frame_rms(pcm)
                tc.voice_rms = rms
                if rms > Float32(0.002):
                    tc.speaking = True
                    tc.silence_frames = 0
                else:
                    tc.silence_frames += 1
                    if tc.silence_frames > 4:
                        tc.speaking = False
                self.push_scratch.clear()
                var n = len(pcm)
                for si in range(n):
                    var s = Float32(Int(pcm[si])) / Float32(32768.0)
                    if tc.radio_bandpass:
                        _ = tc.radio_bp.process(s)
                        s = soft_clip_tanh(tc.radio_bp.bp * Float32(1.8)) * Float32(0.85)
                    self.push_scratch.append(s)
                var pushed = live_pcm_push(tc.live_ring_addr, self.push_scratch, n)
                if pushed > 0:
                    tc.frames_pushed += pushed
                    total_pushed += pushed
                frames_this_tick += 1

            if tc.speaking:
                speaking_count += 1

            # Sync 3D position + BVH8 wall occlusion / portal diffraction on AudioServer
            if tc.handle.is_valid() and tc.spatial:
                _ = server.update_emitter(tc.handle, pos, vel, tc.volume, Float32(1.0))
                if tc.enable_occlusion and has_listener and sync_opt:
                    ref sync = sync_opt.value()[unsafe_offset=0]
                    if len(sync.occlusion_bvh) > 0:
                        var vpos = pos
                        var use_vpos = False
                        if len(active_portals) > 0:
                            var pd = evaluate_portal_diffraction(
                                sync.occlusion_bvh[0],
                                sync.material_table,
                                active_portals,
                                listener_pos,
                                pos,
                            )
                            tc.occlusion_gain = pd.diffraction_gain
                            tc.cutoff_hz = pd.diffraction_cutoff_hz
                            tc.obstruction = Float32(1.0) if pd.direct_blocked else Float32(0.0)
                            if pd.portal_index >= 0:
                                vpos = pd.virtual_source_pos
                                use_vpos = True
                        else:
                            var occ = evaluate_emitter_acoustics(
                                sync.occlusion_bvh[0],
                                sync.material_table,
                                listener_pos,
                                pos,
                            )
                            tc.occlusion_gain = occ.occlusion_gain
                            tc.cutoff_hz = occ.occlusion_cutoff_hz
                            tc.obstruction = occ.obstruction_factor
                        _ = server.set_emitter_occlusion(
                            tc.handle, tc.occlusion_gain, tc.cutoff_hz, tc.obstruction, vpos, use_vpos
                        )

        self.active_talkers = speaking_count

        # 3. Smooth BUS_VOICE -> BUS_MUSIC ducking whenever any talker is active
        if self.duck_music_when_speaking:
            var target_g = self.music_duck_gain if speaking_count > 0 else self.music_normal_gain
            var slew = Float32(10.0) if speaking_count > 0 else Float32(3.5)
            var alpha = min(Float32(1.0), step_dt * slew)
            var next_g = self.current_music_gain + (target_g - self.current_music_gain) * alpha
            if abs(next_g - self.current_music_gain) > Float32(1.0e-4):
                self.current_music_gain = next_g
                _ = server.set_bus_gain(BUS_MUSIC, next_g)

        return total_pushed


# ---------------------------------------------------------------------------
# ECS Systems & VoipPlugin
# ---------------------------------------------------------------------------

def voip_startup_system(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    user_data: Int,
):
    _ = res_ptr
    _ = pool_ptr
    _ = cmds_ptr
    _ = user_data
    ref world = world_ptr[unsafe_offset=0]
    _ = world.register_component[VoipTalkerComponent]()


def voip_sync_system(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    user_data: Int,
):
    _ = pool_ptr
    _ = cmds_ptr
    _ = user_data
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var srv_opt = resources.get_ptr_mut[AudioServer]()
    var rt_opt = resources.get_ptr_mut[VoipRuntimeResource]()
    if not srv_opt or not rt_opt:
        return
    var dt = Float32(0.0166667)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    ref rt = rt_opt.value()[unsafe_offset=0]
    ref srv = srv_opt.value()[unsafe_offset=0]
    srv.set_far_end_reference_rate(rt.sample_rate)
    _ = rt.pull_far_end_reference(srv)
    if rt.auto_capture and rt.capture.is_open():
        var local_pos = Vec3()
        var l_mask = world.bit_for[AudioListenerComponent]().union(world.bit_for[GlobalTransform]())
        var l_entities = world.query_entities(l_mask)
        if len(l_entities) > 0:
            var lgt_opt = world.get_ptr[GlobalTransform](l_entities[0])
            if lgt_opt:
                local_pos = lgt_opt.value()[unsafe_offset=0].translation
        _ = rt.capture_and_encode(local_pos)
    var sync_opt = resources.get_ptr_mut[AudioSyncStateResource]()
    _ = rt.sync_talkers(world, srv, dt, sync_opt)


def voip_shutdown_system(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    user_data: Int,
):
    _ = world_ptr
    _ = pool_ptr
    _ = cmds_ptr
    _ = user_data
    ref resources = res_ptr[unsafe_offset=0]
    var rt_opt = resources.get_ptr_mut[VoipRuntimeResource]()
    if rt_opt:
        rt_opt.value()[unsafe_offset=0].capture.close()
        rt_opt.value()[unsafe_offset=0]._drain_retired_rings(force=True)


struct VoipPlugin(EnginePlugin, Copyable, Movable):
    """ECS Plugin registering `VoipTalkerComponent`, `VoipRuntimeResource`, and live spatial
    `BUS_VOICE` streaming into `AudioServer`."""

    var local_talker_id: UInt32
    var sample_rate: Int
    var frame_samples: Int
    var loopback_mic: Bool

    def __init__(
        out self,
        local_talker_id: UInt32 = 1,
        sample_rate: Int = VOIP_WIDEBAND_SAMPLE_RATE,
        frame_samples: Int = VOIP_WIDEBAND_FRAME_SAMPLES,
        loopback_mic: Bool = False,
    ):
        self.local_talker_id = local_talker_id
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.loopback_mic = loopback_mic

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[VoipTalkerComponent]()
        var rt = VoipRuntimeResource(self.local_talker_id, self.sample_rate, self.frame_samples)
        if self.loopback_mic:
            rt.open_loopback_mic()
        app.insert_resource(rt^)
        _ = app.add_system(STAGE_STARTUP, "voip_startup", voip_startup_system)
        _ = app.add_system(STAGE_LAST, "voip_sync", voip_sync_system)
        _ = app.add_system(STAGE_SHUTDOWN, "voip_shutdown", voip_shutdown_system)

"""DAG Agentic Batch Pipeline, Pure-Mojo SHA-256 Cache & Look/Material Presets (`flint.devtools.agent_batch`).

100% Pure Mojo 1.2 (zero OpenSSL/C/Rust dependencies):
  - `sha256_bytes` / `sha256_hex`: Pure-Mojo NIST FIPS 180-4 SHA-256 content hasher.
  - `resolve_look_preset` & `resolve_material_preset`: Declarative zero-overhead shorthands
    (`studio_pbr`, `cinematic_agx`, `night_interior`, `daylight_exterior`, `clay_turntable`,
    `preview_fast` + 12 PBR material presets) cutting AI-agent prompt/JSON tokens.
  - `BatchPipeline` / `BatchStep` / `BatchRunResult`: Topological DAG scheduler with cycle
    detection, `@step_id` / `@step_id.<field>` wiring, `only_if_pass: "@qa"` conditional gates,
    SHA-256 content-addressed caching, and `compact: true` 1-line JSON receipts.
"""
from std.collections import Dict, List
from flint.assets.json_write import json_quote
from flint.core.math import Vec3


# ---------------------------------------------------------------------------
# 1. Pure-Mojo NIST FIPS 180-4 SHA-256
# ---------------------------------------------------------------------------


@always_inline
def _rotr32(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (UInt32(32) - n))


def _sha256_k() -> List[UInt32]:
    var k = List[UInt32](capacity=64)
    k.append(0x428A2F98); k.append(0x71374491); k.append(0xB5C0FBCF); k.append(0xE9B5DBA5)
    k.append(0x3956C25B); k.append(0x59F111F1); k.append(0x923F82A4); k.append(0xAB1C5ED5)
    k.append(0xD807AA98); k.append(0x12835B01); k.append(0x243185BE); k.append(0x550C7DC3)
    k.append(0x72BE5D74); k.append(0x80DEB1FE); k.append(0x9BDC06A7); k.append(0xC19BF174)
    k.append(0xE49B69C1); k.append(0xEFBE4786); k.append(0x0FC19DC6); k.append(0x240CA1CC)
    k.append(0x2DE92C6F); k.append(0x4A7484AA); k.append(0x5CB0A9DC); k.append(0x76F988DA)
    k.append(0x983E5152); k.append(0xA831C66D); k.append(0xB00327C8); k.append(0xBF597FC7)
    k.append(0xC6E00BF3); k.append(0xD5A79147); k.append(0x06CA6351); k.append(0x14292967)
    k.append(0x27B70A85); k.append(0x2E1B2138); k.append(0x4D2C6DFC); k.append(0x53380D13)
    k.append(0x650A7354); k.append(0x766A0ABB); k.append(0x81C2C92E); k.append(0x92722C85)
    k.append(0xA2BFE8A1); k.append(0xA81A664B); k.append(0xC24B8B70); k.append(0xC76C51A3)
    k.append(0xD192E819); k.append(0xD6990624); k.append(0xF40E3585); k.append(0x106AA070)
    k.append(0x19A4C116); k.append(0x1E376C08); k.append(0x2748774C); k.append(0x34B0BCB5)
    k.append(0x391C0CB3); k.append(0x4ED8AA4A); k.append(0x5B9CCA4F); k.append(0x682E6FF3)
    k.append(0x748F82EE); k.append(0x78A5636F); k.append(0x84C87814); k.append(0x8CC70208)
    k.append(0x90BEFFFA); k.append(0xA4506CEB); k.append(0xBEF9A3F7); k.append(0xC67178F2)
    return k^


def sha256_bytes(data: List[UInt8]) -> List[UInt8]:
    """Computes exact NIST FIPS 180-4 SHA-256 digest (32 bytes)."""
    var h0 = UInt32(0x6A09E667)
    var h1 = UInt32(0xBB67AE85)
    var h2 = UInt32(0x3C6EF372)
    var h3 = UInt32(0xA54FF53A)
    var h4 = UInt32(0x510E527F)
    var h5 = UInt32(0x9B05688C)
    var h6 = UInt32(0x1F83D9AB)
    var h7 = UInt32(0x5BE0CD19)

    var k_tbl = _sha256_k()
    var orig_len = len(data)
    var bit_len = UInt64(orig_len) * UInt64(8)

    var msg = data.copy()
    msg.append(UInt8(0x80))
    while (len(msg) % 64) != 56:
        msg.append(UInt8(0))
    for s in range(8):
        var shift = UInt64((7 - s) * 8)
        msg.append(UInt8((bit_len >> shift) & UInt64(0xFF)))

    var w = List[UInt32](length=64, fill=UInt32(0))
    var n_blocks = len(msg) // 64
    for blk in range(n_blocks):
        var base = blk * 64
        for i in range(16):
            var o = base + i * 4
            w[i] = (
                (UInt32(msg[o]) << UInt32(24))
                | (UInt32(msg[o + 1]) << UInt32(16))
                | (UInt32(msg[o + 2]) << UInt32(8))
                | UInt32(msg[o + 3])
            )
        for i in range(16, 64):
            var s0 = _rotr32(w[i - 15], 7) ^ _rotr32(w[i - 15], 18) ^ (w[i - 15] >> UInt32(3))
            var s1 = _rotr32(w[i - 2], 17) ^ _rotr32(w[i - 2], 19) ^ (w[i - 2] >> UInt32(10))
            w[i] = w[i - 16] + s0 + w[i - 7] + s1

        var a = h0; var b = h1; var c = h2; var d = h3
        var e = h4; var f = h5; var g = h6; var h = h7
        for i in range(64):
            var s1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            var ch = (e & f) ^ ((~e) & g)
            var t1 = h + s1 + ch + k_tbl[i] + w[i]
            var s0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            var maj = (a & b) ^ (a & c) ^ (b & c)
            var t2 = s0 + maj
            h = g; g = f; f = e; e = d + t1
            d = c; c = b; b = a; a = t1 + t2
        h0 += a; h1 += b; h2 += c; h3 += d
        h4 += e; h5 += f; h6 += g; h7 += h

    var digest = List[UInt8](capacity=32)
    var hs = List[UInt32](capacity=8)
    hs.append(h0); hs.append(h1); hs.append(h2); hs.append(h3)
    hs.append(h4); hs.append(h5); hs.append(h6); hs.append(h7)
    for i in range(8):
        var v = hs[i]
        digest.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))
        digest.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
        digest.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
        digest.append(UInt8(v & UInt32(0xFF)))
    return digest^


def sha256_hex(text: String) -> String:
    """Computes lowercase 64-char hex SHA-256 digest of a UTF-8 string."""
    var raw = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        raw.append(b)
    var d = sha256_bytes(raw)
    var hex = "0123456789abcdef".as_bytes()
    var out = List[UInt8](capacity=64)
    for i in range(32):
        var b = d[i]
        out.append(hex[Int(b >> UInt8(4))])
        out.append(hex[Int(b & UInt8(0x0F))])
    return String(unsafe_from_utf8=out)


# ---------------------------------------------------------------------------
# 2. Declarative Look Presets & 12 Material Presets (Token-Efficient Shorthands)
# ---------------------------------------------------------------------------


struct LookPreset(Copyable, Movable):
    var name: String
    var tonemap_mode: String
    var exposure: Float32
    var sun_azimuth_deg: Float32
    var sun_elevation_deg: Float32
    var sun_color: Vec3
    var sun_intensity: Float32
    var env_intensity: Float32
    var ao_strength: Float32
    var bloom_intensity: Float32
    var fog_density: Float32
    var ssr_enabled: Bool
    var ssgi_enabled: Bool

    def __init__(out self):
        self.name = "studio_pbr"
        self.tonemap_mode = "agx"
        self.exposure = 1.0
        self.sun_azimuth_deg = 42.0
        self.sun_elevation_deg = 38.0
        self.sun_color = Vec3(1.0, 0.96, 0.90)
        self.sun_intensity = 5.0
        self.env_intensity = 1.0
        self.ao_strength = 0.65
        self.bloom_intensity = 0.08
        self.fog_density = 0.0
        self.ssr_enabled = True
        self.ssgi_enabled = False


def resolve_look_preset(name: String) -> LookPreset:
    """Expands declarative `look_preset` shorthands with zero runtime render-loop cost."""
    var p = LookPreset()
    p.name = name
    if name == "cinematic_agx":
        p.tonemap_mode = "agx"
        p.exposure = 1.18
        p.sun_azimuth_deg = 48.0
        p.sun_elevation_deg = 24.0
        p.sun_color = Vec3(1.0, 0.82, 0.56)
        p.sun_intensity = 8.5
        p.env_intensity = 1.1
        p.ao_strength = 0.85
        p.bloom_intensity = 0.14
        p.fog_density = 0.0028
        p.ssr_enabled = True
        p.ssgi_enabled = True
    elif name == "night_interior":
        p.tonemap_mode = "agx"
        p.exposure = 1.35
        p.sun_azimuth_deg = 120.0
        p.sun_elevation_deg = 12.0
        p.sun_color = Vec3(0.42, 0.54, 0.82)
        p.sun_intensity = 1.2
        p.env_intensity = 0.35
        p.ao_strength = 0.95
        p.bloom_intensity = 0.22
        p.fog_density = 0.0045
        p.ssr_enabled = True
        p.ssgi_enabled = True
    elif name == "daylight_exterior":
        p.tonemap_mode = "aces"
        p.exposure = 1.05
        p.sun_azimuth_deg = 35.0
        p.sun_elevation_deg = 48.0
        p.sun_color = Vec3(1.0, 0.95, 0.86)
        p.sun_intensity = 10.5
        p.env_intensity = 1.25
        p.ao_strength = 0.55
        p.bloom_intensity = 0.06
        p.fog_density = 0.0014
        p.ssr_enabled = True
        p.ssgi_enabled = False
    elif name == "clay_turntable":
        p.tonemap_mode = "aces"
        p.exposure = 1.0
        p.sun_azimuth_deg = 38.0
        p.sun_elevation_deg = 44.0
        p.sun_color = Vec3(0.98, 0.98, 1.0)
        p.sun_intensity = 4.2
        p.env_intensity = 0.95
        p.ao_strength = 1.0
        p.bloom_intensity = 0.0
        p.fog_density = 0.0
        p.ssr_enabled = False
        p.ssgi_enabled = False
    elif name == "preview_fast":
        p.tonemap_mode = "aces"
        p.exposure = 1.0
        p.sun_azimuth_deg = 40.0
        p.sun_elevation_deg = 45.0
        p.sun_color = Vec3(1.0, 0.98, 0.95)
        p.sun_intensity = 4.5
        p.env_intensity = 0.85
        p.ao_strength = 0.0
        p.bloom_intensity = 0.0
        p.fog_density = 0.0
        p.ssr_enabled = False
        p.ssgi_enabled = False
    return p^


struct MaterialPreset(Copyable, Movable):
    var name: String
    var base_color: Vec3
    var metallic: Float32
    var roughness: Float32
    var clearcoat: Float32
    var opacity: Float32
    var wetness: Float32
    var wear: Float32

    def __init__(out self):
        self.name = "standard"
        self.base_color = Vec3(0.72, 0.72, 0.72)
        self.metallic = 0.0
        self.roughness = 0.55
        self.clearcoat = 0.0
        self.opacity = 1.0
        self.wetness = 0.0
        self.wear = 0.0


def resolve_material_preset(name: String) -> MaterialPreset:
    """Expands the 12 FormFrame-style material preset shorthands to Flint PBR parameters."""
    var m = MaterialPreset()
    m.name = name
    if name == "concrete_dry":
        m.base_color = Vec3(0.54, 0.53, 0.50); m.roughness = 0.88; m.wear = 0.25
    elif name == "concrete_wet":
        m.base_color = Vec3(0.32, 0.33, 0.34); m.roughness = 0.24; m.clearcoat = 0.65; m.wetness = 0.85
    elif name == "weathered_plaster":
        m.base_color = Vec3(0.76, 0.70, 0.58); m.roughness = 0.84; m.wear = 0.45
    elif name == "plaster_clean":
        m.base_color = Vec3(0.88, 0.85, 0.79); m.roughness = 0.72; m.wear = 0.05
    elif name == "brushed_steel":
        m.base_color = Vec3(0.78, 0.80, 0.83); m.metallic = 0.94; m.roughness = 0.28
    elif name == "painted_steel":
        m.base_color = Vec3(0.24, 0.34, 0.44); m.metallic = 0.35; m.roughness = 0.38; m.clearcoat = 0.35; m.wear = 0.20
    elif name == "warm_wood":
        m.base_color = Vec3(0.52, 0.34, 0.20); m.roughness = 0.62; m.wear = 0.15
    elif name == "dark_wood":
        m.base_color = Vec3(0.22, 0.15, 0.10); m.roughness = 0.70; m.wear = 0.25
    elif name == "clear_glass":
        m.base_color = Vec3(0.92, 0.96, 0.98); m.roughness = 0.04; m.clearcoat = 1.0; m.opacity = 0.22
    elif name == "frosted_glass":
        m.base_color = Vec3(0.88, 0.92, 0.95); m.roughness = 0.36; m.opacity = 0.48
    elif name == "mirror":
        m.base_color = Vec3(0.95, 0.96, 0.97); m.metallic = 1.0; m.roughness = 0.02
    elif name == "matte_fabric":
        m.base_color = Vec3(0.46, 0.42, 0.38); m.roughness = 0.94
    return m^


# ---------------------------------------------------------------------------
# 3. DAG Agentic Batch Pipeline with `@step_id`, `only_if_pass` & SHA-256 Cache
# ---------------------------------------------------------------------------


struct BatchStep(Copyable, Movable):
    var id: String
    var op: String
    var payload: String
    var depends_on: List[String]
    var only_if_pass: String

    def __init__(
        out self,
        id: String,
        op: String,
        payload: String = "",
        only_if_pass: String = "",
    ):
        self.id = id
        self.op = op
        self.payload = payload
        self.depends_on = List[String]()
        self.only_if_pass = only_if_pass

    def require(mut self, step_id: String):
        self.depends_on.append(step_id)


struct StepReceipt(Copyable, Movable):
    var id: String
    var op: String
    var status: String  # "ok" | "cached" | "skipped" | "failed"
    var sha256: String
    var output: String
    var level: Int

    def __init__(out self):
        self.id = ""
        self.op = ""
        self.status = "ok"
        self.sha256 = ""
        self.output = ""
        self.level = 0


struct BatchRunResult(Copyable, Movable):
    var ok: Bool
    var cycle_detected: Bool
    var receipts: List[StepReceipt]
    var levels: Int
    var cache_hits: Int
    var skipped_steps: Int

    def __init__(out self):
        self.ok = True
        self.cycle_detected = False
        self.receipts = List[StepReceipt]()
        self.levels = 0
        self.cache_hits = 0
        self.skipped_steps = 0

    def to_json(self, compact: Bool = True) -> String:
        if compact and self.ok and not self.cycle_detected:
            return (
                "{\"ok\":true,\"steps\":"
                + String(len(self.receipts))
                + ",\"levels\":"
                + String(self.levels)
                + ",\"cache_hits\":"
                + String(self.cache_hits)
                + ",\"skipped\":"
                + String(self.skipped_steps)
                + "}"
            )
        var s = (
            "{\"ok\":"
            + ("true" if self.ok else "false")
            + ",\"cycle\":"
            + ("true" if self.cycle_detected else "false")
            + ",\"levels\":"
            + String(self.levels)
            + ",\"cache_hits\":"
            + String(self.cache_hits)
            + ",\"skipped\":"
            + String(self.skipped_steps)
            + ",\"receipts\":["
        )
        for i in range(len(self.receipts)):
            if i > 0:
                s += ","
            ref r = self.receipts[i]
            s += (
                "{\"id\":"
                + json_quote(r.id)
                + ",\"op\":"
                + json_quote(r.op)
                + ",\"status\":"
                + json_quote(r.status)
                + ",\"level\":"
                + String(r.level)
                + ",\"sha256\":"
                + json_quote(r.sha256)
                + ",\"out\":"
                + json_quote(r.output)
                + "}"
            )
        s += "]}"
        return s^


def _strip_at(ref_str: String) -> String:
    var b = ref_str.as_bytes()
    if len(b) > 0 and b[0] == UInt8(64):  # '@'
        var sub = List[UInt8](capacity=len(b) - 1)
        for i in range(1, len(b)):
            sub.append(b[i])
        return String(unsafe_from_utf8=sub)
    return ref_str


def _replace_all(src: String, needle: String, repl: String) -> String:
    var sb = src.as_bytes()
    var nb = needle.as_bytes()
    var rb = repl.as_bytes()
    var sn = len(sb)
    var nn = len(nb)
    if nn == 0 or nn > sn:
        return src
    var out = List[UInt8](capacity=sn)
    var i = 0
    while i < sn:
        var match_ok = False
        if i + nn <= sn:
            match_ok = True
            for k in range(nn):
                if sb[i + k] != nb[k]:
                    match_ok = False
                    break
        if match_ok:
            for k in range(len(rb)):
                out.append(rb[k])
            i += nn
        else:
            out.append(sb[i])
            i += 1
    return String(unsafe_from_utf8=out)


struct BatchPipeline(Copyable, Movable):
    """DAG-parallel agentic batch runner with `@step_id` resolution, `only_if_pass` QA gating,
    and SHA-256 content-addressed caching."""

    var steps: List[BatchStep]
    var cache: Dict[String, String]

    def __init__(out self):
        self.steps = List[BatchStep]()
        self.cache = Dict[String, String]()

    def add(mut self, var step: BatchStep):
        self.steps.append(step^)

    def _find_step_index(self, id: String) -> Int:
        for i in range(len(self.steps)):
            if self.steps[i].id == id:
                return i
        return -1

    def topological_levels(self) -> Tuple[List[List[Int]], Bool]:
        """Groups DAG steps into parallelizable execution waves; returns `(levels, has_cycle)`."""
        var n = len(self.steps)
        var indeg = List[Int](length=n, fill=0)
        var edges = List[List[Int]](capacity=n)
        for _ in range(n):
            edges.append(List[Int]())

        for i in range(n):
            var seen_deps = List[Int]()
            for d in range(len(self.steps[i].depends_on)):
                var dep_id = _strip_at(self.steps[i].depends_on[d])
                var di = self._find_step_index(dep_id)
                if di >= 0 and di != i:
                    var dup = False
                    for s in range(len(seen_deps)):
                        if seen_deps[s] == di:
                            dup = True
                            break
                    if not dup:
                        seen_deps.append(di)
                        edges[di].append(i)
                        indeg[i] += 1
            if self.steps[i].only_if_pass.byte_length() > 0:
                var gi = self._find_step_index(_strip_at(self.steps[i].only_if_pass))
                if gi >= 0 and gi != i:
                    var dup = False
                    for s in range(len(seen_deps)):
                        if seen_deps[s] == gi:
                            dup = True
                            break
                    if not dup:
                        seen_deps.append(gi)
                        edges[gi].append(i)
                        indeg[i] += 1

        var levels = List[List[Int]]()
        var done = List[Bool](length=n, fill=False)
        var scheduled = 0
        while scheduled < n:
            var wave = List[Int]()
            for i in range(n):
                if not done[i] and indeg[i] == 0:
                    wave.append(i)
            if len(wave) == 0:
                return (levels^, True)
            for wi in range(len(wave)):
                var u = wave[wi]
                done[u] = True
                scheduled += 1
                for ei in range(len(edges[u])):
                    indeg[edges[u][ei]] -= 1
            levels.append(wave^)
        return (levels^, False)

    def run(
        mut self,
        executor: def(String, String) thin -> Tuple[Bool, String],
    ) -> BatchRunResult:
        """Executes the DAG wave-by-wave, substituting `@step_id` outputs, enforcing
        `only_if_pass` QA gates, and reusing SHA-256 cached results."""
        var res = BatchRunResult()
        var topo = self.topological_levels()
        if topo[1]:
            res.ok = False
            res.cycle_detected = True
            return res^

        var n = len(self.steps)
        res.levels = len(topo[0])
        var outputs = List[String](length=n, fill=String(""))
        var passed = List[Bool](length=n, fill=False)
        var hashes = List[String](length=n, fill=String(""))

        for lv in range(len(topo[0])):
            for wi in range(len(topo[0][lv])):
                var idx = topo[0][lv][wi]
                var step = self.steps[idx].copy()
                var rec = StepReceipt()
                rec.id = step.id
                rec.op = step.op
                rec.level = lv

                # Check `only_if_pass` gate
                if step.only_if_pass.byte_length() > 0:
                    var gi = self._find_step_index(_strip_at(step.only_if_pass))
                    if gi < 0 or not passed[gi]:
                        rec.status = "skipped"
                        rec.output = "gate_not_passed:" + step.only_if_pass
                        res.skipped_steps += 1
                        res.receipts.append(rec^)
                        continue

                # Substitute `@dep_id` tokens in payload and fold upstream hashes
                var resolved = step.payload
                var hash_input = step.op + "|" + resolved
                for d in range(len(step.depends_on)):
                    var dep_name = _strip_at(step.depends_on[d])
                    var di = self._find_step_index(dep_name)
                    if di >= 0:
                        resolved = _replace_all(resolved, "@" + dep_name, outputs[di])
                        hash_input += "|" + dep_name + "=" + hashes[di]
                if step.only_if_pass.byte_length() > 0:
                    var gname = _strip_at(step.only_if_pass)
                    var gi = self._find_step_index(gname)
                    if gi >= 0:
                        resolved = _replace_all(resolved, "@" + gname, outputs[gi])
                        hash_input += "|gate=" + hashes[gi]

                var digest = sha256_hex(hash_input)
                rec.sha256 = digest
                hashes[idx] = digest

                # Content-addressed SHA-256 cache lookup
                if digest in self.cache:
                    var cached_out = self.cache.get(digest, "")
                    rec.status = "cached"
                    rec.output = cached_out
                    outputs[idx] = cached_out
                    passed[idx] = True
                    res.cache_hits += 1
                    res.receipts.append(rec^)
                    continue

                var exec_out = executor(step.op, resolved)
                passed[idx] = exec_out[0]
                outputs[idx] = exec_out[1]
                rec.output = exec_out[1]
                if exec_out[0]:
                    rec.status = "ok"
                    self.cache[digest] = exec_out[1]
                else:
                    rec.status = "failed"
                    res.ok = False
                res.receipts.append(rec^)

        return res^

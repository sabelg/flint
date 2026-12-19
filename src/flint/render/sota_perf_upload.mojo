"""Area F round 2: scene-upload instrumentation and the parallel upload prepass.

`SotaUploadStats` accumulates wall-clock time per upload phase (`upload_native_model` and `add_mesh`
hooks in `aaa_renderer.mojo`, marked `# --- sota:perf hook ---`), so the bench lab and tests can
report where a scene load goes.

`sota_prepare_model` is the parallel prepass: every texture's BC7/BC5 mip chain and every mesh's
cluster DAG is built on a `JobPool` before `upload_native_model` walks the meshes. The serial walk
then only does the order-dependent work (bindless slots, materials, pool append, BLAS) and consumes
the prepared results, so slots, materials and pool contents are bit-identical to the serial path.
cvar `r.sota_perf.parallel_upload` (`FLINT_SOTA_PARALLEL_UPLOAD=0` restores the serial walk).
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from flint.core.detsort import stable_order
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.assets.meshlet import (
    clusterize_triangles,
    weld_positions,
)
from flint.assets.bc_compress import (
    downsample_argb_2x,
    downsample_normals_2x,
    encode_bc5_normals,
    encode_bc5_normals_rgba8,
    encode_bc7_rgba,
)
from flint.platform.os import env_now, get_time
from flint.render.sota_geometry_cluster_dag import ClusterDag
from flint.render.sota_geometry_dag_cache import DagCacheStats, build_cluster_dag_cached


struct SotaUploadStats(Copyable, Movable):
    var prepare_s: Float64  # parallel prepass (texture encodes + DAG builds), wall time
    var tex_cpu_s: Float64  # downsample + BC7/BC5 encode (all mips) done in the serial walk
    var tex_gpu_s: Float64  # staging copy + command record + submit/wait + descriptor writes
    var textures: Int
    var mesh_cook_s: Float64  # meshlets / QEM LODs / cluster DAG into the CPU pool
    var dag_build_s: Float64  # part of mesh_cook_s: cluster DAG build in the serial walk
    var mesh_copy_s: Float64  # pool -> host-visible buffer memcpy (+ buffer growth)
    var blas_s: Float64  # BLAS record + build + submit/wait
    var meshes: Int
    var blas_builds: Int
    var submits: Int  # queue submissions made by the upload path
    var prepared_jobs: Int
    var prepared_workers: Int
    var dag_cache_hits: Int

    def __init__(out self):
        self.prepare_s = 0.0
        self.tex_cpu_s = 0.0
        self.tex_gpu_s = 0.0
        self.textures = 0
        self.mesh_cook_s = 0.0
        self.dag_build_s = 0.0
        self.mesh_copy_s = 0.0
        self.blas_s = 0.0
        self.meshes = 0
        self.blas_builds = 0
        self.submits = 0
        self.prepared_jobs = 0
        self.prepared_workers = 0
        self.dag_cache_hits = 0

    def summary(self) -> String:
        return (
            "prepass " + _f(self.prepare_s) + " s (" + String(self.prepared_jobs) + " jobs on "
            + String(self.prepared_workers) + " workers, " + String(self.dag_cache_hits) + " DAG cache hits), tex cpu "
            + _f(self.tex_cpu_s) + " s, tex gpu " + _f(self.tex_gpu_s) + " s (" + String(self.textures)
            + " tex), mesh cook " + _f(self.mesh_cook_s) + " s (dag " + _f(self.dag_build_s) + " s), copy "
            + _f(self.mesh_copy_s) + " s, blas " + _f(self.blas_s) + " s (" + String(self.meshes) + " meshes, "
            + String(self.blas_builds) + " BLAS, " + String(self.submits) + " submits)"
        )


def _f(x: Float64) -> String:
    var r = Float64(Int(x * 1000.0 + 0.5)) / 1000.0
    return String(r)


def sota_now() -> Float64:
    return get_time()


# ---------------------------------------------------------------------------------------------
# Parallel upload prepass
# ---------------------------------------------------------------------------------------------
comptime SOTA_PREP_ALBEDO = 0  # BC7 sRGB
comptime SOTA_PREP_NORMAL = 1  # BC5 tangent normals
comptime SOTA_PREP_ORM = 2  # BC7 UNORM, AO forced to 255 when 0
comptime SOTA_PREP_DAG = 3
comptime SOTA_PREP_SORT = 4  # `_spatial_sort_triangles_sah` of a DAG mesh (the vertex-pack order)


struct SotaPreparedTexture(Copyable, Movable):
    var ready: Bool
    var srgb: Bool
    var bc5: Bool
    var blobs: List[List[UInt8]]
    var widths: List[Int]
    var heights: List[Int]

    def __init__(out self):
        self.ready = False
        self.srgb = False
        self.bc5 = False
        self.blobs = List[List[UInt8]]()
        self.widths = List[Int]()
        self.heights = List[Int]()


def sota_mip_count(width: Int, height: Int, generate_mips: Bool) -> Int:
    """Same rule as `upload_bc7_texture` / `upload_bc5_normal_texture`."""
    var mips = 1
    if generate_mips:
        var d = min(width, height)
        while d > 4 and mips < 8:
            d >>= 1
            mips += 1
    return mips


def sota_encode_bc7_chain(
    pixels_argb: List[UInt32],
    width: Int,
    height: Int,
    srgb: Bool,
    fast_mode6_only: Bool = True,
) -> SotaPreparedTexture:
    """The CPU half of `upload_bc7_texture(generate_mips=True)`: fast SIMD8 Mode-6 BC7 by default for live upload."""
    var out = SotaPreparedTexture()
    out.srgb = srgb
    var mips = sota_mip_count(width, height, True)
    var eff_multi = not fast_mode6_only
    out.blobs.append(encode_bc7_rgba(pixels_argb, width, height, multi_mode=eff_multi, fast_mode6_only=fast_mode6_only))
    out.widths.append(width)
    out.heights.append(height)
    if mips > 1:
        var ds0 = downsample_argb_2x(pixels_argb, width, height)
        var cur_px = List[UInt32]()
        swap(cur_px, ds0[0])
        var cw = ds0[1]
        var ch = ds0[2]
        for m in range(1, mips):
            out.blobs.append(encode_bc7_rgba(cur_px, cw, ch, multi_mode=eff_multi, fast_mode6_only=fast_mode6_only))
            out.widths.append(cw)
            out.heights.append(ch)
            if m + 1 < mips:
                var ds = downsample_argb_2x(cur_px, cw, ch)
                swap(cur_px, ds[0])
                cw = ds[1]
                ch = ds[2]
    out.ready = True
    return out^


def sota_encode_bc5_chain(normals: List[Vec3], width: Int, height: Int) -> SotaPreparedTexture:
    """The CPU half of `upload_bc5_normal_texture(generate_mips=True)`."""
    var out = SotaPreparedTexture()
    out.bc5 = True
    var mips = sota_mip_count(width, height, True)
    out.blobs.append(encode_bc5_normals(normals, width, height))
    out.widths.append(width)
    out.heights.append(height)
    if mips > 1:
        var ds0 = downsample_normals_2x(normals, width, height)
        var cur_n = List[Vec3]()
        swap(cur_n, ds0[0])
        var cw = ds0[1]
        var ch = ds0[2]
        for m in range(1, mips):
            out.blobs.append(encode_bc5_normals(cur_n, cw, ch))
            out.widths.append(cw)
            out.heights.append(ch)
            if m + 1 < mips:
                var ds = downsample_normals_2x(cur_n, cw, ch)
                swap(cur_n, ds[0])
                cw = ds[1]
                ch = ds[2]
    out.ready = True
    return out^


def sota_encode_bc5_chain_argb(pixels_argb: List[UInt32], width: Int, height: Int) -> SotaPreparedTexture:
    """Direct zero-sqrt BC5 mip chain encoding tangent (Nx, Ny) straight from `0xAARRGGBB` R & G channels."""
    var out = SotaPreparedTexture()
    out.bc5 = True
    var mips = sota_mip_count(width, height, True)
    out.blobs = encode_bc5_normals_rgba8(pixels_argb, width, height, mips)
    var cw = width
    var ch = height
    for _ in range(len(out.blobs)):
        out.widths.append(cw)
        out.heights.append(ch)
        cw = max(1, cw >> 1)
        ch = max(1, ch >> 1)
    out.ready = len(out.blobs) > 0
    return out^


def _cap_argb(tx: NativeTexture, cap_dim: Int) -> Tuple[List[UInt32], Int, Int]:
    var ds0 = downsample_argb_2x(tx.pixels, tx.width, tx.height)
    var cur_px = List[UInt32]()
    swap(cur_px, ds0[0])
    var cw = ds0[1]
    var ch = ds0[2]
    while (cw > cap_dim or ch > cap_dim) and cw >= 8 and ch >= 8:
        var ds = downsample_argb_2x(cur_px, cw, ch)
        swap(cur_px, ds[0])
        cw = ds[1]
        ch = ds[2]
    return (cur_px^, cw, ch)


def _fix_orm_ao(pixels: List[UInt32]) -> List[UInt32]:
    var n = len(pixels)
    var orm_px = List[UInt32](length=n, fill=0)
    var src_p = pixels.unsafe_ptr()
    var dst_p = orm_px.unsafe_ptr()
    for i in range(n):
        var p = src_p[unsafe_offset=i]
        var r_ao = (p >> 16) & 0xFF
        var use_ao = UInt32(255) if r_ao == 0 else r_ao
        dst_p[unsafe_offset=i] = UInt32(0xFF000000) | (use_ao << 16) | (p & 0x0000FFFF)
    _ = len(pixels)
    return orm_px^


def sota_prepare_texture(
    tx: NativeTexture,
    role: Int,
    cap_dim: Int,
    fast_mode6_only: Bool = True,
) -> SotaPreparedTexture:
    """Exactly the per-role pre-processing of `upload_native_model`, then the encode chain.
    Short-circuits immediately when `tx.has_gpu_mips()` is True (pre-compressed KTX2/BCn payload)."""
    if tx.has_gpu_mips():
        return SotaPreparedTexture()
    if tx.width <= 0 or tx.height <= 0 or len(tx.pixels) < tx.width * tx.height:
        return SotaPreparedTexture()
    var needs_cap = (tx.width > cap_dim or tx.height > cap_dim) and tx.width >= 8 and tx.height >= 8
    if not needs_cap:
        if role == SOTA_PREP_ALBEDO:
            return sota_encode_bc7_chain(tx.pixels, tx.width, tx.height, True, fast_mode6_only)
        if role == SOTA_PREP_NORMAL:
            return sota_encode_bc5_chain_argb(tx.pixels, tx.width, tx.height)
        var orm_px = _fix_orm_ao(tx.pixels)
        return sota_encode_bc7_chain(orm_px, tx.width, tx.height, False, fast_mode6_only)
    var c = _cap_argb(tx, cap_dim)
    var w = c[1]
    var h = c[2]
    if role == SOTA_PREP_ALBEDO:
        return sota_encode_bc7_chain(c[0], w, h, True, fast_mode6_only)
    if role == SOTA_PREP_NORMAL:
        return sota_encode_bc5_chain_argb(c[0], w, h)
    var orm_px = _fix_orm_ao(c[0])
    return sota_encode_bc7_chain(orm_px, w, h, False, fast_mode6_only)


struct SotaPreparedModel(Movable):
    """Prepass results for one `upload_native_model` call (cleared when it returns)."""
    var active: Bool
    var albedo: List[SotaPreparedTexture]
    var normal: List[SotaPreparedTexture]
    var orm: List[SotaPreparedTexture]
    var dags: List[ClusterDag]
    var dag_ready: List[Bool]
    var sorted: List[List[Int]]  # SOTA_PREP_SORT
    var sorted_ready: List[Bool]
    var current_mesh: Int  # mesh index `upload_native_model` is cooking (-1 outside it)
    var prepare_s: Float64
    var jobs: Int
    var workers: Int

    def __init__(out self):
        self.active = False
        self.albedo = List[SotaPreparedTexture]()
        self.normal = List[SotaPreparedTexture]()
        self.orm = List[SotaPreparedTexture]()
        self.dags = List[ClusterDag]()
        self.dag_ready = List[Bool]()
        self.sorted = List[List[Int]]()
        self.sorted_ready = List[Bool]()
        self.current_mesh = -1
        self.prepare_s = 0.0
        self.jobs = 0
        self.workers = 0

    def clear(mut self):
        self.active = False
        self.albedo = List[SotaPreparedTexture]()
        self.normal = List[SotaPreparedTexture]()
        self.orm = List[SotaPreparedTexture]()
        self.dags = List[ClusterDag]()
        self.dag_ready = List[Bool]()
        self.sorted = List[List[Int]]()
        self.sorted_ready = List[Bool]()
        self.current_mesh = -1

    def has_sorted(self, m: Int) -> Bool:
        return self.active and m >= 0 and m < len(self.sorted_ready) and self.sorted_ready[m]

    def take_sorted(mut self, m: Int) -> List[Int]:
        self.sorted_ready[m] = False
        var r = self.sorted[m].copy()
        self.sorted[m] = List[Int]()
        return r^

    def has_texture(self, role: Int, t: Int) -> Bool:
        if not self.active or t < 0:
            return False
        if role == SOTA_PREP_ALBEDO:
            return t < len(self.albedo) and self.albedo[t].ready
        if role == SOTA_PREP_NORMAL:
            return t < len(self.normal) and self.normal[t].ready
        return t < len(self.orm) and self.orm[t].ready

    def take_texture(mut self, role: Int, t: Int) -> SotaPreparedTexture:
        var r: SotaPreparedTexture
        if role == SOTA_PREP_ALBEDO:
            r = self.albedo[t].copy()
            self.albedo[t] = SotaPreparedTexture()
        elif role == SOTA_PREP_NORMAL:
            r = self.normal[t].copy()
            self.normal[t] = SotaPreparedTexture()
        else:
            r = self.orm[t].copy()
            self.orm[t] = SotaPreparedTexture()
        return r^

    def has_dag(self, m: Int) -> Bool:
        return self.active and m >= 0 and m < len(self.dag_ready) and self.dag_ready[m]

    def take_dag(mut self, m: Int) -> ClusterDag:
        self.dag_ready[m] = False
        var d = self.dags.pop(m)
        self.dags.insert(m, ClusterDag())
        return d^


struct _PrepCtx(Movable):
    var model: Int  # NativeModel
    var kinds: Int  # List[Int]
    var items: Int  # List[Int]
    var prep: Int  # SotaPreparedModel
    var hits: Int  # List[Int] per job: DAG .flpk cache hits
    var cap_dim: Int
    var cache_dir: Int  # String
    var mt_pool: Int  # JobPool for the single largest DAG build (0: none)
    var mt_mesh: Int
    var fast_mode6_only: Bool

    def __init__(out self):
        self.model = 0
        self.kinds = 0
        self.items = 0
        self.prep = 0
        self.hits = 0
        self.cap_dim = 1024
        self.cache_dir = 0
        self.mt_pool = 0
        self.mt_mesh = -1
        self.fast_mode6_only = True


def _clusterize_indices_flat(mesh: NativeMesh) -> List[Int]:
    var vc = mesh.vertex_count()
    if vc <= 0 or len(mesh.indices) < 3:
        return List[Int]()
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=vc, fill=0)
    var stamp_base = 0
    var clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, stamp_base)
    var flat = List[Int](capacity=len(mesh.indices))
    for ci in range(len(clusters)):
        for v in clusters[ci]:
            flat.append(v)
    return flat^


def _prep_worker(ctx_addr: Int, job: Int):
    var c = Pointer[_PrepCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var model = Pointer[NativeModel, ImmutAnyOrigin](unsafe_from_address=c[].model)
    var kinds = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c[].kinds)
    var items = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c[].items)
    var prep = Pointer[SotaPreparedModel, MutAnyOrigin](unsafe_from_address=c[].prep)
    var hits = Pointer[List[Int], MutAnyOrigin](unsafe_from_address=c[].hits)
    var cache_dir = Pointer[String, ImmutAnyOrigin](unsafe_from_address=c[].cache_dir)
    var k = kinds[][job]
    var i = items[][job]
    if k == SOTA_PREP_DAG:
        var st = DagCacheStats()
        var dag: ClusterDag
        if i == c[].mt_mesh and c[].mt_pool != 0:
            # the critical path: the largest mesh also spreads its group simplification over a second pool
            dag = build_cluster_dag_cached(
                model[].meshes[i], cache_dir[], Pointer[JobPool, MutAnyOrigin](unsafe_from_address=c[].mt_pool)[], st
            )
        else:
            var serial = JobPool()  # no workers: the build runs on this worker thread (bit-identical to MT)
            dag = build_cluster_dag_cached(model[].meshes[i], cache_dir[], serial, st)
        prep[].dags[i] = dag^
        prep[].dag_ready[i] = True
        hits[][job] = st.hits
        return
    if k == SOTA_PREP_SORT:
        prep[].sorted[i] = _clusterize_indices_flat(model[].meshes[i])
        prep[].sorted_ready[i] = True
        return
    var t = sota_prepare_texture(model[].textures[i], k, c[].cap_dim, c[].fast_mode6_only)
    if k == SOTA_PREP_ALBEDO:
        prep[].albedo[i] = t^
    elif k == SOTA_PREP_NORMAL:
        prep[].normal[i] = t^
    else:
        prep[].orm[i] = t^


def sota_upload_worker_count() -> Int:
    """`FLINT_SOTA_UPLOAD_THREADS` (0 = serial prepass), else every online core but one: the upload is a
    one-off burst, and `default_worker_count` assumes SMT siblings (it gives 9 workers on a 20-core GB10)."""
    var e = env_now("FLINT_SOTA_UPLOAD_THREADS")
    if e.byte_length() > 0:
        try:
            return max(0, min(31, Int(e)))
        except:
            pass
    var logical = Int(external_call["sysconf", Int64](Int32(84)))  # _SC_NPROCESSORS_ONLN
    return max(0, min(31, logical - 1))


def sota_upload_parallel_enabled() -> Bool:
    """cvar `r.sota_perf.parallel_upload` (`FLINT_SOTA_PARALLEL_UPLOAD=0` turns the prepass off)."""
    return env_now("FLINT_SOTA_PARALLEL_UPLOAD") != "0"


def sota_prepare_model(
    model: NativeModel,
    mut prep: SotaPreparedModel,
    mut pool: JobPool,
    want_albedo: List[Bool],
    want_normal: List[Bool],
    want_orm: List[Bool],
    want_dag: List[Bool],
    cap_dim: Int,
    cache_dir: String,
    mt_pool_addr: Int = 0,
    fast_mode6_only: Bool = True,
) -> Int:
    """Runs every wanted texture encode and DAG build on `pool`, largest first. Returns the DAG cache hits."""
    var t0 = get_time()
    var n_tex = len(model.textures)
    var n_mesh = len(model.meshes)
    prep.clear()
    prep.albedo = List[SotaPreparedTexture](length=n_tex, fill=SotaPreparedTexture())
    prep.normal = List[SotaPreparedTexture](length=n_tex, fill=SotaPreparedTexture())
    prep.orm = List[SotaPreparedTexture](length=n_tex, fill=SotaPreparedTexture())
    for _ in range(n_mesh):
        prep.dags.append(ClusterDag())
    prep.dag_ready = List[Bool](length=n_mesh, fill=False)
    prep.sorted = List[List[Int]](length=n_mesh, fill=List[Int]())
    prep.sorted_ready = List[Bool](length=n_mesh, fill=False)
    var kinds = List[Int]()
    var items = List[Int]()
    var cost = List[Int]()
    for t in range(n_tex):
        var px = model.textures[t].width * model.textures[t].height
        if t < len(want_albedo) and want_albedo[t]:
            kinds.append(SOTA_PREP_ALBEDO)
            items.append(t)
            cost.append(px)
        if t < len(want_normal) and want_normal[t]:
            kinds.append(SOTA_PREP_NORMAL)
            items.append(t)
            cost.append(px)
        if t < len(want_orm) and want_orm[t]:
            kinds.append(SOTA_PREP_ORM)
            items.append(t)
            cost.append(px)
    for m in range(n_mesh):
        if m < len(want_dag) and want_dag[m]:
            # DAG build ~1.8 us per triangle vs ~0.09 us per source texel (Forest): rough common unit
            kinds.append(SOTA_PREP_DAG)
            items.append(m)
            cost.append(len(model.meshes[m].indices) * 7)
            kinds.append(SOTA_PREP_SORT)
            items.append(m)
            cost.append(len(model.meshes[m].indices))
    # largest first: the pool hands jobs out in index order, so the long DAG builds start at once
    var neg = List[Int](capacity=len(cost))
    for c in cost:
        neg.append(-c)
    var order = stable_order(neg)
    var k2 = List[Int](capacity=len(order))
    var i2 = List[Int](capacity=len(order))
    for o in order:
        k2.append(kinds[o])
        i2.append(items[o])
    var hits = List[Int](length=len(k2), fill=0)
    var cdir = cache_dir
    var ctx = _PrepCtx()
    ctx.model = Int(Pointer(to=model))
    ctx.kinds = Int(Pointer(to=k2))
    ctx.items = Int(Pointer(to=i2))
    ctx.prep = Int(Pointer(to=prep))
    ctx.hits = Int(Pointer(to=hits))
    ctx.cap_dim = cap_dim
    ctx.cache_dir = Int(Pointer(to=cdir))
    ctx.mt_pool = mt_pool_addr
    ctx.fast_mode6_only = fast_mode6_only
    for j in range(len(k2)):
        if k2[j] == SOTA_PREP_DAG:  # largest DAG job (jobs are sorted by cost)
            ctx.mt_mesh = i2[j]
            break
    if len(k2) > 0:
        if pool.ready():
            run_parallel_ctx(pool, len(k2), ctx, _prep_worker)
        else:
            for j in range(len(k2)):
                _prep_worker(Int(Pointer(to=ctx)), j)
    # keep everything the workers read through raw addresses alive past the barrier (ASAP destructors)
    _ = len(k2)
    _ = len(i2)
    _ = cdir.byte_length()
    var n_hits = 0
    for h in hits:
        n_hits += h
    prep.active = True
    prep.jobs = len(k2)
    prep.workers = pool.workers
    prep.prepare_s = get_time() - t0
    return n_hits

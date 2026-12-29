"""Multi-root Workspace-Relative SigLIP Asset Index for Flint Studio (`flint.studio.asset_index`, `#090`).

Wraps `flint.ml.siglip.search.AssetIndex` with multi-root scanning (`update_roots` /
`update_asset_index_roots`) that keys every entry by its workspace-relative path (for example
`.flint/gen/hero.glb`, `creative/runs/run_01/mesh.glb`, `assets/crate.png`) and only prunes
entries belonging to the scanned roots whose files no longer exist on disk.

This guarantees that `creative.place` (`creative/runs`), `ai_index_creative_asset_siglip`
(`.flint/gen`), and `asset.search_semantic` (`assets`) share the canonical
`.flint/gen/.siglip_<model>.flsg` cache without ever wiping each other's entries.
"""
from std.collections import List
from std.time import perf_counter_ns
from flint.ml.siglip.image import siglip_preprocess
from flint.ml.siglip.model import SiglipModel
from flint.ml.siglip.search import (
    AssetHit,
    AssetIndex,
    IndexReport,
    asset_kind,
    load_asset_image,
    scan_assets,
)
from flint.platform.os import file_size, file_stamp, is_directory, make_dirs


def _strip_trailing_slashes(path: String) -> String:
    var out = String(path.strip())
    while out.byte_length() > 1 and out.endswith("/"):
        var trimmed = String(out[byte = 0 : out.byte_length() - 1])
        out = trimmed^
    return out^


def _strip_leading_dot_slash(path: String) -> String:
    var out = String(path.strip())
    while out.startswith("./"):
        var trimmed = String(out[byte=2:])
        out = trimmed^
    while out.startswith("/"):
        var trimmed = String(out[byte=1:])
        out = trimmed^
    return _strip_trailing_slashes(out)


def workspace_relative_asset_path(workspace_root: String, full_path: String) -> String:
    """Normalizes `full_path` into a stable workspace-relative key (never colliding across roots)."""
    var ws = _strip_trailing_slashes(workspace_root)
    var fp = _strip_trailing_slashes(full_path)
    if ws.byte_length() == 0 or ws == ".":
        return _strip_leading_dot_slash(fp)
    if fp == ws:
        return String("")
    var prefix = ws + "/"
    if fp.startswith(prefix):
        return _strip_leading_dot_slash(String(fp[byte = prefix.byte_length() :]))
    return _strip_leading_dot_slash(fp)


def resolve_root_pair(workspace_root: String, root: String) -> Tuple[String, String]:
    """Resolves `root` into `(abs_dir, workspace_rel_prefix)`."""
    var ws = _strip_trailing_slashes(workspace_root)
    if ws.byte_length() == 0:
        ws = String(".")
    var r = _strip_trailing_slashes(root)
    if r.byte_length() == 0 or r == "." or r == ws:
        return (ws, String(""))
    if r.startswith("/"):
        var rel = workspace_relative_asset_path(ws, r)
        return (r, rel)
    var rel = _strip_leading_dot_slash(r)
    if rel.byte_length() == 0:
        return (ws, String(""))
    return (ws + "/" + rel, rel)


def canonical_studio_siglip_roots(workspace_root: String, extra_root: String = "") -> List[String]:
    """Returns deduplicated canonical Studio SigLIP asset roots relative to `workspace_root`:
    `[".flint/gen", "creative/runs", "assets"]` plus optional `extra_root`."""
    var roots = List[String]()
    roots.append(String(".flint/gen"))
    roots.append(String("creative/runs"))
    roots.append(String("assets"))
    if extra_root.byte_length() > 0:
        var pair = resolve_root_pair(workspace_root, extra_root)
        var candidate = pair[1] if pair[1].byte_length() > 0 else pair[0]
        var seen = False
        for i in range(len(roots)):
            var rp = resolve_root_pair(workspace_root, roots[i])
            if rp[0] == pair[0] or roots[i] == candidate:
                seen = True
                break
        if not seen:
            roots.append(candidate)
    return roots^


def _path_belongs_to_prefix(rel_path: String, root_rel: String) -> Bool:
    if root_rel.byte_length() == 0:
        return True
    if rel_path == root_rel:
        return True
    return rel_path.startswith(root_rel + "/")


def scan_multi_root_assets(
    workspace_root: String, roots: List[String]
) -> List[Tuple[String, String]]:
    """Scans all `roots` under `workspace_root`, returning deduplicated `(workspace_rel_key, abs_path)` pairs."""
    var out = List[Tuple[String, String]]()
    var seen_keys = List[String]()
    for ri in range(len(roots)):
        var pair = resolve_root_pair(workspace_root, roots[ri])
        var root_abs = pair[0]
        var root_rel = pair[1]
        if root_abs.byte_length() == 0 or not is_directory(root_abs, follow_symlinks=True):
            continue
        var files = scan_assets(root_abs)
        for fi in range(len(files)):
            var rel_in_root = files[fi]
            var ws_key = (
                (root_rel + "/" + rel_in_root) if root_rel.byte_length() > 0 else rel_in_root
            )
            var dup = False
            for si in range(len(seen_keys)):
                if seen_keys[si] == ws_key:
                    dup = True
                    break
            if not dup:
                seen_keys.append(ws_key)
                out.append((ws_key, root_abs + "/" + rel_in_root))
    return out^


def prune_missing_entries_for_roots(
    mut idx: AssetIndex,
    workspace_root: String,
    roots: List[String],
    live_rel_paths: List[String],
) -> Int:
    """Prunes vanished entries belonging to any root in `roots` while NEVER wiping live entries
    from other roots (e.g. `.flint/gen` vs `creative/runs` vs `assets`)."""
    var prefixes = List[String](capacity=len(roots))
    for ri in range(len(roots)):
        var pair = resolve_root_pair(workspace_root, roots[ri])
        prefixes.append(pair[1])

    var removed = 0
    var i = 0
    while i < len(idx.paths):
        var p = idx.paths[i]
        var in_live = False
        for li in range(len(live_rel_paths)):
            if live_rel_paths[li] == p:
                in_live = True
                break
        if in_live:
            i += 1
            continue
        var in_scanned_root = False
        for pi in range(len(prefixes)):
            if _path_belongs_to_prefix(p, prefixes[pi]):
                in_scanned_root = True
                break
        if in_scanned_root:
            idx.remove_at(i)
            removed += 1
        else:
            # Entry belongs to another root outside `roots`: preserve unless its file vanished.
            var full_other = (
                p
                if p.startswith("/")
                else (_strip_trailing_slashes(workspace_root) + "/" + p)
            )
            if workspace_root.byte_length() > 0 and file_size(full_other) <= 0 and p.find("/").or_else(-1) >= 0:
                idx.remove_at(i)
                removed += 1
            else:
                i += 1
    return removed


def _flush_multi_root(
    mut idx: AssetIndex,
    mut model: SiglipModel,
    mut rel: List[String],
    mut kind: List[Int],
    mut size: List[Int],
    mut mtime: List[Int],
    mut pixels: List[Float32],
) raises:
    var n = len(rel)
    if n == 0:
        return
    var e = model.embed_pixels(pixels, n)
    var D = model.dim
    for k in range(n):
        var row = List[Float32](length=D, fill=0.0)
        for d in range(D):
            row[d] = e[k * D + d]
        idx.add(rel[k], kind[k], size[k], mtime[k], row)
    rel.clear()
    kind.clear()
    size.clear()
    mtime.clear()
    pixels.clear()


def update_asset_index_roots(
    mut idx: AssetIndex,
    mut model: SiglipModel,
    workspace_root: String,
    roots: List[String],
    batch: Int = 16,
    thumbs_dir: String = "",
) raises -> IndexReport:
    """Brings `idx` up to date across multiple workspace `roots`, storing workspace-relative paths
    so `.flint/gen`, `creative/runs`, and `assets` never wipe each other's `.siglip_*.flsg` entries."""
    var t0 = perf_counter_ns()
    var rep = IndexReport()
    var scanned = scan_multi_root_assets(workspace_root, roots)
    rep.scanned = len(scanned)
    var live_keys = List[String](capacity=len(scanned))
    for i in range(len(scanned)):
        live_keys.append(scanned[i][0])
    rep.removed = prune_missing_entries_for_roots(idx, workspace_root, roots, live_keys)

    var S = model.image_size()
    var pend_rel = List[String]()
    var pend_kind = List[Int]()
    var pend_size = List[Int]()
    var pend_mtime = List[Int]()
    var pixels = List[Float32]()
    var eff_batch = max(1, batch)

    for i in range(len(scanned)):
        var ws_rel = scanned[i][0]
        var full = scanned[i][1]
        var st = file_stamp(full)
        var at = idx.find(ws_rel)
        if at >= 0 and idx.sizes[at] == st[0] and idx.mtimes[at] == st[1]:
            rep.reused += 1
            continue
        var kind = asset_kind(ws_rel)
        var img = load_asset_image(full, kind, thumbs_dir, ws_rel)
        if img.width <= 0 or img.height <= 0 or len(img.pixels) < img.width * img.height:
            rep.failed += 1
            continue
        pixels.extend(siglip_preprocess(img, S))
        pend_rel.append(ws_rel)
        pend_kind.append(kind)
        pend_size.append(st[0])
        pend_mtime.append(st[1])
        if len(pend_rel) >= eff_batch:
            _flush_multi_root(idx, model, pend_rel, pend_kind, pend_size, pend_mtime, pixels)
            rep.embedded += eff_batch
    if len(pend_rel) > 0:
        rep.embedded += len(pend_rel)
        _flush_multi_root(idx, model, pend_rel, pend_kind, pend_size, pend_mtime, pixels)
    rep.seconds = Float64(perf_counter_ns() - t0) / 1e9
    return rep^


struct StudioAssetIndex(Movable):
    """Studio multi-root wrapper over `flint.ml.siglip.search.AssetIndex` (`#090`)."""

    var inner: AssetIndex

    def __init__(out self, var inner: AssetIndex):
        self.inner = inner^

    @staticmethod
    def open(path: String, model: SiglipModel) -> Self:
        return Self(AssetIndex.open(path, model))

    def count(self) -> Int:
        return self.inner.count()

    def find(self, rel: String) -> Int:
        return self.inner.find(rel)

    def save(self, path: String) -> Bool:
        return self.inner.save(path)

    def update_roots(
        mut self,
        mut model: SiglipModel,
        workspace_root: String,
        roots: List[String],
        batch: Int = 16,
        thumbs_dir: String = "",
    ) raises -> IndexReport:
        """Multi-root incremental update storing workspace-relative paths without cross-root wipes."""
        return update_asset_index_roots(
            self.inner, model, workspace_root, roots, batch=batch, thumbs_dir=thumbs_dir
        )

    def search(self, mut model: SiglipModel, query: String, k: Int = 10) raises -> List[AssetHit]:
        return self.inner.search(model, query, k)

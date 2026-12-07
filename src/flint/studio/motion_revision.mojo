"""Named, revision-bound edits to rig joints and shot keys. Publish immutable candidates."""
from std.math import isfinite
from flint.anim.flrig import load_flrig_bytes, save_flrig_bytes, validate_rig_bindings
from flint.studio.revision_artifacts import publish_revision_artifact, revision_digest
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.devtools.mcp_transport import _fmt_vec3_json, _parse_vec3_arg
from flint.devtools.safe_fs import SAFE_FS_OK, read_agent_file


def _rig_candidate(raw: List[UInt8], key: String, args: JsonDocument, value: Int, mut candidate: List[UInt8]) raises -> String:
    var rig = load_flrig_bytes(raw)
    validate_rig_bindings(rig)
    var joint = rig.find_joint(key)
    if joint < 0:
        raise Error("unknown rig joint: " + key)
    for i in range(joint + 1, len(rig.joints)):
        if rig.joints[i].name == key:
            raise Error("ambiguous rig joint: " + key)
    var before = rig.joints[joint].translation
    var after = _parse_vec3_arg(args, value, before)
    if not after[0]:
        raise Error("translation_m requires three finite numbers")
    if value >= 0:
        # Preserve any extension or trailing records this writer cannot reproduce.
        if save_flrig_bytes(rig) != raw:
            raise Error("this rig needs a newer lossless writer")
        rig.joints[joint].translation = after[1]
        candidate = save_flrig_bytes(rig)
        var reopened = load_flrig_bytes(candidate)
        validate_rig_bindings(reopened)
    return ',"joint":' + json_quote(key) + ',"parent_index":' + String(rig.joints[joint].parent_index) + ',"before":' + _fmt_vec3_json(before) + ',"after":' + _fmt_vec3_json(after[1])


def _shot_candidate(raw: List[UInt8], name: String, label: String, args: JsonDocument, value: Int, mut candidate: List[UInt8]) raises -> String:
    var doc = parse_json(raw)
    if not doc.valid or doc.text(doc.object_get(doc.root, "format")) != "flseq" or doc.integer(doc.object_get(doc.root, "version")) != 2:
        raise Error("expected version 2 FLSEQ")
    var tracks = doc.object_get(doc.root, "tracks")
    var track = -1
    for i in range(doc.array_size(tracks)):
        var node = doc.at(tracks, i)
        if doc.text(doc.object_get(node, "name")) == name:
            if track >= 0:
                raise Error("ambiguous track name: " + name)
            track = node
    if track < 0:
        raise Error("unknown track: " + name)
    var keys = doc.object_get(track, "keyframes")
    var target = -1
    var prior = Float32(-1)
    var lo = Float32(-1)
    var hi = Float32(-1)
    for i in range(doc.array_size(keys)):
        var node = doc.at(keys, i)
        var t = doc.object_get(node, "t")
        var sec = Float32(doc.number(t, -1))
        if not isfinite(sec) or sec < 0 or sec <= prior:
            raise Error("track key times must be finite and strictly increasing")
        if target >= 0 and hi < 0:
            hi = sec
        if doc.text(doc.object_get(node, "label")) == label:
            if target >= 0:
                raise Error("ambiguous key label: " + label)
            target = t
            lo = prior
        prior = sec
    if target < 0:
        raise Error("unknown shot key: " + label)
    var before = doc.nodes[target].number
    var after = before
    if value >= 0:
        after = args.number(value, -1)
        var duration = doc.number(doc.object_get(doc.root, "duration_sec"), -1)
        # TimelineKeyframe stores playback time in Float32.
        var playback = Float32(after)
        if not isfinite(playback) or after < 0 or after > duration or playback <= lo or (hi >= 0 and playback >= hi):
            raise Error("key time must stay in the shot and between its neighbouring keys")
        doc.nodes[target].number = after
        doc.nodes[target].text = args.number_text(value)
        var authored = json_text(doc, doc.root)
        for b in authored.as_bytes():
            candidate.append(b)
    return ',"track":' + json_quote(name) + ',"key":' + json_quote(label) + ',"before":' + String(before) + ',"after":' + String(after)


def revise_motion_asset(root: String, args: JsonDocument, node: Int) raises -> String:
    var mode = args.text(args.object_get(node, "mode"))
    var read = mode == "read"
    if not read and mode != "preview_patch" and mode != "apply_patch":
        raise Error("expected read, preview_patch or apply_patch")
    var path = args.text(args.object_get(node, "path"))
    var key = args.text(args.object_get(node, "key"))
    var field = args.text(args.object_get(node, "field"))
    var rig = path.endswith(".flrig")
    if not key or (not rig and not path.endswith(".flseq")):
        raise Error("choose a named joint or key in a .flrig or .flseq")
    var value = args.object_get(node, "value")
    if read and value >= 0:
        raise Error("read does not take a value")
    if not read and (value < 0 or field != ("translation_m" if rig else "time_sec")):
        raise Error("use translation_m for a rig or time_sec for a shot")
    var source = read_agent_file(root, path, 8 * 1024 * 1024)
    if source[0] != SAFE_FS_OK:
        raise Error(source[2])
    var base = revision_digest(source[1])
    if not read and args.text(args.object_get(node, "expected_revision")) != base:
        raise Error("stale source revision: " + base)
    var candidate = List[UInt8]()
    var evidence: String
    if rig:
        evidence = _rig_candidate(source[1], key, args, value, candidate)
    else:
        evidence = _shot_candidate(source[1], args.text(args.object_get(node, "track")), key, args, value, candidate)
    if read:
        return '{"ok":true,"revision":' + json_quote(base) + evidence + "}"
    var proposed = revision_digest(candidate)
    var rel = ".flint/revisions/" + proposed + (".flrig" if rig else ".flseq")
    if mode == "apply_patch":
        if args.text(args.object_get(node, "preview_revision")) != proposed:
            raise Error("candidate does not match preview_revision")
        publish_revision_artifact(root, rel, candidate)
    return '{"ok":true,"base_revision":' + json_quote(base) + ',"revision":' + json_quote(proposed) + ',"candidate_path":' + json_quote(rel) + evidence + "}"

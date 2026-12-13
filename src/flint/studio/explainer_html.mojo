"""Zero-Dependency Standalone Offline HTML5 Interactive Cutaway & Tactile Exporter (`flint.studio.explainer_html`).

100% Pure Mojo 1.2 emitter compiling any `ExplainerDeck` (Engine A 3D CAD cutaway or Engine C
Braun/Rams 2D tactile instrument) into a single offline `.html` file with:
  - Raw WebGL2 orthographic matte-clay 3D shading + hard-crease edge lines + damped orbit (Engine A)
  - Braun/Rams milled-rail Canvas2D instrument with live flow pulses (Engine C)
  - Light drafting-paper (`#f6f5f0`) / Dark Obsidian (`#111317`) studio theme toggle
  - Dim & Illuminate step tour, What-If variants, Tune sliders, live monospace telemetry, and
    single-source-of-truth *Now You Try* challenge verifier.
"""
from std.collections import List
from std.math import abs, max, min, round, sqrt

from flint.assets.json_write import json_quote
from flint.procedural.cad_kit import cad_token_rgb
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    ExplainerDeck,
    KIN_NONE,
    resolve_deck_sim_graph,
)


def _fmt_f3(v: Float32) -> String:
    var scaled = Int(round(Float64(v) * 1000.0))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var whole = a // 1000
    var frac = a % 1000
    var fs = String(frac)
    while fs.byte_length() < 3:
        fs = "0" + fs
    return ("-" if neg else "") + String(whole) + "." + fs


def _compute_deck_section_bounds(
    deck: ExplainerDeck,
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Derives dynamic per-axis section plane bounds `(min_x, max_x, min_y, max_y, min_z, max_z, extent)` from deck geometry."""
    var has_v = False
    var min_x = Float32(1.0e9)
    var max_x = Float32(-1.0e9)
    var min_y = Float32(1.0e9)
    var max_y = Float32(-1.0e9)
    var min_z = Float32(1.0e9)
    var max_z = Float32(-1.0e9)
    for pi in range(len(deck.parts)):
        ref p = deck.parts[pi]
        var ki = deck.find_kinematic(p.id)
        var ex = deck.kinematics[ki].explode_offset.x if ki >= 0 else Float32(0.0)
        var ey = deck.kinematics[ki].explode_offset.y if ki >= 0 else Float32(0.0)
        var ez = deck.kinematics[ki].explode_offset.z if ki >= 0 else Float32(0.0)
        var n_floats = len(p.mesh.positions)
        var i = 0
        while i + 2 < n_floats:
            var vx = p.mesh.positions[i]
            var vy = p.mesh.positions[i + 1]
            var vz = p.mesh.positions[i + 2]
            has_v = True
            min_x = min(min_x, min(vx, vx + ex))
            max_x = max(max_x, max(vx, vx + ex))
            min_y = min(min_y, min(vy, vy + ey))
            max_y = max(max_y, max(vy, vy + ey))
            min_z = min(min_z, min(vz, vz + ez))
            max_z = max(max_z, max(vz, vz + ez))
            i += 3
    if not has_v:
        return (
            Float32(-1.5),
            Float32(1.5),
            Float32(-1.5),
            Float32(1.5),
            Float32(-1.5),
            Float32(1.5),
            Float32(1.5),
        )
    var pad_x = max(Float32(1.0e-4), (max_x - min_x) * Float32(0.06))
    var pad_y = max(Float32(1.0e-4), (max_y - min_y) * Float32(0.06))
    var pad_z = max(Float32(1.0e-4), (max_z - min_z) * Float32(0.06))
    min_x -= pad_x
    max_x += pad_x
    min_y -= pad_y
    max_y += pad_y
    min_z -= pad_z
    max_z += pad_z
    var extent = max(
        Float32(1.0),
        max(
            max(abs(min_x), abs(max_x)),
            max(max(abs(min_y), abs(max_y)), max(abs(min_z), abs(max_z))),
        ),
    )
    return (min_x, max_x, min_y, max_y, min_z, max_z, extent)


def compute_deck_aabb_framing(
    deck: ExplainerDeck,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Computes assembly AABB center `(cx, cy, cz)` and bounding radius `R` across all parts
    (including exploded positions) so arbitrary off-origin / non-unit-scale `.glb`, `.flscn`,
    and B-Rep assemblies auto-frame cleanly without hardcoded scale or Z-clip constants."""
    var sb = _compute_deck_section_bounds(deck)
    var cx = (sb[0] + sb[1]) * Float32(0.5)
    var cy = (sb[2] + sb[3]) * Float32(0.5)
    var cz = (sb[4] + sb[5]) * Float32(0.5)
    var rx = (sb[1] - sb[0]) * Float32(0.5)
    var ry = (sb[3] - sb[2]) * Float32(0.5)
    var rz = (sb[5] - sb[4]) * Float32(0.5)
    var r = max(Float32(1.0e-3), sqrt(rx * rx + ry * ry + rz * rz))
    return (cx, cy, cz, r)


def _serialize_deck_payload(deck: ExplainerDeck) -> String:
    var parts_j = String("[")
    for pi in range(len(deck.parts)):
        if pi > 0: parts_j += ","
        ref p = deck.parts[pi]
        var rgb_l = cad_token_rgb(p.color_token, False)
        var rgb_d = cad_token_rgb(p.color_token, True)
        var pos_s = String("[")
        for i in range(len(p.mesh.positions)):
            if i > 0: pos_s += ","
            pos_s += _fmt_f3(p.mesh.positions[i])
        pos_s += "]"
        var nrm_s = String("[")
        for i in range(len(p.mesh.normals)):
            if i > 0: nrm_s += ","
            nrm_s += _fmt_f3(p.mesh.normals[i])
        nrm_s += "]"
        var idx_s = String("[")
        for i in range(len(p.mesh.indices)):
            if i > 0: idx_s += ","
            idx_s += String(p.mesh.indices[i])
        idx_s += "]"
        var edg_s = String("[")
        for ei in range(len(p.edges)):
            if ei > 0: edg_s += ","
            ref e = p.edges[ei]
            edg_s += (
                _fmt_f3(e.a.x) + "," + _fmt_f3(e.a.y) + "," + _fmt_f3(e.a.z)
                + "," + _fmt_f3(e.b.x) + "," + _fmt_f3(e.b.y) + "," + _fmt_f3(e.b.z)
            )
        edg_s += "]"
        var kin_idx = deck.find_kinematic(p.id)
        var k_stage = deck.kinematics[kin_idx].stage if kin_idx >= 0 else 0
        var k_shell = deck.kinematics[kin_idx].is_shell if kin_idx >= 0 else False
        var k_kind = deck.kinematics[kin_idx].kinematic_kind if kin_idx >= 0 else KIN_NONE
        var k_ex = deck.kinematics[kin_idx].explode_offset.x if kin_idx >= 0 else Float32(0.0)
        var k_ey = deck.kinematics[kin_idx].explode_offset.y if kin_idx >= 0 else Float32(0.0)
        var k_ez = deck.kinematics[kin_idx].explode_offset.z if kin_idx >= 0 else Float32(0.0)
        var k_px = deck.kinematics[kin_idx].pivot.x if kin_idx >= 0 else Float32(0.0)
        var k_py = deck.kinematics[kin_idx].pivot.y if kin_idx >= 0 else Float32(0.0)
        var k_pz = deck.kinematics[kin_idx].pivot.z if kin_idx >= 0 else Float32(0.0)
        var k_ax = deck.kinematics[kin_idx].axis.x if kin_idx >= 0 else Float32(1.0)
        var k_ay = deck.kinematics[kin_idx].axis.y if kin_idx >= 0 else Float32(0.0)
        var k_az = deck.kinematics[kin_idx].axis.z if kin_idx >= 0 else Float32(0.0)
        parts_j += (
            '{"id":' + json_quote(p.id)
            + ',"label":' + json_quote(p.label)
            + ',"token":' + json_quote(p.color_token)
            + ',"isForce":' + ("true" if p.is_force else "false")
            + ',"stage":' + String(k_stage)
            + ',"isShell":' + ("true" if k_shell else "false")
            + ',"kinKind":' + String(k_kind)
            + ',"explodeOffset":[' + _fmt_f3(k_ex) + "," + _fmt_f3(k_ey) + "," + _fmt_f3(k_ez) + "]"
            + ',"pivot":[' + _fmt_f3(k_px) + "," + _fmt_f3(k_py) + "," + _fmt_f3(k_pz) + "]"
            + ',"axis":[' + _fmt_f3(k_ax) + "," + _fmt_f3(k_ay) + "," + _fmt_f3(k_az) + "]"
            + ',"rgbLight":[' + _fmt_f3(rgb_l.x) + "," + _fmt_f3(rgb_l.y) + "," + _fmt_f3(rgb_l.z) + "]"
            + ',"rgbDark":[' + _fmt_f3(rgb_d.x) + "," + _fmt_f3(rgb_d.y) + "," + _fmt_f3(rgb_d.z) + "]"
            + ',"pos":' + pos_s
            + ',"nrm":' + nrm_s
            + ',"idx":' + idx_s
            + ',"edges":' + edg_s + "}"
        )
    parts_j += "]"

    var nodes_j = String("[")
    for ni in range(len(deck.tactile_nodes)):
        if ni > 0: nodes_j += ","
        ref n = deck.tactile_nodes[ni]
        var c = cad_token_rgb(n.accent_token, False)
        nodes_j += (
            '{"id":' + json_quote(n.id)
            + ',"label":' + json_quote(n.label)
            + ',"stage":' + json_quote(n.stage)
            + ',"rgb":[' + _fmt_f3(c.x) + "," + _fmt_f3(c.y) + "," + _fmt_f3(c.z) + "]"
            + ',"x":' + _fmt_f3(n.x_norm) + ',"y":' + _fmt_f3(n.y_norm)
            + ',"w":' + _fmt_f3(n.w_norm) + ',"h":' + _fmt_f3(n.h_norm) + "}"
        )
    nodes_j += "]"

    var steps_j = String("[")
    for si in range(len(deck.steps)):
        if si > 0: steps_j += ","
        ref s = deck.steps[si]
        var f_j = String("[")
        for fi in range(len(s.focus_part_ids)):
            if fi > 0: f_j += ","
            f_j += json_quote(s.focus_part_ids[fi])
        f_j += "]"
        steps_j += (
            '{"title":' + json_quote(s.title)
            + ',"caption":' + json_quote(s.caption)
            + ',"narration":' + json_quote(s.narration)
            + ',"focus":' + f_j
            + ',"yaw":' + _fmt_f3(s.cam_yaw_deg)
            + ',"pitch":' + _fmt_f3(s.cam_pitch_deg)
            + ',"zoom":' + _fmt_f3(s.cam_zoom) + "}"
        )
    steps_j += "]"

    var sliders_j = String("[")
    for li in range(len(deck.sliders)):
        if li > 0: sliders_j += ","
        ref sl = deck.sliders[li]
        sliders_j += (
            '{"id":' + json_quote(sl.id)
            + ',"label":' + json_quote(sl.label)
            + ',"min":' + _fmt_f3(sl.min_val)
            + ',"max":' + _fmt_f3(sl.max_val)
            + ',"def":' + _fmt_f3(sl.default_val)
            + ',"step":' + _fmt_f3(sl.step)
            + ',"unit":' + json_quote(sl.unit) + "}"
        )
    sliders_j += "]"

    var vars_j = String("[")
    for vi in range(len(deck.variants)):
        if vi > 0: vars_j += ","
        ref vr = deck.variants[vi]
        var pv_j = String("[")
        for pi in range(len(vr.param_values)):
            if pi > 0: pv_j += ","
            pv_j += _fmt_f3(vr.param_values[pi])
        pv_j += "]"
        vars_j += (
            '{"id":' + json_quote(vr.id)
            + ',"label":' + json_quote(vr.label)
            + ',"desc":' + json_quote(vr.description)
            + ',"params":' + pv_j + "}"
        )
    vars_j += "]"

    var chal_j = (
        '{"prompt":' + json_quote(deck.challenge.prompt)
        + ',"metricId":' + json_quote(deck.challenge.metric_id)
        + ',"min":' + _fmt_f3(deck.challenge.target_min)
        + ',"max":' + _fmt_f3(deck.challenge.target_max)
        + ',"secId":' + json_quote(deck.challenge.secondary_metric_id)
        + ',"secMin":' + _fmt_f3(deck.challenge.secondary_min)
        + ',"hint":' + json_quote(deck.challenge.hint) + "}"
    )

    var sb = _compute_deck_section_bounds(deck)
    var af = compute_deck_aabb_framing(deck)
    var sb_j = (
        '{"x":[' + _fmt_f3(sb[0]) + "," + _fmt_f3(sb[1]) + "]"
        + ',"y":[' + _fmt_f3(sb[2]) + "," + _fmt_f3(sb[3]) + "]"
        + ',"z":[' + _fmt_f3(sb[4]) + "," + _fmt_f3(sb[5]) + "]"
        + ',"extent":' + _fmt_f3(sb[6])
        + ',"center":[' + _fmt_f3(af[0]) + "," + _fmt_f3(af[1]) + "," + _fmt_f3(af[2]) + "]"
        + ',"radius":' + _fmt_f3(af[3]) + "}"
    )

    return (
        '{"slug":' + json_quote(deck.slug)
        + ',"title":' + json_quote(deck.title)
        + ',"subtitle":' + json_quote(deck.subtitle)
        + ',"engine":' + json_quote("A" if deck.engine_kind == EXPLAINER_ENGINE_CAD_3D else "C")
        + ',"simId":' + json_quote(deck.sim_id)
        + ',"explodeDefault":' + _fmt_f3(deck.explode_default)
        + ',"sectionDefault":' + _fmt_f3(deck.section_plane_default)
        + ',"sectionBounds":' + sb_j
        + ',"arch":' + json_quote(deck.verified_architecture)
        + ',"parts":' + parts_j
        + ',"nodes":' + nodes_j
        + ',"steps":' + steps_j
        + ',"sliders":' + sliders_j
        + ',"variants":' + vars_j
        + ',"challenge":' + chal_j + "}"
    )


def _html_escape(text: String) -> String:
    """Escapes HTML special characters (`&`, `<`, `>`, `\"`, `'`) for safe interpolation."""
    var out = List[UInt8](capacity=text.byte_length() + 16)
    for b in text.as_bytes():
        if b == UInt8(38):  # &
            for c in "&amp;".as_bytes(): out.append(c)
        elif b == UInt8(60):  # <
            for c in "&lt;".as_bytes(): out.append(c)
        elif b == UInt8(62):  # >
            for c in "&gt;".as_bytes(): out.append(c)
        elif b == UInt8(34):  # "
            for c in "&quot;".as_bytes(): out.append(c)
        elif b == UInt8(39):  # '
            for c in "&#39;".as_bytes(): out.append(c)
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def _script_safe_json(json_str: String) -> String:
    """Escapes `<` and `>` inside script-embedded JSON so `</script>` or `<!--` cannot break out."""
    var out = List[UInt8](capacity=json_str.byte_length() + 16)
    for b in json_str.as_bytes():
        if b == UInt8(60):  # <
            for c in "\\u003c".as_bytes(): out.append(c)
        elif b == UInt8(62):  # >
            for c in "\\u003e".as_bytes(): out.append(c)
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def _compile_kinematics_js(deck: ExplainerDeck) -> String:
    """Compiles per-part `SimExpr` kinematic rate & amplitude ASTs to JS without hand-duplicated math."""
    var empty_vars = List[String]()
    var js = String("const KIN_EVAL=[")
    for pi in range(len(deck.parts)):
        if pi > 0:
            js += ","
        var ki = deck.find_kinematic(deck.parts[pi].id)
        if ki >= 0:
            ref kb = deck.kinematics[ki]
            var rate_s = kb.rate_expr.compile_js(empty_vars) if not kb.rate_expr.is_empty() else String("0")
            var amp_s = kb.amp_expr.compile_js(empty_vars) if not kb.amp_expr.is_empty() else String("0")
            js += "(p,t)=>[" + rate_s + "," + amp_s + "]"
        else:
            js += "()=>[0,0]"
    js += "];"
    return js^


def export_explainer_html(deck: ExplainerDeck) -> String:
    """Emits a zero-dependency standalone offline HTML5 interactive 3D/2D explainer compiled from `SimExpr` AST."""
    var payload = _script_safe_json(_serialize_deck_payload(deck))
    var sim_js = resolve_deck_sim_graph(deck).compile_js_function()
    var kin_js = _compile_kinematics_js(deck)
    var safe_title = _html_escape(deck.title)
    var safe_subtitle = _html_escape(deck.subtitle)
    var sb = _compute_deck_section_bounds(deck)
    var cut_x_min_s = _fmt_f3(sb[0])
    var cut_x_max_s = _fmt_f3(sb[1])
    var cut_x_step_s = _fmt_f3(max(Float32(0.005), (sb[1] - sb[0]) / Float32(150.0)))
    var cut_x_val_s = _fmt_f3(max(sb[0], min(sb[1], deck.section_plane_default)))
    var html = String(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>" + safe_title + " — Flint Visualize</title>"
        "<style>"
        ":root{--bg:#f6f5f0;--panel:#eceae2;--ink:#1b1b19;--muted:#605e56;--border:#d4d1c7;--accent:#e86a1f;}"
        "body.dark{--bg:#111317;--panel:#191d24;--ink:#f0efe9;--muted:#9aa0ad;--border:#2a303c;--accent:#f27629;}"
        "*{box-sizing:border-box;margin:0;padding:0;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;}"
        "body{background:var(--bg);color:var(--ink);display:grid;grid-template-columns:1fr 340px;height:100vh;overflow:hidden;}"
        "#stage{position:relative;width:100%;height:100%;}"
        "canvas{width:100%;height:100%;display:block;cursor:grab;}"
        "#callout-cv{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;}"
        "#hud-top{position:absolute;top:16px;left:18px;right:18px;display:flex;justify-content:space-between;pointer-events:none;}"
        "#hud-top .card{pointer-events:auto;background:var(--panel);border:1px solid var(--border);padding:10px 14px;border-radius:8px;}"
        ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}"
        "#sidebar{background:var(--panel);border-left:1px solid var(--border);padding:16px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;}"
        "button{background:var(--bg);color:var(--ink);border:1px solid var(--border);padding:6px 10px;border-radius:6px;cursor:pointer;font-size:12px;}"
        "button.active,button:hover{border-color:var(--accent);color:var(--accent);}"
        ".telem{display:grid;grid-template-columns:1fr 1fr;gap:8px;}"
        ".metric{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:8px;}"
        ".metric .val{font-size:18px;font-weight:700;}"
        ".metric .lbl{font-size:11px;color:var(--muted);}"
        ".slider-row{display:flex;flex-direction:column;gap:4px;font-size:12px;}"
        ".slider-head{display:flex;justify-content:space-between;}"
        "input[type=range]{width:100%;accent-color:var(--accent);}"
        ".chal{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:12px;}"
        ".chal.pass{border-color:#22a06b;}"
        ".step-nav{display:flex;gap:6px;align-items:center;}"
        ".view-ctl{display:flex;flex-direction:column;gap:8px;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:12px;}"
        ".view-row{display:flex;gap:12px;align-items:center;}"
        "</style></head><body>"
        "<div id='stage'><canvas id='cv'></canvas><canvas id='callout-cv'></canvas>"
        "<div id='hud-top'>"
        "<div class='card'><div style='font-weight:700;font-size:15px'>" + safe_title + "</div>"
        "<div style='font-size:11px;color:var(--muted)'>" + safe_subtitle + "</div></div>"
        "<div class='card' style='display:flex;gap:8px;align-items:center'>"
        "<button id='btn-theme'>Dark Mode</button></div></div></div>"
        "<aside id='sidebar'>"
        "<div><div class='step-nav'><button id='btn-prev'>Prev</button><span id='step-idx' class='mono' style='font-size:12px'></span><button id='btn-next'>Next</button></div>"
        "<h3 id='step-title' style='margin-top:8px;font-size:15px'></h3>"
        "<p id='step-cap' style='font-size:12px;color:var(--muted);margin-top:4px'></p>"
        "<p id='step-nar' style='font-size:12px;margin-top:6px;line-height:1.45'></p></div>"
        "<div id='variants' style='display:flex;gap:6px;flex-wrap:wrap'></div>"
        "<div id='telem' class='telem'></div>"
        "<div id='sliders' style='display:flex;flex-direction:column;gap:10px'></div>"
        "<div id='view-ctl' class='view-ctl'>"
        "<div class='slider-row'><div class='slider-head'><span>Explode Assembly</span><span class='mono' id='sv-explode'>0%</span></div>"
        "<input id='ctl-explode' type='range' min='0' max='1' step='0.01' value='0'></div>"
        "<div class='slider-row'><div class='slider-head'><span>Section Plane</span><span class='mono' id='sv-cut'>" + cut_x_val_s + "</span></div>"
        "<input id='ctl-cut-x' type='range' min='" + cut_x_min_s + "' max='" + cut_x_max_s + "' step='" + cut_x_step_s + "' value='" + cut_x_val_s + "'></div>"
        "<div class='view-row'><label><input id='ctl-cut' type='checkbox'> Cut</label>"
        "<select id='ctl-cut-axis' style='background:var(--bg);color:var(--ink);border:1px solid var(--border);border-radius:4px;padding:2px 6px;font-size:11px'><option value='x'>X-Axis</option><option value='y'>Y-Axis</option><option value='z'>Z-Axis</option></select>"
        "<label><input id='ctl-xray' type='checkbox'> X-Ray</label>"
        "<label><input id='ctl-callouts' type='checkbox' checked> Callouts</label></div>"
        "</div>"
        "<div id='chal' class='chal'></div>"
        "</aside>"
        "<script>const DECK=" + payload + ";"
        + sim_js + kin_js
        + "function escHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;').replace(/'/g,'&#39;');}"
        "const qUrl=new URLSearchParams(location.search);"
        "let dark=false,stepIdx=0,params=DECK.sliders.map(s=>s.def);"
        "let explodeVal=qUrl.has('explode')?Math.max(0,Math.min(1,parseFloat(qUrl.get('explode'))||0)):(DECK.explodeDefault||0);"
        "let sectionCut=qUrl.get('cut')==='1',sectionX=DECK.sectionDefault||0,sectionAxis=qUrl.get('axis')||'x',xrayShells=qUrl.get('xray')==='1',showCallouts=qUrl.get('callouts')!=='0';"
        "let yaw=DECK.steps[0]?DECK.steps[0].yaw*Math.PI/180:0.6,pitch=DECK.steps[0]?DECK.steps[0].pitch*Math.PI/180:0.35,zoom=DECK.steps[0]?DECK.steps[0].zoom:1.0;"
        "let tYaw=yaw,tPitch=pitch,tZoom=zoom,drag=false,lx=0,ly=0;"
        "const elEx=document.getElementById('ctl-explode'),elCut=document.getElementById('ctl-cut'),elCutX=document.getElementById('ctl-cut-x'),elCutAxis=document.getElementById('ctl-cut-axis'),elXray=document.getElementById('ctl-xray'),elCo=document.getElementById('ctl-callouts'),coCv=document.getElementById('callout-cv'),coCtx=coCv?coCv.getContext('2d'):null;"
        "if(DECK.engine==='C'){document.getElementById('view-ctl').style.display='none';if(coCv)coCv.style.display='none';}"
        "function syncSectionBounds(ax){const sb=(DECK.sectionBounds&&DECK.sectionBounds[ax])||[-1.5,1.5];const lo=sb[0],hi=Math.max(lo+0.05,sb[1]);elCutX.min=lo.toFixed(3);elCutX.max=hi.toFixed(3);elCutX.step=Math.max(0.005,(hi-lo)/150).toFixed(4);sectionX=Math.max(lo,Math.min(hi,sectionX));elCutX.value=sectionX;document.getElementById('sv-cut').textContent=sectionX.toFixed(2);}"
        "elEx.value=explodeVal;document.getElementById('sv-explode').textContent=Math.round(explodeVal*100)+'%';"
        "elCut.checked=sectionCut;elCutAxis.value=sectionAxis;syncSectionBounds(sectionAxis);elXray.checked=xrayShells;elCo.checked=showCallouts;"
        "elEx.oninput=()=>{explodeVal=parseFloat(elEx.value)||0;document.getElementById('sv-explode').textContent=Math.round(explodeVal*100)+'%';};"
        "elCut.onchange=()=>{sectionCut=elCut.checked;};"
        "elCutAxis.onchange=()=>{sectionAxis=elCutAxis.value||'x';syncSectionBounds(sectionAxis);};"
        "elCutX.oninput=()=>{sectionX=parseFloat(elCutX.value)||0;document.getElementById('sv-cut').textContent=sectionX.toFixed(2);};"
        "elXray.onchange=()=>{xrayShells=elXray.checked;};"
        "elCo.onchange=()=>{showCallouts=elCo.checked;if(coCtx&&!showCallouts)coCtx.clearRect(0,0,coCv.width,coCv.height);};"
        "function solveNonOverlappingCallouts(items,cw,ch){"
        "const left=[],right=[];const padX=16,minGap=26;"
        "items.forEach(it=>{(it.sx<cw*0.5?left:right).push(it);});"
        "const layoutSide=(arr,isLeft)=>{arr.sort((a,b)=>a.sy-b.sy);let prevY=68;"
        "arr.forEach(it=>{const ly=Math.max(prevY,Math.min(ch-28,it.sy));prevY=ly+minGap;it.lx=isLeft?padX:(cw-padX-Math.min(180,Math.max(54,it.label.length*7+18)));it.ly=ly;it.isLeft=isLeft;});};"
        "layoutSide(left,true);layoutSide(right,false);return left.concat(right);}"
        "function renderCalloutOverlay(anchors,cw,ch){if(!coCv||!coCtx)return;"
        "const dpr=window.devicePixelRatio||1;const tw=Math.max(1,Math.round(cw*dpr)),th=Math.max(1,Math.round(ch*dpr));"
        "if(coCv.width!==tw||coCv.height!==th){coCv.width=tw;coCv.height=th;}"
        "coCtx.setTransform(dpr,0,0,dpr,0,0);coCtx.clearRect(0,0,cw,ch);"
        "if(!showCallouts||!anchors.length)return;"
        "const laid=solveNonOverlappingCallouts(anchors,cw,ch);"
        "coCtx.font='600 11px ui-sans-serif,system-ui,sans-serif';"
        "laid.forEach(it=>{const bw=Math.min(180,Math.max(54,it.label.length*7+18));const bx=it.lx,by=it.ly-10;"
        "const ex=it.isLeft?(bx+bw):bx,ey=it.ly;const mx=(ex+it.sx)*0.5;"
        "coCtx.strokeStyle=dark?'#f27629':'#e86a1f';coCtx.lineWidth=1.3;coCtx.beginPath();coCtx.moveTo(it.sx,it.sy);coCtx.lineTo(mx,ey);coCtx.lineTo(ex,ey);coCtx.stroke();"
        "coCtx.fillStyle=dark?'#f27629':'#e86a1f';coCtx.beginPath();coCtx.arc(it.sx,it.sy,3,0,Math.PI*2);coCtx.fill();"
        "coCtx.fillStyle=dark?'#191d24':'#eceae2';coCtx.strokeStyle=dark?'#2a303c':'#d4d1c7';coCtx.lineWidth=1;coCtx.fillRect(bx,by,bw,20);coCtx.strokeRect(bx,by,bw,20);"
        "coCtx.fillStyle=dark?'#f0efe9':'#1b1b19';coCtx.fillText(it.label.slice(0,22),bx+8,it.ly+4);});}"
        "function stageFactor(t,stage,maxStage){const span=2/Math.max(2,maxStage+2);const u=Math.max(0,Math.min(1,(t-stage*0.5*span)/span));return u*u*(3-2*u);}"
        "function buildPartModel(p,idx,tSec){"
        "const m=new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);"
        "const kv=KIN_EVAL[idx]?KIN_EVAL[idx](params,tSec):[0,0];const rate=kv[0]||0,amp=kv[1]||0;"
        "const pv=p.pivot||[0,0,0],ax=p.axis||[1,0,0];"
        "if(p.kinKind===1||p.kinKind===2||p.kinKind===3){"
        "const ang=tSec*rate,c=Math.cos(ang),s=Math.sin(ang);"
        "if(p.kinKind===1){m[5]=c;m[6]=s;m[9]=-s;m[10]=c;m[13]=pv[1]-c*pv[1]+s*pv[2];m[14]=pv[2]-s*pv[1]-c*pv[2];}"
        "else if(p.kinKind===2){m[0]=c;m[2]=-s;m[8]=s;m[10]=c;m[12]=pv[0]-c*pv[0]-s*pv[2];m[14]=pv[2]+s*pv[0]-c*pv[2];}"
        "else{m[0]=c;m[1]=s;m[4]=-s;m[5]=c;m[12]=pv[0]-c*pv[0]+s*pv[1];m[13]=pv[1]-s*pv[0]-c*pv[1];}"
        "}else if(p.kinKind===4){const disp=Math.sin(tSec*rate)*amp;m[12]=ax[0]*disp;m[13]=ax[1]*disp;m[14]=ax[2]*disp;}"
        "else if(p.kinKind===5){const sc=1+Math.sin(tSec*rate)*amp;m[0]=sc;m[5]=sc;m[10]=sc;m[12]=pv[0]*(1-sc);m[13]=pv[1]*(1-sc);m[14]=pv[2]*(1-sc);}"
        "return m;}"
        "function updateUI(){const st=DECK.steps[stepIdx]||{title:DECK.title,caption:DECK.subtitle,narration:'',focus:[]};"
        "document.getElementById('step-idx').textContent=(stepIdx+1)+' / '+Math.max(1,DECK.steps.length);"
        "document.getElementById('step-title').textContent=st.title;document.getElementById('step-cap').textContent=st.caption;document.getElementById('step-nar').textContent=st.narration;"
        "const ms=simModel(params);const te=document.getElementById('telem');te.innerHTML='';"
        "ms.forEach(m=>{const d=document.createElement('div');d.className='metric';d.innerHTML='<div class=\"val mono\">'+m.v.toFixed(2)+' <span style=\"font-size:11px\">'+escHtml(m.unit)+'</span></div><div class=\"lbl\">'+escHtml(m.label)+'</div>';te.appendChild(d);});"
        "const ch=DECK.challenge,m1=ms.find(x=>x.id===ch.metricId),m2=ch.secId?ms.find(x=>x.id===ch.secId):null;"
        "const ok=ch.metricId?((m1&&m1.v>=ch.min&&m1.v<=ch.max)&&(!m2||m2.v>=ch.secMin)):false;"
        "const ce=document.getElementById('chal');ce.style.display=ch.prompt?'block':'none';ce.className='chal'+(ok?' pass':'');"
        "if(ch.prompt){ce.innerHTML='<b>Now You Try '+(ok?'[SOLVED]':'[ACTIVE]')+'</b><div style=\"margin-top:4px\">'+escHtml(ch.prompt)+'</div><div style=\"margin-top:4px;color:var(--muted)\">Hint: '+escHtml(ch.hint)+'</div>';}}"
        "function buildControls(){const vr=document.getElementById('variants');DECK.variants.forEach(v=>{const b=document.createElement('button');b.textContent=v.label;b.onclick=()=>{params=v.params.slice();buildSliders();updateUI();};vr.appendChild(b);});buildSliders();}"
        "function buildSliders(){const sl=document.getElementById('sliders');sl.innerHTML='';DECK.sliders.forEach((s,i)=>{const r=document.createElement('div');r.className='slider-row';"
        "r.innerHTML='<div class=\"slider-head\"><span>'+escHtml(s.label)+'</span><span class=\"mono\" id=\"sv_'+i+'\">'+params[i].toFixed(2)+' '+escHtml(s.unit)+'</span></div>';"
        "const inp=document.createElement('input');inp.type='range';inp.min=s.min;inp.max=s.max;inp.step=s.step;inp.value=params[i];"
        "inp.oninput=()=>{params[i]=parseFloat(inp.value);document.getElementById('sv_'+i).textContent=params[i].toFixed(2)+' '+s.unit;updateUI();};r.appendChild(inp);sl.appendChild(r);});}"
        "document.getElementById('btn-prev').onclick=()=>{if(!DECK.steps.length)return;stepIdx=(stepIdx+DECK.steps.length-1)%DECK.steps.length;const s=DECK.steps[stepIdx];tYaw=s.yaw*Math.PI/180;tPitch=s.pitch*Math.PI/180;tZoom=s.zoom;updateUI();};"
        "document.getElementById('btn-next').onclick=()=>{if(!DECK.steps.length)return;stepIdx=(stepIdx+1)%DECK.steps.length;const s=DECK.steps[stepIdx];tYaw=s.yaw*Math.PI/180;tPitch=s.pitch*Math.PI/180;tZoom=s.zoom;updateUI();};"
        "document.getElementById('btn-theme').onclick=()=>{dark=!dark;document.body.classList.toggle('dark',dark);document.getElementById('btn-theme').textContent=dark?'Light Mode':'Dark Mode';};"
        "const cv=document.getElementById('cv');"
        "cv.onpointerdown=e=>{drag=true;lx=e.clientX;ly=e.clientY;};window.onpointerup=()=>{drag=false;};"
        "window.onpointermove=e=>{if(!drag)return;tYaw+=(e.clientX-lx)*0.008;tPitch=Math.max(-1.2,Math.min(1.2,tPitch+(e.clientY-ly)*0.008));lx=e.clientX;ly=e.clientY;};"
        "function startEngine(){if(DECK.engine==='C'){const ctx=cv.getContext('2d');function loop(t){const dpr=window.devicePixelRatio||1;const cw=Math.max(1,cv.clientWidth),ch=Math.max(1,cv.clientHeight);const tw=Math.max(1,Math.round(cw*dpr)),th=Math.max(1,Math.round(ch*dpr));if(cv.width!==tw||cv.height!==th){cv.width=tw;cv.height=th;}ctx.setTransform(dpr,0,0,dpr,0,0);const w=cw,h=ch;"
        "ctx.fillStyle=dark?'#111317':'#f6f5f0';ctx.fillRect(0,0,w,h);const focus=(DECK.steps[stepIdx]&&DECK.steps[stepIdx].focus)||[];const ms=simModel(params);"
        "const speedScale=ms[1]?Math.max(0.4,Math.min(4.0,ms[1].v*0.25)):1.0;const loadFrac=ms[0]?Math.max(0.08,Math.min(1.0,ms[0].v/20.0)):0.5;"
        "ctx.strokeStyle=dark?'#2e3645':'#c6c2b5';ctx.lineWidth=3;ctx.beginPath();DECK.nodes.forEach((n,i)=>{const x=n.x*w,y=n.y*h;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();"
        "const pulse=((t*0.00035*speedScale)%1);const px=w*(0.14+0.72*pulse),py=h*0.5;ctx.fillStyle='#e86a1f';ctx.beginPath();ctx.arc(px,py,6,0,Math.PI*2);ctx.fill();"
        "DECK.nodes.forEach((n,ni)=>{const x=n.x*w,y=n.y*h,bw=n.w*w,bh=n.h*h,act=focus.length===0||focus.includes(n.id);"
        "ctx.globalAlpha=act?1:0.28;ctx.fillStyle=dark?'#1b2029':'#eceae2';ctx.strokeStyle=act?'rgb('+Math.round(n.rgb[0]*255)+','+Math.round(n.rgb[1]*255)+','+Math.round(n.rgb[2]*255)+')':(dark?'#333a47':'#c2beb1');"
        "ctx.lineWidth=act?2.5:1.2;ctx.fillRect(x-bw/2,y-bh/2,bw,bh);ctx.strokeRect(x-bw/2,y-bh/2,bw,bh);"
        "const barW=(bw-16)*Math.max(0.1,Math.min(1,loadFrac*(0.7+0.3*((ni+1)/Math.max(1,DECK.nodes.length)))));ctx.fillStyle='#e86a1f';ctx.fillRect(x-bw/2+8,y+bh/2-10,barW,4);"
        "ctx.fillStyle=dark?'#f0efe9':'#1b1b19';ctx.font='600 13px ui-sans-serif';ctx.textAlign='center';ctx.fillText(n.label,x,y+4);ctx.font='11px ui-monospace';ctx.fillStyle=dark?'#9aa0ad':'#605e56';ctx.fillText(n.stage,x,y-14);});"
        "ctx.globalAlpha=1;requestAnimationFrame(loop);}requestAnimationFrame(loop);return;}"
        "const gl=cv.getContext('webgl2',{antialias:true,stencil:true});if(!gl)return;"
        "const vs=`#version 300 es\nlayout(location=0)in vec3 aP;layout(location=1)in vec3 aN;"
        "uniform mat4 uMVP;uniform mat4 uPartModel;uniform vec3 uExplodeOffset;uniform float uExplodeFactor;"
        "out vec3 vN;out vec3 vWorldPos;"
        "void main(){vec4 wp=uPartModel*vec4(aP,1.0)+vec4(uExplodeOffset*uExplodeFactor,0.0);vWorldPos=wp.xyz;vN=mat3(uPartModel)*aN;gl_Position=uMVP*wp;}`;"
        "const fs=`#version 300 es\nprecision highp float;in vec3 vN;in vec3 vWorldPos;"
        "uniform vec4 uCol;uniform float uLine;uniform vec4 uSectionPlane;uniform float uSectionEnabled;uniform float uCapPass;out vec4 oC;"
        "void main(){if(uSectionEnabled>0.5&&dot(vWorldPos,uSectionPlane.xyz)>uSectionPlane.w){discard;}"
        "if(uCapPass>0.5){float h=step(0.5,fract((vWorldPos.x+vWorldPos.y+vWorldPos.z)*9.0));vec3 capRgb=mix(uCol.rgb*0.76,uCol.rgb*0.94,h);oC=vec4(capRgb,1.0);return;}"
        "if(uLine>0.5){oC=uCol;return;}vec3 n=normalize(gl_FrontFacing?vN:-vN);"
        "float l=0.52+0.48*max(dot(n,normalize(vec3(0.5,0.8,0.6))),0.0);"
        "vec3 tint=gl_FrontFacing?uCol.rgb:(uCol.rgb*0.65+vec3(0.28,0.12,0.05));oC=vec4(tint*l,uCol.a);}`;"
        "function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}"
        "const pg=gl.createProgram();gl.attachShader(pg,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pg,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pg);"
        "const uMVP=gl.getUniformLocation(pg,'uMVP'),uPartModel=gl.getUniformLocation(pg,'uPartModel'),uExplodeOffset=gl.getUniformLocation(pg,'uExplodeOffset'),uExplodeFactor=gl.getUniformLocation(pg,'uExplodeFactor');"
        "const uSectionPlane=gl.getUniformLocation(pg,'uSectionPlane'),uSectionEnabled=gl.getUniformLocation(pg,'uSectionEnabled'),uCol=gl.getUniformLocation(pg,'uCol'),uLine=gl.getUniformLocation(pg,'uLine'),uCapPass=gl.getUniformLocation(pg,'uCapPass');"
        "const capPosBuf=gl.createBuffer(),capNrmBuf=gl.createBuffer();const capIdxBuf=gl.createBuffer();"
        "gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,capIdxBuf);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array([0,1,2,0,2,3]),gl.STATIC_DRAW);"
        "const ID_MAT=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);"
        "const aabbCenter=(DECK.sectionBounds&&DECK.sectionBounds.center)||[0,0,0];"
        "const aabbRadius=Math.max(0.05,(DECK.sectionBounds&&DECK.sectionBounds.radius)||1.5);"
        "function updateSectionCapQuad(sax,cutVal){const E=Math.max(2.0,aabbRadius*2.5);const bc=aabbCenter;let p,n;"
        "if(sax[0]>0.5){p=new Float32Array([cutVal,bc[1]-E,bc[2]-E, cutVal,bc[1]+E,bc[2]-E, cutVal,bc[1]+E,bc[2]+E, cutVal,bc[1]-E,bc[2]+E]);n=new Float32Array([1,0,0,1,0,0,1,0,0,1,0,0]);}"
        "else if(sax[1]>0.5){p=new Float32Array([bc[0]-E,cutVal,bc[2]-E, bc[0]+E,cutVal,bc[2]-E, bc[0]+E,cutVal,bc[2]+E, bc[0]-E,cutVal,bc[2]+E]);n=new Float32Array([0,1,0,0,1,0,0,1,0,0,1,0]);}"
        "else{p=new Float32Array([bc[0]-E,bc[1]-E,cutVal, bc[0]+E,bc[1]-E,cutVal, bc[0]+E,bc[1]+E,cutVal, bc[0]-E,bc[1]+E,cutVal]);n=new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]);}"
        "gl.bindBuffer(gl.ARRAY_BUFFER,capPosBuf);gl.bufferData(gl.ARRAY_BUFFER,p,gl.DYNAMIC_DRAW);"
        "gl.bindBuffer(gl.ARRAY_BUFFER,capNrmBuf);gl.bufferData(gl.ARRAY_BUFFER,n,gl.DYNAMIC_DRAW);}"
        "const maxStage=DECK.parts.reduce((m,p)=>Math.max(m,p.stage||0),0);"
        "const gpuParts=DECK.parts.map((p,idx)=>{const pb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.pos),gl.STATIC_DRAW);"
        "const nb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,nb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.nrm),gl.STATIC_DRAW);"
        "const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(p.idx),gl.STATIC_DRAW);"
        "const eb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,eb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.edges),gl.STATIC_DRAW);"
        "let cx=0,cy=0,cz=0,nv=Math.max(1,p.pos.length/3);for(let vi=0;vi<p.pos.length;vi+=3){cx+=p.pos[vi];cy+=p.pos[vi+1];cz+=p.pos[vi+2];}"
        "return {p,idx,pb,nb,ib,eb,ic:p.idx.length,ec:p.edges.length/3,center:[cx/nv,cy/nv,cz/nv]};});"
        "let vpW=0,vpH=0;function loop(tMs){const tSec=(tMs||0)*0.001;const dpr=window.devicePixelRatio||1;const cw=Math.max(1,cv.clientWidth),ch=Math.max(1,cv.clientHeight);const tw=Math.max(1,Math.round(cw*dpr)),th=Math.max(1,Math.round(ch*dpr));if(cv.width!==tw||cv.height!==th){cv.width=tw;cv.height=th;}if(vpW!==tw||vpH!==th){vpW=tw;vpH=th;gl.viewport(0,0,tw,th);}"
        "yaw+=(tYaw-yaw)*0.12;pitch+=(tPitch-pitch)*0.12;zoom+=(tZoom-zoom)*0.12;"
        "gl.clearColor(dark?0.067:0.965,dark?0.075:0.961,dark?0.090:0.941,1);gl.clearStencil(0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT|gl.STENCIL_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);"
        "const asp=cv.width/Math.max(1,cv.height),s=(0.78/aabbRadius)*zoom,zs=0.72/Math.max(0.05,aabbRadius*1.5),cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);"
        "const m00=cy*s/asp,m10=sy*sp*s,m20=sy*cp*zs,m01=0,m11=cp*s,m21=-sp*zs,m02=-sy*s/asp,m12=cy*sp*s,m22=cy*cp*zs;"
        "const tx=-(m00*aabbCenter[0]+m01*aabbCenter[1]+m02*aabbCenter[2]),ty=-(m10*aabbCenter[0]+m11*aabbCenter[1]+m12*aabbCenter[2]),tz=-(m20*aabbCenter[0]+m21*aabbCenter[1]+m22*aabbCenter[2]);"
        "const m=new Float32Array([m00,m10,m20,0, m01,m11,m21,0, m02,m12,m22,0, tx,ty,tz,1]);"
        "gl.useProgram(pg);gl.uniformMatrix4fv(uMVP,false,m);"
        "const sax=sectionAxis==='y'?[0,1,0]:(sectionAxis==='z'?[0,0,1]:[1,0,0]);"
        "gl.uniform4f(uSectionPlane,sax[0],sax[1],sax[2],sectionX);gl.uniform1f(uSectionEnabled,sectionCut?1.0:0.0);gl.uniform1f(uCapPass,0.0);"
        "if(sectionCut){updateSectionCapQuad(sax,sectionX);}"
        "const foc=(DECK.steps[stepIdx]&&DECK.steps[stepIdx].focus)||[];const coAnchors=[];"
        "gpuParts.forEach(g=>{const isF=foc.length===0||foc.includes(g.p.id);const rgb=dark?g.p.rgbDark:g.p.rgbLight;"
        "const col=isF?(g.p.isForce?rgb:[rgb[0]*0.72+0.28,rgb[1]*0.72+0.13,rgb[2]*0.72+0.04]):rgb;"
        "let op=isF?1.0:(g.p.isForce?0.18:0.28);if(xrayShells&&g.p.isShell)op=Math.min(op,0.24);"
        "const exF=stageFactor(explodeVal,g.p.stage||0,maxStage);const exOff=g.p.explodeOffset||[0,0,0];"
        "const pm=buildPartModel(g.p,g.idx,tSec);"
        "const wcx=pm[0]*g.center[0]+pm[4]*g.center[1]+pm[8]*g.center[2]+pm[12]+exOff[0]*exF;"
        "const wcy=pm[1]*g.center[0]+pm[5]*g.center[1]+pm[9]*g.center[2]+pm[13]+exOff[1]*exF;"
        "const wcz=pm[2]*g.center[0]+pm[6]*g.center[1]+pm[10]*g.center[2]+pm[14]+exOff[2]*exF;"
        "const ndcx=m[0]*wcx+m[4]*wcy+m[8]*wcz+m[12],ndcy=m[1]*wcx+m[5]*wcy+m[9]*wcz+m[13];"
        "if(isF&&g.p.label){coAnchors.push({label:g.p.label,sx:(ndcx*0.5+0.5)*cw,sy:(0.5-ndcy*0.5)*ch});}"
        "gl.uniformMatrix4fv(uPartModel,false,pm);gl.uniform3f(uExplodeOffset,exOff[0],exOff[1],exOff[2]);gl.uniform1f(uExplodeFactor,exF);"
        "gl.uniform1f(uSectionEnabled,sectionCut?1.0:0.0);gl.uniform1f(uCapPass,0.0);"
        "gl.uniform1f(uLine,0);gl.uniform4f(uCol,col[0],col[1],col[2],op);gl.bindBuffer(gl.ARRAY_BUFFER,g.pb);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);"
        "gl.bindBuffer(gl.ARRAY_BUFFER,g.nb);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,g.ib);gl.drawElements(gl.TRIANGLES,g.ic,gl.UNSIGNED_INT,0);"
        "if(sectionCut&&op>0.5&&g.ic>=3){"
        "gl.enable(gl.STENCIL_TEST);gl.clear(gl.STENCIL_BUFFER_BIT);gl.disable(gl.DEPTH_TEST);gl.depthMask(false);gl.colorMask(false,false,false,false);gl.enable(gl.CULL_FACE);gl.stencilFunc(gl.ALWAYS,0,0xFF);"
        "gl.cullFace(gl.FRONT);gl.stencilOp(gl.KEEP,gl.KEEP,gl.INCR_WRAP);gl.drawElements(gl.TRIANGLES,g.ic,gl.UNSIGNED_INT,0);"
        "gl.cullFace(gl.BACK);gl.stencilOp(gl.KEEP,gl.KEEP,gl.DECR_WRAP);gl.drawElements(gl.TRIANGLES,g.ic,gl.UNSIGNED_INT,0);"
        "gl.disable(gl.CULL_FACE);gl.colorMask(true,true,true,true);gl.enable(gl.DEPTH_TEST);gl.depthMask(true);"
        "gl.stencilFunc(gl.NOTEQUAL,0,0xFF);gl.stencilOp(gl.KEEP,gl.KEEP,gl.KEEP);"
        "gl.uniform1f(uSectionEnabled,0.0);gl.uniform1f(uCapPass,1.0);gl.uniformMatrix4fv(uPartModel,false,ID_MAT);gl.uniform3f(uExplodeOffset,0,0,0);gl.uniform1f(uExplodeFactor,0.0);"
        "gl.uniform4f(uCol,col[0]*0.82+0.18,col[1]*0.68+0.12,col[2]*0.55+0.06,1.0);"
        "gl.bindBuffer(gl.ARRAY_BUFFER,capPosBuf);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);"
        "gl.bindBuffer(gl.ARRAY_BUFFER,capNrmBuf);gl.vertexAttribPointer(1,3,gl.FLOAT,false,0,0);"
        "gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,capIdxBuf);gl.drawElements(gl.TRIANGLES,6,gl.UNSIGNED_INT,0);"
        "gl.disable(gl.STENCIL_TEST);gl.uniform1f(uCapPass,0.0);gl.uniform1f(uSectionEnabled,1.0);"
        "gl.uniformMatrix4fv(uPartModel,false,pm);gl.uniform3f(uExplodeOffset,exOff[0],exOff[1],exOff[2]);gl.uniform1f(uExplodeFactor,exF);}"
        "if(g.ec>0){gl.uniform1f(uLine,1);gl.uniform4f(uCol,dark?0.85:0.12,dark?0.87:0.12,dark?0.90:0.12,isF?0.55:0.14);gl.bindBuffer(gl.ARRAY_BUFFER,g.eb);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);gl.disableVertexAttribArray(1);gl.drawArrays(gl.LINES,0,g.ec);}});"
        "renderCalloutOverlay(coAnchors,cw,ch);"
        "requestAnimationFrame(loop);}requestAnimationFrame(loop);}"
        "window.__studio={diagnostics:()=>({slug:DECK.slug,engine:DECK.engine,parts:DECK.parts.length,steps:DECK.steps.length,stepIdx,dark,explodeVal,sectionCut,sectionAxis,sectionBounds:DECK.sectionBounds,xrayShells,showCallouts,telemetry:simModel(params)})};"
        "buildControls();updateUI();startEngine();"
        "</script></body></html>"
    )
    return html^

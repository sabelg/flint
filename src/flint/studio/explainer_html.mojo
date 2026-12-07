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
from std.math import round

from flint.assets.json_write import json_quote
from flint.procedural.cad_kit import cad_token_rgb
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    ExplainerDeck,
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
        parts_j += (
            '{"id":' + json_quote(p.id)
            + ',"label":' + json_quote(p.label)
            + ',"token":' + json_quote(p.color_token)
            + ',"isForce":' + ("true" if p.is_force else "false")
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

    return (
        '{"slug":' + json_quote(deck.slug)
        + ',"title":' + json_quote(deck.title)
        + ',"subtitle":' + json_quote(deck.subtitle)
        + ',"engine":' + json_quote("A" if deck.engine_kind == EXPLAINER_ENGINE_CAD_3D else "C")
        + ',"simId":' + json_quote(deck.sim_id)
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


def export_explainer_html(deck: ExplainerDeck) -> String:
    """Emits a zero-dependency standalone offline HTML5 interactive explainer."""
    var payload = _script_safe_json(_serialize_deck_payload(deck))
    var safe_title = _html_escape(deck.title)
    var safe_subtitle = _html_escape(deck.subtitle)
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
        "</style></head><body>"
        "<div id='stage'><canvas id='cv'></canvas>"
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
        "<div id='chal' class='chal'></div>"
        "</aside>"
        "<script>const DECK=" + payload + ";"
        "function escHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;').replace(/'/g,'&#39;');}"
        "let dark=false,stepIdx=0,params=DECK.sliders.map(s=>s.def);"
        "let yaw=DECK.steps[0]?DECK.steps[0].yaw*Math.PI/180:0.6,pitch=DECK.steps[0]?DECK.steps[0].pitch*Math.PI/180:0.35,zoom=DECK.steps[0]?DECK.steps[0].zoom:1.0;"
        "let tYaw=yaw,tPitch=pitch,tZoom=zoom,drag=false,lx=0,ly=0;"
        "function simModel(p){"
        "if(DECK.simId==='turbofan'){const bpr=Math.max(1,Math.min(12,p[0])),thr=Math.max(.2,Math.min(1,p[1])),alt=Math.max(0,Math.min(12,p[2]));"
        "const rho=Math.max(.25,1-alt*.058),cm=42*thr*rho,bm=cm*bpr,vc=540*Math.sqrt(thr),vb=280*Math.sqrt(thr)/(1+bpr*.04);"
        "const thrust=(cm*vc+bm*vb)*.001,tsfc=(.84/(1+.075*bpr))*(.92+.14*thr),egt=440+510*thr-bpr*8,bpct=100*bpr/(1+bpr);"
        "return [{id:'thrust_kn',label:'Net Thrust',unit:'kN',v:thrust},{id:'tsfc',label:'TSFC',unit:'lb/lbf-h',v:tsfc},{id:'egt_c',label:'Exhaust Gas Temp',unit:'C',v:egt},{id:'bypass_pct',label:'Bypass Airflow',unit:'%',v:bpct}];}"
        "if(DECK.simId==='v6_engine'){const rpm=Math.max(800,Math.min(7200,p[0])),thr=Math.max(.1,Math.min(1,p[1])),bst=Math.max(0,Math.min(1.6,p[2]));"
        "const ve=.82+.14*Math.sin(((rpm-800)/6400)*2.6),bmep=11.5*thr*(1+bst*.78)*ve,tq=(bmep*300)/12.56637,kw=(tq*rpm)/9549.3,hz=(rpm/60)*3;"
        "return [{id:'power_kw',label:'Shaft Power',unit:'kW',v:kw},{id:'torque_nm',label:'Crank Torque',unit:'Nm',v:tq},{id:'bmep_bar',label:'BMEP',unit:'bar',v:bmep},{id:'firing_hz',label:'Firing Freq',unit:'Hz',v:hz}];}"
        "const ents=Math.max(1000,Math.min(1e5,p[0])),lod=Math.max(.5,Math.min(2,p[1])),w=Math.max(1,Math.min(16,p[2]));"
        "const sp=w/(1+.06*(w-1)),ecs=(ents*.00018)/sp,cull=Math.min(94,62+lod*14),tris=(ents*.00014)*(1-cull*.01)*(1.6/lod),gpu=2.2+tris*2.4,ms=Math.max(ecs,gpu)+1.1;"
        "return [{id:'frame_ms',label:'Frame Time',unit:'ms',v:ms},{id:'ecs_speedup',label:'ECS Speedup',unit:'x',v:sp},{id:'cull_ratio',label:'Hi-Z Culled',unit:'%',v:cull},{id:'ents_k',label:'Active Entities',unit:'k',v:ents*.001}];}"
        "function updateUI(){const st=DECK.steps[stepIdx];document.getElementById('step-idx').textContent=(stepIdx+1)+' / '+DECK.steps.length;"
        "document.getElementById('step-title').textContent=st.title;document.getElementById('step-cap').textContent=st.caption;document.getElementById('step-nar').textContent=st.narration;"
        "const ms=simModel(params);const te=document.getElementById('telem');te.innerHTML='';"
        "ms.forEach(m=>{const d=document.createElement('div');d.className='metric';d.innerHTML='<div class=\"val mono\">'+m.v.toFixed(2)+' <span style=\"font-size:11px\">'+escHtml(m.unit)+'</span></div><div class=\"lbl\">'+escHtml(m.label)+'</div>';te.appendChild(d);});"
        "const ch=DECK.challenge,m1=ms.find(x=>x.id===ch.metricId),m2=ch.secId?ms.find(x=>x.id===ch.secId):null;"
        "const ok=(m1&&m1.v>=ch.min&&m1.v<=ch.max)&&(!m2||m2.v>=ch.secMin);"
        "const ce=document.getElementById('chal');ce.className='chal'+(ok?' pass':'');"
        "ce.innerHTML='<b>Now You Try '+(ok?'[SOLVED]':'[ACTIVE]')+'</b><div style=\"margin-top:4px\">'+escHtml(ch.prompt)+'</div><div style=\"margin-top:4px;color:var(--muted)\">Hint: '+escHtml(ch.hint)+'</div>';}"
        "function buildControls(){const vr=document.getElementById('variants');DECK.variants.forEach(v=>{const b=document.createElement('button');b.textContent=v.label;b.onclick=()=>{params=v.params.slice();buildSliders();updateUI();};vr.appendChild(b);});buildSliders();}"
        "function buildSliders(){const sl=document.getElementById('sliders');sl.innerHTML='';DECK.sliders.forEach((s,i)=>{const r=document.createElement('div');r.className='slider-row';"
        "r.innerHTML='<div class=\"slider-head\"><span>'+escHtml(s.label)+'</span><span class=\"mono\" id=\"sv_'+i+'\">'+params[i].toFixed(2)+' '+escHtml(s.unit)+'</span></div>';"
        "const inp=document.createElement('input');inp.type='range';inp.min=s.min;inp.max=s.max;inp.step=s.step;inp.value=params[i];"
        "inp.oninput=()=>{params[i]=parseFloat(inp.value);document.getElementById('sv_'+i).textContent=params[i].toFixed(2)+' '+s.unit;updateUI();};r.appendChild(inp);sl.appendChild(r);});}"
        "document.getElementById('btn-prev').onclick=()=>{stepIdx=(stepIdx+DECK.steps.length-1)%DECK.steps.length;const s=DECK.steps[stepIdx];tYaw=s.yaw*Math.PI/180;tPitch=s.pitch*Math.PI/180;tZoom=s.zoom;updateUI();};"
        "document.getElementById('btn-next').onclick=()=>{stepIdx=(stepIdx+1)%DECK.steps.length;const s=DECK.steps[stepIdx];tYaw=s.yaw*Math.PI/180;tPitch=s.pitch*Math.PI/180;tZoom=s.zoom;updateUI();};"
        "document.getElementById('btn-theme').onclick=()=>{dark=!dark;document.body.classList.toggle('dark',dark);document.getElementById('btn-theme').textContent=dark?'Light Mode':'Dark Mode';};"
        "const cv=document.getElementById('cv');"
        "cv.onpointerdown=e=>{drag=true;lx=e.clientX;ly=e.clientY;};window.onpointerup=()=>{drag=false;};"
        "window.onpointermove=e=>{if(!drag)return;tYaw+=(e.clientX-lx)*0.008;tPitch=Math.max(-1.2,Math.min(1.2,tPitch+(e.clientY-ly)*0.008));lx=e.clientX;ly=e.clientY;};"
        "function startEngine(){if(DECK.engine==='C'){const ctx=cv.getContext('2d');function loop(t){const dpr=window.devicePixelRatio||1;const cw=Math.max(1,cv.clientWidth),ch=Math.max(1,cv.clientHeight);const tw=Math.max(1,Math.round(cw*dpr)),th=Math.max(1,Math.round(ch*dpr));if(cv.width!==tw||cv.height!==th){cv.width=tw;cv.height=th;}ctx.setTransform(dpr,0,0,dpr,0,0);const w=cw,h=ch;"
        "ctx.fillStyle=dark?'#111317':'#f6f5f0';ctx.fillRect(0,0,w,h);const focus=DECK.steps[stepIdx].focus||[];"
        "ctx.strokeStyle=dark?'#2e3645':'#c6c2b5';ctx.lineWidth=3;ctx.beginPath();DECK.nodes.forEach((n,i)=>{const x=n.x*w,y=n.y*h;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();"
        "const pulse=((t*0.0004)%1);const px=w*(0.14+0.72*pulse),py=h*0.5;ctx.fillStyle='#e86a1f';ctx.beginPath();ctx.arc(px,py,6,0,Math.PI*2);ctx.fill();"
        "DECK.nodes.forEach(n=>{const x=n.x*w,y=n.y*h,bw=n.w*w,bh=n.h*h,act=focus.length===0||focus.includes(n.id);"
        "ctx.globalAlpha=act?1:0.28;ctx.fillStyle=dark?'#1b2029':'#eceae2';ctx.strokeStyle=act?'rgb('+Math.round(n.rgb[0]*255)+','+Math.round(n.rgb[1]*255)+','+Math.round(n.rgb[2]*255)+')':(dark?'#333a47':'#c2beb1');"
        "ctx.lineWidth=act?2.5:1.2;ctx.fillRect(x-bw/2,y-bh/2,bw,bh);ctx.strokeRect(x-bw/2,y-bh/2,bw,bh);"
        "ctx.fillStyle=dark?'#f0efe9':'#1b1b19';ctx.font='600 13px ui-sans-serif';ctx.textAlign='center';ctx.fillText(n.label,x,y+4);ctx.font='11px ui-monospace';ctx.fillStyle=dark?'#9aa0ad':'#605e56';ctx.fillText(n.stage,x,y-14);});"
        "ctx.globalAlpha=1;requestAnimationFrame(loop);}requestAnimationFrame(loop);return;}"
        "const gl=cv.getContext('webgl2',{antialias:true});if(!gl)return;"
        "const vs=`#version 300 es\nlayout(location=0)in vec3 aP;layout(location=1)in vec3 aN;uniform mat4 uMVP;out vec3 vN;void main(){vN=aN;gl_Position=uMVP*vec4(aP,1.0);}`;"
        "const fs=`#version 300 es\nprecision highp float;in vec3 vN;uniform vec4 uCol;uniform float uLine;out vec4 oC;void main(){if(uLine>0.5){oC=uCol;return;}vec3 n=normalize(vN);float l=0.55+0.45*max(dot(n,normalize(vec3(0.5,0.8,0.6))),0.0);oC=vec4(uCol.rgb*l,uCol.a);}`;"
        "function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}"
        "const pg=gl.createProgram();gl.attachShader(pg,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pg,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pg);"
        "const uMVP=gl.getUniformLocation(pg,'uMVP'),uCol=gl.getUniformLocation(pg,'uCol'),uLine=gl.getUniformLocation(pg,'uLine');"
        "const gpuParts=DECK.parts.map(p=>{const pb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.pos),gl.STATIC_DRAW);"
        "const nb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,nb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.nrm),gl.STATIC_DRAW);"
        "const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(p.idx),gl.STATIC_DRAW);"
        "const eb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,eb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p.edges),gl.STATIC_DRAW);"
        "return {p,pb,nb,ib,eb,ic:p.idx.length,ec:p.edges.length/3};});"
        "let vpW=0,vpH=0;function loop(){const dpr=window.devicePixelRatio||1;const tw=Math.max(1,Math.round(cv.clientWidth*dpr)),th=Math.max(1,Math.round(cv.clientHeight*dpr));if(cv.width!==tw||cv.height!==th){cv.width=tw;cv.height=th;}if(vpW!==tw||vpH!==th){vpW=tw;vpH=th;gl.viewport(0,0,tw,th);}"
        "yaw+=(tYaw-yaw)*0.12;pitch+=(tPitch-pitch)*0.12;zoom+=(tZoom-zoom)*0.12;"
        "gl.clearColor(dark?0.067:0.965,dark?0.075:0.961,dark?0.090:0.941,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);"
        "const asp=cv.width/Math.max(1,cv.height),s=0.52*zoom,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);"
        "const m=new Float32Array([cy*s/asp,sy*sp*s,sy*cp*0.2,0, 0,cp*s,-sp*0.2,0, -sy*s/asp,cy*sp*s,cy*cp*0.2,0, 0,0,0,1]);"
        "gl.useProgram(pg);gl.uniformMatrix4fv(uMVP,false,m);const foc=DECK.steps[stepIdx].focus||[];"
        "gpuParts.forEach(g=>{const isF=foc.length===0||foc.includes(g.p.id);const rgb=dark?g.p.rgbDark:g.p.rgbLight;"
        "const col=isF?(g.p.isForce?rgb:[rgb[0]*0.72+0.28,rgb[1]*0.72+0.13,rgb[2]*0.72+0.04]):rgb;const op=isF?1.0:(g.p.isForce?0.18:0.28);"
        "gl.uniform1f(uLine,0);gl.uniform4f(uCol,col[0],col[1],col[2],op);gl.bindBuffer(gl.ARRAY_BUFFER,g.pb);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);"
        "gl.bindBuffer(gl.ARRAY_BUFFER,g.nb);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,g.ib);gl.drawElements(gl.TRIANGLES,g.ic,gl.UNSIGNED_INT,0);"
        "if(g.ec>0){gl.uniform1f(uLine,1);gl.uniform4f(uCol,dark?0.85:0.12,dark?0.87:0.12,dark?0.90:0.12,isF?0.55:0.14);gl.bindBuffer(gl.ARRAY_BUFFER,g.eb);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);gl.disableVertexAttribArray(1);gl.drawArrays(gl.LINES,0,g.ec);}});"
        "requestAnimationFrame(loop);}requestAnimationFrame(loop);}"
        "window.__studio={diagnostics:()=>({slug:DECK.slug,engine:DECK.engine,parts:DECK.parts.length,steps:DECK.steps.length,stepIdx,dark,telemetry:simModel(params)})};"
        "buildControls();updateUI();startEngine();"
        "</script></body></html>"
    )
    return html^

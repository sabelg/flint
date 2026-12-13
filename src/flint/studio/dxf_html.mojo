"""Single-File Self-Contained Offline Interactive CAD HTML Viewer (`flint.studio.dxf_html`).

Emits a zero-dependency offline `.html` CAD viewer (adapted from MLightCAD's
one-click HTML export) with smooth wheel zoom, drag pan, fit-to-extents,
per-layer visibility toggles, interactive 2-point distance measurement, and
optional revision-diff / scalloped revision-cloud overlay controls.
"""
from std.collections import List
from flint.assets.json_write import json_quote
from flint.procedural.dxf import (
    DXF_ELLIPSE,
    DXF_SPLINE,
    DxfDocument,
    DxfEntity,
    DxfLayer,
    aci_to_hex,
    entity_kind_name,
    expand_dxf_inserts,
    tessellate_dxf_ellipse,
    tessellate_dxf_spline,
)
from flint.procedural.dxf_diff import (
    DxfDiffReport,
    diff_status_name,
)


def _entity_to_json(e: DxfEntity, status: String) -> String:
    var pts = String("[")
    if e.kind == DXF_SPLINE:
        var spts = tessellate_dxf_spline(e, 8)
        for i in range(len(spts)):
            if i > 0:
                pts += ","
            pts += "[" + String(Float64(spts[i].x)) + "," + String(Float64(spts[i].y)) + "]"
    elif e.kind == DXF_ELLIPSE:
        var epts = tessellate_dxf_ellipse(e, 32)
        for i in range(len(epts)):
            if i > 0:
                pts += ","
            pts += "[" + String(Float64(epts[i].x)) + "," + String(Float64(epts[i].y)) + "]"
    else:
        for i in range(len(e.points)):
            if i > 0:
                pts += ","
            pts += "[" + String(Float64(e.points[i].x)) + "," + String(Float64(e.points[i].y)) + "]"
    pts += "]"
    var bulges = String("[")
    for i in range(len(e.bulges)):
        if i > 0:
            bulges += ","
        bulges += String(Float64(e.bulges[i]))
    bulges += "]"
    return (
        '{"kind":' + json_quote(entity_kind_name(e.kind))
        + ',"layer":' + json_quote(e.layer)
        + ',"status":' + json_quote(status)
        + ',"color":' + json_quote(aci_to_hex(e.aci_color) if e.aci_color > 0 else "")
        + ',"x0":' + String(Float64(e.x0))
        + ',"y0":' + String(Float64(e.y0))
        + ',"x1":' + String(Float64(e.x1))
        + ',"y1":' + String(Float64(e.y1))
        + ',"r":' + String(Float64(e.radius))
        + ',"ratio":' + String(Float64(e.ratio))
        + ',"rot":' + String(Float64(e.rotation_deg))
        + ',"a0":' + String(Float64(e.start_deg))
        + ',"a1":' + String(Float64(e.end_deg))
        + ',"closed":' + ("true" if e.closed else "false")
        + ',"pts":' + pts
        + ',"bulges":' + bulges
        + ',"text":' + json_quote(e.text)
        + ',"th":' + String(Float64(e.text_height)) + "}"
    )


def _layers_to_json(layers: List[DxfLayer]) -> String:
    var out = String("[")
    for i in range(len(layers)):
        if i > 0:
            out += ","
        ref ly = layers[i]
        out += (
            '{"name":' + json_quote(ly.name)
            + ',"color":' + json_quote(aci_to_hex(ly.aci_color))
            + ',"visible":' + ("true" if ly.visible else "false") + "}"
        )
    return out + "]"


def _build_offline_html(title: String, payload_json: String) -> String:
    var html = String("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n")
    html += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
    html += "<title>" + title + " — Flint Offline CAD Viewer</title>\n"
    html += "<style>\n"
    html += "*{box-sizing:border-box;margin:0;padding:0}body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;height:100vh;overflow:hidden}\n"
    html += "#side{width:260px;background:#1e293b;border-right:1px solid #334155;padding:14px;display:flex;flex-direction:column;gap:12px;overflow:auto}\n"
    html += "h1{font-size:15px;font-weight:600;color:#f8fafc}h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin-bottom:6px}\n"
    html += ".btn{background:#334155;color:#f1f5f9;border:1px solid #475569;border-radius:6px;padding:6px 10px;font-size:12px;cursor:pointer}.btn:hover{background:#475569}.btn.on{background:#2563eb;border-color:#3b82f6}\n"
    html += ".row{display:flex;gap:6px;flex-wrap:wrap}.layer{display:flex;align-items:center;gap:8px;font-size:12px;padding:3px 0}\n"
    html += ".swatch{width:10px;height:10px;border-radius:2px;display:inline-block}.stat{font-size:12px;color:#cbd5e1;line-height:1.6}\n"
    html += "#main{flex:1;position:relative;display:flex;flex-direction:column}#cv{flex:1;width:100%;height:100%;display:block;cursor:grab}\n"
    html += "#hud{position:absolute;bottom:10px;left:12px;background:rgba(15,23,42,.85);border:1px solid #334155;border-radius:6px;padding:5px 10px;font-size:12px;font-family:monospace;color:#cbd5e1}\n"
    html += "</style>\n</head>\n<body>\n"
    html += "<aside id=\"side\">\n<h1>" + title + "</h1>\n"
    html += "<div class=\"row\"><button class=\"btn\" id=\"bFit\">Fit</button><button class=\"btn\" id=\"bMeas\">Measure</button><button class=\"btn on\" id=\"bClouds\">Clouds</button></div>\n"
    html += "<div id=\"stats\" class=\"stat\"></div>\n"
    html += "<div><h2>Layers</h2><div id=\"layers\"></div></div>\n"
    html += "</aside>\n<main id=\"main\"><canvas id=\"cv\"></canvas><div id=\"hud\">x: 0.00  y: 0.00</div></main>\n"
    html += "<script>\nconst DATA = " + payload_json + ";\n"
    html += "const cv=document.getElementById('cv'),ctx=cv.getContext('2d'),hud=document.getElementById('hud');\n"
    html += "let cam={x:0,y:0,s:1},drag=null,measuring=false,mPts=[],showClouds=true;\n"
    html += "const layerVis={},layerCol={};for(const l of DATA.layers){layerVis[l.name]=l.visible;layerCol[l.name]=l.color;}\n"
    html += "const STATUS_COL={unchanged:'#64748b',deleted:'#ef4444',added:'#22c55e',modified:'#f59e0b'};\n"
    html += "function resize(){cv.width=cv.clientWidth*devicePixelRatio;cv.height=cv.clientHeight*devicePixelRatio;draw();}\n"
    html += "function w2s(x,y){return[(x-cam.x)*cam.s+cv.width/2,cv.height/2-(y-cam.y)*cam.s];}\n"
    html += "function s2w(sx,sy){return[(sx-cv.width/2)/cam.s+cam.x,(cv.height/2-sy)/cam.s+cam.y];}\n"
    html += "function bulgeArc(p0,p1,b){if(!b||Math.abs(b)<1e-4)return null;const dx=p1[0]-p0[0],dy=p1[1]-p0[1],d=Math.hypot(dx,dy);if(d<1e-5)return null;const th=4*Math.atan(b),sh=Math.sin(th/2);if(Math.abs(sh)<1e-6)return null;const r=Math.abs(d/(2*sh)),mx=(p0[0]+p1[0])/2,my=(p0[1]+p1[1])/2,nx=-dy/d,ny=dx/d;let h=r*Math.cos(th/2);if(b<0)h=-h;const cx=mx+nx*h,cy=my+ny*h,a0=Math.atan2(p0[1]-cy,p0[0]-cx);return{cx,cy,r,a0,th,b};}\n"
    html += "function snapWorld(w){const tol=12*devicePixelRatio/Math.max(1e-6,cam.s);let best=w,bd=tol;const chk=(x,y)=>{const d=Math.hypot(x-w[0],y-w[1]);if(d<bd){bd=d;best=[x,y];}};for(const e of DATA.entities){if(layerVis[e.layer]===false)continue;if(e.kind==='LINE'||e.kind==='DIMENSION'){chk(e.x0,e.y0);chk(e.x1,e.y1);}else if(e.kind==='CIRCLE'||e.kind==='ARC'||e.kind==='ELLIPSE'){chk(e.x0,e.y0);}else if((e.kind==='LWPOLYLINE'||e.kind==='SPLINE')&&e.pts){const n=e.pts.length,sc=e.closed?n:Math.max(0,n-1);for(let i=0;i<n;i++)chk(e.pts[i][0],e.pts[i][1]);if(e.kind==='LWPOLYLINE'&&e.bulges){for(let i=0;i<sc;i++){const arc=bulgeArc(e.pts[i],e.pts[(i+1)%n],e.bulges[i]||0);if(arc)chk(arc.cx,arc.cy);}}}}return best;}\n"
    html += "function fit(){let mnx=1e9,mny=1e9,mxx=-1e9,mxy=-1e9;const add=(x,y)=>{if(x<mnx)mnx=x;if(y<mny)mny=y;if(x>mxx)mxx=x;if(y>mxy)mxy=y;};\n"
    html += "for(const e of DATA.entities){if(e.kind==='LINE'||e.kind==='DIMENSION'){add(e.x0,e.y0);add(e.x1,e.y1);}else if(e.kind==='CIRCLE'||e.kind==='ARC'){add(e.x0-e.r,e.y0-e.r);add(e.x0+e.r,e.y0+e.r);}else if((e.kind==='LWPOLYLINE'||e.kind==='SPLINE'||e.kind==='ELLIPSE')&&e.pts&&e.pts.length>0){const n=e.pts.length,sc=e.closed?n:Math.max(0,n-1);for(const p of e.pts)add(p[0],p[1]);if(e.kind==='LWPOLYLINE'&&e.bulges){for(let i=0;i<sc;i++){const arc=bulgeArc(e.pts[i],e.pts[(i+1)%n],e.bulges[i]||0);if(arc){for(let k=1;k<8;k++){const a=arc.a0+arc.th*k/8;add(arc.cx+Math.cos(a)*arc.r,arc.cy+Math.sin(a)*arc.r);}}}}}else{add(e.x0,e.y0);}}\n"
    html += "if(mnx>mxx){mnx=0;mny=0;mxx=100;mxy=100;}cam.x=(mnx+mxx)/2;cam.y=(mny+mxy)/2;cam.s=0.82*Math.min(cv.width/Math.max(1e-3,mxx-mnx),cv.height/Math.max(1e-3,mxy-mny));draw();}\n"
    html += "function draw(){ctx.fillStyle='#0f172a';ctx.fillRect(0,0,cv.width,cv.height);ctx.lineWidth=1.5*devicePixelRatio;\n"
    html += "for(const e of DATA.entities){if(layerVis[e.layer]===false)continue;\n"
    html += "ctx.strokeStyle=DATA.is_diff?(STATUS_COL[e.status]||'#e2e8f0'):(e.color||layerCol[e.layer]||'#e2e8f0');ctx.fillStyle=ctx.strokeStyle;ctx.setLineDash(e.layer==='HIDDEN'?[6*devicePixelRatio,4*devicePixelRatio]:[]);\n"
    html += "if(e.kind==='LINE'){const a=w2s(e.x0,e.y0),b=w2s(e.x1,e.y1);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}\n"
    html += "else if(e.kind==='CIRCLE'){const c=w2s(e.x0,e.y0);ctx.beginPath();ctx.arc(c[0],c[1],Math.max(1,e.r*cam.s),0,Math.PI*2);ctx.stroke();}\n"
    html += "else if(e.kind==='ARC'){const c=w2s(e.x0,e.y0);ctx.beginPath();ctx.arc(c[0],c[1],Math.max(1,e.r*cam.s),-e.a1*Math.PI/180,-e.a0*Math.PI/180);ctx.stroke();}\n"
    html += "else if(e.kind==='ELLIPSE'&&e.pts&&e.pts.length>1){ctx.beginPath();const p0=w2s(e.pts[0][0],e.pts[0][1]);ctx.moveTo(p0[0],p0[1]);for(let i=1;i<e.pts.length;i++){const p=w2s(e.pts[i][0],e.pts[i][1]);ctx.lineTo(p[0],p[1]);}if(Math.abs((e.a1-e.a0)-Math.PI*2)<0.05)ctx.closePath();ctx.stroke();}\n"
    html += "else if(e.kind==='SPLINE'&&e.pts&&e.pts.length>1){ctx.beginPath();const p0=w2s(e.pts[0][0],e.pts[0][1]);ctx.moveTo(p0[0],p0[1]);for(let i=1;i<e.pts.length;i++){const p=w2s(e.pts[i][0],e.pts[i][1]);ctx.lineTo(p[0],p[1]);}if(e.closed)ctx.closePath();ctx.stroke();}\n"
    html += "else if(e.kind==='DIMENSION'){const a=w2s(e.x0,e.y0),b=w2s(e.x1,e.y1);const dx=b[0]-a[0],dy=b[1]-a[1],L=Math.max(1,Math.hypot(dx,dy)),nx=-dy/L,ny=dx/L,tk=5*devicePixelRatio;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.moveTo(a[0]-nx*tk,a[1]-ny*tk);ctx.lineTo(a[0]+nx*tk,a[1]+ny*tk);ctx.moveTo(b[0]-nx*tk,b[1]-ny*tk);ctx.lineTo(b[0]+nx*tk,b[1]+ny*tk);ctx.stroke();const dist=Math.hypot(e.x1-e.x0,e.y1-e.y0);const lbl=e.text&&e.text.length?e.text:(dist.toFixed(2)+' '+DATA.units);ctx.font=Math.max(10,11*devicePixelRatio)+'px monospace';ctx.fillText(lbl,(a[0]+b[0])/2+nx*tk*1.6,(a[1]+b[1])/2+ny*tk*1.6);}\n"
    html += "else if(e.kind==='LWPOLYLINE'&&e.pts.length>1){const n=e.pts.length,sc=e.closed?n:n-1;ctx.beginPath();const p0=w2s(e.pts[0][0],e.pts[0][1]);ctx.moveTo(p0[0],p0[1]);for(let i=0;i<sc;i++){const a=e.pts[i],b=e.pts[(i+1)%n],bg=(e.bulges&&i<e.bulges.length)?e.bulges[i]:0;const arc=bulgeArc(a,b,bg);if(arc){const c=w2s(arc.cx,arc.cy);ctx.arc(c[0],c[1],Math.max(0.5,arc.r*cam.s),-arc.a0,-(arc.a0+arc.th),arc.b>0);}else{const p=w2s(b[0],b[1]);ctx.lineTo(p[0],p[1]);}}ctx.stroke();}\n"
    html += "else if(e.kind==='TEXT'){const p=w2s(e.x0,e.y0);ctx.save();ctx.translate(p[0],p[1]);if(e.rot)ctx.rotate(-e.rot*Math.PI/180);ctx.font=Math.max(10,e.th*cam.s)+'px monospace';ctx.fillText(e.text,0,0);ctx.restore();}}\n"
    html += "ctx.setLineDash([]);\n"
    html += "if(showClouds&&DATA.clouds){ctx.strokeStyle='#f43f5e';ctx.lineWidth=2*devicePixelRatio;for(const cl of DATA.clouds){if(cl.pts.length<3)continue;ctx.beginPath();const p0=w2s(cl.pts[0][0],cl.pts[0][1]);ctx.moveTo(p0[0],p0[1]);for(let i=1;i<cl.pts.length;i++){const p=w2s(cl.pts[i][0],cl.pts[i][1]);ctx.lineTo(p[0],p[1]);}ctx.closePath();ctx.stroke();}}\n"
    html += "if(mPts.length===2){const a=w2s(mPts[0][0],mPts[0][1]),b=w2s(mPts[1][0],mPts[1][1]);ctx.strokeStyle='#38bdf8';ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}}\n"
    html += "const ldiv=document.getElementById('layers');for(const l of DATA.layers){const d=document.createElement('label');d.className='layer';const cb=document.createElement('input');cb.type='checkbox';cb.checked=l.visible;cb.onchange=()=>{layerVis[l.name]=cb.checked;draw();};const sw=document.createElement('span');sw.className='swatch';sw.style.background=l.color;d.append(cb,sw,document.createTextNode(l.name));ldiv.appendChild(d);}\n"
    html += "document.getElementById('stats').textContent=DATA.summary;\n"
    html += "document.getElementById('bFit').onclick=fit;const bm=document.getElementById('bMeas');bm.onclick=()=>{measuring=!measuring;mPts=[];bm.classList.toggle('on',measuring);draw();};\n"
    html += "const bc=document.getElementById('bClouds');bc.onclick=()=>{showClouds=!showClouds;bc.classList.toggle('on',showClouds);draw();};\n"
    html += "cv.addEventListener('wheel',ev=>{ev.preventDefault();const f=ev.deltaY<0?1.15:1/1.15;const rect=cv.getBoundingClientRect();const sx=(ev.clientX-rect.left)*devicePixelRatio,sy=(ev.clientY-rect.top)*devicePixelRatio;const w0=s2w(sx,sy);cam.s*=f;const w1=s2w(sx,sy);cam.x+=w0[0]-w1[0];cam.y+=w0[1]-w1[1];draw();},{passive:false});\n"
    html += "cv.addEventListener('mousedown',ev=>{const rect=cv.getBoundingClientRect();const sx=(ev.clientX-rect.left)*devicePixelRatio,sy=(ev.clientY-rect.top)*devicePixelRatio;if(measuring){const w=snapWorld(s2w(sx,sy));if(mPts.length>=2)mPts=[w];else mPts.push(w);if(mPts.length===2){const d=Math.hypot(mPts[1][0]-mPts[0][0],mPts[1][1]-mPts[0][1]);hud.textContent='dist: '+d.toFixed(3)+' '+DATA.units;}draw();}else{drag={x:ev.clientX,y:ev.clientY,cx:cam.x,cy:cam.y};}});\n"
    html += "window.addEventListener('mousemove',ev=>{const rect=cv.getBoundingClientRect();const w=s2w((ev.clientX-rect.left)*devicePixelRatio,(ev.clientY-rect.top)*devicePixelRatio);if(!measuring||mPts.length<2)hud.textContent='x: '+w[0].toFixed(2)+'  y: '+w[1].toFixed(2)+' '+DATA.units;if(drag){cam.x=drag.cx-(ev.clientX-drag.x)*devicePixelRatio/cam.s;cam.y=drag.cy+(ev.clientY-drag.y)*devicePixelRatio/cam.s;draw();}});\n"
    html += "window.addEventListener('mouseup',()=>{drag=null;});window.addEventListener('resize',resize);resize();fit();\n"
    html += "</script>\n</body>\n</html>\n"
    return html


def export_dxf_viewer_html(doc: DxfDocument) -> String:
    """Exports a `DxfDocument` (with expanded `INSERT` blocks, `ELLIPSE`, `SPLINE`, `DIMENSION`) as a single self-contained offline HTML viewer."""
    var flat = expand_dxf_inserts(doc)
    var ents = String("[")
    for i in range(len(flat)):
        if i > 0:
            ents += ","
        ents += _entity_to_json(flat[i], "unchanged")
    ents += "]"
    var summary = (
        "Entities: " + String(len(flat))
        + " | Layers: " + String(len(doc.layers))
        + " | Units: " + doc.units
    )
    var payload = (
        '{"is_diff":false,"units":' + json_quote(doc.units)
        + ',"summary":' + json_quote(summary)
        + ',"layers":' + _layers_to_json(doc.layers)
        + ',"entities":' + ents
        + ',"clouds":[]}'
    )
    return _build_offline_html(doc.name, payload)


def export_dxf_diff_html(diff: DxfDiffReport, layers: List[DxfLayer]) -> String:
    """Exports a `DxfDiffReport` (with red/green/amber overlay & scalloped revision clouds) to offline HTML."""
    var ents = String("[")
    for i in range(len(diff.items)):
        if i > 0:
            ents += ","
        ents += _entity_to_json(diff.items[i].entity, diff_status_name(diff.items[i].status))
    ents += "]"

    var clouds = String("[")
    for ci in range(len(diff.clouds)):
        if ci > 0:
            clouds += ","
        ref cl = diff.clouds[ci]
        var cpts = String("[")
        for pi in range(len(cl.scallop_points)):
            if pi > 0:
                cpts += ","
            cpts += "[" + String(Float64(cl.scallop_points[pi].x)) + "," + String(Float64(cl.scallop_points[pi].y)) + "]"
        cpts += "]"
        clouds += '{"changed":' + String(cl.changed_count) + ',"pts":' + cpts + "}"
    clouds += "]"

    var summary = (
        "Unchanged: " + String(diff.unchanged_count)
        + " | Added: " + String(diff.added_count)
        + " | Deleted: " + String(diff.deleted_count)
        + " | Modified: " + String(diff.modified_count)
        + " | Clouds: " + String(len(diff.clouds))
    )
    var payload = (
        '{"is_diff":true,"units":' + json_quote(diff.units)
        + ',"summary":' + json_quote(summary)
        + ',"layers":' + _layers_to_json(layers)
        + ',"entities":' + ents
        + ',"clouds":' + clouds + "}"
    )
    return _build_offline_html(diff.old_name + " vs " + diff.new_name, payload)

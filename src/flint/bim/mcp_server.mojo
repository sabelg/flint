"""Local-First Pure-Mojo Flint BIM MCP Server (`flint.bim.mcp_server`).

Clean-room 100% Pure Mojo 1.3 Model Context Protocol (MCP `2025-03-26`, JSON-RPC 2.0) server
sharing the exact `BimSceneAuthority` used by Flint Studio & CLI (zero Python/Node deps):
  - Methods: `initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`
  - **14 MCP Tools**:
      `bim.scene_summary`, `bim.list_nodes`, `bim.get_node`, `bim.create_node`,
      `bim.update_node`, `bim.delete_node`, `bim.undo`, `bim.redo`,
      `bim.ingest_scan_points`, `bim.extract_scan_to_bim`, `bim.validate`,
      `bim.measure`, `bim.export_ifc`, `bim.export_obj`, `bim.save_project`
  - **3 MCP Resources**:
      `flint://bim/scene.json`, `flint://bim/diagnostics.json`, `flint://bim/schema.json`
"""

from std.collections import List
from std.math import sqrt
from flint.bim.graph import (
    BimNode,
    BimSceneAuthority,
    NODE_KIND_COUNT,
    PROVENANCE_INFERRED,
    PROVENANCE_MEASURED,
    PROVENANCE_PROPOSED,
    PROVENANCE_UNKNOWN,
    node_kind_from_name,
    node_kind_name,
    provenance_from_name,
    provenance_name,
)
from flint.bim.geom_builder import (
    export_bim_glb,
    export_bim_obj_detailed,
    export_bim_stl,
    export_ifc4_step_geom,
)
from flint.bim.scan_to_bim import (
    DIAG_ERROR,
    DIAG_WARNING,
    extract_building_ransac,
    ingest_point_cloud_scan,
    validate_bim_graph,
)
from flint.core.json import JsonDocument, parse_json
from flint.platform.os import write_bytes

comptime FLINT_BIM_MCP_PROTOCOL: String = "2025-03-26"
comptime FLINT_BIM_MCP_VERSION: String = "1.0.0"


def _str_to_bytes(s: String) -> List[UInt8]:
    var sp = s.as_bytes()
    var n = len(sp)
    var b = List[UInt8](capacity=n)
    for i in range(n):
        b.append(sp[i])
    return b^


def _esc(s: String) -> String:
    var out = String()
    for i in range(s.byte_length()):
        var ch = s[byte=i]
        if ch == '"':
            out += '\\"'
        elif ch == "\\":
            out += "\\\\"
        elif ch == "\n":
            out += "\\n"
        elif ch == "\r":
            out += "\\r"
        elif ch == "\t":
            out += "\\t"
        else:
            out += ch
    return out


def _rpc_ok(id_json: String, result_json: String) -> String:
    return '{"jsonrpc":"2.0","id":' + id_json + ',"result":' + result_json + '}'


def _rpc_err(id_json: String, code: Int, message: String) -> String:
    return (
        '{"jsonrpc":"2.0","id":' + id_json
        + ',"error":{"code":' + String(code)
        + ',"message":"' + _esc(message) + '"}}'
    )


def _tool_result_text(payload: String, is_error: Bool = False) -> String:
    return (
        '{"content":[{"type":"text","text":"' + _esc(payload)
        + '"}],"isError":' + ("true" if is_error else "false") + '}'
    )


def _extract_id_json(doc: JsonDocument, root: Int) -> String:
    var id_n = doc.object_get(root, "id")
    if id_n < 0:
        return "null"
    var s = doc.text(id_n, "")
    if s.byte_length() > 0:
        return '"' + _esc(s) + '"'
    var nt = doc.number_text(id_n)
    if nt.byte_length() > 0:
        return nt
    return "0"


struct FlintBimMcpServer(Movable):
    """Stateful local-first MCP JSON-RPC 2.0 host over `BimSceneAuthority`."""

    var auth: BimSceneAuthority
    var requests_handled: Int

    def __init__(out self, var auth: BimSceneAuthority):
        self.auth = auth^
        self.requests_handled = 0

    def handle_json_rpc(mut self, request_line: String) -> String:
        """Process one JSON-RPC 2.0 MCP request string and return the JSON-RPC response."""
        self.requests_handled += 1
        var doc = parse_json(_str_to_bytes(request_line))
        var root = doc.root
        if root < 0:
            return _rpc_err("null", -32700, "Parse error: invalid JSON")
        var id_json = _extract_id_json(doc, root)
        var method_n = doc.object_get(root, "method")
        if method_n < 0:
            return _rpc_err(id_json, -32600, "Invalid Request: missing method")
        var method = doc.text(method_n)
        var params_n = doc.object_get(root, "params")

        if method == "initialize":
            var res = (
                '{"protocolVersion":"' + FLINT_BIM_MCP_PROTOCOL
                + '","serverInfo":{"name":"flint-bim-mcp","version":"' + FLINT_BIM_MCP_VERSION
                + '"},"capabilities":{"tools":{},"resources":{}}}'
            )
            return _rpc_ok(id_json, res)

        if method == "tools/list":
            return _rpc_ok(id_json, _tools_manifest_json())

        if method == "resources/list":
            var res = (
                '{"resources":['
                + '{"uri":"flint://bim/scene.json","name":"Live BIM Graph","mimeType":"application/json"},'
                + '{"uri":"flint://bim/diagnostics.json","name":"AECO/IBC/Clash Diagnostics","mimeType":"application/json"},'
                + '{"uri":"flint://bim/schema.json","name":"43 Semantic Node Kinds & Provenance Tiers","mimeType":"application/json"}'
                + ']}'
            )
            return _rpc_ok(id_json, res)

        if method == "resources/read":
            var uri = doc.text(doc.object_get(params_n, "uri")) if params_n >= 0 else String("")
            if uri == "flint://bim/scene.json":
                var txt = self.auth.export_graph_json()
                return _rpc_ok(id_json, '{"contents":[{"uri":"' + uri + '","mimeType":"application/json","text":"' + _esc(txt) + '"}]}')
            if uri == "flint://bim/diagnostics.json":
                var txt = self._diagnostics_json()
                return _rpc_ok(id_json, '{"contents":[{"uri":"' + uri + '","mimeType":"application/json","text":"' + _esc(txt) + '"}]}')
            if uri == "flint://bim/schema.json":
                var txt = _schema_json()
                return _rpc_ok(id_json, '{"contents":[{"uri":"' + uri + '","mimeType":"application/json","text":"' + _esc(txt) + '"}]}')
            return _rpc_err(id_json, -32002, "Unknown resource URI: " + uri)

        if method == "tools/call":
            if params_n < 0:
                return _rpc_err(id_json, -32602, "Missing params for tools/call")
            var tname = doc.text(doc.object_get(params_n, "name"))
            var args_n = doc.object_get(params_n, "arguments")
            return _rpc_ok(id_json, self._dispatch_tool(doc, tname, args_n))

        return _rpc_err(id_json, -32601, "Method not found: " + method)

    def _diagnostics_json(self) -> String:
        var diags = validate_bim_graph(self.auth)
        var errs = 0; var warns = 0
        var out = String('{"diagnostics":[')
        for i in range(len(diags)):
            if i > 0:
                out += ","
            out += diags[i].to_json()
            if diags[i].severity == DIAG_ERROR:
                errs += 1
            elif diags[i].severity == DIAG_WARNING:
                warns += 1
        out += '],"errors":' + String(errs) + ',"warnings":' + String(warns) + ',"valid":' + ("true" if errs == 0 else "false") + '}'
        return out

    def _dispatch_tool(mut self, doc: JsonDocument, name: String, args: Int) -> String:
        if name == "bim.scene_summary":
            var b = self.auth.scene_bounds()
            var payload = (
                '{"project":"' + _esc(self.auth.project_name)
                + '","active_nodes":' + String(self.auth.active_node_count())
                + ',"scan_layers":' + String(len(self.auth.scan_layers))
                + ',"history_cursor":' + String(self.auth.history_cursor)
                + ',"provenance":{"measured":' + String(self.auth.count_by_provenance(PROVENANCE_MEASURED))
                + ',"inferred":' + String(self.auth.count_by_provenance(PROVENANCE_INFERRED))
                + ',"unknown":' + String(self.auth.count_by_provenance(PROVENANCE_UNKNOWN))
                + ',"proposed":' + String(self.auth.count_by_provenance(PROVENANCE_PROPOSED))
                + '},"bounds":{"min":[' + String(b.min_x) + ',' + String(b.min_y) + ',' + String(b.min_z)
                + '],"max":[' + String(b.max_x) + ',' + String(b.max_y) + ',' + String(b.max_z) + ']}}'
            )
            return _tool_result_text(payload)

        if name == "bim.list_nodes":
            var filter_kind = -1
            var filter_prov = -1
            if args >= 0:
                var kn = doc.object_get(args, "kind")
                if kn >= 0:
                    filter_kind = node_kind_from_name(doc.text(kn))
                var pn = doc.object_get(args, "provenance")
                if pn >= 0:
                    filter_prov = provenance_from_name(doc.text(pn))
            var out = String('{"nodes":[')
            var first = True
            for i in range(len(self.auth.nodes)):
                if not self.auth.nodes[i].alive:
                    continue
                if filter_kind >= 0 and self.auth.nodes[i].kind != filter_kind:
                    continue
                if filter_prov >= 0 and self.auth.nodes[i].provenance != filter_prov:
                    continue
                if not first:
                    out += ","
                out += self.auth.nodes[i].to_json()
                first = False
            out += ']}'
            return _tool_result_text(out)

        if name == "bim.get_node":
            var nid = doc.integer(doc.object_get(args, "id"), -1) if args >= 0 else -1
            var opt = self.auth.get_node(nid)
            if not opt:
                return _tool_result_text('{"error":"Node not found: ' + String(nid) + '"}', True)
            return _tool_result_text(opt.value().to_json())

        if name == "bim.create_node":
            if args < 0:
                return _tool_result_text('{"error":"Missing arguments"}', True)
            var kind_s = doc.text(doc.object_get(args, "kind"), "")
            var kind = node_kind_from_name(kind_s)
            if kind < 0:
                return _tool_result_text('{"error":"Unknown node kind: ' + kind_s + '"}', True)
            var label = doc.text(doc.object_get(args, "name"), kind_s)
            var parent_id = doc.integer(doc.object_get(args, "parent_id"), -1)
            var host_id = doc.integer(doc.object_get(args, "host_id"), -1)
            var level_id = doc.integer(doc.object_get(args, "level_id"), -1)
            var x = Float32(doc.number(doc.object_get(args, "x"), 0.0))
            var y = Float32(doc.number(doc.object_get(args, "y"), 0.0))
            var z = Float32(doc.number(doc.object_get(args, "z"), 0.0))
            var yaw = Float32(doc.number(doc.object_get(args, "yaw_rad"), 0.0))
            var sx = Float32(doc.number(doc.object_get(args, "size_x"), 1.0))
            var sy = Float32(doc.number(doc.object_get(args, "size_y"), 1.0))
            var sz = Float32(doc.number(doc.object_get(args, "size_z"), 1.0))
            var prov_s = doc.text(doc.object_get(args, "provenance"), "proposed")
            var prov = provenance_from_name(prov_s)
            var mat = doc.text(doc.object_get(args, "material"), "concrete")
            var author = doc.text(doc.object_get(args, "author"), "agent:mcp")
            var nid = self.auth.create_node(
                kind=kind, name=label, parent_id=parent_id, host_id=host_id, level_id=level_id,
                x=x, y=y, z=z, yaw_rad=yaw, size_x=sx, size_y=sy, size_z=sz,
                provenance=prov, author=author, material=mat, reason="mcp_create_node",
            )
            return _tool_result_text('{"created_id":' + String(nid) + ',"kind":"' + kind_s + '","provenance":"' + provenance_name(prov) + '"}')

        if name == "bim.update_node":
            if args < 0:
                return _tool_result_text('{"error":"Missing arguments"}', True)
            var nid = doc.integer(doc.object_get(args, "id"), -1)
            var opt = self.auth.get_node(nid)
            if not opt:
                return _tool_result_text('{"error":"Node not found: ' + String(nid) + '"}', True)
            var nd = opt.value().copy()
            var nn = doc.object_get(args, "name")
            if nn >= 0: nd.name = doc.text(nn)
            var xn = doc.object_get(args, "x")
            if xn >= 0: nd.x = Float32(doc.number(xn))
            var yn = doc.object_get(args, "y")
            if yn >= 0: nd.y = Float32(doc.number(yn))
            var zn = doc.object_get(args, "z")
            if zn >= 0: nd.z = Float32(doc.number(zn))
            var sxn = doc.object_get(args, "size_x")
            if sxn >= 0: nd.size_x = Float32(doc.number(sxn))
            var syn = doc.object_get(args, "size_y")
            if syn >= 0: nd.size_y = Float32(doc.number(syn))
            var szn = doc.object_get(args, "size_z")
            if szn >= 0: nd.size_z = Float32(doc.number(szn))
            var pn = doc.object_get(args, "provenance")
            if pn >= 0: nd.provenance = provenance_from_name(doc.text(pn))
            var mn = doc.object_get(args, "material")
            if mn >= 0: nd.material = doc.text(mn)
            var author = doc.text(doc.object_get(args, "author"), "agent:mcp")
            _ = self.auth.update_node(nid, nd^, author, "mcp_update_node")
            return _tool_result_text('{"updated_id":' + String(nid) + '}')

        if name == "bim.delete_node":
            var nid = doc.integer(doc.object_get(args, "id"), -1) if args >= 0 else -1
            var author = doc.text(doc.object_get(args, "author"), "agent:mcp") if args >= 0 else String("agent:mcp")
            var ok = self.auth.delete_node(nid, author, "mcp_delete_node")
            if not ok:
                return _tool_result_text('{"error":"Node not found: ' + String(nid) + '"}', True)
            return _tool_result_text('{"deleted_id":' + String(nid) + '}')

        if name == "bim.undo":
            var ok = self.auth.undo()
            return _tool_result_text('{"undone":' + ("true" if ok else "false") + ',"history_cursor":' + String(self.auth.history_cursor) + '}')

        if name == "bim.redo":
            var ok = self.auth.redo()
            return _tool_result_text('{"redone":' + ("true" if ok else "false") + ',"history_cursor":' + String(self.auth.history_cursor) + '}')

        if name == "bim.ingest_scan_points":
            var sname = doc.text(doc.object_get(args, "name"), "Uploaded Scan") if args >= 0 else String("Uploaded Scan")
            var pts_n = doc.object_get(args, "points_xyz") if args >= 0 else -1
            var pts = List[Float32]()
            if pts_n >= 0:
                var sz = doc.array_size(pts_n)
                for i in range(sz):
                    pts.append(Float32(doc.number(doc.at(pts_n, i), 0.0)))
            var n_pts = len(pts) // 3
            var cols = List[UInt8](length=n_pts * 3, fill=UInt8(180))
            var confs = List[Float32](length=n_pts, fill=Float32(1.0))
            var sid = ingest_point_cloud_scan(self.auth, sname, "agent:mcp_scan", pts^, cols^, confs^)
            return _tool_result_text('{"scan_node_id":' + String(sid) + ',"points":' + String(n_pts) + '}')

        if name == "bim.extract_scan_to_bim":
            var sid = doc.integer(doc.object_get(args, "scan_node_id"), -1) if args >= 0 else -1
            var rep = extract_building_ransac(self.auth, sid)
            var payload = (
                '{"scan_node_id":' + String(rep.scan_node_id)
                + ',"level_id":' + String(rep.level_id)
                + ',"slab_id":' + String(rep.slab_id)
                + ',"ceiling_id":' + String(rep.ceiling_id)
                + ',"walls_created":' + String(len(rep.wall_ids))
                + ',"columns_created":' + String(len(rep.column_ids))
                + ',"floor_y":' + String(rep.floor_y)
                + ',"ceiling_y":' + String(rep.ceiling_y)
                + ',"mean_wall_rmse_m":' + String(rep.mean_wall_rmse_m) + '}'
            )
            return _tool_result_text(payload)

        if name == "bim.validate":
            return _tool_result_text(self._diagnostics_json())

        if name == "bim.measure":
            var id_a = doc.integer(doc.object_get(args, "node_a"), -1) if args >= 0 else -1
            var id_b = doc.integer(doc.object_get(args, "node_b"), -1) if args >= 0 else -1
            var na = self.auth.get_node(id_a)
            var nb = self.auth.get_node(id_b)
            if not na or not nb:
                return _tool_result_text('{"error":"Both node_a and node_b must exist"}', True)
            var a = na.value().copy()
            var b = nb.value().copy()
            var dx = b.x - a.x; var dy = b.y - a.y; var dz = b.z - a.z
            var dist = sqrt(dx * dx + dy * dy + dz * dz)
            var payload = (
                '{"node_a":' + String(id_a) + ',"node_b":' + String(id_b)
                + ',"center_distance_m":' + String(dist)
                + ',"volume_a_m3":' + String(a.world_aabb().volume())
                + ',"volume_b_m3":' + String(b.world_aabb().volume()) + '}'
            )
            return _tool_result_text(payload)

        if name == "bim.export_ifc":
            var step = export_ifc4_step_geom(self.auth)
            var path = doc.text(doc.object_get(args, "path"), "") if args >= 0 else String("")
            if path.byte_length() > 0:
                var raw = _str_to_bytes(step)
                _ = write_bytes(path, raw)
                return _tool_result_text('{"exported_path":"' + _esc(path) + '","bytes":' + String(step.byte_length()) + '}')
            return _tool_result_text(step)

        if name == "bim.export_obj":
            var obj = export_bim_obj_detailed(self.auth)
            var path = doc.text(doc.object_get(args, "path"), "") if args >= 0 else String("")
            if path.byte_length() > 0:
                var raw = _str_to_bytes(obj)
                _ = write_bytes(path, raw)
                return _tool_result_text('{"exported_path":"' + _esc(path) + '","bytes":' + String(obj.byte_length()) + '}')
            return _tool_result_text(obj)

        if name == "bim.export_glb":
            var path = doc.text(doc.object_get(args, "path"), "flint_bim_scene.glb") if args >= 0 else String("flint_bim_scene.glb")
            var glb = export_bim_glb(self.auth, False)
            var n_bytes = len(glb)
            _ = write_bytes(path, glb)
            return _tool_result_text('{"exported_path":"' + _esc(path) + '","bytes":' + String(n_bytes) + '}')

        if name == "bim.export_stl":
            var path = doc.text(doc.object_get(args, "path"), "flint_bim_scene.stl") if args >= 0 else String("flint_bim_scene.stl")
            var stl = export_bim_stl(self.auth)
            var n_bytes = len(stl)
            _ = write_bytes(path, stl)
            return _tool_result_text('{"exported_path":"' + _esc(path) + '","bytes":' + String(n_bytes) + '}')

        if name == "bim.save_project":
            var path = doc.text(doc.object_get(args, "path"), "flint_bim_scene.json") if args >= 0 else String("flint_bim_scene.json")
            var js = self.auth.export_graph_json()
            var raw = _str_to_bytes(js)
            _ = write_bytes(path, raw)
            return _tool_result_text('{"saved_path":"' + _esc(path) + '","bytes":' + String(js.byte_length()) + '}')

        return _tool_result_text('{"error":"Unknown tool: ' + name + '"}', True)


def _schema_json() -> String:
    var out = String('{"provenance":["measured","inferred","unknown","proposed"],"node_kinds":[')
    for k in range(NODE_KIND_COUNT):
        if k > 0:
            out += ","
        out += '"' + node_kind_name(k) + '"'
    out += ']}'
    return out


def _tools_manifest_json() -> String:
    return (
        '{"tools":['
        + '{"name":"bim.scene_summary","description":"Inspect active nodes, provenance counts, scan layers, and scene bounds"},'
        + '{"name":"bim.list_nodes","description":"List building graph nodes filtered by kind or provenance"},'
        + '{"name":"bim.get_node","description":"Inspect one semantic node by id"},'
        + '{"name":"bim.create_node","description":"Create any of 43 AECO/MEP/Scan node types with provenance & attribution"},'
        + '{"name":"bim.update_node","description":"Update node geometry, material, or promote provenance tier"},'
        + '{"name":"bim.delete_node","description":"Reversibly delete a building node"},'
        + '{"name":"bim.undo","description":"Undo the last attributable graph transaction"},'
        + '{"name":"bim.redo","description":"Redo the last undone transaction"},'
        + '{"name":"bim.ingest_scan_points","description":"Ingest measured metric 3D scan points as a NODE_SCAN layer"},'
        + '{"name":"bim.extract_scan_to_bim","description":"Infer floor slab, ceiling, walls, and columns over a NODE_SCAN layer"},'
        + '{"name":"bim.validate","description":"Run IBC headroom/door, opening-host, MEP-structural clash, and scan-drift checks"},'
        + '{"name":"bim.measure","description":"Compute metric 3D distance and AABB volumes between two nodes"},'
        + '{"name":"bim.export_ifc","description":"Export building graph as ISO-10303-21 IFC4X3 STEP with IFCEXTRUDEDAREASOLID & Pset_FlintProvenance"},'
        + '{"name":"bim.export_obj","description":"Export true boolean-cut 3D Wavefront OBJ mesh"},'
        + '{"name":"bim.export_glb","description":"Export Binary glTF 2.0 (.glb) 3D mesh with PBR normals & vertex colors"},'
        + '{"name":"bim.export_stl","description":"Export Binary STL 3D mesh"},'
        + '{"name":"bim.save_project","description":"Persist local-first building graph JSON to disk"}'
        + ']}'
    )

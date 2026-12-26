"""Flint Pure-Mojo 1.3 Typed SSA IR, GVN, CFG-DCE, Control-Dependence Uniformity & Multi-Statement Inliner (`flint.render.mojo_ssa_ir`).

Provides Frontier 2 compiler infrastructure for Flint's Pure-Mojo GPU shader compiler:
  1. Typed SSA IR (`SsaInst`, `SsaBlock`, `SsaFunction`, `SsaOptReport`) with explicit
     CFG predecessor/successor edges and per-value/per-block uniformity metadata.
  2. Global Value Numbering (`run_ssa_gvn`) across the dominator tree with commutative
     operator canonicalization and dominator-scoped value tables.
  3. CFG Dead-Code Elimination (`run_ssa_cfg_dce`) via reachability + backward liveness
     worklist from side-effecting roots (`Store`, `Return`, `Barrier`, `WorkgroupBarrier`,
     `ImageWrite`, `Atomic`, `Branch`, `BranchCond`, `Switch`).
  4. Control-Dependence Uniformity Analysis (`analyze_cfg_uniformity`) using iterative
     Cooper-Harvey-Kennedy post-dominators and Ferrante-Ottenstein-Warren control-dependence
     taint propagation matching WGSL Section 14 (flags `WorkgroupBarrier`, `SubgroupAdd`,
     `TextureSample` inside non-uniformly controlled blocks, including post-early-return).
  5. Multi-Statement WGSL Helper Inliner (`inline_multi_stmt_wgsl_helpers`) with clean
     alpha-renaming (`_inl0_<var>`) for 2..8-statement helpers ending in a single `return`.
  6. High-level WGSL lowering & analysis entry (`analyze_wgsl_with_ssa_ir`).
  7. Active WGSL-optimizing pass (`apply_ssa_ir_optimizations_to_wgsl`) wired into `-O3`:
     single-use pure multi-statement helper inlining, dominating-scope GVN rewrite,
     fixed-point pure dead-`let` CFG-DCE, and WGSL §14 uniformity verification.
"""

from std.collections import Dict, List


# ============================================================================
# 1. Typed SSA IR Structures
# ============================================================================


struct SsaInst(Copyable, Movable):
    """Single typed SSA instruction within a basic block."""

    var id: Int
    var op: String
    var result_type: String
    var args: List[Int]
    var imm_str: String
    var block_id: Int
    var is_uniform: Bool
    var dead: Bool

    def __init__(
        out self,
        id: Int,
        op: String,
        result_type: String = "f32",
        var args: List[Int] = List[Int](),
        imm_str: String = "",
        block_id: Int = 0,
        is_uniform: Bool = True,
        dead: Bool = False,
    ):
        self.id = id
        self.op = op
        self.result_type = result_type
        self.args = args^
        self.imm_str = imm_str
        self.block_id = block_id
        self.is_uniform = is_uniform
        self.dead = dead

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.op = copy.op
        self.result_type = copy.result_type
        self.args = copy.args.copy()
        self.imm_str = copy.imm_str
        self.block_id = copy.block_id
        self.is_uniform = copy.is_uniform
        self.dead = copy.dead


struct SsaBlock(Copyable, Movable):
    """Single CFG basic block containing ordered SSA instruction IDs."""

    var id: Int
    var label: String
    var preds: List[Int]
    var succs: List[Int]
    var inst_ids: List[Int]
    var branch_uniform: Bool

    def __init__(
        out self,
        id: Int,
        label: String,
        var preds: List[Int] = List[Int](),
        var succs: List[Int] = List[Int](),
        var inst_ids: List[Int] = List[Int](),
        branch_uniform: Bool = True,
    ):
        self.id = id
        self.label = label
        self.preds = preds^
        self.succs = succs^
        self.inst_ids = inst_ids^
        self.branch_uniform = branch_uniform

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.preds = copy.preds.copy()
        self.succs = copy.succs.copy()
        self.inst_ids = copy.inst_ids.copy()
        self.branch_uniform = copy.branch_uniform


struct SsaFunction(Copyable, Movable):
    """Typed SSA function consisting of a CFG of `SsaBlock`s and flat `SsaInst` pool."""

    var name: String
    var blocks: List[SsaBlock]
    var insts: List[SsaInst]

    def __init__(out self, name: String):
        self.name = name
        self.blocks = List[SsaBlock]()
        self.insts = List[SsaInst]()

    def __init__(
        out self,
        name: String,
        var blocks: List[SsaBlock],
        var insts: List[SsaInst],
    ):
        self.name = name
        self.blocks = blocks^
        self.insts = insts^

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.blocks = copy.blocks.copy()
        self.insts = copy.insts.copy()

    def add_block(mut self, label: String, branch_uniform: Bool = True) -> Int:
        var bid = len(self.blocks)
        self.blocks.append(SsaBlock(bid, label, branch_uniform=branch_uniform))
        return bid

    def add_edge(mut self, from_block: Int, to_block: Int):
        if from_block < 0 or from_block >= len(self.blocks) or to_block < 0 or to_block >= len(self.blocks):
            return
        var has_succ = False
        for s in self.blocks[from_block].succs:
            if s == to_block:
                has_succ = True
                break
        if not has_succ:
            self.blocks[from_block].succs.append(to_block)
        var has_pred = False
        for p in self.blocks[to_block].preds:
            if p == from_block:
                has_pred = True
                break
        if not has_pred:
            self.blocks[to_block].preds.append(from_block)

    def add_inst(
        mut self,
        block_id: Int,
        op: String,
        result_type: String = "f32",
        var args: List[Int] = List[Int](),
        imm_str: String = "",
        is_uniform: Bool = True,
    ) -> Int:
        var iid = len(self.insts)
        self.insts.append(
            SsaInst(
                iid,
                op,
                result_type,
                args^,
                imm_str,
                block_id,
                is_uniform,
                False,
            )
        )
        if block_id >= 0 and block_id < len(self.blocks):
            self.blocks[block_id].inst_ids.append(iid)
        return iid


struct SsaOptReport(Copyable, Movable):
    """Summary report from SSA IR optimization & uniformity analysis passes."""

    var gvn_eliminated: Int
    var cfg_dce_eliminated: Int
    var multi_stmt_inlined: Int
    var uniformity_violations: List[String]
    var blocks_analyzed: Int
    var insts_analyzed: Int
    var ok: Bool

    def __init__(out self):
        self.gvn_eliminated = 0
        self.cfg_dce_eliminated = 0
        self.multi_stmt_inlined = 0
        self.uniformity_violations = List[String]()
        self.blocks_analyzed = 0
        self.insts_analyzed = 0
        self.ok = True

    def __init__(out self, *, copy: Self):
        self.gvn_eliminated = copy.gvn_eliminated
        self.cfg_dce_eliminated = copy.cfg_dce_eliminated
        self.multi_stmt_inlined = copy.multi_stmt_inlined
        self.uniformity_violations = copy.uniformity_violations.copy()
        self.blocks_analyzed = copy.blocks_analyzed
        self.insts_analyzed = copy.insts_analyzed
        self.ok = copy.ok


# ============================================================================
# 2. CFG Dominator & Post-Dominator Infrastructure
# ============================================================================


def _build_id_to_idx(func: SsaFunction) -> Dict[Int, Int]:
    var m = Dict[Int, Int]()
    for i in range(len(func.insts)):
        m[func.insts[i].id] = i
    return m^


def _build_block_id_to_idx(func: SsaFunction) -> Dict[Int, Int]:
    var m = Dict[Int, Int]()
    for i in range(len(func.blocks)):
        m[func.blocks[i].id] = i
    return m^


def _compute_dominators(
    func: SsaFunction,
) -> Tuple[List[Int], List[Bool], List[List[Int]]]:
    """Computes Cooper-Harvey-Kennedy immediate dominators, reachability, and dominator tree children."""
    var num_b = len(func.blocks)
    var idom = List[Int](length=num_b, fill=-1)
    var reachable = List[Bool](length=num_b, fill=False)
    var dom_children = List[List[Int]](capacity=num_b)
    for _ in range(num_b):
        dom_children.append(List[Int]())
    if num_b == 0:
        return (idom^, reachable^, dom_children^)

    var bid_map = _build_block_id_to_idx(func)
    var succs = List[List[Int]](capacity=num_b)
    var preds = List[List[Int]](capacity=num_b)
    for _ in range(num_b):
        succs.append(List[Int]())
        preds.append(List[Int]())
    for bi in range(num_b):
        for s_raw in func.blocks[bi].succs:
            var s_opt = bid_map.get(s_raw)
            if s_opt:
                var si = s_opt.value()
                succs[bi].append(si)
                preds[si].append(bi)

    # Iterative DFS postorder from entry block 0
    var postorder = List[Int](capacity=num_b)
    var dfs_node = List[Int]()
    var dfs_edge = List[Int]()
    reachable[0] = True
    dfs_node.append(0)
    dfs_edge.append(0)
    while len(dfs_node) > 0:
        var top = len(dfs_node) - 1
        var u = dfs_node[top]
        var ei = dfs_edge[top]
        if ei < len(succs[u]):
            dfs_edge[top] = ei + 1
            var v = succs[u][ei]
            if not reachable[v]:
                reachable[v] = True
                dfs_node.append(v)
                dfs_edge.append(0)
        else:
            postorder.append(u)
            _ = dfs_node.pop()
            _ = dfs_edge.pop()

    var n_rpo = len(postorder)
    var rpo = List[Int](capacity=n_rpo)
    var rpo_pos = List[Int](length=num_b, fill=-1)
    for i in range(n_rpo):
        var b = postorder[n_rpo - 1 - i]
        rpo.append(b)
        rpo_pos[b] = i

    idom[0] = 0
    var changed = True
    while changed:
        changed = False
        for ri in range(1, n_rpo):
            var b = rpo[ri]
            var new_idom = -1
            for p in preds[b]:
                if reachable[p] and idom[p] != -1:
                    if new_idom == -1:
                        new_idom = p
                    else:
                        var f1 = p
                        var f2 = new_idom
                        while f1 != f2:
                            while rpo_pos[f1] > rpo_pos[f2]:
                                f1 = idom[f1]
                            while rpo_pos[f2] > rpo_pos[f1]:
                                f2 = idom[f2]
                        new_idom = f1
            if new_idom != -1 and idom[b] != new_idom:
                idom[b] = new_idom
                changed = True

    for b in range(1, num_b):
        if reachable[b] and idom[b] >= 0:
            dom_children[idom[b]].append(b)

    return (idom^, reachable^, dom_children^)


def _compute_post_dominators(func: SsaFunction) -> Tuple[List[Int], List[List[Int]]]:
    """Computes immediate post-dominators using a virtual exit node `num_b`.

    Returns `(ipdom, succs_idx)` where `ipdom` has length `num_b + 1` and `ipdom[num_b] = num_b`.
    """
    var num_b = len(func.blocks)
    var exit_node = num_b
    var ipdom = List[Int](length=num_b + 1, fill=-1)
    var succs = List[List[Int]](capacity=num_b)
    for _ in range(num_b):
        succs.append(List[Int]())
    if num_b == 0:
        ipdom[0] = 0
        return (ipdom^, succs^)

    var bid_map = _build_block_id_to_idx(func)
    # Reversed CFG edges: rev_succs[v] contains predecessors of v in forward CFG
    var rev_succs = List[List[Int]](capacity=num_b + 1)
    var rev_preds = List[List[Int]](capacity=num_b + 1)
    for _ in range(num_b + 1):
        rev_succs.append(List[Int]())
        rev_preds.append(List[Int]())

    for bi in range(num_b):
        var out_deg = 0
        for s_raw in func.blocks[bi].succs:
            var s_opt = bid_map.get(s_raw)
            if s_opt:
                var si = s_opt.value()
                succs[bi].append(si)
                rev_succs[si].append(bi)
                rev_preds[bi].append(si)
                out_deg += 1
        if out_deg == 0:
            rev_succs[exit_node].append(bi)
            rev_preds[bi].append(exit_node)

    # Reverse DFS from virtual exit_node
    var rev_reach = List[Bool](length=num_b + 1, fill=False)
    var postorder = List[Int](capacity=num_b + 1)
    var dfs_node = List[Int]()
    var dfs_edge = List[Int]()
    rev_reach[exit_node] = True
    dfs_node.append(exit_node)
    dfs_edge.append(0)
    while len(dfs_node) > 0:
        var top = len(dfs_node) - 1
        var u = dfs_node[top]
        var ei = dfs_edge[top]
        if ei < len(rev_succs[u]):
            dfs_edge[top] = ei + 1
            var v = rev_succs[u][ei]
            if not rev_reach[v]:
                rev_reach[v] = True
                dfs_node.append(v)
                dfs_edge.append(0)
        else:
            postorder.append(u)
            _ = dfs_node.pop()
            _ = dfs_edge.pop()

    var n_rpo = len(postorder)
    var rpo = List[Int](capacity=n_rpo)
    var rpo_pos = List[Int](length=num_b + 1, fill=-1)
    for i in range(n_rpo):
        var b = postorder[n_rpo - 1 - i]
        rpo.append(b)
        rpo_pos[b] = i

    ipdom[exit_node] = exit_node
    var changed = True
    while changed:
        changed = False
        for ri in range(1, n_rpo):
            var b = rpo[ri]
            var new_ipdom = -1
            for p in rev_preds[b]:
                if rev_reach[p] and ipdom[p] != -1:
                    if new_ipdom == -1:
                        new_ipdom = p
                    else:
                        var f1 = p
                        var f2 = new_ipdom
                        while f1 != f2:
                            while rpo_pos[f1] > rpo_pos[f2]:
                                f1 = ipdom[f1]
                            while rpo_pos[f2] > rpo_pos[f1]:
                                f2 = ipdom[f2]
                        new_ipdom = f1
            if new_ipdom != -1 and ipdom[b] != new_ipdom:
                ipdom[b] = new_ipdom
                changed = True

    return (ipdom^, succs^)


# ============================================================================
# 3. Global Value Numbering (GVN) Pass
# ============================================================================


def _is_pure_gvn_op(op: String, imm_str: String) -> Bool:
    if (
        op == "Const"
        or op == "Add"
        or op == "Sub"
        or op == "Mul"
        or op == "Div"
        or op == "Mod"
        or op == "BitAnd"
        or op == "BitOr"
        or op == "BitXor"
        or op == "Shl"
        or op == "Shr"
        or op == "Eq"
        or op == "Ne"
        or op == "Lt"
        or op == "Le"
        or op == "Gt"
        or op == "Ge"
        or op == "And"
        or op == "Or"
        or op == "Neg"
        or op == "Not"
        or op == "Cast"
        or op == "Field"
        or op == "Ctor"
        or op == "Select"
        or op == "Min"
        or op == "Max"
    ):
        return True
    if op == "Call":
        if (
            imm_str == "sin"
            or imm_str == "cos"
            or imm_str == "abs"
            or imm_str == "floor"
            or imm_str == "ceil"
            or imm_str == "fract"
            or imm_str == "exp2"
            or imm_str == "log2"
            or imm_str == "sqrt"
            or imm_str == "inverseSqrt"
            or imm_str == "normalize"
            or imm_str == "length"
            or imm_str == "saturate"
            or imm_str == "pow"
            or imm_str == "min"
            or imm_str == "max"
            or imm_str == "clamp"
            or imm_str == "mix"
            or imm_str == "smoothstep"
            or imm_str == "step"
            or imm_str == "fma"
            or imm_str == "dot"
            or imm_str == "cross"
            or imm_str == "distance"
            or imm_str == "reflect"
            or imm_str == "select"
            or imm_str == "f32"
            or imm_str == "u32"
            or imm_str == "i32"
            or imm_str == "bool"
            or imm_str == "vec2"
            or imm_str == "vec3"
            or imm_str == "vec4"
            or imm_str == "vec2<f32>"
            or imm_str == "vec3<f32>"
            or imm_str == "vec4<f32>"
            or imm_str == "vec2<i32>"
            or imm_str == "vec2<u32>"
            or imm_str == "vec3<u32>"
            or imm_str == "vec4<u32>"
        ):
            return True
    return False


def _is_commutative_op(op: String, imm_str: String) -> Bool:
    if (
        op == "Add"
        or op == "Mul"
        or op == "BitAnd"
        or op == "BitOr"
        or op == "BitXor"
        or op == "Eq"
        or op == "Ne"
        or op == "And"
        or op == "Or"
        or op == "Min"
        or op == "Max"
    ):
        return True
    if op == "Call" and (imm_str == "min" or imm_str == "max" or imm_str == "dot"):
        return True
    return False


def _resolve_val_id(val_replace: Dict[Int, Int], raw_id: Int) -> Int:
    var cur = raw_id
    for _ in range(32):
        var nxt = val_replace.get(cur)
        if not nxt:
            break
        var target = nxt.value()
        if target == cur:
            break
        cur = target
    return cur


def _gvn_key(inst: SsaInst) -> String:
    var key = inst.op + "|" + inst.result_type + "|" + inst.imm_str + "|"
    var nargs = len(inst.args)
    if nargs == 2 and _is_commutative_op(inst.op, inst.imm_str):
        var a0 = inst.args[0]
        var a1 = inst.args[1]
        if a0 <= a1:
            key += String(a0) + "," + String(a1)
        else:
            key += String(a1) + "," + String(a0)
    else:
        for ai in range(nargs):
            if ai > 0:
                key += ","
            key += String(inst.args[ai])
    return key


def _gvn_dfs_block(
    mut func: SsaFunction,
    block_idx: Int,
    id_to_idx: Dict[Int, Int],
    dom_children: List[List[Int]],
    mut val_table: Dict[String, Int],
    mut val_replace: Dict[Int, Int],
    mut eliminated: Int,
):
    var inserted_keys = List[String]()
    var n_insts = len(func.blocks[block_idx].inst_ids)
    for k in range(n_insts):
        var iid = func.blocks[block_idx].inst_ids[k]
        var idx_opt = id_to_idx.get(iid)
        if not idx_opt:
            continue
        var idx = idx_opt.value()
        if func.insts[idx].dead:
            continue

        # Rewrite args with canonical dominating value IDs
        for ai in range(len(func.insts[idx].args)):
            func.insts[idx].args[ai] = _resolve_val_id(val_replace, func.insts[idx].args[ai])

        # Copy propagation for explicit Copy instructions
        if func.insts[idx].op == "Copy" and len(func.insts[idx].args) == 1:
            val_replace[func.insts[idx].id] = func.insts[idx].args[0]
            func.insts[idx].dead = True
            eliminated += 1
            continue

        if _is_pure_gvn_op(func.insts[idx].op, func.insts[idx].imm_str):
            var key = _gvn_key(func.insts[idx])
            var existing = val_table.get(key)
            if existing:
                val_replace[func.insts[idx].id] = existing.value()
                func.insts[idx].dead = True
                eliminated += 1
            else:
                val_table[key] = func.insts[idx].id
                inserted_keys.append(key)

    for child_b in dom_children[block_idx]:
        _gvn_dfs_block(
            func, child_b, id_to_idx, dom_children, val_table, val_replace, eliminated
        )

    # Pop scoped value table entries owned by this block
    for key in inserted_keys:
        _ = val_table.pop(key, 0)


def run_ssa_gvn(mut func: SsaFunction) -> Int:
    """Runs dominator-tree Global Value Numbering on `func`, returning eliminated instruction count."""
    if len(func.blocks) == 0 or len(func.insts) == 0:
        return 0
    var dom_res = _compute_dominators(func)
    var dom_children = dom_res[2].copy()
    var id_to_idx = _build_id_to_idx(func)
    var val_table = Dict[String, Int]()
    var val_replace = Dict[Int, Int]()
    var eliminated = 0

    _gvn_dfs_block(func, 0, id_to_idx, dom_children, val_table, val_replace, eliminated)

    # Final rewrite pass over all non-dead instructions (catches back-edge / Phi operands)
    if eliminated > 0:
        for i in range(len(func.insts)):
            if not func.insts[i].dead:
                for ai in range(len(func.insts[i].args)):
                    func.insts[i].args[ai] = _resolve_val_id(val_replace, func.insts[i].args[ai])

    return eliminated


# ============================================================================
# 4. CFG Dead-Code Elimination (CFG-DCE) Pass
# ============================================================================


def _is_side_effect_root(op: String, imm_str: String) -> Bool:
    if (
        op == "Store"
        or op == "Return"
        or op == "Barrier"
        or op == "WorkgroupBarrier"
        or op == "ImageWrite"
        or op == "Atomic"
        or op == "Branch"
        or op == "BranchCond"
        or op == "Switch"
        or op == "Merge"
    ):
        return True
    if op == "Call":
        if (
            imm_str == "workgroupBarrier"
            or imm_str == "storageBarrier"
            or imm_str == "textureStore"
            or imm_str == "atomicAdd"
            or imm_str == "atomicSub"
            or imm_str == "atomicMax"
            or imm_str == "atomicMin"
            or imm_str == "atomicExchange"
            or imm_str == "atomicCompareExchangeWeak"
        ):
            return True
    return False


def run_ssa_cfg_dce(mut func: SsaFunction) -> Int:
    """Runs reachability + backward liveness CFG-DCE on `func`, marking unused pure values dead."""
    var n_inst = len(func.insts)
    var n_blk = len(func.blocks)
    if n_inst == 0 or n_blk == 0:
        return 0

    var dom_res = _compute_dominators(func)
    var reachable = dom_res[1].copy()
    var id_to_idx = _build_id_to_idx(func)

    var live = List[Bool](length=n_inst, fill=False)
    var worklist = List[Int](capacity=n_inst)

    # Seed worklist with all side-effecting roots in reachable blocks
    for bi in range(n_blk):
        if not reachable[bi]:
            continue
        for iid in func.blocks[bi].inst_ids:
            var idx_opt = id_to_idx.get(iid)
            if not idx_opt:
                continue
            var idx = idx_opt.value()
            if func.insts[idx].dead:
                continue
            if _is_side_effect_root(func.insts[idx].op, func.insts[idx].imm_str):
                if not live[idx]:
                    live[idx] = True
                    worklist.append(idx)

    # Backward liveness propagation
    while len(worklist) > 0:
        var cur = worklist.pop()
        for arg_id in func.insts[cur].args:
            var a_opt = id_to_idx.get(arg_id)
            if not a_opt:
                continue
            var a_idx = a_opt.value()
            if not func.insts[a_idx].dead and not live[a_idx]:
                live[a_idx] = True
                worklist.append(a_idx)

    # Sweep dead instructions (including unreachable block instructions)
    var eliminated = 0
    for idx in range(n_inst):
        if not func.insts[idx].dead and not live[idx]:
            func.insts[idx].dead = True
            eliminated += 1

    return eliminated


# ============================================================================
# 5. Control-Dependence Uniformity Analysis (WGSL Section 14)
# ============================================================================


def _is_non_uniform_source_imm(imm_str: String) -> Bool:
    if (
        "global_invocation_id" in imm_str
        or "local_invocation_id" in imm_str
        or "local_invocation_index" in imm_str
        or "subgroup_invocation_id" in imm_str
        or "frag_coord" in imm_str
        or "vertex_index" in imm_str
        or "instance_index" in imm_str
        or imm_str == "uv"
        or imm_str == "frag_uv"
        or imm_str == "in_uv"
        or imm_str == "gid"
        or imm_str == "lid"
        or imm_str == "sg_inv"
    ):
        return True
    return False


def _requires_uniform_control_flow(op: String, imm_str: String) -> Bool:
    if (
        op == "WorkgroupBarrier"
        or op == "Barrier"
        or op == "SubgroupAdd"
        or op == "TextureSample"
    ):
        return True
    if op == "Call":
        if (
            imm_str == "workgroupBarrier"
            or imm_str == "storageBarrier"
            or imm_str == "subgroupAdd"
            or imm_str == "subgroupBroadcast"
            or imm_str == "subgroupShuffle"
            or imm_str == "textureSample"
            or imm_str == "dpdx"
            or imm_str == "dpdy"
            or imm_str == "fwidth"
        ):
            return True
    return False


def analyze_cfg_uniformity(func: SsaFunction) -> List[String]:
    """Computes data + control-dependence uniformity across CFG (WGSL Section 14).

    Uses Cooper-Harvey-Kennedy post-dominators and Ferrante-Ottenstein-Warren control
    dependence to propagate non-uniform branch taint to merge-bounded dominated blocks
    (and past early returns). Returns list of uniformity violation diagnostics.
    """
    var violations = List[String]()
    var n_blk = len(func.blocks)
    var n_inst = len(func.insts)
    if n_blk == 0 or n_inst == 0:
        return violations^

    var dom_res = _compute_dominators(func)
    var reachable = dom_res[1].copy()
    var pdom_res = _compute_post_dominators(func)
    var ipdom = pdom_res[0].copy()
    var succs = pdom_res[1].copy()
    var exit_node = n_blk
    var id_to_idx = _build_id_to_idx(func)

    # Initial value uniformity from IR metadata + non-uniform builtin/input sources
    var val_uniform = List[Bool](length=n_inst, fill=True)
    var var_non_uniform = Dict[String, Bool]()
    for i in range(n_inst):
        if not func.insts[i].is_uniform:
            val_uniform[i] = False
        elif func.insts[i].op == "Param" and _is_non_uniform_source_imm(func.insts[i].imm_str):
            val_uniform[i] = False
        elif func.insts[i].op == "Load" and _is_non_uniform_source_imm(func.insts[i].imm_str):
            val_uniform[i] = False
        if not val_uniform[i] and func.insts[i].imm_str.byte_length() > 0:
            if func.insts[i].op == "Param" or func.insts[i].op == "Alloc":
                var_non_uniform[func.insts[i].imm_str] = True

    var block_uniform = List[Bool](length=n_blk, fill=True)
    var branch_cond_uniform = List[Bool](length=n_blk, fill=True)
    for bi in range(n_blk):
        if not func.blocks[bi].branch_uniform:
            branch_cond_uniform[bi] = False

    # Fixed-point iteration coupling data-flow taint and control-dependence taint
    var changed = True
    var iters = 0
    while changed and iters < (n_blk + n_inst + 16):
        changed = False
        iters += 1

        # 1. Propagate value uniformity across instructions and local variable stores/loads
        for bi in range(n_blk):
            if not reachable[bi]:
                continue
            for iid in func.blocks[bi].inst_ids:
                var idx_opt = id_to_idx.get(iid)
                if not idx_opt:
                    continue
                var idx = idx_opt.value()
                if func.insts[idx].dead:
                    continue
                var op = func.insts[idx].op
                var imm_val = func.insts[idx].imm_str

                # Check if any operand is non-uniform
                var any_arg_nu = False
                for arg_id in func.insts[idx].args:
                    var a_opt = id_to_idx.get(arg_id)
                    if a_opt:
                        if not val_uniform[a_opt.value()]:
                            any_arg_nu = True
                            break

                # Load from a tainted local variable is non-uniform
                if op == "Load" and imm_val.byte_length() > 0:
                    if var_non_uniform.get(imm_val).or_else(False):
                        any_arg_nu = True

                # Phi/value produced inside non-uniformly controlled block is non-uniform
                if op == "Phi" and not block_uniform[bi]:
                    any_arg_nu = True

                if any_arg_nu and val_uniform[idx]:
                    val_uniform[idx] = False
                    changed = True

                # Store of a non-uniform value OR inside a non-uniform block taints target variable
                if op == "Store" and imm_val.byte_length() > 0:
                    if any_arg_nu or not block_uniform[bi]:
                        if not var_non_uniform.get(imm_val).or_else(False):
                            var_non_uniform[imm_val] = True
                            changed = True

                # Conditional branch / switch on a non-uniform value taints branch_cond_uniform[bi]
                if (op == "BranchCond" or op == "Switch") and (any_arg_nu or not val_uniform[idx]):
                    if branch_cond_uniform[bi]:
                        branch_cond_uniform[bi] = False
                        changed = True

        # 2. Propagate control-dependence taint via post-dominator tree
        for bi in range(n_blk):
            if not reachable[bi]:
                continue
            if len(succs[bi]) <= 1:
                continue
            if (not branch_cond_uniform[bi]) or (not block_uniform[bi]):
                var stop_node = ipdom[bi]
                for si in succs[bi]:
                    var runner = si
                    var steps = 0
                    while runner >= 0 and runner < n_blk and runner != stop_node and runner != exit_node and steps <= n_blk:
                        steps += 1
                        if block_uniform[runner]:
                            block_uniform[runner] = False
                            changed = True
                        var nxt = ipdom[runner]
                        if nxt == runner:
                            break
                        runner = nxt

    # 3. Check all uniformity-requiring operations in reachable blocks
    for bi in range(n_blk):
        if not reachable[bi]:
            continue
        if block_uniform[bi]:
            continue
        for iid in func.blocks[bi].inst_ids:
            var idx_opt = id_to_idx.get(iid)
            if not idx_opt:
                continue
            var idx = idx_opt.value()
            if func.insts[idx].dead:
                continue
            var op = func.insts[idx].op
            var imm_val = func.insts[idx].imm_str
            if _requires_uniform_control_flow(op, imm_val):
                var op_label = imm_val if (op == "Call" and imm_val.byte_length() > 0) else op
                violations.append(
                    String("uniformity violation (WGSL §14): ")
                    + op_label
                    + " in block '"
                    + func.blocks[bi].label
                    + "' (id="
                    + String(func.blocks[bi].id)
                    + ") executes under non-uniform control dependence"
                )

    return violations^


# ============================================================================
# 6. Multi-Statement WGSL Helper Inliner (with Alpha-Renaming)
# ============================================================================


def _is_id_start(c: UInt8) -> Bool:
    return (c >= UInt8(65) and c <= UInt8(90)) or (c >= UInt8(97) and c <= UInt8(122)) or c == UInt8(95)


def _is_id_cont(c: UInt8) -> Bool:
    return _is_id_start(c) or (c >= UInt8(48) and c <= UInt8(57))


def _is_ws(c: UInt8) -> Bool:
    return c == UInt8(32) or c == UInt8(9) or c == UInt8(10) or c == UInt8(13)


def _copy_text(src: Span[UInt8, _], lo: Int, hi: Int) -> String:
    """Copies `src[lo:hi]` in one step. A shader compile does this thousands of times."""
    if lo < 0 or hi > len(src) or hi <= lo:
        return String("")
    var out = String(unsafe_uninit_length=hi - lo)
    var to = out.unsafe_ptr_mut()
    for i in range(hi - lo):
        to[unsafe_offset=i] = src[lo + i]
    return out^


def _slice_str(src: List[UInt8], lo: Int, hi: Int) -> String:
    return _copy_text(src, lo, hi)


def _str_to_byte_list(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    out.extend(s.as_bytes())
    return out^


def _trim_ws(s: String) -> String:
    var b = _str_to_byte_list(s)
    var n = len(b)
    var lo = 0
    while lo < n and _is_ws(b[lo]):
        lo += 1
    var hi = n
    while hi > lo and _is_ws(b[hi - 1]):
        hi -= 1
    return _slice_str(b, lo, hi)


def _leading_indent(s: String) -> String:
    var b = _str_to_byte_list(s)
    var n = len(b)
    var i = 0
    while i < n and (b[i] == UInt8(32) or b[i] == UInt8(9)):
        i += 1
    return _slice_str(b, 0, i)


def _split_lines(src: String) -> List[String]:
    var b = _str_to_byte_list(src)
    var n = len(b)
    var lines = List[String]()
    var start = 0
    for i in range(n):
        if b[i] == UInt8(10):
            var end = i
            if end > start and b[end - 1] == UInt8(13):
                end -= 1
            lines.append(_slice_str(b, start, end))
            start = i + 1
    if start <= n:
        var end = n
        if end > start and b[end - 1] == UInt8(13):
            end -= 1
        lines.append(_slice_str(b, start, end))
    return lines^


def _join_lines(lines: List[String]) -> String:
    var out = String("")
    for i in range(len(lines)):
        if i > 0:
            out += "\n"
        out += lines[i]
    return out


def _starts_with(s: String, pfx: String) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _strip_line_comment(s: String) -> String:
    var b = _str_to_byte_list(s)
    var n = len(b)
    for i in range(n - 1):
        if b[i] == UInt8(47) and b[i + 1] == UInt8(47):
            return _slice_str(b, 0, i)
    return s


def _alpha_rename_wgsl_expr(expr: String, rename_map: Dict[String, String]) -> String:
    """Replaces whole-word identifiers in `expr` using `rename_map`, preserving `.member` accesses."""
    var b = _str_to_byte_list(expr)
    var n = len(b)
    var out = List[UInt8](capacity=n + 32)
    var i = 0
    while i < n:
        if _is_id_start(b[i]):
            var lo = i
            var preceded_by_dot = lo > 0 and b[lo - 1] == UInt8(46)
            i += 1
            while i < n and _is_id_cont(b[i]):
                i += 1
            var ident = _slice_str(b, lo, i)
            var followed_by_lparen = False
            var k = i
            while k < n and (b[k] == UInt8(32) or b[k] == UInt8(9)):
                k += 1
            if k < n and b[k] == UInt8(40):
                followed_by_lparen = True
            var repl_opt = rename_map.get(ident)
            if repl_opt and (not preceded_by_dot) and (not followed_by_lparen):
                var rb = repl_opt.value().as_bytes()
                for ri in range(len(rb)):
                    out.append(rb[ri])
            else:
                for ci in range(lo, i):
                    out.append(b[ci])
        else:
            out.append(b[i])
            i += 1
    return _copy_text(out, 0, len(out))


def _split_top_level_args(arg_str: String) -> List[String]:
    var args = List[String]()
    var b = _str_to_byte_list(arg_str)
    var n = len(b)
    var pd = 0
    var bd = 0
    var ad = 0
    var start = 0
    for i in range(n):
        var c = b[i]
        if c == UInt8(40):
            pd += 1
        elif c == UInt8(41):
            pd -= 1
        elif c == UInt8(91):
            bd += 1
        elif c == UInt8(93):
            bd -= 1
        elif c == UInt8(60):
            ad += 1
        elif c == UInt8(62):
            if ad > 0:
                ad -= 1
        elif c == UInt8(44) and pd == 0 and bd == 0 and ad == 0:
            args.append(_trim_ws(_slice_str(b, start, i)))
            start = i + 1
    var tail = _trim_ws(_slice_str(b, start, n))
    if tail.byte_length() > 0:
        args.append(tail)
    return args^


struct _InlHelper(Copyable, Movable):
    var name: String
    var param_names: List[String]
    var param_types: List[String]
    var ret_type: String
    var body_stmts: List[String]  # statements BEFORE final return
    var return_expr: String
    var local_vars: List[String]
    var start_line: Int
    var end_line: Int

    def __init__(out self, name: String):
        self.name = name
        self.param_names = List[String]()
        self.param_types = List[String]()
        self.ret_type = String("f32")
        self.body_stmts = List[String]()
        self.return_expr = String("")
        self.local_vars = List[String]()
        self.start_line = 0
        self.end_line = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.param_names = copy.param_names.copy()
        self.param_types = copy.param_types.copy()
        self.ret_type = copy.ret_type
        self.body_stmts = copy.body_stmts.copy()
        self.return_expr = copy.return_expr
        self.local_vars = copy.local_vars.copy()
        self.start_line = copy.start_line
        self.end_line = copy.end_line


def _parse_decl_var_name(stmt: String) -> String:
    """Extracts declared variable name from `let x ... = ...` or `var x ... = ...`."""
    var t = _trim_ws(stmt)
    var rest: String
    if _starts_with(t, "let "):
        rest = _trim_ws(String(t[byte=4:]))
    elif _starts_with(t, "var "):
        rest = _trim_ws(String(t[byte=4:]))
    else:
        return String("")
    var b = _str_to_byte_list(rest)
    var i = 0
    while i < len(b) and _is_id_cont(b[i]):
        i += 1
    return _slice_str(b, 0, i)


def _contains_whole_word(text: String, word: String) -> Bool:
    var tb = _str_to_byte_list(text)
    var wb = _str_to_byte_list(word)
    var tn = len(tb)
    var wn = len(wb)
    if wn == 0 or wn > tn:
        return False
    var i = 0
    while i + wn <= tn:
        var matched = True
        for k in range(wn):
            if tb[i + k] != wb[k]:
                matched = False
                break
        if matched:
            var left_ok = (i == 0) or (not _is_id_cont(tb[i - 1]))
            var right_ok = (i + wn == tn) or (not _is_id_cont(tb[i + wn]))
            if left_ok and right_ok:
                return True
        i += 1
    return False


def _collect_multi_stmt_helpers(lines: List[String]) -> List[_InlHelper]:
    var helpers = List[_InlHelper]()
    var n = len(lines)
    var li = 0
    while li < n:
        var t = _trim_ws(_strip_line_comment(lines[li]))
        # Check if previous non-empty line had a stage attribute (`@vertex`, `@fragment`, `@compute`)
        var is_entry = (
            "@vertex" in t or "@fragment" in t or "@compute" in t
        )
        if not is_entry and li > 0:
            var prev = _trim_ws(_strip_line_comment(lines[li - 1]))
            if "@vertex" in prev or "@fragment" in prev or "@compute" in prev or "@workgroup_size" in prev:
                is_entry = True

        if (not is_entry) and _starts_with(t, "fn "):
            # Parse signature: `fn name(p1: T1, p2: T2) -> RetT {`
            var b = _str_to_byte_list(t)
            var p = 3
            while p < len(b) and _is_ws(b[p]):
                p += 1
            var n_lo = p
            while p < len(b) and _is_id_cont(b[p]):
                p += 1
            var fname = _slice_str(b, n_lo, p)

            # Find `(` and matching `)`
            while p < len(b) and b[p] != UInt8(40):
                p += 1
            if p >= len(b):
                li += 1
                continue
            var p_open = p
            var pd = 0
            var p_close = -1
            while p < len(b):
                if b[p] == UInt8(40):
                    pd += 1
                elif b[p] == UInt8(41):
                    pd -= 1
                    if pd == 0:
                        p_close = p
                        break
                p += 1
            if p_close < 0:
                li += 1
                continue

            var params_raw = _slice_str(b, p_open + 1, p_close)
            var after_params = _trim_ws(_slice_str(b, p_close + 1, len(b)))
            if not _starts_with(after_params, "->"):
                li += 1
                continue
            var ret_part = _trim_ws(String(after_params[byte=2:]))
            var brace_in_sig = ret_part.find("{").or_else(-1)
            if brace_in_sig < 0:
                li += 1
                continue
            var ret_ty = _trim_ws(String(ret_part[byte=:brace_in_sig]))
            if ret_ty.byte_length() == 0 or "ptr<" in params_raw or "@" in params_raw:
                li += 1
                continue

            # Find closing `}` of function body
            var brace_depth = 0
            var end_line = li
            var found_end = False
            var scan = li
            while scan < n:
                var sb = _str_to_byte_list(_strip_line_comment(lines[scan]))
                for ci in range(len(sb)):
                    if sb[ci] == UInt8(123):
                        brace_depth += 1
                    elif sb[ci] == UInt8(125):
                        brace_depth -= 1
                        if brace_depth == 0:
                            end_line = scan
                            found_end = True
                            break
                if found_end:
                    break
                scan += 1
            if not found_end or end_line <= li + 1:
                li += 1
                continue

            # Extract statements inside `{ ... }`
            var stmts = List[String]()
            var disqualified = False
            for bi in range(li + 1, end_line):
                var st = _trim_ws(_strip_line_comment(lines[bi]))
                if st.byte_length() == 0:
                    continue
                if (
                    "{" in st
                    or "}" in st
                    or _starts_with(st, "if ")
                    or _starts_with(st, "if(")
                    or _starts_with(st, "for ")
                    or _starts_with(st, "for(")
                    or _starts_with(st, "while ")
                    or _starts_with(st, "while(")
                    or _starts_with(st, "switch ")
                    or _starts_with(st, "switch(")
                    or _starts_with(st, "loop")
                    or _contains_whole_word(st, fname)
                ):
                    disqualified = True
                    break
                stmts.append(st)

            # Qualification: 2..8 statements, single final `return <expr>;`
            var n_stmts = len(stmts)
            if (not disqualified) and n_stmts >= 2 and n_stmts <= 8:
                var last_st = stmts[n_stmts - 1]
                var early_ret = False
                for si in range(n_stmts - 1):
                    if _starts_with(stmts[si], "return ") or stmts[si] == "return;":
                        early_ret = True
                        break
                if (not early_ret) and _starts_with(last_st, "return "):
                    var ret_body = _trim_ws(String(last_st[byte=7:]))
                    var rb_bytes = _str_to_byte_list(ret_body)
                    if len(rb_bytes) > 0 and rb_bytes[len(rb_bytes) - 1] == UInt8(59):
                        ret_body = _trim_ws(_slice_str(rb_bytes, 0, len(rb_bytes) - 1))
                    if ret_body.byte_length() > 0:
                        var h = _InlHelper(fname)
                        h.ret_type = ret_ty
                        h.return_expr = ret_body
                        h.start_line = li
                        h.end_line = end_line
                        # Parse parameters
                        var p_parts = _split_top_level_args(params_raw)
                        var params_ok = True
                        for pp in p_parts:
                            var col_idx = pp.find(":").or_else(-1)
                            if col_idx < 0:
                                params_ok = False
                                break
                            var pn = _trim_ws(String(pp[byte=:col_idx]))
                            var pt = _trim_ws(String(pp[byte=col_idx + 1:]))
                            h.param_names.append(pn)
                            h.param_types.append(pt)
                        if params_ok:
                            for si in range(n_stmts - 1):
                                h.body_stmts.append(stmts[si])
                                var vname = _parse_decl_var_name(stmts[si])
                                if vname.byte_length() > 0:
                                    h.local_vars.append(vname)
                            helpers.append(h^)
            li = end_line + 1
            continue
        li += 1
    return helpers^


def _find_call_in_line(line: String, callee: String) -> Tuple[Int, Int, String]:
    """Finds first `callee(args...)` in `line` (not preceded by `.` or `fn `).

    Returns `(call_start, call_end, args_inner)` or `(-1, -1, "")`.
    """
    var clean = _strip_line_comment(line)
    var b = _str_to_byte_list(clean)
    var cb = _str_to_byte_list(callee)
    var n = len(b)
    var cn = len(cb)
    if cn == 0 or cn + 2 > n:
        return (-1, -1, String(""))

    var i = 0
    while i + cn < n:
        var matched = True
        for k in range(cn):
            if b[i + k] != cb[k]:
                matched = False
                break
        if matched:
            var left_ok = (i == 0) or ((not _is_id_cont(b[i - 1])) and b[i - 1] != UInt8(46))
            var is_fn_def = False
            if i >= 3:
                var before = _trim_ws(_slice_str(b, 0, i))
                if before == "fn":
                    is_fn_def = True
            var after = i + cn
            if left_ok and (not is_fn_def) and after < n and b[after] == UInt8(40):
                # Match balanced parentheses
                var pd = 0
                var p = after
                while p < n:
                    if b[p] == UInt8(40):
                        pd += 1
                    elif b[p] == UInt8(41):
                        pd -= 1
                        if pd == 0:
                            var args_inner = _slice_str(b, after + 1, p)
                            return (i, p + 1, args_inner)
                    p += 1
        i += 1
    return (-1, -1, String(""))


def inline_multi_stmt_wgsl_helpers(wgsl: String, mut inlined_count: Int) -> String:
    """Inlines small multi-statement WGSL helpers (2..8 stmts, single final return) with `_inl<k>_<var>` alpha-renaming."""
    var lines = _split_lines(wgsl)
    var helpers = _collect_multi_stmt_helpers(lines)
    if len(helpers) == 0:
        return wgsl

    var inl_seq = 0
    var out_lines = List[String](capacity=len(lines) + 32)
    var helper_was_inlined = List[Bool](length=len(helpers), fill=False)

    var n = len(lines)
    for li in range(n):
        # Do not rewrite inside a helper's own definition range unless we track ranges
        var in_helper_idx = -1
        for hi in range(len(helpers)):
            if li >= helpers[hi].start_line and li <= helpers[hi].end_line:
                in_helper_idx = hi
                break
        if in_helper_idx >= 0:
            out_lines.append(lines[li])
            continue

        var cur_line = lines[li]
        var t = _trim_ws(_strip_line_comment(cur_line))
        # Skip loop headers (`for`, `while`) where hoisting statements before line changes semantics
        if (
            _starts_with(t, "for ")
            or _starts_with(t, "for(")
            or _starts_with(t, "while ")
            or _starts_with(t, "while(")
            or _starts_with(t, "fn ")
            or _starts_with(t, "struct ")
        ):
            out_lines.append(cur_line)
            continue

        var indent = _leading_indent(cur_line)
        var hoisted = List[String]()

        var made_progress = True
        var iter_guard = 0
        while made_progress and iter_guard < 16:
            made_progress = False
            iter_guard += 1
            for hi in range(len(helpers)):
                var found = _find_call_in_line(cur_line, helpers[hi].name)
                if found[0] >= 0:
                    var call_args = _split_top_level_args(found[2])
                    if len(call_args) != len(helpers[hi].param_names):
                        continue
                    var pfx = String("_inl") + String(inl_seq) + "_"
                    inl_seq += 1
                    inlined_count += 1
                    helper_was_inlined[hi] = True

                    # Build alpha-renaming map for params + helper-local variables
                    var rmap = Dict[String, String]()
                    for pi in range(len(helpers[hi].param_names)):
                        var pn = helpers[hi].param_names[pi]
                        var rname = pfx + pn
                        rmap[pn] = rname
                        hoisted.append(
                            indent
                            + "let "
                            + rname
                            + ": "
                            + helpers[hi].param_types[pi]
                            + " = ("
                            + call_args[pi]
                            + ");"
                        )
                    for lv in helpers[hi].local_vars:
                        rmap[lv] = pfx + lv

                    for st in helpers[hi].body_stmts:
                        hoisted.append(indent + _alpha_rename_wgsl_expr(st, rmap))

                    var ret_var = pfx + "ret"
                    var ret_renamed = _alpha_rename_wgsl_expr(helpers[hi].return_expr, rmap)
                    hoisted.append(
                        indent
                        + "let "
                        + ret_var
                        + ": "
                        + helpers[hi].ret_type
                        + " = ("
                        + ret_renamed
                        + ");"
                    )

                    # Replace call expression in `cur_line` with `ret_var`
                    var cb = _str_to_byte_list(cur_line)
                    var new_line = (
                        _slice_str(cb, 0, found[0])
                        + ret_var
                        + _slice_str(cb, found[1], len(cb))
                    )
                    cur_line = new_line
                    made_progress = True
                    break

        for hl in hoisted:
            out_lines.append(hl)
        out_lines.append(cur_line)

    # Prune helper definitions that were inlined and have zero remaining external references
    var pruned_lines = List[String](capacity=len(out_lines))
    var skip_helper = List[Bool](length=len(helpers), fill=False)
    for hi in range(len(helpers)):
        if not helper_was_inlined[hi]:
            continue
        var still_used = False
        var hname = helpers[hi].name
        for li in range(len(out_lines)):
            var line_t = _trim_ws(_strip_line_comment(out_lines[li]))
            if _starts_with(line_t, "fn " + hname + "("):
                continue
            if _find_call_in_line(out_lines[li], hname)[0] >= 0:
                still_used = True
                break
        if not still_used:
            skip_helper[hi] = True

    var skipping = False
    var skip_depth = 0
    for li in range(len(out_lines)):
        if not skipping:
            var line_t = _trim_ws(_strip_line_comment(out_lines[li]))
            var start_skip = False
            for hi in range(len(helpers)):
                if skip_helper[hi] and _starts_with(line_t, "fn " + helpers[hi].name + "("):
                    start_skip = True
                    break
            if start_skip:
                skipping = True
                skip_depth = 0
                var sb = _str_to_byte_list(_strip_line_comment(out_lines[li]))
                for ci in range(len(sb)):
                    if sb[ci] == UInt8(123):
                        skip_depth += 1
                    elif sb[ci] == UInt8(125):
                        skip_depth -= 1
                if skip_depth <= 0:
                    skipping = False
                continue
            pruned_lines.append(out_lines[li])
        else:
            var sb = _str_to_byte_list(_strip_line_comment(out_lines[li]))
            for ci in range(len(sb)):
                if sb[ci] == UInt8(123):
                    skip_depth += 1
                elif sb[ci] == UInt8(125):
                    skip_depth -= 1
            if skip_depth <= 0:
                skipping = False

    return _join_lines(pruned_lines)


# ============================================================================
# 7. WGSL -> Typed SSA IR Lowering & High-Level Analysis Entry
# ============================================================================

comptime _STK_EOF: Int = 0
comptime _STK_IDENT: Int = 1
comptime _STK_NUM: Int = 2
comptime _STK_LPAREN: Int = 3
comptime _STK_RPAREN: Int = 4
comptime _STK_LBRACE: Int = 5
comptime _STK_RBRACE: Int = 6
comptime _STK_LBRACK: Int = 7
comptime _STK_RBRACK: Int = 8
comptime _STK_COMMA: Int = 9
comptime _STK_SEMI: Int = 10
comptime _STK_COLON: Int = 11
comptime _STK_DOT: Int = 12
comptime _STK_AT: Int = 13
comptime _STK_OP: Int = 14


struct _SsaTok(Copyable, Movable):
    var kind: Int
    var text: String

    def __init__(out self, kind: Int = _STK_EOF, text: String = ""):
        self.kind = kind
        self.text = text

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.text = copy.text


def _lex_wgsl_ssa(src: String) -> List[_SsaTok]:
    var toks = List[_SsaTok]()
    var b = _str_to_byte_list(src)
    var n = len(b)
    var i = 0
    while i < n:
        var c = b[i]
        if _is_ws(c):
            i += 1
            continue
        if c == UInt8(47) and i + 1 < n and b[i + 1] == UInt8(47):
            i += 2
            while i < n and b[i] != UInt8(10):
                i += 1
            continue
        if c == UInt8(47) and i + 1 < n and b[i + 1] == UInt8(42):
            i += 2
            while i + 1 < n and not (b[i] == UInt8(42) and b[i + 1] == UInt8(47)):
                i += 1
            if i + 1 < n:
                i += 2
            continue
        if _is_id_start(c):
            var lo = i
            i += 1
            while i < n and _is_id_cont(b[i]):
                i += 1
            toks.append(_SsaTok(_STK_IDENT, _slice_str(b, lo, i)))
            continue
        if (c >= UInt8(48) and c <= UInt8(57)) or (
            c == UInt8(46) and i + 1 < n and b[i + 1] >= UInt8(48) and b[i + 1] <= UInt8(57)
        ):
            var lo = i
            while i < n and ((b[i] >= UInt8(48) and b[i] <= UInt8(57)) or b[i] == UInt8(46)):
                i += 1
            if i < n and (b[i] == UInt8(101) or b[i] == UInt8(69)):
                i += 1
                if i < n and (b[i] == UInt8(43) or b[i] == UInt8(45)):
                    i += 1
                while i < n and b[i] >= UInt8(48) and b[i] <= UInt8(57):
                    i += 1
            if i < n and (
                b[i] == UInt8(102) or b[i] == UInt8(104) or b[i] == UInt8(117) or b[i] == UInt8(105)
            ):
                i += 1
            toks.append(_SsaTok(_STK_NUM, _slice_str(b, lo, i)))
            continue
        if c == UInt8(40):
            toks.append(_SsaTok(_STK_LPAREN, "("))
            i += 1
            continue
        if c == UInt8(41):
            toks.append(_SsaTok(_STK_RPAREN, ")"))
            i += 1
            continue
        if c == UInt8(123):
            toks.append(_SsaTok(_STK_LBRACE, "{"))
            i += 1
            continue
        if c == UInt8(125):
            toks.append(_SsaTok(_STK_RBRACE, "}"))
            i += 1
            continue
        if c == UInt8(91):
            toks.append(_SsaTok(_STK_LBRACK, "["))
            i += 1
            continue
        if c == UInt8(93):
            toks.append(_SsaTok(_STK_RBRACK, "]"))
            i += 1
            continue
        if c == UInt8(44):
            toks.append(_SsaTok(_STK_COMMA, ","))
            i += 1
            continue
        if c == UInt8(59):
            toks.append(_SsaTok(_STK_SEMI, ";"))
            i += 1
            continue
        if c == UInt8(58):
            toks.append(_SsaTok(_STK_COLON, ":"))
            i += 1
            continue
        if c == UInt8(46):
            toks.append(_SsaTok(_STK_DOT, "."))
            i += 1
            continue
        if c == UInt8(64):
            toks.append(_SsaTok(_STK_AT, "@"))
            i += 1
            continue
        if i + 1 < n:
            var two = _slice_str(b, i, i + 2)
            if (
                two == "->"
                or two == "++"
                or two == "--"
                or two == "+="
                or two == "-="
                or two == "*="
                or two == "/="
                or two == "=="
                or two == "!="
                or two == "<="
                or two == ">="
                or two == "&&"
                or two == "||"
                or two == "<<"
                or two == ">>"
            ):
                toks.append(_SsaTok(_STK_OP, two))
                i += 2
                continue
        toks.append(_SsaTok(_STK_OP, _slice_str(b, i, i + 1)))
        i += 1
    toks.append(_SsaTok(_STK_EOF, ""))
    return toks^


def _ssa_find_matching_brace(toks: List[_SsaTok], open_pos: Int) -> Int:
    var n = len(toks)
    var depth = 0
    var p = open_pos
    while p < n and toks[p].kind != _STK_EOF:
        if toks[p].kind == _STK_LBRACE:
            depth += 1
        elif toks[p].kind == _STK_RBRACE:
            depth -= 1
            if depth == 0:
                return p
        p += 1
    return n - 1


def _ssa_parse_type(toks: List[_SsaTok], mut p: Int) -> String:
    var n = len(toks)
    if p >= n or toks[p].kind != _STK_IDENT:
        return String("f32")
    var out = toks[p].text
    p += 1
    if p < n and toks[p].kind == _STK_OP and toks[p].text == "<":
        var depth = 0
        while p < n and toks[p].kind != _STK_EOF:
            out += toks[p].text
            if toks[p].kind == _STK_OP and toks[p].text == "<":
                depth += 1
            elif toks[p].kind == _STK_OP and toks[p].text == ">":
                depth -= 1
                p += 1
                if depth <= 0:
                    break
                continue
            elif toks[p].kind == _STK_OP and toks[p].text == ">>":
                depth -= 2
                p += 1
                if depth <= 0:
                    break
                continue
            p += 1
    return out


struct _WgslToSsaBuilder(Movable):
    var func: SsaFunction
    var cur_block: Int
    var terminated: Bool
    var env_names: List[String]
    var env_ids: List[Int]
    var env_is_mut: List[Bool]
    var env_types: List[String]
    var loop_merge_stack: List[Int]
    var loop_cont_stack: List[Int]

    def __init__(out self, name: String):
        self.func = SsaFunction(name)
        self.cur_block = self.func.add_block("entry")
        self.terminated = False
        self.env_names = List[String]()
        self.env_ids = List[Int]()
        self.env_is_mut = List[Bool]()
        self.env_types = List[String]()
        self.loop_merge_stack = List[Int]()
        self.loop_cont_stack = List[Int]()

    def bind(mut self, name: String, inst_id: Int, is_mut: Bool, ty: String):
        self.env_names.append(name)
        self.env_ids.append(inst_id)
        self.env_is_mut.append(is_mut)
        self.env_types.append(ty)

    def lookup(self, name: String) -> Int:
        for i in range(len(self.env_names) - 1, -1, -1):
            if self.env_names[i] == name:
                return i
        return -1

    def pop_env(mut self, saved: Int):
        while len(self.env_names) > saved:
            _ = self.env_names.pop()
            _ = self.env_ids.pop()
            _ = self.env_is_mut.pop()
            _ = self.env_types.pop()

    def inst_type(self, iid: Int) -> String:
        if iid >= 0 and iid < len(self.func.insts):
            return self.func.insts[iid].result_type
        return String("f32")

    def inst_uniform(self, iid: Int) -> Bool:
        if iid >= 0 and iid < len(self.func.insts):
            return self.func.insts[iid].is_uniform
        return True

    def emit_op(
        mut self,
        op: String,
        ty: String,
        var args: List[Int],
        imm_val: String = "",
        force_uniform: Bool = True,
    ) -> Int:
        var u = force_uniform
        if u:
            for a in args:
                if not self.inst_uniform(a):
                    u = False
                    break
        return self.func.add_inst(self.cur_block, op, ty, args^, imm_val, u)

    def emit_bin(mut self, op_tok: String, lhs: Int, rhs: Int) -> Int:
        var op = String("Add")
        var ty = self.inst_type(lhs)
        if op_tok == "+":
            op = String("Add")
        elif op_tok == "-":
            op = String("Sub")
        elif op_tok == "*":
            op = String("Mul")
        elif op_tok == "/":
            op = String("Div")
        elif op_tok == "%":
            op = String("Mod")
        elif op_tok == "&":
            op = String("BitAnd")
        elif op_tok == "|":
            op = String("BitOr")
        elif op_tok == "^":
            op = String("BitXor")
        elif op_tok == "<<":
            op = String("Shl")
        elif op_tok == ">>":
            op = String("Shr")
        elif op_tok == "==":
            op = String("Eq")
            ty = String("bool")
        elif op_tok == "!=":
            op = String("Ne")
            ty = String("bool")
        elif op_tok == "<":
            op = String("Lt")
            ty = String("bool")
        elif op_tok == "<=":
            op = String("Le")
            ty = String("bool")
        elif op_tok == ">":
            op = String("Gt")
            ty = String("bool")
        elif op_tok == ">=":
            op = String("Ge")
            ty = String("bool")
        elif op_tok == "&&":
            op = String("And")
            ty = String("bool")
        elif op_tok == "||":
            op = String("Or")
            ty = String("bool")
        var args = List[Int]()
        args.append(lhs)
        args.append(rhs)
        return self.emit_op(op, ty, args^)

    def find_semi(self, toks: List[_SsaTok], start: Int, end: Int) -> Int:
        var p = start
        var pd = 0
        var bd = 0
        while p < end:
            if toks[p].kind == _STK_LPAREN:
                pd += 1
            elif toks[p].kind == _STK_RPAREN:
                pd -= 1
            elif toks[p].kind == _STK_LBRACK:
                bd += 1
            elif toks[p].kind == _STK_RBRACK:
                bd -= 1
            elif toks[p].kind == _STK_SEMI and pd <= 0 and bd <= 0:
                return p
            p += 1
        return end

    def eval_expr(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        return self.eval_or(toks, p, end)

    def eval_or(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_and(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and toks[p].text == "||":
            p += 1
            var rhs = self.eval_and(toks, p, end)
            lhs = self.emit_bin("||", lhs, rhs)
        return lhs

    def eval_and(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_bit(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and toks[p].text == "&&":
            p += 1
            var rhs = self.eval_bit(toks, p, end)
            lhs = self.emit_bin("&&", lhs, rhs)
        return lhs

    def eval_bit(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_eq(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (
            toks[p].text == "|" or toks[p].text == "^" or toks[p].text == "&"
        ):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_eq(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_eq(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_rel(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (toks[p].text == "==" or toks[p].text == "!="):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_rel(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_rel(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_shift(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (
            toks[p].text == "<" or toks[p].text == "<=" or toks[p].text == ">" or toks[p].text == ">="
        ):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_shift(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_shift(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_add(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (toks[p].text == "<<" or toks[p].text == ">>"):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_add(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_add(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_mul(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (toks[p].text == "+" or toks[p].text == "-"):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_mul(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_mul(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var lhs = self.eval_unary(toks, p, end)
        while p < end and toks[p].kind == _STK_OP and (
            toks[p].text == "*" or toks[p].text == "/" or toks[p].text == "%"
        ):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_unary(toks, p, end)
            lhs = self.emit_bin(op, lhs, rhs)
        return lhs

    def eval_unary(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        if p < end and toks[p].kind == _STK_OP and (
            toks[p].text == "-" or toks[p].text == "!" or toks[p].text == "+" or toks[p].text == "&" or toks[p].text == "*"
        ):
            var op_t = toks[p].text
            p += 1
            var v = self.eval_unary(toks, p, end)
            if op_t == "-":
                var args = List[Int]()
                args.append(v)
                return self.emit_op("Neg", self.inst_type(v), args^)
            if op_t == "!":
                var args = List[Int]()
                args.append(v)
                return self.emit_op("Not", "bool", args^)
            return v
        return self.eval_postfix(toks, p, end)

    def eval_postfix(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        var val = self.eval_primary(toks, p, end)
        while p < end:
            if toks[p].kind == _STK_DOT:
                p += 1
                if p < end and toks[p].kind == _STK_IDENT:
                    var mem = toks[p].text
                    p += 1
                    var args = List[Int]()
                    args.append(val)
                    val = self.emit_op("Field", "f32", args^, mem)
            elif toks[p].kind == _STK_LBRACK:
                p += 1
                var idx_v = self.eval_expr(toks, p, end)
                if p < end and toks[p].kind == _STK_RBRACK:
                    p += 1
                var args = List[Int]()
                args.append(val)
                args.append(idx_v)
                val = self.emit_op("Index", "f32", args^)
            else:
                break
        return val

    def eval_primary(mut self, toks: List[_SsaTok], mut p: Int, end: Int) -> Int:
        if p >= end:
            return self.emit_op("Const", "f32", List[Int](), "0.0")
        if toks[p].kind == _STK_LPAREN:
            p += 1
            var v = self.eval_expr(toks, p, end)
            if p < end and toks[p].kind == _STK_RPAREN:
                p += 1
            return v
        if toks[p].kind == _STK_NUM:
            var txt = toks[p].text
            p += 1
            var ty = String("f32")
            var b = txt.as_bytes()
            if len(b) > 0 and b[len(b) - 1] == UInt8(117):
                ty = String("u32")
            elif not ("." in txt):
                ty = String("i32")
            return self.emit_op("Const", ty, List[Int](), txt)
        if toks[p].kind == _STK_IDENT:
            var name = toks[p].text
            if name == "true" or name == "false":
                p += 1
                return self.emit_op("Const", "bool", List[Int](), name)
            # Vector/matrix constructor with generic args: `vec3<f32>(...)`
            if (
                (name == "vec2" or name == "vec3" or name == "vec4" or name == "mat3x3" or name == "mat4x4")
                and p + 1 < end
                and toks[p + 1].kind == _STK_OP
                and toks[p + 1].text == "<"
            ):
                var full_ty = _ssa_parse_type(toks, p)
                var args = List[Int]()
                if p < end and toks[p].kind == _STK_LPAREN:
                    p += 1
                    while p < end and toks[p].kind != _STK_RPAREN:
                        args.append(self.eval_expr(toks, p, end))
                        if p < end and toks[p].kind == _STK_COMMA:
                            p += 1
                        else:
                            break
                    if p < end and toks[p].kind == _STK_RPAREN:
                        p += 1
                return self.emit_op("Ctor", full_ty, args^, full_ty)
            p += 1
            # Call expression
            if p < end and toks[p].kind == _STK_LPAREN:
                p += 1
                var args = List[Int]()
                while p < end and toks[p].kind != _STK_RPAREN:
                    args.append(self.eval_expr(toks, p, end))
                    if p < end and toks[p].kind == _STK_COMMA:
                        p += 1
                    else:
                        break
                if p < end and toks[p].kind == _STK_RPAREN:
                    p += 1
                if name == "workgroupBarrier" or name == "storageBarrier":
                    return self.emit_op("WorkgroupBarrier", "void", args^, name)
                if name == "subgroupAdd":
                    return self.emit_op("SubgroupAdd", "f32", args^, name)
                if name == "textureSample":
                    return self.emit_op("TextureSample", "vec4<f32>", args^, name)
                if name == "textureStore":
                    return self.emit_op("ImageWrite", "void", args^, name)
                if _starts_with(name, "atomic"):
                    return self.emit_op("Atomic", "u32", args^, name)
                return self.emit_op("Call", "f32", args^, name)

            var vi = self.lookup(name)
            if vi >= 0:
                if self.env_is_mut[vi]:
                    var ety = self.env_types[vi]
                    var args = List[Int]()
                    args.append(self.env_ids[vi])
                    return self.emit_op("Load", ety, args^, name)
                return self.env_ids[vi]
            # Global/uniform reference
            return self.emit_op("Load", "f32", List[Int](), name, not _is_non_uniform_source_imm(name))
        p += 1
        return self.emit_op("Const", "f32", List[Int](), "0.0")

    def lower_assign_or_decl(mut self, toks: List[_SsaTok], start: Int, end: Int):
        if start >= end or self.terminated:
            return
        var p = start
        if toks[p].kind == _STK_IDENT and (toks[p].text == "let" or toks[p].text == "var"):
            var is_mut = toks[p].text == "var"
            p += 1
            if p >= end or toks[p].kind != _STK_IDENT:
                return
            var vname = toks[p].text
            p += 1
            var ty = String("f32")
            if p < end and toks[p].kind == _STK_COLON:
                p += 1
                ty = _ssa_parse_type(toks, p)
            var init_id: Int
            if p < end and toks[p].kind == _STK_OP and toks[p].text == "=":
                p += 1
                init_id = self.eval_expr(toks, p, end)
            else:
                init_id = self.emit_op("Const", ty, List[Int](), "0.0")
            if is_mut:
                var alloc_id = self.emit_op("Alloc", ty, List[Int](), vname)
                var sargs = List[Int]()
                sargs.append(alloc_id)
                sargs.append(init_id)
                _ = self.emit_op("Store", "void", sargs^, vname)
                self.bind(vname, alloc_id, True, ty)
            else:
                self.bind(vname, init_id, False, ty)
            return

        if toks[p].kind == _STK_IDENT:
            var lhs_name = toks[p].text
            # `i++` / `i--`
            if p + 1 < end and toks[p + 1].kind == _STK_OP and (
                toks[p + 1].text == "++" or toks[p + 1].text == "--"
            ):
                var vi = self.lookup(lhs_name)
                if vi >= 0:
                    var ety = self.env_types[vi]
                    var cur = self.emit_op("Load", ety, List[Int](), lhs_name)
                    var one = self.emit_op("Const", "i32", List[Int](), "1")
                    var nxt = self.emit_bin("+" if toks[p + 1].text == "++" else "-", cur, one)
                    var sargs = List[Int]()
                    sargs.append(self.env_ids[vi])
                    sargs.append(nxt)
                    _ = self.emit_op("Store", "void", sargs^, lhs_name)
                return

            # Assignment (`x = ...`, `x.f = ...`, `arr[i] = ...`)
            var eq_pos = -1
            var scan = p
            var pd = 0
            var bd = 0
            while scan < end:
                if toks[scan].kind == _STK_LPAREN:
                    pd += 1
                elif toks[scan].kind == _STK_RPAREN:
                    pd -= 1
                elif toks[scan].kind == _STK_LBRACK:
                    bd += 1
                elif toks[scan].kind == _STK_RBRACK:
                    bd -= 1
                elif pd == 0 and bd == 0 and toks[scan].kind == _STK_OP and (
                    toks[scan].text == "="
                    or toks[scan].text == "+="
                    or toks[scan].text == "-="
                    or toks[scan].text == "*="
                    or toks[scan].text == "/="
                ):
                    eq_pos = scan
                    break
                scan += 1
            if eq_pos >= 0:
                var aop = toks[eq_pos].text
                var rp = eq_pos + 1
                var rhs = self.eval_expr(toks, rp, end)
                var sargs = List[Int]()
                if eq_pos > p + 1 and toks[p + 1].kind == _STK_LBRACK:
                    var ip = p + 2
                    var idx_v = self.eval_expr(toks, ip, eq_pos - 1)
                    sargs.append(idx_v)
                var vi = self.lookup(lhs_name)
                if vi >= 0:
                    sargs.append(self.env_ids[vi])
                if aop != "=":
                    var prev_v = self.emit_op("Load", "f32", List[Int](), lhs_name)
                    var bop = String("+") if aop == "+=" else (
                        String("-") if aop == "-=" else (String("*") if aop == "*=" else String("/"))
                    )
                    rhs = self.emit_bin(bop, prev_v, rhs)
                sargs.append(rhs)
                _ = self.emit_op("Store", "void", sargs^, lhs_name)
                return

        _ = self.eval_expr(toks, p, end)

    def lower_if(mut self, toks: List[_SsaTok], mut p: Int, end: Int):
        p += 1  # consume `if`
        var cond_id: Int
        if p < end and toks[p].kind == _STK_LPAREN:
            var cp = p + 1
            var close_p = cp
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _STK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _STK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            cond_id = self.eval_expr(toks, cp, close_p)
            p = close_p + 1
        else:
            # WGSL also allows `if cond { ... }` without parens
            var brace_p = p
            while brace_p < end and toks[brace_p].kind != _STK_LBRACE:
                brace_p += 1
            cond_id = self.eval_expr(toks, p, brace_p)
            p = brace_p

        var then_s = p
        var then_e = p
        if p < end and toks[p].kind == _STK_LBRACE:
            var cb = _ssa_find_matching_brace(toks, p)
            then_s = p + 1
            then_e = cb
            p = cb + 1

        var has_else = p < end and toks[p].kind == _STK_IDENT and toks[p].text == "else"
        var hdr_blk = self.cur_block
        var then_blk = self.func.add_block("if_then_" + String(hdr_blk))
        var merge_blk = self.func.add_block("if_merge_" + String(hdr_blk))
        var cond_u = self.inst_uniform(cond_id)
        self.func.blocks[hdr_blk].branch_uniform = cond_u

        if not has_else:
            var bargs = List[Int]()
            bargs.append(cond_id)
            _ = self.emit_op("BranchCond", "void", bargs^, String(then_blk) + "," + String(merge_blk), cond_u)
            self.func.add_edge(hdr_blk, then_blk)
            self.func.add_edge(hdr_blk, merge_blk)

            self.cur_block = then_blk
            self.terminated = False
            var saved = len(self.env_names)
            self.lower_stmts(toks, then_s, then_e)
            self.pop_env(saved)
            if not self.terminated:
                _ = self.emit_op("Branch", "void", List[Int](), String(merge_blk))
                self.func.add_edge(self.cur_block, merge_blk)

            self.cur_block = merge_blk
            self.terminated = False
            return

        p += 1  # consume `else`
        var else_blk = self.func.add_block("if_else_" + String(hdr_blk))
        var bargs = List[Int]()
        bargs.append(cond_id)
        _ = self.emit_op("BranchCond", "void", bargs^, String(then_blk) + "," + String(else_blk), cond_u)
        self.func.add_edge(hdr_blk, then_blk)
        self.func.add_edge(hdr_blk, else_blk)

        self.cur_block = then_blk
        self.terminated = False
        var saved1 = len(self.env_names)
        self.lower_stmts(toks, then_s, then_e)
        self.pop_env(saved1)
        if not self.terminated:
            _ = self.emit_op("Branch", "void", List[Int](), String(merge_blk))
            self.func.add_edge(self.cur_block, merge_blk)

        self.cur_block = else_blk
        self.terminated = False
        var saved2 = len(self.env_names)
        if p < end and toks[p].kind == _STK_IDENT and toks[p].text == "if":
            self.lower_if(toks, p, end)
        elif p < end and toks[p].kind == _STK_LBRACE:
            var cb2 = _ssa_find_matching_brace(toks, p)
            self.lower_stmts(toks, p + 1, cb2)
            p = cb2 + 1
        self.pop_env(saved2)
        if not self.terminated:
            _ = self.emit_op("Branch", "void", List[Int](), String(merge_blk))
            self.func.add_edge(self.cur_block, merge_blk)

        self.cur_block = merge_blk
        self.terminated = False

    def lower_loop(mut self, toks: List[_SsaTok], mut p: Int, end: Int, is_for: Bool):
        p += 1  # consume `for` or `while`
        var init_s = p
        var init_e = p
        var cond_s = p
        var cond_e = p
        var step_s = p
        var step_e = p
        if p < end and toks[p].kind == _STK_LPAREN:
            var ip = p + 1
            var cp = ip
            var pd = 1
            while cp < end and pd > 0:
                if toks[cp].kind == _STK_LPAREN:
                    pd += 1
                elif toks[cp].kind == _STK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                cp += 1
            if is_for:
                var s1 = self.find_semi(toks, ip, cp)
                var s2 = self.find_semi(toks, s1 + 1, cp) if s1 < cp else cp
                init_s = ip
                init_e = s1
                cond_s = s1 + 1 if s1 < cp else cp
                cond_e = s2
                step_s = s2 + 1 if s2 < cp else cp
                step_e = cp
            else:
                cond_s = ip
                cond_e = cp
            p = cp + 1

        var body_s = p
        var body_e = p
        if p < end and toks[p].kind == _STK_LBRACE:
            var cb = _ssa_find_matching_brace(toks, p)
            body_s = p + 1
            body_e = cb
            p = cb + 1

        var saved_outer = len(self.env_names)
        if is_for and init_s < init_e:
            self.lower_assign_or_decl(toks, init_s, init_e)

        var hdr_blk = self.func.add_block("loop_hdr_" + String(self.cur_block))
        var body_blk = self.func.add_block("loop_body_" + String(hdr_blk))
        var merge_blk = self.func.add_block("loop_merge_" + String(hdr_blk))

        _ = self.emit_op("Branch", "void", List[Int](), String(hdr_blk))
        self.func.add_edge(self.cur_block, hdr_blk)

        self.cur_block = hdr_blk
        self.terminated = False
        var cond_id = self.emit_op("Const", "bool", List[Int](), "true")
        if cond_s < cond_e:
            var cp2 = cond_s
            cond_id = self.eval_expr(toks, cp2, cond_e)
        var cond_u = self.inst_uniform(cond_id)
        self.func.blocks[hdr_blk].branch_uniform = cond_u
        var bargs = List[Int]()
        bargs.append(cond_id)
        _ = self.emit_op("BranchCond", "void", bargs^, String(body_blk) + "," + String(merge_blk), cond_u)
        self.func.add_edge(hdr_blk, body_blk)
        self.func.add_edge(hdr_blk, merge_blk)

        self.cur_block = body_blk
        self.terminated = False
        self.loop_merge_stack.append(merge_blk)
        self.loop_cont_stack.append(hdr_blk)
        var saved_body = len(self.env_names)
        self.lower_stmts(toks, body_s, body_e)
        self.pop_env(saved_body)
        _ = self.loop_merge_stack.pop()
        _ = self.loop_cont_stack.pop()

        if not self.terminated:
            if is_for and step_s < step_e:
                self.lower_assign_or_decl(toks, step_s, step_e)
            _ = self.emit_op("Branch", "void", List[Int](), String(hdr_blk))
            self.func.add_edge(self.cur_block, hdr_blk)

        self.cur_block = merge_blk
        self.terminated = False
        self.pop_env(saved_outer)

    def lower_switch(mut self, toks: List[_SsaTok], mut p: Int, end: Int):
        p += 1  # consume `switch`
        var sel_id: Int
        if p < end and toks[p].kind == _STK_LPAREN:
            var cp = p + 1
            var close_p = cp
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _STK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _STK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            sel_id = self.eval_expr(toks, cp, close_p)
            p = close_p + 1
        else:
            var brace_p = p
            while brace_p < end and toks[brace_p].kind != _STK_LBRACE:
                brace_p += 1
            sel_id = self.eval_expr(toks, p, brace_p)
            p = brace_p

        if p >= end or toks[p].kind != _STK_LBRACE:
            return
        var sw_end = _ssa_find_matching_brace(toks, p)
        var hdr_blk = self.cur_block
        var merge_blk = self.func.add_block("switch_merge_" + String(hdr_blk))
        var sel_u = self.inst_uniform(sel_id)
        self.func.blocks[hdr_blk].branch_uniform = sel_u
        var sargs = List[Int]()
        sargs.append(sel_id)
        _ = self.emit_op("Switch", "void", sargs^, String(merge_blk), sel_u)

        var cp = p + 1
        var saw_default = False
        while cp < sw_end:
            if toks[cp].kind == _STK_IDENT and (toks[cp].text == "case" or toks[cp].text == "default"):
                var is_def = toks[cp].text == "default"
                if is_def:
                    saw_default = True
                cp += 1
                while cp < sw_end and toks[cp].kind != _STK_LBRACE and toks[cp].kind != _STK_COLON:
                    cp += 1
                if cp < sw_end and toks[cp].kind == _STK_COLON:
                    cp += 1
                if cp < sw_end and toks[cp].kind == _STK_LBRACE:
                    var cb = _ssa_find_matching_brace(toks, cp)
                    var case_blk = self.func.add_block("switch_case_" + String(len(self.func.blocks)))
                    self.func.add_edge(hdr_blk, case_blk)
                    self.cur_block = case_blk
                    self.terminated = False
                    var saved = len(self.env_names)
                    self.lower_stmts(toks, cp + 1, cb)
                    self.pop_env(saved)
                    if not self.terminated:
                        _ = self.emit_op("Branch", "void", List[Int](), String(merge_blk))
                        self.func.add_edge(self.cur_block, merge_blk)
                    cp = cb + 1
                    continue
            cp += 1

        if not saw_default:
            self.func.add_edge(hdr_blk, merge_blk)
        self.cur_block = merge_blk
        self.terminated = False
        p = sw_end + 1

    def lower_stmts(mut self, toks: List[_SsaTok], start: Int, end: Int):
        var p = start
        while p < end and not self.terminated:
            if toks[p].kind == _STK_SEMI:
                p += 1
                continue
            if toks[p].kind == _STK_LBRACE:
                var cb = _ssa_find_matching_brace(toks, p)
                var saved = len(self.env_names)
                self.lower_stmts(toks, p + 1, cb)
                self.pop_env(saved)
                p = cb + 1
                continue
            if toks[p].kind == _STK_IDENT:
                var kw = toks[p].text
                if kw == "if":
                    self.lower_if(toks, p, end)
                    continue
                if kw == "for":
                    self.lower_loop(toks, p, end, True)
                    continue
                if kw == "while":
                    self.lower_loop(toks, p, end, False)
                    continue
                if kw == "switch":
                    self.lower_switch(toks, p, end)
                    continue
                if kw == "break":
                    var semi = self.find_semi(toks, p, end)
                    if len(self.loop_merge_stack) > 0:
                        var tgt = self.loop_merge_stack[len(self.loop_merge_stack) - 1]
                        _ = self.emit_op("Branch", "void", List[Int](), String(tgt))
                        self.func.add_edge(self.cur_block, tgt)
                        self.terminated = True
                    p = semi + 1 if semi < end else end
                    continue
                if kw == "continue":
                    var semi = self.find_semi(toks, p, end)
                    if len(self.loop_cont_stack) > 0:
                        var tgt = self.loop_cont_stack[len(self.loop_cont_stack) - 1]
                        _ = self.emit_op("Branch", "void", List[Int](), String(tgt))
                        self.func.add_edge(self.cur_block, tgt)
                        self.terminated = True
                    p = semi + 1 if semi < end else end
                    continue
                if kw == "return":
                    var semi = self.find_semi(toks, p, end)
                    var ep = p + 1
                    var rargs = List[Int]()
                    if ep < semi:
                        rargs.append(self.eval_expr(toks, ep, semi))
                    _ = self.emit_op("Return", "void", rargs^)
                    self.terminated = True
                    p = semi + 1 if semi < end else end
                    continue
            var semi = self.find_semi(toks, p, end)
            self.lower_assign_or_decl(toks, p, semi)
            p = semi + 1 if semi < end else end


def lower_wgsl_entry_points_to_ssa(wgsl: String) -> List[SsaFunction]:
    """Lowers all WGSL entry point functions (or all functions if none have stage attrs) into `SsaFunction`s."""
    var toks = _lex_wgsl_ssa(wgsl)
    var n = len(toks)
    var entry_funcs = List[SsaFunction]()
    var all_funcs = List[SsaFunction]()

    var p = 0
    while p < n and toks[p].kind != _STK_EOF:
        var stage = String("")
        while p < n and toks[p].kind == _STK_AT:
            p += 1
            if p >= n:
                break
            var an = toks[p].text
            p += 1
            if an == "vertex" or an == "fragment" or an == "compute":
                stage = an
            if p < n and toks[p].kind == _STK_LPAREN:
                var pd = 0
                while p < n and toks[p].kind != _STK_EOF:
                    if toks[p].kind == _STK_LPAREN:
                        pd += 1
                    elif toks[p].kind == _STK_RPAREN:
                        pd -= 1
                        p += 1
                        if pd <= 0:
                            break
                        continue
                    p += 1
        if p >= n or toks[p].kind == _STK_EOF:
            break
        if toks[p].kind == _STK_IDENT and toks[p].text == "fn":
            p += 1
            if p >= n or toks[p].kind != _STK_IDENT:
                continue
            var fname = toks[p].text
            p += 1
            var builder = _WgslToSsaBuilder(fname)
            # Parse parameter list with @builtin / @location annotations
            if p < n and toks[p].kind == _STK_LPAREN:
                p += 1
                while p < n and toks[p].kind != _STK_RPAREN and toks[p].kind != _STK_EOF:
                    var p_builtin = String("")
                    var p_loc = -1
                    while p < n and toks[p].kind == _STK_AT:
                        p += 1
                        if p >= n:
                            break
                        var pan = toks[p].text
                        p += 1
                        if p < n and toks[p].kind == _STK_LPAREN:
                            p += 1
                            if pan == "builtin" and p < n:
                                p_builtin = toks[p].text
                            elif pan == "location" and p < n:
                                p_loc = 0
                            while p < n and toks[p].kind != _STK_RPAREN and toks[p].kind != _STK_EOF:
                                p += 1
                            if p < n and toks[p].kind == _STK_RPAREN:
                                p += 1
                    if p < n and toks[p].kind == _STK_IDENT:
                        var pname = toks[p].text
                        p += 1
                        var pty = String("f32")
                        if p < n and toks[p].kind == _STK_COLON:
                            p += 1
                            pty = _ssa_parse_type(toks, p)
                        var is_nu = False
                        if p_builtin.byte_length() > 0:
                            if (
                                p_builtin == "global_invocation_id"
                                or p_builtin == "local_invocation_id"
                                or p_builtin == "local_invocation_index"
                                or p_builtin == "subgroup_invocation_id"
                                or p_builtin == "vertex_index"
                                or p_builtin == "instance_index"
                                or (p_builtin == "position" and stage == "fragment")
                            ):
                                is_nu = True
                        elif p_loc >= 0 and stage == "fragment":
                            is_nu = True
                        elif _is_non_uniform_source_imm(pname):
                            is_nu = True
                        var imm_val = p_builtin if p_builtin.byte_length() > 0 else pname
                        var pid = builder.func.add_inst(0, "Param", pty, List[Int](), imm_val, not is_nu)
                        builder.bind(pname, pid, False, pty)
                    if p < n and toks[p].kind == _STK_COMMA:
                        p += 1
                    elif p < n and toks[p].kind != _STK_RPAREN:
                        p += 1
                if p < n and toks[p].kind == _STK_RPAREN:
                    p += 1
            # Skip optional return type
            if p < n and toks[p].kind == _STK_OP and toks[p].text == "->":
                p += 1
                while p < n and toks[p].kind != _STK_LBRACE and toks[p].kind != _STK_EOF:
                    p += 1
            if p < n and toks[p].kind == _STK_LBRACE:
                var close_b = _ssa_find_matching_brace(toks, p)
                builder.lower_stmts(toks, p + 1, close_b)
                if not builder.terminated:
                    _ = builder.emit_op("Return", "void", List[Int]())
                p = close_b + 1
            if stage.byte_length() > 0:
                entry_funcs.append(builder.func.copy())
            all_funcs.append(builder.func.copy())
            continue
        p += 1

    if len(entry_funcs) > 0:
        return entry_funcs^
    return all_funcs^


def analyze_wgsl_with_ssa_ir(wgsl: String) -> SsaOptReport:
    """High-level entry: inlines multi-stmt helpers, lowers WGSL to SSA IR, runs Uniformity + GVN + CFG-DCE."""
    var rep = SsaOptReport()
    var inlined_cnt = 0
    var opt_wgsl = inline_multi_stmt_wgsl_helpers(wgsl, inlined_cnt)
    rep.multi_stmt_inlined = inlined_cnt

    var funcs = lower_wgsl_entry_points_to_ssa(opt_wgsl)
    for fi in range(len(funcs)):
        rep.blocks_analyzed += len(funcs[fi].blocks)
        rep.insts_analyzed += len(funcs[fi].insts)
        var viols = analyze_cfg_uniformity(funcs[fi])
        for v in viols:
            rep.uniformity_violations.append(v)
        rep.gvn_eliminated += run_ssa_gvn(funcs[fi])
        rep.cfg_dce_eliminated += run_ssa_cfg_dce(funcs[fi])

    rep.ok = len(rep.uniformity_violations) == 0
    return rep^


# ============================================================================
# 8. Active WGSL-Optimizing SSA IR Passes (Single-Use Inline, GVN, DCE, §14)
# ============================================================================


def _split_line_and_comment(line: String) -> Tuple[String, String]:
    """Splits a WGSL line into `(code, comment)` at the first `//`."""
    var b = _str_to_byte_list(line)
    var n = len(b)
    for i in range(n - 1):
        if b[i] == UInt8(47) and b[i + 1] == UInt8(47):
            return (_slice_str(b, 0, i), _slice_str(b, i, n))
    return (line, String(""))


def _is_plain_ident_ssa(s: String) -> Bool:
    var b = _str_to_byte_list(s)
    var n = len(b)
    if n == 0 or not _is_id_start(b[0]):
        return False
    for i in range(1, n):
        if not _is_id_cont(b[i]):
            return False
    return True


def _is_impure_wgsl_callee(name: String) -> Bool:
    if (
        _starts_with(name, "atomic")
        or _starts_with(name, "subgroup")
        or _starts_with(name, "texture")
        or _starts_with(name, "dpdx")
        or _starts_with(name, "dpdy")
        or _starts_with(name, "fwidth")
        or name == "workgroupBarrier"
        or name == "storageBarrier"
        or name == "textureBarrier"
        or name == "workgroupUniformLoad"
    ):
        return True
    return False


def _is_pure_wgsl_builtin_callee(name: String) -> Bool:
    return (
        name == "abs"
        or name == "acos"
        or name == "acosh"
        or name == "all"
        or name == "any"
        or name == "array"
        or name == "asin"
        or name == "asinh"
        or name == "atan"
        or name == "atan2"
        or name == "atanh"
        or name == "bitcast"
        or name == "bool"
        or name == "ceil"
        or name == "clamp"
        or name == "cos"
        or name == "cosh"
        or name == "countLeadingZeros"
        or name == "countOneBits"
        or name == "countTrailingZeros"
        or name == "cross"
        or name == "degrees"
        or name == "determinant"
        or name == "distance"
        or name == "dot"
        or name == "exp"
        or name == "exp2"
        or name == "extractBits"
        or name == "f16"
        or name == "f32"
        or name == "faceForward"
        or name == "firstLeadingBit"
        or name == "firstTrailingBit"
        or name == "floor"
        or name == "fma"
        or name == "fract"
        or name == "frexp"
        or name == "i32"
        or name == "insertBits"
        or name == "inverseSqrt"
        or name == "ldexp"
        or name == "length"
        or name == "log"
        or name == "log2"
        or name == "mat2x2"
        or name == "mat2x3"
        or name == "mat2x4"
        or name == "mat3x2"
        or name == "mat3x3"
        or name == "mat3x4"
        or name == "mat4x2"
        or name == "mat4x3"
        or name == "mat4x4"
        or name == "max"
        or name == "min"
        or name == "mix"
        or name == "modf"
        or name == "normalize"
        or name == "pack2x16float"
        or name == "pack2x16snorm"
        or name == "pack2x16unorm"
        or name == "pack4x8snorm"
        or name == "pack4x8unorm"
        or name == "pow"
        or name == "quantizeToF16"
        or name == "radians"
        or name == "reflect"
        or name == "refract"
        or name == "reverseBits"
        or name == "round"
        or name == "saturate"
        or name == "select"
        or name == "sign"
        or name == "sin"
        or name == "sinh"
        or name == "smoothstep"
        or name == "sqrt"
        or name == "step"
        or name == "tan"
        or name == "tanh"
        or name == "transpose"
        or name == "trunc"
        or name == "u32"
        or name == "unpack2x16float"
        or name == "unpack2x16snorm"
        or name == "unpack2x16unorm"
        or name == "unpack4x8snorm"
        or name == "unpack4x8unorm"
        or name == "vec2"
        or name == "vec3"
        or name == "vec4"
    )


def _is_wgsl_assign_op(op: String) -> Bool:
    return (
        op == "="
        or op == "+="
        or op == "-="
        or op == "*="
        or op == "/="
        or op == "%="
        or op == "&="
        or op == "|="
        or op == "^="
        or op == "<<="
        or op == ">>="
    )


def _wgsl_toks_is_pure(
    toks: List[_SsaTok],
    lo: Int,
    hi: Int,
    struct_names: Dict[String, Bool],
    pure_user_fns: Dict[String, Bool],
) -> Bool:
    var i = lo
    while i < hi and toks[i].kind != _STK_EOF:
        if toks[i].kind == _STK_OP and toks[i].text == "&":
            return False
        if toks[i].kind == _STK_IDENT:
            var txt = toks[i].text
            if txt == "discard":
                return False
            var preceded_by_dot = i > lo and toks[i - 1].kind == _STK_DOT
            if not preceded_by_dot:
                var is_call = False
                if i + 1 < hi and toks[i + 1].kind == _STK_LPAREN:
                    is_call = True
                elif i + 1 < hi and toks[i + 1].kind == _STK_OP and toks[i + 1].text == "<":
                    # Check generic constructor `vec3<f32>(...)` / `array<f32, 4>(...)`
                    var q = i + 1
                    var ad = 0
                    while q < hi and toks[q].kind != _STK_EOF:
                        if toks[q].kind == _STK_OP and toks[q].text == "<":
                            ad += 1
                        elif toks[q].kind == _STK_OP and toks[q].text == ">":
                            ad -= 1
                            q += 1
                            if ad <= 0:
                                break
                            continue
                        elif toks[q].kind == _STK_OP and toks[q].text == ">>":
                            ad -= 2
                            q += 1
                            if ad <= 0:
                                break
                            continue
                        q += 1
                    if q < hi and toks[q].kind == _STK_LPAREN:
                        is_call = True
                if is_call:
                    if _is_impure_wgsl_callee(txt):
                        return False
                    if (
                        (not _is_pure_wgsl_builtin_callee(txt))
                        and (not struct_names.get(txt).or_else(False))
                        and (not pure_user_fns.get(txt).or_else(False))
                    ):
                        return False
        i += 1
    return True


def _wgsl_expr_is_pure(
    expr: String,
    struct_names: Dict[String, Bool],
    pure_user_fns: Dict[String, Bool],
) -> Bool:
    var toks = _lex_wgsl_ssa(expr)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    return _wgsl_toks_is_pure(toks, 0, hi, struct_names, pure_user_fns)


def _find_fn_close_line(lines: List[String], start_line: Int) -> Int:
    var n = len(lines)
    var depth = 0
    var saw_open = False
    for li in range(start_line, n):
        var code = _strip_line_comment(lines[li])
        var b = _str_to_byte_list(code)
        for ci in range(len(b)):
            if b[ci] == UInt8(123):
                depth += 1
                saw_open = True
            elif b[ci] == UInt8(125):
                depth -= 1
                if saw_open and depth <= 0:
                    return li
    return n - 1


def _collect_module_purity_info(
    lines: List[String],
) -> Tuple[Dict[String, Bool], Dict[String, Bool], Dict[String, Bool]]:
    """Pre-scans WGSL lines for struct names, mutable storage/workgroup globals, and pure helper functions."""
    var struct_names = Dict[String, Bool]()
    var mutable_globals = Dict[String, Bool]()
    var pure_user_fns = Dict[String, Bool]()
    var cand_names = List[String]()
    var cand_starts = List[Int]()
    var cand_ends = List[Int]()

    var n = len(lines)
    var li = 0
    while li < n:
        var code = _strip_line_comment(lines[li])
        var indent = _leading_indent(code)
        var t = _trim_ws(code)
        if indent.byte_length() == 0:
            if _starts_with(t, "struct "):
                var rest = _trim_ws(String(t[byte=7:]))
                var rb = _str_to_byte_list(rest)
                var k = 0
                while k < len(rb) and _is_id_cont(rb[k]):
                    k += 1
                var sname = _slice_str(rb, 0, k)
                if sname.byte_length() > 0:
                    struct_names[sname] = True
            elif ("var<workgroup>" in t) or ("var<storage, read_write>" in t) or ("var<storage,read_write>" in t):
                var vpos = t.find("var<").or_else(-1)
                if vpos >= 0:
                    var rest = String(t[byte=vpos + 4:])
                    var gt = rest.find(">").or_else(-1)
                    if gt >= 0:
                        var after_gt = _trim_ws(String(rest[byte=gt + 1:]))
                        var ab = _str_to_byte_list(after_gt)
                        var k = 0
                        while k < len(ab) and _is_id_cont(ab[k]):
                            k += 1
                        var gname = _slice_str(ab, 0, k)
                        if gname.byte_length() > 0:
                            mutable_globals[gname] = True
            elif _starts_with(t, "fn "):
                var is_entry = False
                if li > 0:
                    var prev = _trim_ws(_strip_line_comment(lines[li - 1]))
                    if "@vertex" in prev or "@fragment" in prev or "@compute" in prev or "@workgroup_size" in prev:
                        is_entry = True
                var end_li = _find_fn_close_line(lines, li)
                if (not is_entry) and ("->" in t) and (not ("ptr<" in t)):
                    var rest = _trim_ws(String(t[byte=3:]))
                    var rb = _str_to_byte_list(rest)
                    var k = 0
                    while k < len(rb) and _is_id_cont(rb[k]):
                        k += 1
                    var fname = _slice_str(rb, 0, k)
                    if fname.byte_length() > 0:
                        cand_names.append(fname)
                        cand_starts.append(li)
                        cand_ends.append(end_li)
                li = end_li + 1
                continue
        li += 1

    # Fixed-point purity inference over non-entry module helpers
    for _ in range(4):
        var added = False
        for ci in range(len(cand_names)):
            var fnm = cand_names[ci]
            if pure_user_fns.get(fnm).or_else(False):
                continue
            var fn_pure = True
            for bl in range(cand_starts[ci] + 1, cand_ends[ci]):
                var bcode = _trim_ws(_strip_line_comment(lines[bl]))
                if bcode.byte_length() == 0:
                    continue
                var btoks = _lex_wgsl_ssa(bcode)
                var bhi = len(btoks)
                if bhi > 0 and btoks[bhi - 1].kind == _STK_EOF:
                    bhi -= 1
                if not _wgsl_toks_is_pure(btoks, 0, bhi, struct_names, pure_user_fns):
                    fn_pure = False
                    break
                # Disallow writes to mutable globals inside a pure helper
                if bhi > 0 and btoks[0].kind == _STK_IDENT and mutable_globals.get(btoks[0].text).or_else(False):
                    for ti in range(1, bhi):
                        if btoks[ti].kind == _STK_OP and _is_wgsl_assign_op(btoks[ti].text):
                            fn_pure = False
                            break
                    if not fn_pure:
                        break
            if fn_pure:
                pure_user_fns[fnm] = True
                added = True
        if not added:
            break

    return (struct_names^, mutable_globals^, pure_user_fns^)


def _strip_outer_paren_toks(toks: List[_SsaTok], lo: Int, hi: Int) -> Tuple[Int, Int]:
    var cur_lo = lo
    var cur_hi = hi
    while cur_hi - cur_lo >= 2 and toks[cur_lo].kind == _STK_LPAREN and toks[cur_hi - 1].kind == _STK_RPAREN:
        var pd = 0
        var matches_end = False
        for k in range(cur_lo, cur_hi):
            if toks[k].kind == _STK_LPAREN:
                pd += 1
            elif toks[k].kind == _STK_RPAREN:
                pd -= 1
                if pd == 0:
                    matches_end = (k == cur_hi - 1)
                    break
        if matches_end:
            cur_lo += 1
            cur_hi -= 1
        else:
            break
    return (cur_lo, cur_hi)


def _wgsl_expr_is_nontrivial(expr: String) -> Bool:
    """Returns True when `expr` performs real work (op, call, or index) rather than a bare constant/var/field."""
    var toks = _lex_wgsl_ssa(expr)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    var rng = _strip_outer_paren_toks(toks, 0, hi)
    var lo = rng[0]
    hi = rng[1]
    var m = hi - lo
    if m <= 1:
        return False
    if (
        m == 2
        and toks[lo].kind == _STK_OP
        and (toks[lo].text == "-" or toks[lo].text == "+")
        and toks[lo + 1].kind == _STK_NUM
    ):
        return False
    var only_ident_dot = True
    for i in range(lo, hi):
        if toks[i].kind != _STK_IDENT and toks[i].kind != _STK_DOT:
            only_ident_dot = False
            break
    if only_ident_dot:
        return False
    return True


def _canonicalize_toks(toks: List[_SsaTok], lo_in: Int, hi_in: Int, depth_guard: Int) -> String:
    var rng = _strip_outer_paren_toks(toks, lo_in, hi_in)
    var lo = rng[0]
    var hi = rng[1]
    if lo >= hi:
        return String("")

    if depth_guard < 8:
        # Check for single top-level binary commutative operator (`+` or `*`)
        var pd = 0
        var bd = 0
        var ad = 0
        var top_op_count = 0
        var top_op_pos = -1
        var top_op_text = String("")
        for i in range(lo, hi):
            var k = toks[i].kind
            if k == _STK_LPAREN:
                pd += 1
            elif k == _STK_RPAREN:
                pd -= 1
            elif k == _STK_LBRACK:
                bd += 1
            elif k == _STK_RBRACK:
                bd -= 1
            elif k == _STK_OP and toks[i].text == "<":
                ad += 1
            elif k == _STK_OP and toks[i].text == ">":
                if ad > 0:
                    ad -= 1
            elif pd == 0 and bd == 0 and ad == 0 and k == _STK_OP:
                # Ignore unary prefix at start of range
                if i == lo and (toks[i].text == "-" or toks[i].text == "+" or toks[i].text == "!"):
                    continue
                top_op_count += 1
                top_op_pos = i
                top_op_text = toks[i].text

        if (
            top_op_count == 1
            and top_op_pos > lo
            and top_op_pos + 1 < hi
            and (top_op_text == "+" or top_op_text == "*")
        ):
            var lhs_c = _canonicalize_toks(toks, lo, top_op_pos, depth_guard + 1)
            var rhs_c = _canonicalize_toks(toks, top_op_pos + 1, hi, depth_guard + 1)
            if lhs_c <= rhs_c:
                return lhs_c + top_op_text + rhs_c
            return rhs_c + top_op_text + lhs_c

        # Check for commutative 2-arg call: `min(a, b)`, `max(a, b)`, `dot(a, b)`
        if (
            hi - lo >= 5
            and toks[lo].kind == _STK_IDENT
            and (toks[lo].text == "min" or toks[lo].text == "max" or toks[lo].text == "dot")
            and toks[lo + 1].kind == _STK_LPAREN
            and toks[hi - 1].kind == _STK_RPAREN
        ):
            var pd2 = 0
            var matches_end = False
            for k in range(lo + 1, hi):
                if toks[k].kind == _STK_LPAREN:
                    pd2 += 1
                elif toks[k].kind == _STK_RPAREN:
                    pd2 -= 1
                    if pd2 == 0:
                        matches_end = (k == hi - 1)
                        break
            if matches_end:
                var comma_cnt = 0
                var comma_pos = -1
                var cpd = 0
                var cbd = 0
                var cad = 0
                for k in range(lo + 2, hi - 1):
                    var tk = toks[k].kind
                    if tk == _STK_LPAREN:
                        cpd += 1
                    elif tk == _STK_RPAREN:
                        cpd -= 1
                    elif tk == _STK_LBRACK:
                        cbd += 1
                    elif tk == _STK_RBRACK:
                        cbd -= 1
                    elif tk == _STK_OP and toks[k].text == "<":
                        cad += 1
                    elif tk == _STK_OP and toks[k].text == ">":
                        if cad > 0:
                            cad -= 1
                    elif tk == _STK_COMMA and cpd == 0 and cbd == 0 and cad == 0:
                        comma_cnt += 1
                        comma_pos = k
                if comma_cnt == 1 and comma_pos > lo + 2 and comma_pos + 1 < hi - 1:
                    var a_c = _canonicalize_toks(toks, lo + 2, comma_pos, depth_guard + 1)
                    var b_c = _canonicalize_toks(toks, comma_pos + 1, hi - 1, depth_guard + 1)
                    if a_c <= b_c:
                        return toks[lo].text + "(" + a_c + "," + b_c + ")"
                    return toks[lo].text + "(" + b_c + "," + a_c + ")"

    var out = String("")
    var prev_alnum = False
    for i in range(lo, hi):
        var cur_alnum = toks[i].kind == _STK_IDENT or toks[i].kind == _STK_NUM
        if prev_alnum and cur_alnum:
            out += " "
        out += toks[i].text
        prev_alnum = cur_alnum
    return out


def _canonicalize_wgsl_expr(expr: String) -> String:
    var toks = _lex_wgsl_ssa(expr)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    return _canonicalize_toks(toks, 0, hi, 0)


def _extract_expr_root_idents(expr: String) -> List[String]:
    var toks = _lex_wgsl_ssa(expr)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    var deps = List[String]()
    var seen = Dict[String, Bool]()
    for i in range(hi):
        if toks[i].kind != _STK_IDENT:
            continue
        if i > 0 and toks[i - 1].kind == _STK_DOT:
            continue
        if i + 1 < hi and (
            toks[i + 1].kind == _STK_LPAREN
            or (toks[i + 1].kind == _STK_OP and toks[i + 1].text == "<")
        ):
            continue
        var txt = toks[i].text
        if (
            txt == "true"
            or txt == "false"
            or txt == "f32"
            or txt == "f16"
            or txt == "i32"
            or txt == "u32"
            or txt == "bool"
        ):
            continue
        if not seen.get(txt).or_else(False):
            seen[txt] = True
            deps.append(txt)
    return deps^


def _parse_wgsl_let_line(
    line: String,
) -> Tuple[Bool, String, String, String, String, String]:
    """Parses `indent + let name[: T] = expr; + comment`."""
    var parts = _split_line_and_comment(line)
    var code = parts[0]
    var comment = parts[1]
    var indent = _leading_indent(code)
    var t = _trim_ws(code)
    if not _starts_with(t, "let "):
        return (False, String(""), String(""), String(""), String(""), String(""))
    var tb = _str_to_byte_list(t)
    var tn = len(tb)
    if tn < 6 or tb[tn - 1] != UInt8(59):
        return (False, String(""), String(""), String(""), String(""), String(""))

    # Find top-level `=` (excluding `==`, `!=`, `<=`, `>=`)
    var eq_pos = -1
    var pd = 0
    var bd = 0
    var ad = 0
    for i in range(4, tn - 1):
        var c = tb[i]
        if c == UInt8(40):
            pd += 1
        elif c == UInt8(41):
            pd -= 1
        elif c == UInt8(91):
            bd += 1
        elif c == UInt8(93):
            bd -= 1
        elif c == UInt8(60):
            ad += 1
        elif c == UInt8(62):
            if ad > 0:
                ad -= 1
        elif c == UInt8(61) and pd == 0 and bd == 0 and ad == 0:
            var prev_c = tb[i - 1]
            var next_c = tb[i + 1] if i + 1 < tn else UInt8(0)
            if (
                prev_c != UInt8(61)
                and prev_c != UInt8(33)
                and prev_c != UInt8(60)
                and prev_c != UInt8(62)
                and next_c != UInt8(61)
            ):
                eq_pos = i
                break

    if eq_pos <= 4:
        return (False, String(""), String(""), String(""), String(""), String(""))

    var lhs = _trim_ws(_slice_str(tb, 4, eq_pos))
    var rhs = _trim_ws(_slice_str(tb, eq_pos + 1, tn - 1))
    if lhs.byte_length() == 0 or rhs.byte_length() == 0:
        return (False, String(""), String(""), String(""), String(""), String(""))

    var vname = lhs
    var ty_ann = String("")
    var col = lhs.find(":").or_else(-1)
    if col >= 0:
        vname = _trim_ws(String(lhs[byte=:col]))
        ty_ann = _trim_ws(String(lhs[byte=col + 1:]))
    if not _is_plain_ident_ssa(vname):
        return (False, String(""), String(""), String(""), String(""), String(""))

    return (True, indent, vname, ty_ann, rhs, comment)


def _extract_stmt_mutations(
    code: String,
    mut mutated: List[String],
    mut has_deref_write: Bool,
    mut has_mem_barrier: Bool,
):
    """Extracts mutated/address-taken identifiers, deref writes, and memory barriers from a WGSL line."""
    var toks = _lex_wgsl_ssa(code)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    if hi == 0:
        return

    for i in range(hi):
        # Address-of `&ident`
        if toks[i].kind == _STK_OP and toks[i].text == "&":
            if i + 1 < hi and toks[i + 1].kind == _STK_IDENT:
                mutated.append(toks[i + 1].text)
        # Increment / decrement `x++`, `x--`, `arr[i]++`
        elif toks[i].kind == _STK_OP and (toks[i].text == "++" or toks[i].text == "--"):
            var back = i - 1
            var bd = 0
            while back >= 0:
                if toks[back].kind == _STK_RBRACK:
                    bd += 1
                    back -= 1
                elif toks[back].kind == _STK_LBRACK:
                    if bd > 0:
                        bd -= 1
                    back -= 1
                elif bd > 0:
                    back -= 1
                elif toks[back].kind == _STK_IDENT or toks[back].kind == _STK_DOT:
                    back -= 1
                else:
                    break
            var root_i = back + 1
            if root_i < i and toks[root_i].kind == _STK_IDENT:
                mutated.append(toks[root_i].text)
        # Memory barriers / atomics / storage texture stores
        elif toks[i].kind == _STK_IDENT:
            var txt = toks[i].text
            if (
                txt == "workgroupBarrier"
                or txt == "storageBarrier"
                or txt == "textureBarrier"
                or txt == "textureStore"
                or _starts_with(txt, "atomic")
            ):
                has_mem_barrier = True
            # Local declaration (`var x ...` or `for (var i: ...`) shadows/defines `x`
            if (txt == "var" or txt == "let") and i + 1 < hi and toks[i + 1].kind == _STK_IDENT:
                mutated.append(toks[i + 1].text)

    # Check direct assignment statement (`x = ...`, `x.f += ...`, `arr[i] = ...`, `*p = ...`)
    var first_kw = toks[0].text if toks[0].kind == _STK_IDENT else String("")
    var is_ctrl_or_decl = (
        first_kw == "let"
        or first_kw == "var"
        or first_kw == "const"
        or first_kw == "if"
        or first_kw == "else"
        or first_kw == "while"
        or first_kw == "switch"
        or first_kw == "return"
        or first_kw == "fn"
        or first_kw == "struct"
        or first_kw == "case"
        or first_kw == "default"
        or first_kw == "for"
    )
    if not is_ctrl_or_decl:
        var pd = 0
        var bd = 0
        var has_assign = False
        for i in range(hi):
            if toks[i].kind == _STK_LPAREN:
                pd += 1
            elif toks[i].kind == _STK_RPAREN:
                pd -= 1
            elif toks[i].kind == _STK_LBRACK:
                bd += 1
            elif toks[i].kind == _STK_RBRACK:
                bd -= 1
            elif pd == 0 and bd == 0 and toks[i].kind == _STK_OP and _is_wgsl_assign_op(toks[i].text):
                has_assign = True
                break
        if has_assign:
            if toks[0].kind == _STK_OP and toks[0].text == "*":
                has_deref_write = True
            elif toks[0].kind == _STK_IDENT:
                mutated.append(toks[0].text)

    # Also catch `for (...; ...; i += 1)` step assignments inside `for` headers
    if first_kw == "for":
        var semis = 0
        for i in range(hi):
            if toks[i].kind == _STK_SEMI:
                semis += 1
            elif semis >= 2 and toks[i].kind == _STK_IDENT and i + 1 < hi:
                if toks[i + 1].kind == _STK_OP and _is_wgsl_assign_op(toks[i + 1].text):
                    mutated.append(toks[i].text)


def _count_calls_in_line(line: String, callee: String) -> Int:
    """Counts all calls `callee(...)` in `line` (ignoring comments, `.callee(`, and `fn callee(`)."""
    var clean = _strip_line_comment(line)
    var b = _str_to_byte_list(clean)
    var cb = _str_to_byte_list(callee)
    var n = len(b)
    var cn = len(cb)
    if cn == 0 or cn + 2 > n:
        return 0
    var cnt = 0
    var i = 0
    while i + cn < n:
        var matched = True
        for k in range(cn):
            if b[i + k] != cb[k]:
                matched = False
                break
        if matched:
            var left_ok = (i == 0) or ((not _is_id_cont(b[i - 1])) and b[i - 1] != UInt8(46))
            var is_fn_def = False
            if i >= 3:
                var before = _trim_ws(_slice_str(b, 0, i))
                if before == "fn":
                    is_fn_def = True
            var after = i + cn
            if left_ok and (not is_fn_def) and after < n and b[after] == UInt8(40):
                cnt += 1
                i = after + 1
                continue
        i += 1
    return cnt


def _is_helper_body_pure(
    h: _InlHelper,
    struct_names: Dict[String, Bool],
    pure_user_fns: Dict[String, Bool],
) -> Bool:
    var locals = Dict[String, Bool]()
    for lv in h.local_vars:
        locals[lv] = True
    for st in h.body_stmts:
        var toks = _lex_wgsl_ssa(st)
        var hi = len(toks)
        if hi > 0 and toks[hi - 1].kind == _STK_EOF:
            hi -= 1
        if hi == 0:
            continue
        if not _wgsl_toks_is_pure(toks, 0, hi, struct_names, pure_user_fns):
            return False
        if toks[0].kind == _STK_IDENT and toks[0].text != "let" and toks[0].text != "var":
            # Any assignment must target one of this helper's own local variables
            var has_assign = False
            for ti in range(hi):
                if toks[ti].kind == _STK_OP and _is_wgsl_assign_op(toks[ti].text):
                    has_assign = True
                    break
            if has_assign and not locals.get(toks[0].text).or_else(False):
                return False
        elif toks[0].kind == _STK_OP and toks[0].text == "*":
            return False
    return _wgsl_expr_is_pure(h.return_expr, struct_names, pure_user_fns)


def _inline_single_use_pure_wgsl_helpers(wgsl: String, mut inlined_count: Int) -> String:
    """Auto-inlines small 2..5-statement pure helpers called ONLY ONCE (`call_count == 1`, zero bloat)."""
    var lines = _split_lines(wgsl)
    var all_helpers = _collect_multi_stmt_helpers(lines)
    if len(all_helpers) == 0:
        return wgsl

    var purity = _collect_module_purity_info(lines)
    var struct_names = purity[0].copy()
    var pure_user_fns = purity[2].copy()

    # Filter to 2..5-statement pure non-method helpers with `call_count == 1` on an inlinable line
    var helpers = List[_InlHelper]()
    var n = len(lines)
    for hi in range(len(all_helpers)):
        var total_stmts = len(all_helpers[hi].body_stmts) + 1
        if total_stmts < 2 or total_stmts > 5:
            continue
        # Preserve lowered struct methods (`self_v: Struct`) for method-level ABI/source-map fidelity
        if len(all_helpers[hi].param_names) > 0 and all_helpers[hi].param_names[0] == "self_v":
            continue
        if not _is_helper_body_pure(all_helpers[hi], struct_names, pure_user_fns):
            continue

        var hname = all_helpers[hi].name
        var call_count = 0
        var call_on_bad_line = False
        for li in range(n):
            if li >= all_helpers[hi].start_line and li <= all_helpers[hi].end_line:
                continue
            var cnt = _count_calls_in_line(lines[li], hname)
            if cnt > 0:
                call_count += cnt
                var t = _trim_ws(_strip_line_comment(lines[li]))
                if (
                    _starts_with(t, "for ")
                    or _starts_with(t, "for(")
                    or _starts_with(t, "while ")
                    or _starts_with(t, "while(")
                    or _starts_with(t, "fn ")
                    or _starts_with(t, "struct ")
                    or _starts_with(t, "}")
                    or _starts_with(t, "else")
                ):
                    call_on_bad_line = True
        if call_count == 1 and not call_on_bad_line:
            helpers.append(all_helpers[hi].copy())

    if len(helpers) == 0:
        return wgsl

    var inl_seq = 0
    var out_lines = List[String](capacity=n + 32)
    var helper_was_inlined = List[Bool](length=len(helpers), fill=False)

    for li in range(n):
        var in_helper_idx = -1
        for hi in range(len(helpers)):
            if li >= helpers[hi].start_line and li <= helpers[hi].end_line:
                in_helper_idx = hi
                break
        if in_helper_idx >= 0:
            out_lines.append(lines[li])
            continue

        var cur_line = lines[li]
        var t = _trim_ws(_strip_line_comment(cur_line))
        if (
            _starts_with(t, "for ")
            or _starts_with(t, "for(")
            or _starts_with(t, "while ")
            or _starts_with(t, "while(")
            or _starts_with(t, "fn ")
            or _starts_with(t, "struct ")
            or _starts_with(t, "}")
            or _starts_with(t, "else")
        ):
            out_lines.append(cur_line)
            continue

        var indent = _leading_indent(cur_line)
        var hoisted = List[String]()

        var made_progress = True
        var iter_guard = 0
        while made_progress and iter_guard < 16:
            made_progress = False
            iter_guard += 1
            for hi in range(len(helpers)):
                var found = _find_call_in_line(cur_line, helpers[hi].name)
                if found[0] >= 0:
                    var call_args = _split_top_level_args(found[2])
                    if len(call_args) != len(helpers[hi].param_names):
                        continue
                    var pfx = String("_inl") + String(inl_seq) + "_"
                    inl_seq += 1
                    inlined_count += 1
                    helper_was_inlined[hi] = True

                    var rmap = Dict[String, String]()
                    for pi in range(len(helpers[hi].param_names)):
                        var pn = helpers[hi].param_names[pi]
                        var rname = pfx + pn
                        rmap[pn] = rname
                        hoisted.append(
                            indent
                            + "let "
                            + rname
                            + ": "
                            + helpers[hi].param_types[pi]
                            + " = ("
                            + call_args[pi]
                            + ");"
                        )
                    for lv in helpers[hi].local_vars:
                        rmap[lv] = pfx + lv

                    for st in helpers[hi].body_stmts:
                        hoisted.append(indent + _alpha_rename_wgsl_expr(st, rmap))

                    var ret_var = pfx + "ret"
                    var ret_renamed = _alpha_rename_wgsl_expr(helpers[hi].return_expr, rmap)
                    hoisted.append(
                        indent
                        + "let "
                        + ret_var
                        + ": "
                        + helpers[hi].ret_type
                        + " = ("
                        + ret_renamed
                        + ");"
                    )

                    var cb = _str_to_byte_list(cur_line)
                    cur_line = (
                        _slice_str(cb, 0, found[0])
                        + ret_var
                        + _slice_str(cb, found[1], len(cb))
                    )
                    made_progress = True
                    break

        for hl in hoisted:
            out_lines.append(hl)
        out_lines.append(cur_line)

    # Prune helper definitions that were inlined and now have zero remaining references
    var pruned_lines = List[String](capacity=len(out_lines))
    var skip_helper = List[Bool](length=len(helpers), fill=False)
    for hi in range(len(helpers)):
        if not helper_was_inlined[hi]:
            continue
        var still_used = False
        var hname = helpers[hi].name
        for li in range(len(out_lines)):
            var line_t = _trim_ws(_strip_line_comment(out_lines[li]))
            if _starts_with(line_t, "fn " + hname + "("):
                continue
            if _find_call_in_line(out_lines[li], hname)[0] >= 0:
                still_used = True
                break
        if not still_used:
            skip_helper[hi] = True

    var skipping = False
    var skip_depth = 0
    for li in range(len(out_lines)):
        if not skipping:
            var line_t = _trim_ws(_strip_line_comment(out_lines[li]))
            var start_skip = False
            for hi in range(len(helpers)):
                if skip_helper[hi] and _starts_with(line_t, "fn " + helpers[hi].name + "("):
                    start_skip = True
                    break
            if start_skip:
                skipping = True
                skip_depth = 0
                var sb = _str_to_byte_list(_strip_line_comment(out_lines[li]))
                for ci in range(len(sb)):
                    if sb[ci] == UInt8(123):
                        skip_depth += 1
                    elif sb[ci] == UInt8(125):
                        skip_depth -= 1
                if skip_depth <= 0:
                    skipping = False
                continue
            pruned_lines.append(out_lines[li])
        else:
            var sb = _str_to_byte_list(_strip_line_comment(out_lines[li]))
            for ci in range(len(sb)):
                if sb[ci] == UInt8(123):
                    skip_depth += 1
                elif sb[ci] == UInt8(125):
                    skip_depth -= 1
            if skip_depth <= 0:
                skipping = False

    return _join_lines(pruned_lines)


struct _GvnEntry(Copyable, Movable):
    var key: String
    var bound_name: String
    var deps: List[String]
    var scope_depth: Int
    var active: Bool

    def __init__(
        out self,
        key: String,
        bound_name: String,
        var deps: List[String],
        scope_depth: Int,
    ):
        self.key = key
        self.bound_name = bound_name
        self.deps = deps^
        self.scope_depth = scope_depth
        self.active = True

    def __init__(out self, *, copy: Self):
        self.key = copy.key
        self.bound_name = copy.bound_name
        self.deps = copy.deps.copy()
        self.scope_depth = copy.scope_depth
        self.active = copy.active


def _gvn_invalidate_ident(mut entries: List[_GvnEntry], ident: String):
    for ei in range(len(entries)):
        if not entries[ei].active:
            continue
        if entries[ei].bound_name == ident:
            entries[ei].active = False
            continue
        for di in range(len(entries[ei].deps)):
            if entries[ei].deps[di] == ident:
                entries[ei].active = False
                break


def _gvn_invalidate_globals(mut entries: List[_GvnEntry], mutable_globals: Dict[String, Bool]):
    for ei in range(len(entries)):
        if not entries[ei].active:
            continue
        for di in range(len(entries[ei].deps)):
            if mutable_globals.get(entries[ei].deps[di]).or_else(False):
                entries[ei].active = False
                break


def _gvn_invalidate_all(mut entries: List[_GvnEntry]):
    for ei in range(len(entries)):
        entries[ei].active = False


def _apply_wgsl_dominating_gvn_pass(wgsl: String, mut gvn_rewritten: Int) -> String:
    """Pass A: Dominating-scope pure `let` GVN rewrite (invalidates on mutation, loops, shadowing & barriers)."""
    var lines = _split_lines(wgsl)
    var n = len(lines)
    var purity = _collect_module_purity_info(lines)
    var struct_names = purity[0].copy()
    var mutable_globals = purity[1].copy()
    var pure_user_fns = purity[2].copy()

    var out_lines = lines.copy()
    var li = 0
    while li < n:
        var code = _strip_line_comment(lines[li])
        var indent = _leading_indent(code)
        var t = _trim_ws(code)
        if indent.byte_length() == 0 and _starts_with(t, "fn "):
            var fn_end = _find_fn_close_line(lines, li)
            var entries = List[_GvnEntry]()
            var scope_depth = 1

            for bi in range(li + 1, fn_end):
                var cur_line = out_lines[bi]
                var parts = _split_line_and_comment(cur_line)
                var bcode = parts[0]
                var bt = _trim_ws(bcode)
                if bt.byte_length() == 0:
                    continue

                # Pre-scan loop body mutations BEFORE entering `for` / `while` so outer entries
                # depending on loop-mutated variables are invalidated across back-edges!
                if (
                    _starts_with(bt, "for ")
                    or _starts_with(bt, "for(")
                    or _starts_with(bt, "while ")
                    or _starts_with(bt, "while(")
                ):
                    var loop_end = _find_fn_close_line(out_lines, bi)
                    var loop_muts = List[String]()
                    var loop_deref = False
                    var loop_bar = False
                    for lscan in range(bi, loop_end + 1):
                        _extract_stmt_mutations(
                            _strip_line_comment(out_lines[lscan]),
                            loop_muts,
                            loop_deref,
                            loop_bar,
                        )
                    if loop_deref:
                        _gvn_invalidate_all(entries)
                    else:
                        if loop_bar:
                            _gvn_invalidate_globals(entries, mutable_globals)
                        for mi in range(len(loop_muts)):
                            _gvn_invalidate_ident(entries, loop_muts[mi])

                # Handle `let name[: T] = expr;` GVN lookup & registration BEFORE brace/mutation update
                var parsed = _parse_wgsl_let_line(cur_line)
                if parsed[0]:
                    var let_indent = parsed[1]
                    var vname = parsed[2]
                    var ty_ann = parsed[3]
                    var rhs = parsed[4]
                    var comment = parsed[5]

                    var is_pure = _wgsl_expr_is_pure(rhs, struct_names, pure_user_fns)
                    var is_nontriv = _wgsl_expr_is_nontrivial(rhs)

                    if is_pure and is_nontriv:
                        var key = ty_ann + "|" + _canonicalize_wgsl_expr(rhs)
                        var hit_name = String("")
                        for ei in range(len(entries)):
                            if entries[ei].active and entries[ei].key == key and entries[ei].bound_name != vname:
                                hit_name = entries[ei].bound_name
                                break
                        if hit_name.byte_length() > 0:
                            var new_line: String
                            if ty_ann.byte_length() > 0:
                                new_line = let_indent + "let " + vname + ": " + ty_ann + " = " + hit_name + ";" + comment
                            else:
                                new_line = let_indent + "let " + vname + " = " + hit_name + ";" + comment
                            out_lines[bi] = new_line
                            gvn_rewritten += 1
                            # Shadowing invalidation on `vname`
                            _gvn_invalidate_ident(entries, vname)
                        else:
                            # Shadowing invalidation on `vname` BEFORE inserting new binding
                            _gvn_invalidate_ident(entries, vname)
                            var deps = _extract_expr_root_idents(rhs)
                            entries.append(_GvnEntry(key, vname, deps^, scope_depth))
                    else:
                        # Impure or trivial `let`: still invalidate shadowed `vname` + any `&`/barriers
                        var smuts = List[String]()
                        var sderef = False
                        var sbar = False
                        _extract_stmt_mutations(bcode, smuts, sderef, sbar)
                        if sderef:
                            _gvn_invalidate_all(entries)
                        else:
                            if sbar:
                                _gvn_invalidate_globals(entries, mutable_globals)
                            for mi in range(len(smuts)):
                                _gvn_invalidate_ident(entries, smuts[mi])
                        _gvn_invalidate_ident(entries, vname)
                else:
                    # Non-`let` statement: apply mutations, barriers, and ordered brace scope transitions
                    var smuts = List[String]()
                    var sderef = False
                    var sbar = False
                    _extract_stmt_mutations(bcode, smuts, sderef, sbar)
                    if sderef:
                        _gvn_invalidate_all(entries)
                    else:
                        if sbar:
                            _gvn_invalidate_globals(entries, mutable_globals)
                        for mi in range(len(smuts)):
                            _gvn_invalidate_ident(entries, smuts[mi])

                # Process `}` and `{` IN EXACT ORDER so `} else {` pops the closed `if` scope!
                var cb = _str_to_byte_list(bcode)
                for ci in range(len(cb)):
                    if cb[ci] == UInt8(125):
                        for ei in range(len(entries)):
                            if entries[ei].active and entries[ei].scope_depth >= scope_depth:
                                entries[ei].active = False
                        if scope_depth > 1:
                            scope_depth -= 1
                    elif cb[ci] == UInt8(123):
                        scope_depth += 1

            li = fn_end + 1
            continue
        li += 1

    return _join_lines(out_lines)


def _line_references_ident(code: String, name: String) -> Bool:
    """Returns True if `code` contains a non-member, non-callee identifier reference to `name`."""
    var toks = _lex_wgsl_ssa(code)
    var hi = len(toks)
    if hi > 0 and toks[hi - 1].kind == _STK_EOF:
        hi -= 1
    for i in range(hi):
        if toks[i].kind == _STK_IDENT and toks[i].text == name:
            if i > 0 and toks[i - 1].kind == _STK_DOT:
                continue
            if i + 1 < hi and toks[i + 1].kind == _STK_LPAREN:
                continue
            return True
    return False


def _apply_wgsl_pure_dead_let_dce_pass(wgsl: String, mut dce_removed: Int) -> String:
    """Pass B: Fixed-point pure dead-`let` removal within each WGSL function body."""
    var lines = _split_lines(wgsl)
    var n = len(lines)
    var purity = _collect_module_purity_info(lines)
    var struct_names = purity[0].copy()
    var pure_user_fns = purity[2].copy()

    var removed = List[Bool](length=n, fill=False)

    var li = 0
    while li < n:
        var code = _strip_line_comment(lines[li])
        var indent = _leading_indent(code)
        var t = _trim_ws(code)
        if indent.byte_length() == 0 and _starts_with(t, "fn "):
            var fn_end = _find_fn_close_line(lines, li)
            for _ in range(16):
                var changed = False
                for bi in range(li + 1, fn_end):
                    if removed[bi]:
                        continue
                    var parsed = _parse_wgsl_let_line(lines[bi])
                    if not parsed[0]:
                        continue
                    var vname = parsed[2]
                    var rhs = parsed[4]
                    if not _wgsl_expr_is_pure(rhs, struct_names, pure_user_fns):
                        continue
                    var used = False
                    for oi in range(li + 1, fn_end):
                        if oi == bi or removed[oi]:
                            continue
                        var ocode = _strip_line_comment(lines[oi])
                        if _line_references_ident(ocode, vname):
                            used = True
                            break
                    if not used:
                        removed[bi] = True
                        dce_removed += 1
                        changed = True
                if not changed:
                    break
            li = fn_end + 1
            continue
        li += 1

    var kept = List[String](capacity=n)
    for i in range(n):
        if not removed[i]:
            kept.append(lines[i])
    return _join_lines(kept)


def apply_ssa_ir_optimizations_to_wgsl(
    wgsl: String,
    mut gvn_rewritten: Int,
    mut dce_removed: Int,
    mut multi_inlined: Int,
) -> Tuple[String, List[String]]:
    """Active WGSL-optimizing SSA IR pass wired at `-O3`.

    Runs:
      1. Single-use (`call_count == 1`) pure 2..5-statement helper inlining (zero bloat).
      2. Pass A: Safe dominating-scope GVN rewrite (`let b = expr;` -> `let b = a;`).
      3. Pass B: Fixed-point pure dead-`let` removal (CFG-DCE).
      4. Pass C: WGSL §14 Control-Dependence Uniformity verification via `analyze_wgsl_with_ssa_ir`.
    """
    var out_wgsl = _inline_single_use_pure_wgsl_helpers(wgsl, multi_inlined)
    out_wgsl = _apply_wgsl_dominating_gvn_pass(out_wgsl, gvn_rewritten)
    out_wgsl = _apply_wgsl_pure_dead_let_dce_pass(out_wgsl, dce_removed)
    var ssa_report = analyze_wgsl_with_ssa_ir(out_wgsl)
    return (out_wgsl, ssa_report.uniformity_violations.copy())

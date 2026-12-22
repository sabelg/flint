"""Persistent islands and the persistent constraint graph colouring (package 2.2).

Islands. Every body row has an island label. A body starts as an island of its
own, labelled with its body id. A *link* is a touching contact between two
awake bodies, or a joint that is not broken. A link that appears merges the
two islands: the higher label's bodies take the lower label, so a label is
always the lowest body id the island had when it formed, and labels never
repeat (body ids never do). A link that disappears does not split anything at
once: the island is marked *pending* (Box2D v3's constraintRemoveCount).
Splitting is deferred and rate-limited: at most ISLAND_SPLITS_PER_TICK pending
islands are split per tick, the sleepiest first (the largest smallest
sleep_ticks among its bodies; ties go to the lower label), by a breadth-first
walk over the current links in sorted order; each piece is labelled with its
lowest body id. An island sleeps as a whole once every body in it has rested
SLEEP_TICKS ticks and it is not pending; a pending island that is ready to sleep
is the first to be split. Links between two sleeping bodies are kept as they
were (sleeping bodies make no contacts but still touch), so an island that
falls asleep does not look as if it came apart.

Constraint graph. Contact manifolds are coloured so that no colour holds two
constraints on one moving body (a pair with two manifolds needs two colours); a colour's constraints are then solved in
parallel, in batches of eight, without locks (Box2D v3's graph colouring).
The colouring persists: a pair keeps last tick's colour while it keeps
touching. Each tick, the pairs kept from last tick claim their colours first,
in (id, other) order, then new pairs (and kept ones whose colour is no longer
free, because the other side woke) take the first free colour, in the same
order. Pairs of two bodies search up from colour 0; pairs with terrain, a
static box or a sleeping body (one moving body) search down from the last
colour, so they are solved last in every pass: Gauss-Seidel gives the last
word to the constraints solved last, and the terrain is what everything rests
on (the "priority colours"). A pair that finds no free colour among
GRAPH_COLOURS goes to the overflow colour, which one worker solves alone, in
order, before the coloured stages. "Pair" below means one manifold's key:
the pair and the manifold's place among the pair's.
"""
from std.math import min, max
from flint.core.detsort import stable_order, mix64
from flint.core.serial import BlobWriter, BlobReader

comptime GRAPH_COLOURS: Int = 24
comptime OVERFLOW_COLOUR: Int = GRAPH_COLOURS  # solved serially, in constraint order
comptime ISLAND_SPLITS_PER_TICK: Int = 1
comptime NO_ISLAND: Int = -1


@always_inline
def pair_key(a: Int, b: Int) -> Int:
    """One sortable integer for (a, b): a body id first, then the other side
    (a body id, 0 for terrain, -(1 + i) for static box i). Ids stay far below
    2^31."""
    return (a << 32) | ((b + (1 << 31)) & 0xFFFFFFFF)


@always_inline
def manifold_key(pair: Int, ordinal: Int) -> Int:
    """A constraint's key in the graph: its pair's key and which of the
    pair's manifolds it is (at most four normal groups per pair). Body ids
    stay below 2^29."""
    return (pair << 2) | (ordinal & 3)


struct IslandSet(Copyable, Movable):
    """Island labels per body row, the links seen last tick (sorted body id
    pairs), and the labels waiting for a split."""
    var label: List[Int]        # per row; NO_ISLAND for a row without a body
    var link_a: List[Int]       # last tick's links, sorted by (a, b), a < b (body ids)
    var link_b: List[Int]
    var pending: List[Int]      # labels with removed links, sorted
    var splits: Int             # diagnostics: islands split this tick
    var merges: Int             # diagnostics: merges this tick

    def __init__(out self):
        self.label = List[Int]()
        self.link_a = List[Int]()
        self.link_b = List[Int]()
        self.pending = List[Int]()
        self.splits = 0
        self.merges = 0

    def clear(mut self):
        self.label.clear()
        self.link_a.clear()
        self.link_b.clear()
        self.pending.clear()
        self.splits = 0
        self.merges = 0

    def is_default(self, ids: List[Int], active: List[Bool]) -> Bool:
        """True when every body is an island of its own and nothing is linked
        or pending: the state a world without the 2.2 blob loads into."""
        if len(self.link_a) > 0 or len(self.pending) > 0:
            return False
        for row in range(len(self.label)):
            var expected = ids[row] if row < len(active) and active[row] else NO_ISLAND
            if self.label[row] != expected:
                return False
        return True

    def ensure_rows(mut self, rows: Int):
        while len(self.label) < rows:
            self.label.append(NO_ISLAND)

    def set_single(mut self, row: Int, id: Int):
        """A new body: an island of its own."""
        self.ensure_rows(row + 1)
        self.label[row] = id

    def drop(mut self, row: Int):
        """A body left: links to it are dropped next tick, which marks its old
        island pending (what stays may have come apart)."""
        if row < len(self.label):
            self.label[row] = NO_ISLAND

    def mark_pending(mut self, label: Int):
        if label == NO_ISLAND:
            return
        var at = 0
        while at < len(self.pending) and self.pending[at] < label:
            at += 1
        if at < len(self.pending) and self.pending[at] == label:
            return
        self.pending.insert(at, label)

    def is_pending(self, label: Int) -> Bool:
        var lo = 0
        var hi = len(self.pending)
        while lo < hi:
            var mid = (lo + hi) // 2
            if self.pending[mid] < label:
                lo = mid + 1
            elif self.pending[mid] == label:
                return True
            else:
                hi = mid
        return False

    def relabel(mut self, old: Int, new: Int):
        for row in range(len(self.label)):
            if self.label[row] == old:
                self.label[row] = new
        var was = False
        var kept = List[Int]()
        for item in self.pending:
            if item == old:
                was = True
            else:
                kept.append(item)
        self.pending = kept^
        if was:
            self.mark_pending(new)

    def update_links(mut self, now_a: List[Int], now_b: List[Int], now_row_a: List[Int], now_row_b: List[Int], ids: List[Int]):
        """This tick's links (body id pairs with a < b, in any order, and the
        rows of their two ends) against last tick's: new links merge islands in O(N + M alpha(N)),
        missing ones mark islands pending in O(1) per link. `ids` maps a row to its body id."""
        self.merges = 0
        var count = len(now_a)
        var keys = List[Int](capacity=count)
        for k in range(count):
            keys.append(pair_key(now_a[k], now_b[k]))
        var order = stable_order(keys)
        var sorted_a = List[Int](capacity=count)
        var sorted_b = List[Int](capacity=count)
        var rows_a = List[Int](capacity=count)
        var rows_b = List[Int](capacity=count)
        var last = -1
        for k in order:
            if len(sorted_a) > 0 and keys[k] == last:
                continue
            last = keys[k]
            sorted_a.append(now_a[k])
            sorted_b.append(now_b[k])
            rows_a.append(now_row_a[k])
            rows_b.append(now_row_b[k])

        # Build O(1) id -> row lookup hash table for removed-link marking
        var n_rows = min(len(self.label), len(ids))
        var hcap = 16
        while hcap < n_rows * 2 + 8:
            hcap *= 2
        var hmask = hcap - 1
        var h_keys = List[Int](length=hcap, fill=NO_ISLAND)
        var h_rows = List[Int](length=hcap, fill=-1)
        for r in range(n_rows):
            if self.label[r] != NO_ISLAND and ids[r] != NO_ISLAND:
                var s = Int(mix64(UInt64(ids[r]))) & hmask
                for _ in range(hcap):
                    if h_rows[s] < 0:
                        h_keys[s] = ids[r]
                        h_rows[s] = r
                        break
                    s = (s + 1) & hmask

        var old = 0
        for k in range(len(sorted_a)):
            var key = pair_key(sorted_a[k], sorted_b[k])
            while old < len(self.link_a) and pair_key(self.link_a[old], self.link_b[old]) < key:
                self._mark_removed_fast(self.link_a[old], self.link_b[old], h_keys, h_rows, hmask)
                old += 1
            if old < len(self.link_a) and pair_key(self.link_a[old], self.link_b[old]) == key:
                old += 1
        while old < len(self.link_a):
            self._mark_removed_fast(self.link_a[old], self.link_b[old], h_keys, h_rows, hmask)
            old += 1

        # O(N + M alpha(N)) Union-Find over active island labels (min label wins)
        if len(sorted_a) > 0 and len(self.label) > 0:
            var ucap = 16
            var max_labels = len(self.label) + len(self.pending) + 4
            while ucap < max_labels * 2:
                ucap *= 2
            var umask = ucap - 1
            var u_key = List[Int](length=ucap, fill=NO_ISLAND)
            var u_idx = List[Int](length=ucap, fill=-1)
            var uf_label = List[Int]()
            var uf_parent = List[Int]()

            for r in range(len(self.label)):
                var lbl = self.label[r]
                if lbl != NO_ISLAND:
                    _ = Self._uf_intern(lbl, u_key, u_idx, umask, uf_label, uf_parent)
            for item in self.pending:
                if item != NO_ISLAND:
                    _ = Self._uf_intern(item, u_key, u_idx, umask, uf_label, uf_parent)

            for k in range(len(sorted_a)):
                var la = self.label[rows_a[k]]
                var lb = self.label[rows_b[k]]
                if la == NO_ISLAND or lb == NO_ISLAND or la == lb:
                    continue
                var ia = Self._uf_find(Self._uf_intern(la, u_key, u_idx, umask, uf_label, uf_parent), uf_parent)
                var ib = Self._uf_find(Self._uf_intern(lb, u_key, u_idx, umask, uf_label, uf_parent), uf_parent)
                if ia != ib:
                    if uf_label[ia] < uf_label[ib]:
                        uf_parent[ib] = ia
                    else:
                        uf_parent[ia] = ib
                    self.merges += 1

            if self.merges > 0:
                for r in range(len(self.label)):
                    var lbl = self.label[r]
                    if lbl != NO_ISLAND:
                        var ui = Self._uf_intern(lbl, u_key, u_idx, umask, uf_label, uf_parent)
                        self.label[r] = uf_label[Self._uf_find(ui, uf_parent)]
                var old_pending = self.pending.copy()
                self.pending.clear()
                for item in old_pending:
                    if item != NO_ISLAND:
                        var ui = Self._uf_intern(item, u_key, u_idx, umask, uf_label, uf_parent)
                        self.mark_pending(uf_label[Self._uf_find(ui, uf_parent)])

        self.link_a = sorted_a^
        self.link_b = sorted_b^

    @staticmethod
    def _uf_intern(
        lbl: Int,
        mut u_key: List[Int],
        mut u_idx: List[Int],
        umask: Int,
        mut uf_label: List[Int],
        mut uf_parent: List[Int],
    ) -> Int:
        var s = Int(mix64(UInt64(lbl))) & umask
        for _ in range(len(u_idx)):
            var idx = u_idx[s]
            if idx < 0:
                var made = len(uf_label)
                u_key[s] = lbl
                u_idx[s] = made
                uf_label.append(lbl)
                uf_parent.append(made)
                return made
            if u_key[s] == lbl:
                return idx
            s = (s + 1) & umask
        return 0

    @staticmethod
    def _uf_find(start: Int, mut uf_parent: List[Int]) -> Int:
        var root = start
        while uf_parent[root] != root:
            root = uf_parent[root]
        var cur = start
        while uf_parent[cur] != root:
            var nxt = uf_parent[cur]
            uf_parent[cur] = root
            cur = nxt
        return root

    def _mark_removed_fast(mut self, a: Int, b: Int, h_keys: List[Int], h_rows: List[Int], hmask: Int):
        var endpoints = [a, b]
        for ei in range(2):
            var target = endpoints[ei]
            var s = Int(mix64(UInt64(target))) & hmask
            for _ in range(len(h_rows)):
                var r = h_rows[s]
                if r < 0:
                    break
                if h_keys[s] == target:
                    if self.label[r] != NO_ISLAND:
                        self.mark_pending(self.label[r])
                    break
                s = (s + 1) & hmask

    def removed_link(mut self, a: Int, b: Int, ids: List[Int]):
        """A link went away: whichever island its ends are in now may have come apart."""
        for row in range(len(self.label)):
            if row < len(ids) and (ids[row] == a or ids[row] == b) and self.label[row] != NO_ISLAND:
                self.mark_pending(self.label[row])

    def split(mut self, label: Int, ids: List[Int]):
        """Splits one island into its connected pieces over the current links in O(V + E);
        each piece takes its lowest body id as its label."""
        var members = List[Int]()
        for row in range(len(self.label)):
            if self.label[row] == label:
                members.append(row)
        var kept = List[Int]()
        for item in self.pending:
            if item != label:
                kept.append(item)
        self.pending = kept^
        var m_count = len(members)
        if m_count <= 1:
            return

        # O(V) id -> member index hash table
        var hcap = 16
        while hcap < m_count * 2 + 8:
            hcap *= 2
        var hmask = hcap - 1
        var h_keys = List[Int](length=hcap, fill=NO_ISLAND)
        var h_mem = List[Int](length=hcap, fill=-1)
        for m in range(m_count):
            var bid = ids[members[m]]
            var s = Int(mix64(UInt64(bid))) & hmask
            for _ in range(hcap):
                if h_mem[s] < 0:
                    h_keys[s] = bid
                    h_mem[s] = m
                    break
                s = (s + 1) & hmask

        # Build local adjacency list over members in O(E)
        var head = List[Int](length=m_count, fill=-1)
        var adj_to = List[Int]()
        var adj_next = List[Int]()
        for k in range(len(self.link_a)):
            var id_a = self.link_a[k]
            var id_b = self.link_b[k]
            var ma = -1
            var sa = Int(mix64(UInt64(id_a))) & hmask
            for _ in range(hcap):
                if h_mem[sa] < 0:
                    break
                if h_keys[sa] == id_a:
                    ma = h_mem[sa]
                    break
                sa = (sa + 1) & hmask
            if ma < 0:
                continue
            var mb = -1
            var sb = Int(mix64(UInt64(id_b))) & hmask
            for _ in range(hcap):
                if h_mem[sb] < 0:
                    break
                if h_keys[sb] == id_b:
                    mb = h_mem[sb]
                    break
                sb = (sb + 1) & hmask
            if mb < 0:
                continue
            var e0 = len(adj_to)
            adj_to.append(mb)
            adj_next.append(head[ma])
            head[ma] = e0
            var e1 = len(adj_to)
            adj_to.append(ma)
            adj_next.append(head[mb])
            head[mb] = e1

        var piece = List[Int](length=m_count, fill=-1)
        var pieces = 0
        for start in range(m_count):
            if piece[start] >= 0:
                continue
            piece[start] = pieces
            var queue = List[Int]()
            queue.append(start)
            var cursor = 0
            while cursor < len(queue):
                var u = queue[cursor]
                cursor += 1
                var edge = head[u]
                while edge >= 0:
                    var v = adj_to[edge]
                    if piece[v] < 0:
                        piece[v] = pieces
                        queue.append(v)
                    edge = adj_next[edge]
            pieces += 1
        if pieces <= 1:
            return
        self.splits += 1
        for p in range(pieces):
            var lowest = -1
            for m in range(m_count):
                if piece[m] == p and (lowest < 0 or ids[members[m]] < lowest):
                    lowest = ids[members[m]]
            for m in range(m_count):
                if piece[m] == p:
                    self.label[members[m]] = lowest

    def serialize(self, mut out: BlobWriter):
        out.integer(len(self.label))
        for value in self.label:
            out.integer(value)
        out.integer(len(self.link_a))
        for k in range(len(self.link_a)):
            out.integer(self.link_a[k])
            out.integer(self.link_b[k])
        out.integer(len(self.pending))
        for value in self.pending:
            out.integer(value)

    def deserialize(mut self, mut input: BlobReader) raises:
        self.clear()
        var rows = input.integer()
        if input.failed or rows < 0 or rows > 1 << 16 or rows > max(0, input.limit() - input.offset) // 8:
            raise Error("island blob lists " + String(rows) + " rows")
        for _ in range(rows):
            self.label.append(input.integer())
        var links = input.integer()
        if input.failed or links < 0 or links > 1 << 20 or links > max(0, input.limit() - input.offset) // 16:
            raise Error("island blob lists " + String(links) + " links")
        for _ in range(links):
            self.link_a.append(input.integer())
            self.link_b.append(input.integer())
        var pending = input.integer()
        if input.failed or pending < 0 or pending > 1 << 16 or pending > max(0, input.limit() - input.offset) // 8:
            raise Error("island blob lists " + String(pending) + " pending islands")
        for _ in range(pending):
            self.pending.append(input.integer())
        if input.failed:
            raise Error("corrupted island blob")


struct ConstraintGraph(Copyable, Movable):
    """The persistent colouring: last tick's pairs (sorted keys) and their
    colours."""
    var keys: List[Int]
    var colours: List[Int]
    var overflow: Int   # diagnostics: pairs in the overflow colour this tick
    var used: Int       # diagnostics: colours with a pair this tick
    var _body_bits: List[UInt32]

    def __init__(out self):
        self.keys = List[Int]()
        self.colours = List[Int]()
        self.overflow = 0
        self.used = 0
        self._body_bits = List[UInt32]()

    def clear(mut self):
        self.keys.clear()
        self.colours.clear()
        self.overflow = 0
        self.used = 0

    def is_default(self) -> Bool:
        return len(self.keys) == 0

    def previous(self, key: Int) -> Int:
        var lo = 0
        var hi = len(self.keys)
        while lo < hi:
            var mid = (lo + hi) // 2
            if self.keys[mid] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self.keys) and self.keys[lo] == key:
            return self.colours[lo]
        return -1

    def assign(mut self, keys: List[Int], rows_a: List[Int], rows_b: List[Int], rows: Int) -> List[Int]:
        """Colours for this tick's pairs. `keys` are the pairs' sorted unique
        keys; `rows_a`/`rows_b` the moving rows of each pair (-1 for a side
        that does not move: terrain, a static box, a sleeping body). Returns
        each pair's colour (OVERFLOW_COLOUR for the overflow). The debug cvar
        that forces the serial path does not change the colours: the solver
        then runs every pair on one worker in colour order, which gives the
        same result."""
        var count = len(keys)
        var result = List[Int](length=count, fill=-1)
        self._body_bits.clear()
        self._body_bits.resize(rows, UInt32(0))
        # 1. Pairs kept from last tick claim their colour, if it is still free.
        for k in range(count):
            var colour = self.previous(keys[k])
            if colour < 0 or colour >= GRAPH_COLOURS:
                continue
            var bit = UInt32(1) << UInt32(colour)
            var a = rows_a[k]
            var b = rows_b[k]
            if (a >= 0 and (self._body_bits[a] & bit) != 0) or (b >= 0 and (self._body_bits[b] & bit) != 0):
                continue
            result[k] = colour
            if a >= 0:
                self._body_bits[a] |= bit
            if b >= 0:
                self._body_bits[b] |= bit
        # 2. The rest take the first free colour: pairs of two moving bodies
        # from colour 0 up, pairs with one moving body from the last down.
        var overflow = 0
        for k in range(count):
            if result[k] >= 0:
                continue
            var a = rows_a[k]
            var b = rows_b[k]
            var taken = UInt32(0)
            if a >= 0:
                taken |= self._body_bits[a]
            if b >= 0:
                taken |= self._body_bits[b]
            var colour = -1
            if a >= 0 and b >= 0:
                for c in range(GRAPH_COLOURS):
                    if (taken & (UInt32(1) << UInt32(c))) == 0:
                        colour = c
                        break
            else:
                var c = GRAPH_COLOURS - 1
                while c >= 0:
                    if (taken & (UInt32(1) << UInt32(c))) == 0:
                        colour = c
                        break
                    c -= 1
            if colour < 0:
                result[k] = OVERFLOW_COLOUR
                overflow += 1
                continue
            result[k] = colour
            var bit = UInt32(1) << UInt32(colour)
            if a >= 0:
                self._body_bits[a] |= bit
            if b >= 0:
                self._body_bits[b] |= bit
        self.keys.clear()
        for k in range(count):
            self.keys.append(keys[k])
        self.colours.clear()
        for k in range(count):
            self.colours.append(result[k])
        self.overflow = overflow
        var seen = UInt32(0)
        for colour in result:
            if colour < GRAPH_COLOURS:
                seen |= UInt32(1) << UInt32(colour)
        var used = 0
        for c in range(GRAPH_COLOURS):
            if (seen & (UInt32(1) << UInt32(c))) != 0:
                used += 1
        self.used = used
        return result^

    def serialize(self, mut out: BlobWriter):
        out.integer(len(self.keys))
        for k in range(len(self.keys)):
            out.integer(self.keys[k])
            out.integer(self.colours[k])

    def deserialize(mut self, mut input: BlobReader) raises:
        self.clear()
        var count = input.integer()
        if input.failed or count < 0 or count > 1 << 20 or count > max(0, input.limit() - input.offset) // 16:
            raise Error("colour blob lists " + String(count) + " pairs")
        for _ in range(count):
            self.keys.append(input.integer())
            self.colours.append(input.integer())
        if input.failed:
            raise Error("corrupted colour blob")

    def assign_joint_colors_into(
        mut self,
        rows_a: List[Int],
        rows_b: List[Int],
        num_bodies: Int,
        mut colors_out: List[Int],
    ) -> Int:
        """Zero-alloc graph-coloring of Joint or SixDofMotorJoint constraints into `GRAPH_COLOURS`
        conflict-free batches (reusing `self._body_bits` and `colors_out` across ticks, #037)."""
        var count = len(rows_a)
        colors_out.clear()
        colors_out.resize(count, OVERFLOW_COLOUR)
        if count == 0:
            return 0
        self._body_bits.clear()
        self._body_bits.resize(max(1, num_bodies), UInt32(0))
        var seen = UInt32(0)
        for k in range(count):
            var a = rows_a[k]
            var b = rows_b[k]
            var dyn_a = a >= 0 and a < num_bodies
            var dyn_b = b >= 0 and b < num_bodies
            var taken = UInt32(0)
            if dyn_a:
                taken |= self._body_bits[a]
            if dyn_b:
                taken |= self._body_bits[b]
            var chosen = -1
            if dyn_a and dyn_b:
                for c in range(GRAPH_COLOURS):
                    if (taken & (UInt32(1) << UInt32(c))) == 0:
                        chosen = c
                        break
            else:
                var c = GRAPH_COLOURS - 1
                while c >= 0:
                    if (taken & (UInt32(1) << UInt32(c))) == 0:
                        chosen = c
                        break
                    c -= 1
            if chosen < 0:
                colors_out[k] = OVERFLOW_COLOUR
            else:
                colors_out[k] = chosen
                var bit = UInt32(1) << UInt32(chosen)
                seen |= bit
                if dyn_a:
                    self._body_bits[a] |= bit
                if dyn_b:
                    self._body_bits[b] |= bit
        var used = 0
        for c in range(GRAPH_COLOURS):
            if (seen & (UInt32(1) << UInt32(c))) != 0:
                used += 1
        return used

    def assign_joint_colors(
        mut self,
        rows_a: List[Int],
        rows_b: List[Int],
        num_bodies: Int,
    ) -> Tuple[List[Int], Int]:
        """Graph-colors Joint or SixDofMotorJoint constraints into `GRAPH_COLOURS`
        conflict-free batches (reusing `self._body_bits` scratch, #037)."""
        var colors = List[Int]()
        var used = self.assign_joint_colors_into(rows_a, rows_b, num_bodies, colors)
        return (colors^, used)


@fieldwise_init
struct CcdToiEvent(Copyable, ImplicitlyCopyable, Movable):
    """Time-of-impact CCD event stored in a per-island TOI min-heap."""
    var toi: Float32
    var mover_slot: Int
    var obstacle_slot: Int
    var point_x: Float32
    var point_y: Float32
    var point_z: Float32
    var normal_x: Float32
    var normal_y: Float32
    var normal_z: Float32
    var target_dx: Float32
    var target_dy: Float32
    var target_dz: Float32
    var angular: Bool

    @always_inline
    def precedes(self, other: Self) -> Bool:
        if self.toi != other.toi:
            return self.toi < other.toi
        if self.mover_slot != other.mover_slot:
            return self.mover_slot < other.mover_slot
        return self.obstacle_slot < other.obstacle_slot


struct SolverIslandSlice(Copyable, Movable):
    """A single disjoint connected component of dynamic solver bodies, contact manifolds,
    standard joints, SixDofMotorJoints, and TOI-sorted CCD events that can run lock-free."""
    var bodies: List[Int]
    var manifolds: List[Int]
    var joint_rows: List[Int]
    var s6_entries: List[Int]
    var ccd_toi_events: List[CcdToiEvent]

    def __init__(out self):
        self.bodies = List[Int]()
        self.manifolds = List[Int]()
        self.joint_rows = List[Int]()
        self.s6_entries = List[Int]()
        self.ccd_toi_events = List[CcdToiEvent]()

    def clear(mut self):
        """Clears slice entries while preserving internal list capacities for reuse (#037)."""
        self.bodies.clear()
        self.manifolds.clear()
        self.joint_rows.clear()
        self.s6_entries.clear()
        self.ccd_toi_events.clear()

    def push_ccd_event(mut self, ev: CcdToiEvent):
        """Inserts `ev` into this island's binary min-heap ordered by earliest `(toi, mover, obstacle)`."""
        var idx = len(self.ccd_toi_events)
        self.ccd_toi_events.append(ev)
        while idx > 0:
            var parent = (idx - 1) >> 1
            if self.ccd_toi_events[idx].precedes(self.ccd_toi_events[parent]):
                var tmp = self.ccd_toi_events[parent]
                self.ccd_toi_events[parent] = self.ccd_toi_events[idx]
                self.ccd_toi_events[idx] = tmp
                idx = parent
            else:
                break

    def pop_min_ccd_event(mut self) -> CcdToiEvent:
        """Pops and returns the earliest TOI CCD event from this island's min-heap."""
        var n = len(self.ccd_toi_events)
        var top = self.ccd_toi_events[0]
        var last = self.ccd_toi_events.pop()
        n -= 1
        if n > 0:
            self.ccd_toi_events[0] = last
            var idx = 0
            while True:
                var left = (idx << 1) + 1
                var right = left + 1
                var smallest = idx
                if left < n and self.ccd_toi_events[left].precedes(self.ccd_toi_events[smallest]):
                    smallest = left
                if right < n and self.ccd_toi_events[right].precedes(self.ccd_toi_events[smallest]):
                    smallest = right
                if smallest == idx:
                    break
                var tmp = self.ccd_toi_events[idx]
                self.ccd_toi_events[idx] = self.ccd_toi_events[smallest]
                self.ccd_toi_events[smallest] = tmp
                idx = smallest
        return top


struct SolverIslandPartition(Copyable, Movable):
    """Disjoint island partition built over active solver bodies, constraints, and TOI CCD events.
    Persists pooled `SolverIslandSlice`s and union-find scratch across ticks for zero-alloc reuse (#037)."""
    var islands: List[SolverIslandSlice]
    var body_to_island: List[Int]
    var _island_pool: List[SolverIslandSlice]
    var _uf_parent: List[Int]
    var _uf_rank: List[Int]
    var _root_to_island: List[Int]

    def __init__(out self):
        self.islands = List[SolverIslandSlice]()
        self.body_to_island = List[Int]()
        self._island_pool = List[SolverIslandSlice]()
        self._uf_parent = List[Int]()
        self._uf_rank = List[Int]()
        self._root_to_island = List[Int]()

    def reset_for_reuse(mut self, num_bodies: Int):
        """Recycles active island slices into `_island_pool` and resets `body_to_island` without reallocating (#037)."""
        while len(self.islands) > 0:
            var sl = self.islands.pop()
            sl.clear()
            self._island_pool.append(sl^)
        self.body_to_island.clear()
        self.body_to_island.resize(num_bodies, -1)

    def push_ccd_event(mut self, ev: CcdToiEvent):
        """Routes a CCD TOI event into the owning body's island min-heap."""
        var isl = -1
        if ev.mover_slot >= 0 and ev.mover_slot < len(self.body_to_island):
            isl = self.body_to_island[ev.mover_slot]
        if isl < 0 and ev.obstacle_slot >= 0 and ev.obstacle_slot < len(self.body_to_island):
            isl = self.body_to_island[ev.obstacle_slot]
        if isl >= 0 and isl < len(self.islands):
            self.islands[isl].push_ccd_event(ev)


def _uf_find(mut parent: List[Int], x_in: Int) -> Int:
    var x = x_in
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _uf_union(mut parent: List[Int], mut rank: List[Int], a: Int, b: Int):
    var ra = _uf_find(parent, a)
    var rb = _uf_find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        parent[ra] = rb
    elif rank[ra] > rank[rb]:
        parent[rb] = ra
    else:
        parent[rb] = ra
        rank[ra] += 1


def partition_solver_islands_into(
    mut out: SolverIslandPartition,
    num_bodies: Int,
    body_moves: List[Bool],
    contact_a: List[Int],
    contact_b: List[Int],
    joint_a: List[Int],
    joint_b: List[Int],
    s6_a: List[Int],
    s6_b: List[Int],
):
    """Zero-alloc in-place island partitioning reusing `out`'s pooled slices & union-find buffers (#037)."""
    var nb = max(0, num_bodies)
    out.reset_for_reuse(nb)
    if nb == 0:
        return

    out._uf_parent.clear()
    out._uf_parent.resize(nb, 0)
    out._uf_rank.clear()
    out._uf_rank.resize(nb, 0)
    out._root_to_island.clear()
    out._root_to_island.resize(nb, -1)
    for i in range(nb):
        out._uf_parent[i] = i

    for k in range(len(contact_a)):
        var a = contact_a[k]
        var b = contact_b[k]
        if a >= 0 and a < nb and b >= 0 and b < nb:
            if body_moves[a] and body_moves[b]:
                _uf_union(out._uf_parent, out._uf_rank, a, b)

    for k in range(len(joint_a)):
        var a = joint_a[k]
        var b = joint_b[k]
        if a >= 0 and a < nb and b >= 0 and b < nb:
            if body_moves[a] and body_moves[b]:
                _uf_union(out._uf_parent, out._uf_rank, a, b)

    for k in range(len(s6_a)):
        var a = s6_a[k]
        var b = s6_b[k]
        if a >= 0 and a < nb and b >= 0 and b < nb:
            if body_moves[a] and body_moves[b]:
                _uf_union(out._uf_parent, out._uf_rank, a, b)

    for i in range(nb):
        if not body_moves[i]:
            continue
        var r = _uf_find(out._uf_parent, i)
        var isl = out._root_to_island[r]
        if isl < 0:
            isl = len(out.islands)
            out._root_to_island[r] = isl
            if len(out._island_pool) > 0:
                out.islands.append(out._island_pool.pop())
            else:
                out.islands.append(SolverIslandSlice())
        out.body_to_island[i] = isl
        out.islands[isl].bodies.append(i)

    for k in range(len(contact_a)):
        var a = contact_a[k]
        var b = contact_b[k]
        var isl = -1
        if a >= 0 and a < nb and out.body_to_island[a] >= 0:
            isl = out.body_to_island[a]
        elif b >= 0 and b < nb and out.body_to_island[b] >= 0:
            isl = out.body_to_island[b]
        if isl >= 0:
            out.islands[isl].manifolds.append(k)

    for k in range(len(joint_a)):
        var a = joint_a[k]
        var b = joint_b[k]
        var isl = -1
        if a >= 0 and a < nb and out.body_to_island[a] >= 0:
            isl = out.body_to_island[a]
        elif b >= 0 and b < nb and out.body_to_island[b] >= 0:
            isl = out.body_to_island[b]
        if isl >= 0:
            out.islands[isl].joint_rows.append(k)

    for k in range(len(s6_a)):
        var a = s6_a[k]
        var b = s6_b[k]
        var isl = -1
        if a >= 0 and a < nb and out.body_to_island[a] >= 0:
            isl = out.body_to_island[a]
        elif b >= 0 and b < nb and out.body_to_island[b] >= 0:
            isl = out.body_to_island[b]
        if isl >= 0:
            out.islands[isl].s6_entries.append(k)


def partition_solver_islands(
    num_bodies: Int,
    body_moves: List[Bool],
    contact_a: List[Int],
    contact_b: List[Int],
    joint_a: List[Int],
    joint_b: List[Int],
    s6_a: List[Int],
    s6_b: List[Int],
) -> SolverIslandPartition:
    """Partitions active dynamic bodies and all contacts/joints/6-DOF joints into
    independent islands via union-find. Every constraint touches bodies in at most one
    island, so islands can run all physics substeps lock-free in parallel."""
    var out = SolverIslandPartition()
    partition_solver_islands_into(out, num_bodies, body_moves, contact_a, contact_b, joint_a, joint_b, s6_a, s6_b)
    return out^

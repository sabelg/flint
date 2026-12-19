"""CPU-only coverage of range input validation, draw IDs and LOD cuts."""
from std.testing import assert_equal, assert_true
from flint.render.range_cull import RangeTable


def main() raises:
    # Two contiguous ranges, a gap, another draw, and an alternate LOD.
    var columns = List[UInt32](length=50, fill=0)
    for i in range(5):
        columns[30 + i] = UInt32(i >= 3)
        columns[35 + i] = 2 if i == 4 else 1
        columns[40 + i] = UInt32(3 * i + (3 if i >= 2 else 0))
        columns[45 + i] = columns[40 + i] + 3
    var t = RangeTable(columns.copy(), 2)
    var views = List[UInt32](length=52, fill=0)
    views[24] = 1
    views[25] = 1
    views[51] = 2
    var out = List[UInt32](length=52, fill=0)
    t.cull(views, 0, 2, out)
    assert_equal(out[0], UInt32(3))
    assert_equal(out[1], UInt32(6))
    assert_equal(out[8], UInt32(9))
    assert_equal(out[15], UInt32(1))
    assert_equal(out[26], UInt32(1))
    assert_equal(out[29], UInt32(15))
    for k in range(5):
        var bad = columns.copy()
        if k == 0:
            bad[30] = 2
        elif k == 1:
            bad[35] = 0
        elif k == 2:
            bad[45] = 2
        elif k == 3:
            bad[0] = 0x7FC00000
        else:
            bad[0] = 0x3F800000
        var rejected = False
        try:
            _ = RangeTable(bad^, 2)
        except:
            rejected = True
        assert_true(rejected)
    var rejected = 0
    for mode in range(3):
        try:
            t.cull(views, -1 if mode == 0 else 1, 0 if mode == 1 else 2, out)
        except:
            rejected += 1
    assert_equal(rejected, 3)
    print("PASS indexed range table")

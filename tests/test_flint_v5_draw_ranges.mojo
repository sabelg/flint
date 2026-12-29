from std.testing import assert_equal
from flint.render.draw_ranges import merge_draw_ranges


def main() raises:
    var layout: List[Int32] = [0,0,3, 0,3,2, 0,5,4, 0,10,1, 1,11,2, 1,13,6]
    var ids: List[Int32] = [0,1,2,3,4,5,1,0,6,-1]
    var runs = List[Int32](length=14,fill=-123)
    var desc = layout.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var visible = ids.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var output = runs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    assert_equal(merge_draw_ranges(desc,6,visible,0,output,0),0)
    assert_equal(merge_draw_ranges(desc,6,visible,8,output,5),5)
    var expected: List[Int32] = [0,9, 3,1, 4,8, 1,2, 0,3]
    for i in range(10):
        assert_equal(runs[i],expected[i])
    assert_equal(Int(runs[10]),-123)
    assert_equal(merge_draw_ranges(desc,6,visible,8,output,4),-1)
    assert_equal(merge_draw_ranges(desc,6,visible,9,output,7),-1)
    ids[0] = -1
    assert_equal(merge_draw_ranges(desc,6,visible,1,output,7),-1)
    ids[0] = 0
    ids[1] = 2
    assert_equal(merge_draw_ranges(desc,6,visible,2,output,7),2)
    layout[1] = 2147483646
    assert_equal(merge_draw_ranges(desc,6,visible,1,output,7),-1)
    print("PASS ordered draw ranges",len(ids),len(layout),len(runs))

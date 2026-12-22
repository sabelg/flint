"""Native regressions for the shared Wasm/native instance compactor."""
from std.testing import assert_equal, assert_true
from flint.render.frame_delivery import compact_instances, plane_hides, view_ranges, visibility_ahead


def main() raises:
    assert_true(plane_hides(0,0,0,8,0,0,.08,.2,4,0,0,1,1))
    assert_true(plane_hides(8,0,0,0,0,0,.08,.2,4,0,0,1,1))
    # Edge of the silhouette, straddling the plane, and stale-camera margin.
    assert_true(not plane_hides(0,0,0,8,1.9,0,.08,.2,4,0,0,1,1))
    assert_true(not plane_hides(0,0,0,4.01,0,0,.08,.2,4,0,0,1,1))
    assert_true(not plane_hides(3.85,0,0,8,0,0,.08,.2,4,0,0,1,1))
    var src: List[Float32]=[0,1,2,3,4]
    var dst=List[Float32](length=5,fill=-1)
    var order: List[Int32]=[0,1,2,3,4]
    var cache=List[Int32](length=5,fill=-1)
    var runs=List[Int32](length=11,fill=0)
    var ctl=List[Float32](length=8,fill=0)
    for i in range(3):
        if i==2:
            order[0]=-5
            order[4]=0
        var n=compact_instances(src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),order.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            cache.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),runs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),ctl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),0,5,5,1,0,0)
        assert_equal(n,5)
        assert_equal(Int(runs[0]),1 if i==0 else 0 if i==1 else 2)
    assert_equal(Int(runs[1]),0)
    assert_equal(Int(runs[2]),1)
    assert_equal(Int(runs[3]),4)
    assert_equal(Int(runs[4]),5)
    assert_equal(Int(dst[0]),4)
    assert_equal(Int(dst[4]),0)
    print("PASS conservative coverage and retained instance ranges")
    var objects: List[Float32] = [0,0,-1,1,1,1, 0,0,0,1,1,1, 0,0,2,1,1,1]
    var plane: List[Float32] = [0,0,1,0]
    var retained=view_ranges(objects.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        runs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        plane.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),1,3,3,6,.5,0,0,4)
    assert_equal(retained,2)
    assert_equal(Int(runs[0]),1)
    assert_equal(Int(runs[1]),1)
    assert_equal(Int(runs[2]),3)
    print("PASS secondary visibility ranges")
    # Behind us, beyond the allowed range, close to a range boundary, visible.
    var frozen: List[Float32] = [0,0,-9,1,-1, 0,0,9,1,2, 0,0,9,1,8.5, 0,0,2,1,-1]
    var jumps=List[UInt8](length=4,fill=42)
    var skipped=visibility_ahead(frozen.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        jumps.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),4,0,0,0,0,0,1,.55,.6,.12,1.34)
    assert_equal(skipped,2)
    assert_equal(Int(jumps[0]),2)
    assert_equal(Int(jumps[1]),1)
    assert_equal(Int(jumps[2]),0)
    assert_equal(Int(jumps[3]),0)
    print("PASS bounded camera broad phase")

"""Web host ABI for the engine's stable, visibility-aware instance stream."""
from flint.render.frame_delivery import FP, IP, compact_instances, view_ranges, visibility_ahead


@export("flint_pack_instances")
def flint_pack_instances(source: Int, dest: Int, ids: Int, old: Int, spans: Int, control: Int,
                         blockers: Int, count: Int, capacity: Int, stride: Int,
                         bound: Float32, gap: Int) abi("C") -> Int32:
    return Int32(compact_instances(FP(unsafe_from_address=source),FP(unsafe_from_address=dest),
        IP(unsafe_from_address=ids),IP(unsafe_from_address=old),IP(unsafe_from_address=spans),
        FP(unsafe_from_address=control),blockers,count,capacity,stride,bound,gap))



@export("flint_view_ranges")
def flint_view_ranges(src: Int, ranges: Int, planes: Int, plane_count: Int,
                      count: Int, capacity: Int, stride: Int, bound: Float32,
                      padding: Float32, gap: Int, max_runs: Int) abi("C") -> Int32:
    return Int32(view_ranges(FP(unsafe_from_address=src), IP(unsafe_from_address=ranges),
        FP(unsafe_from_address=planes), plane_count, count, capacity, stride,
        bound, padding, gap, max_runs))


@export("flint_motion_ranges")
def flint_motion_ranges(src: Int, ranges: Int, planes: Int, plane_count: Int,
                        count: Int, capacity: Int, stride: Int, bound: Float32,
                        padding: Float32, gap: Int, max_runs: Int,
                        x: Float32, y: Float32, z: Float32, turn: Float32) abi("C") -> Int32:
    return Int32(view_ranges(FP(unsafe_from_address=src), IP(unsafe_from_address=ranges),
        FP(unsafe_from_address=planes), plane_count, count, capacity, stride,
        bound, padding, gap, max_runs, x, y, z, turn))


@export("flint_visibility_ahead")
def flint_visibility_ahead(records: Int, jumps: Int, count: Int,
                           x: Float64, y: Float64, z: Float64, fx: Float64, fy: Float64, fz: Float64,
                           cone: Float64, travel: Float64, turn: Float64, slack: Float64) abi("C") -> Int32:
    return Int32(visibility_ahead(FP(unsafe_from_address=records),
        Pointer[UInt8, MutAnyOrigin](unsafe_from_address=jumps), count,
        x, y, z, fx, fy, fz, cone, travel, turn, slack))

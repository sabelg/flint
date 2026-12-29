struct View:
    aspect: Float32
    time: Float32

@uniform(0, 0)
var view: View

@storage(0, 1, read)
var points: Array[Vec4]

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)
    tint: Float32 @location(1)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index), iid: UInt32 @builtin(instance_index)) -> VOut:
    var out: VOut
    var p = points[iid]
    var corner = Vec2(Float32(vid & 1u) * 2.0 - 1.0, Float32(vid >> 1u) * 2.0 - 1.0)
    var at = p.xy * 0.9 + corner * p.w
    out.pos = Vec4(at.x / view.aspect, at.y, 0.0, 1.0)
    out.uv = corner
    out.tint = length(p.xy)
    return out

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var glow = saturate(1.0 - dot(inp.uv, inp.uv))
    var warm = lerp(Vec3(1.0, 0.75, 0.4), Vec3(0.3, 0.55, 1.0), inp.tint)
    return Vec4(warm * glow * (0.8 + 0.2 * sin(view.time * 2.0 + inp.tint * 12.0)), glow)

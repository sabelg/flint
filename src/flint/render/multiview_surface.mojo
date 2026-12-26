"""Turn an ordered four-corner track into a view-rectified, textured NativeMesh."""
from std.math import abs, min, max, sqrt
from flint.core.math import Vec2, Vec3
from flint.assets.model import NativeMesh, NativeTexture, NativeModel
from flint.assets.mesh_builder import append_node_meshes
from flint.assets.image import NativeImage
from flint.render.multiview_project import Survey, _idx
from flint.render.unrender_fit import project_world_to_pixel


def _surface_score(s: Survey, names: List[String], cam: Int) raises -> Float32:
    var xy = List[Vec2]()
    for j in range(4):
        var k = _idx(s.labels,names[j])
        if k < 0:
            raise Error("missing corner: " + names[j])
        var seen = False
        for m in range(len(s.fits[k].accepted)):
            var idx = s.fits[k].accepted[m]
            seen = seen or s.tracks[k][idx].view == cam
        if not seen:
            return 0
        var q = project_world_to_pixel(s.cams[cam],s.point(names[j]))
        if not q[0] or q[1].x < 0 or q[1].x >= Float32(s.cams[cam].width) or q[1].y < 0 or q[1].y >= Float32(s.cams[cam].height):
            return 0
        xy.append(q[1])
    var min_area = Float32(1e20)
    var sign = Float32(0)
    for j in range(4):
        var a = xy[(j+1)%4]-xy[j]
        var b = xy[(j+2)%4]-xy[(j+1)%4]
        var area = a.x*b.y-a.y*b.x
        if sign*area < 0:
            return 0
        sign = area
        min_area = min(min_area,abs(area))
    return min_area


def select_surface_view(s: Survey, names: List[String], source: String = "*") raises -> Int:
    """Largest minimum projected corner area. Held-out and rejected pixels cannot donate texture."""
    if len(names)!=4 or len(s.fits)!=len(s.labels):
        raise Error("solve first and provide four ordered corners")
    var best = -1
    var score = Float32(1)
    for i in range(len(s.cams)):
        if source!="*" and source!=s.views[i]:
            continue
        var a = _surface_score(s,names,i)
        if a > score:
            score = a
            best = i
    if best<0:
        raise Error("no common inlier camera or corners form a degenerate or folded face")
    return best


def _sample(img: NativeImage, u: Float32,v: Float32) -> UInt32:
    var x=max(Float32(0),min(Float32(img.width-1),u-0.5))
    var y=max(Float32(0),min(Float32(img.height-1),v-0.5))
    var fx=x-Float32(Int(x));var fy=y-Float32(Int(y))
    var lo=Int(y)*img.width;var hi=min(img.height-1,Int(y)+1)*img.width
    var x1=min(Int(x)+1,img.width-1)
    var value=UInt32(0xFF000000)
    for j in range(3):
        var shift=UInt32(j*8)
        var a=Float32((img.pixels[lo+Int(x)]>>shift)&255)*(1-fx)+Float32((img.pixels[lo+x1]>>shift)&255)*fx
        var b=Float32((img.pixels[hi+Int(x)]>>shift)&255)*(1-fx)+Float32((img.pixels[hi+x1]>>shift)&255)*fx
        value |= UInt32(a*(1-fy)+b*fy+0.5)<<shift
    return value


def add_survey_panel(mut model: NativeModel,s: Survey,label: String,names: List[String],
                     cam: Int,img: NativeImage,edge: Int=512) raises:
    """Rectify image perspective in texture space, tessellate a slightly non-planar measured quad."""
    if cam < 0 or cam>=len(s.cams) or not img.valid or edge<16 or edge>4096:
        raise Error("invalid panel view, resolution or image")
    var camera=s.cams[cam]
    if img.width!=camera.width or img.height!=camera.height or len(img.pixels)<img.width*img.height:
        raise Error("source image size differs from the calibration")
    _=select_surface_view(s,names,s.views[cam])
    var p=s.point(names[0]);var q=s.point(names[1])
    var r=s.point(names[2]);var t=s.point(names[3])
    var normal=(t-p).cross(q-p).normalized()
    var flip=normal.dot(camera.eye-p)<0
    if flip:
        normal = -normal
    var w=(q-p).length()+(r-t).length()
    var h=(t-p).length()+(r-q).length()
    if min(w,h)<0.0001:
        raise Error("degenerate survey panel")
    var tex=NativeTexture()
    tex.width=max(4,Int(Float32(edge)*w/max(w,h)))
    tex.height=max(4,Int(Float32(edge)*h/max(w,h)))
    tex.wrap_s=33071;tex.wrap_t=33071
    for j in range(tex.height):
        var v=(Float32(j)+0.5)/Float32(tex.height)
        var a=p+(t-p)*v;var b=q+(r-q)*v
        for i in range(tex.width):
            var u=(Float32(i)+0.5)/Float32(tex.width)
            var xy=project_world_to_pixel(camera,a+(b-a)*u)[1]
            tex.pixels.append(_sample(img,xy.x,xy.y))
    var mesh=NativeMesh()
    mesh.name=label;mesh.double_sided=True;mesh.unlit=True
    mesh.base_color=0xFFFFFFFF;mesh.texture=len(model.textures)
    model.textures.append(tex^)
    comptime K=8
    for j in range(K+1):
        var v=Float32(j)/K
        var a=p+(t-p)*v;var b=q+(r-q)*v
        for i in range(K+1):
            var u=Float32(i)/K
            var pos=a+(b-a)*u
            mesh.positions.append(pos.x);mesh.positions.append(pos.y);mesh.positions.append(pos.z)
            mesh.normals.append(normal.x);mesh.normals.append(normal.y);mesh.normals.append(normal.z)
            mesh.texcoords.append(u);mesh.texcoords.append(v)
            if i*j>0:
                var k=j*(K+1)+i
                var prev=k-1 if not flip else k-K-1
                var other=k-K-1 if not flip else k-1
                mesh.indices.append(k-K-2);mesh.indices.append(prev);mesh.indices.append(k)
                mesh.indices.append(k-K-2);mesh.indices.append(k);mesh.indices.append(other)
    var parts=List[NativeMesh]()
    parts.append(mesh^)
    _=append_node_meshes(model,label,parts)

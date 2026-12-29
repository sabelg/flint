"""Offline image reconstruction. Input paths are relative to the caller."""
from std.sys import argv
from std.math import abs, isfinite, sqrt
from flint.core.math import Vec2, Vec3
from flint.assets.image import linear_to_srgb_u8, write_png
from flint.assets.jpeg import decode_image_auto
from flint.platform.os import read_bytes, write_file_durable
from flint.core.serial import BlobWriter
from flint.render.surface_capture import Plate, calibrate_patch, depth_uncertainty, normalize_plates, reconstruct_patch, luminance, segment_dark_regions, make_surface, SurfaceRegion, vertical_repeats, recover_lighting
from flint.assets.glb_writer import write_native_glb


def main() raises:
    var args=argv()
    if len(args)!=3 and len(args)!=4:
        raise Error("usage: reconstruct scan.capture output_prefix")
    var raw=read_bytes(String(args[1]))
    var prefix=String(args[2])
    for ch in raw:
        if ch==0 or ch>=128:
            raise Error("expected an ASCII manifest")
    var spec=String(unsafe_from_utf8=raw)
    var w=Float32(0)
    var h=Float32(0)
    var nx=0
    var ny=0
    var relief=Float32(0)
    var steps=0
    var threshold=Float32(0)
    var low_band=0
    var high_band=0
    var views=List[Plate]()
    var lights=List[Vec3]()
    var report=String('{"cameras":[')
    for line in spec.split("\n"):
        var a=line.split()
        if len(a)==0 or a[0].startswith("#"):
            continue
        if a[0]=="light" and len(a)==4:
            lights.append(Vec3(Float32(Float64(String(a[1]))),Float32(Float64(String(a[2]))),Float32(Float64(String(a[3])))))
            continue
        if a[0]=="repeats" and len(a)==3:
            low_band=Int(String(a[1]))
            high_band=Int(String(a[2]))
            continue
        if a[0]=="patch" and len(a)==8 and w==0:
            w=Float32(Float64(String(a[1])))
            h=Float32(Float64(String(a[2])))
            nx=Int(String(a[3]))
            ny=Int(String(a[4]))
            relief=Float32(Float64(String(a[5])))
            steps=Int(String(a[6]))
            threshold=Float32(Float64(String(a[7])))
            if not isfinite(w+h+relief+threshold) or w<=0 or h<=0 or threshold<0 or threshold>1:
                raise Error("invalid patch or mask")
            continue
        if String(a[0])!="view" or w<=0 or len(a)<25 or (len(a)-5)%5!=0:
            raise Error("expected view file eyeX eyeY eyeZ plus x y z u v groups")
        var frame=decode_image_auto(read_bytes(String(a[1])),maximum_size=8192)
        if not frame.valid:
            raise Error("invalid or unsupported source image " + String(a[1]))
        var values=List[Float32]()
        for k in range(2,len(a)):
            var v=Float32(Float64(String(a[k])))
            if not isfinite(v):
                raise Error("non-finite observation")
            values.append(v)
        var xyz=List[Vec3]()
        var xy=List[Vec2]()
        for k in range(3,len(values),5):
            xyz.append(Vec3(values[k],values[k+1],values[k+2]))
            xy.append(Vec2(values[k+3],values[k+4]))
        var cam=calibrate_patch(xyz,xy,Vec3(values[0],values[1],values[2]))
        var err=Float32(0)
        for k in range(len(xy)):
            var e=(cam.project(xyz[k])-xy[k]).length()
            err+=e*e
        var rms=sqrt(err/Float32(len(xy)))
        if not isfinite(rms) or rms>4:
            raise Error("control fit exceeds four pixels, check marks or rectify the lens")
        if len(views)>0:
            report+=","
        report+='{"fit_rms_px":'+String(rms)+',"eye":['+String(cam.eye.x)+","+String(cam.eye.y)+","+String(cam.eye.z)+"]}"
        views.append(Plate(cam,frame^,1))
    if len(lights)==0:
        normalize_plates(views,w,h)
    elif relief>0:
        raise Error("use a rectified zero-relief patch for calibrated light stacks")
    var grid=reconstruct_patch(views,w,h,nx,ny,relief,steps)
    var normals=List[Vec3]()
    if len(lights)>0:
        normals=recover_lighting(grid,views,lights)
    var guidance=List[UInt32]()
    var image=List[UInt32]()
    var b=BlobWriter()
    b.begin(0x50414346,1)
    b.u32(UInt32(nx))
    b.u32(UInt32(ny))
    var confident=0
    var weak=0
    var missing=0
    var total=0
    var sigma=depth_uncertainty(views,Vec3(w/2,h/2,0))
    for t in grid:
        var c=t.diffuse
        var pixel=UInt32(linear_to_srgb_u8(c.z))+(UInt32(linear_to_srgb_u8(c.y))<<8)+(UInt32(linear_to_srgb_u8(c.x))<<16)
        image.append(pixel|0xFF000000)
        if t.support<2:
            missing+=1
        if t.confidence>0:
            confident+=1
        var risk=depth_uncertainty(views,t.position)
        if risk>relief:
            weak+=1
        guidance.append(UInt32(0xFFB13D24 if t.support<2 else 0xFFE7B944 if risk>relief else 0xFF245969 if t.confidence==0 else 0xFF389870))
        total+=t.support
        b.vec3(t.position)
        b.vec3(c)
        b.f32(t.rough)
        b.f32(t.confidence)
        b.u32(UInt32(t.support))
        b.u32(UInt32(0 if t.support==0 else 2 if luminance(c)<threshold else 1))
    b.end()
    if not write_png(prefix+"-guidance.png",guidance,nx,ny,False):
        raise Error("cannot write capture guidance")
    if total==0:
        raise Error("the fitted cameras cannot see the patch")
    if not write_file_durable(prefix+".surface",b.data) or not write_png(prefix+".png",image,nx,ny,False):
        raise Error("cannot save reconstruction")
    report+='],"shape":['+String(nx)+","+String(ny)+'],"center_depth_risk_m_per_px":'+String(sigma)
    report+=',"weak_parallax":'+String(weak)+',"single_or_missing":'+String(missing)+',"accepted_depth":'+String(confident)
    report+=',"exposure_gains":['
    for i in range(len(views)):
        if i>0:
            report+=","
        report+=String(views[i].gain)
    report+='],"regions":['
    var regions=segment_dark_regions(grid,nx,ny,threshold)
    var cuts=List[SurfaceRegion]()
    if len(args)==4 and String(args[3])=="--cut":
        cuts=regions.copy()
    var model=make_surface(grid,nx,ny,cuts)
    var lit=0
    for i in range(len(normals)):
        if normals[i].z>0:
            lit+=1
            model.meshes[0].normals[3*i]=normals[i].x
            model.meshes[0].normals[3*i+1]=normals[i].y
            model.meshes[0].normals[3*i+2]=normals[i].z
    if not write_native_glb(prefix+".glb",model):
        raise Error("cannot write capture mesh")
    for i in range(len(regions)):
        if i>0:
            report+=","
        var r=regions[i]
        report+='{"bounds":['+String(r.left)+","+String(r.top)+","+String(r.right)+","+String(r.bottom)+'],"pixels":'+String(r.pixels)+"}"
    report+='],"calibrated_material_samples":'+String(lit)
    if low_band>0:
        report+=',"vertical_repeats":'+String(vertical_repeats(grid,nx,ny,low_band,high_band))
    print(report+"}")

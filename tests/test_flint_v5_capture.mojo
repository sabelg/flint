"""Capture, triangulation risk, oriented surfaces, region segmentation and COLMAP regression."""
from std.math import abs
from std.testing import assert_true, assert_equal
from flint.assets.sfm_io import (
    SfmCameraIntrinsics, SfmTrackObs, SfmTrackedPoint3D, SfmBinaryImage, SfmPoint2D,
    SfmPoint3D, SfmImagePose, parse_colmap_cameras_bin, write_colmap_cameras_bin,
    parse_colmap_images_bin, write_colmap_images_bin, parse_colmap_points3d_bin,
    write_colmap_points3d_bin,
)
from flint.core.math import Vec2, Vec3
from flint.render.room_pages import RoomCell, owner_of, classify_volume, DetailIndex, shielded_from_window
from flint.assets.image import NativeImage
from flint.procedural.loop_bundle import colmap_observations
from flint.render.surface_capture import (
    calibrate_patch, depth_uncertainty, extract_regions, Plate, reconstruct_patch,
    PatchCamera, make_surface, SurfaceRegion, normalize_plates, fuse_texel, photometric_fit,
)


def camera_test() raises:
    var xyz=List[Vec3]()
    var xy=List[Vec2]()
    # Unknown centre, anisotropic focal lengths, shifted principal point.
    var truth=PatchCamera(Vec3(140,0,118),Vec3(0,130,99),Vec3(0,0,1),Vec3(1,0.7,5))
    for z in range(2):
        for j in range(2):
            for i in range(3):
                var p=Vec3(Float32(i),Float32(j),0.75*Float32(z))
                xyz.append(p)
                xy.append(truth.project(p))
    var fit=calibrate_patch(xyz,xy)
    assert_true((fit.eye-truth.eye).length()<0.001)
    var check=Vec3(0.43,0.56,0.25)
    assert_true((truth.project(check)-fit.project(check)).length()<0.001)
    var failed=False
    try:
        var a=List[Vec3](length=6,fill=Vec3())
        var b=List[Vec2](length=6,fill=Vec2())
        _=calibrate_patch(a,b)
    except:
        failed=True
    assert_true(failed)


def texture(cam: PatchCamera, offset: Int) -> Plate:
    var frame=NativeImage()
    frame.width=128
    frame.height=128
    frame.valid=True
    for y in range(128):
        for x in range(128):
            var u=x+offset
            var n=((u*173+y*71+u*y*19)%128)+64
            frame.pixels.append(UInt32(0xFF000000)+UInt32(n)*65536+UInt32(n//2)*256+32)
    return Plate(cam,frame^,1)


def relief_test() raises:
    # Exact disparity of 4 pixels at 0.2 m in front of the plane, 80 px/m.
    var a=PatchCamera(Vec3(80,0,24),Vec3(0,80,24),Vec3(0,0,1),Vec3(0.3,0.5,1))
    var b=a
    b.eye.x=0.5
    var views=List[Plate]()
    views.append(texture(a,0))
    views.append(texture(b,4))
    var p=Vec3(0.4,0.5,0)
    var risk=depth_uncertainty(views,p)
    assert_true(risk>0.05 and risk<0.08)
    normalize_plates(views,1,1)
    var t=fuse_texel(views,Vec3(0.4,0.5,0.2),0.4)
    assert_true(t.diffuse.x>t.diffuse.z)
    var patch=reconstruct_patch(views,1,1,40,40,0.3,6)
    var supported=0
    for texel in patch:
        if abs(texel.position.z-0.2)<0.001 and texel.confidence>0:
            supported+=1
    assert_true(supported>960)
    var holes=List[SurfaceRegion]()
    holes.append(SurfaceRegion(10,10,20,20,100))
    var model=make_surface(patch,40,40,holes)
    assert_equal(len(model.textures),2)
    assert_true(len(model.meshes[0].indices)<39*39*6)
    assert_true(not model.meshes[0].unlit)
    var identical=List[Plate]()
    identical.append(texture(a,0))
    identical.append(texture(a,0))
    assert_true(depth_uncertainty(identical,p)>100)
    var flat=reconstruct_patch(identical,1,1,8,8,0.1,2)
    for q in flat:
        assert_equal(q.confidence,Float32(0))
        assert_equal(q.position.z,Float32(0))
    print("Known relief within 1 mm",supported,"of",len(patch))


def import_test() raises:
    var lenses=List[SfmCameraIntrinsics]()
    lenses.append(SfmCameraIntrinsics(27))
    lenses.append(SfmCameraIntrinsics(89))
    var raw=write_colmap_cameras_bin(lenses)
    assert_equal(len(parse_colmap_cameras_bin(raw)),2)
    raw[12]=99
    assert_equal(len(parse_colmap_cameras_bin(raw)),0)
    var photos=List[SfmBinaryImage]()
    var points=List[SfmTrackedPoint3D]()
    var point=SfmTrackedPoint3D(SfmPoint3D(891,Vec3(0,0,3),Vec3(),0))
    for key in [18,300]:
        var photo=SfmBinaryImage(SfmImagePose(key,27))
        photo.points2d.append(SfmPoint2D(0,0,-1))
        photo.points2d.append(SfmPoint2D(30,71,891))
        point.track.append(SfmTrackObs(key,1))
        photos.append(photo^)
    points.append(point^)
    var ib=write_colmap_images_bin(photos)
    var pb=write_colmap_points3d_bin(points)
    var obs=colmap_observations(parse_colmap_images_bin(ib),parse_colmap_points3d_bin(pb))
    assert_equal(len(obs),2)
    assert_equal(obs[1].pose_idx,1)
    assert_equal(obs[0].point_idx,0)
    _=ib.pop()
    _=pb.pop()
    assert_equal(len(parse_colmap_images_bin(ib)),0)
    assert_equal(len(parse_colmap_points3d_bin(pb)),0)
    photos[0].points2d[1].point3d_id=12
    var failed=False
    try:
        _=colmap_observations(photos,points)
    except:
        failed=True
    assert_true(failed)


def main() raises:
    var lamps:List[Vec3]=[Vec3(-0.6,0,0.8),Vec3(0.6,0,0.8),Vec3(0,0.8,0.6),Vec3(0,-0.8,0.6)]
    var tint=Vec3(0.54,0.28,0.13)
    var expected=Vec3(0.22,-0.31,1).normalized()
    var samples=List[Vec3]()
    for ray in lamps:
        samples.append(tint*expected.dot(ray))
    var photometric=photometric_fit(samples,lamps)
    assert_true((photometric[0]-tint).length()<0.0001)
    assert_true((photometric[1]-expected).length()<0.0001)
    camera_test()
    relief_test()
    import_test()
    var ids: List[UInt8]=[1,1,0,0,2,1,1,0,2,2]
    var found=extract_regions(ids,5,2,2)
    assert_equal(len(found),2)
    assert_equal(found[0].pixels,4)
    assert_equal(found[1].left,3)
    var cells=List[RoomCell]()
    cells.append(RoomCell(1,Vec3(),Vec3(4,3,4)))
    assert_equal(owner_of(cells,Vec3()),1)
    assert_equal(owner_of(cells,Vec3(1.9,0,0),0.2),0)
    assert_equal(classify_volume(Vec3(0.11,2.9,3),3),1)
    assert_equal(classify_volume(Vec3(2,0.4,1.5),3),3)
    # Glazing faces +Z. Only a full partition can hide the prop from all window rays.
    var prop=Vec3(0,0,-1)
    var wall: List[Vec3]=[Vec3(0,-1.5,0),Vec3(3.5,3,0.1)]
    assert_true(shielded_from_window(cells[0],2,prop,0.1,wall))
    assert_true(not shielded_from_window(cells[0],-2,prop,0.1,wall))
    var pages=DetailIndex()
    pages.add_cell(cells[0],1)
    var before=len(pages.pages.data)
    pages.record_shielded(prop,Vec3(0.1,0.1,0.1),0,128,0.5,wall)
    assert_equal(len(pages.pages.data),before+12)
    wall[1].y=1.2
    assert_true(not shielded_from_window(cells[0],2,prop,0.1,wall))
    pages.record_shielded(prop,Vec3(0.1,0.1,0.1),0,256,0.5,wall)
    assert_equal(len(pages.pages.data),before+12)
    print("capture checks passed")

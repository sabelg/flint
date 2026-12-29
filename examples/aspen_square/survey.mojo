"""Metric verification of the Cooper Avenue hotel bays, floor plates and public paths."""
from std.math import abs, round
from kit import sham
from textile import bolster
from flint.assets.model import NativeMesh
from flint.assets.mesh_kit import weld_positions
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import MatingContract, check_assembly_mating, translate_mesh
from flint.procedural.shapes import box
from flint.core.math import Vec2, Vec3
from flint.render.qa_score import score_silhouette_masks, QaRoi
from flint.render.unrender_fit import audit_walk_clearance, WalkClearanceConfig, solve_camera_from_vanishing_points, project_world_to_pixel


def mm(x: Float32) -> Float32:
    return round(x * 1000) * 0.001


def block(p: Vec3, size: Vec3) raises -> NativeMesh:
    var m = box(size.x,size.y,size.z)
    var weld = weld_positions(m)
    var closed = NativeMesh()
    closed.positions = List[Float32](length=3*weld[1], fill=0)
    for i in range(m.vertex_count()):
        for j in range(3):
            closed.positions[weld[0][i]*3+j] = m.positions[3*i+j]
    for i in range(len(m.indices)):
        closed.indices.append(weld[0][m.indices[i]])
    translate_mesh(closed,p)
    if not inspect_mesh_topology(closed).watertight:
        raise Error("open collision envelope")
    return closed^


def mask(a: Vec2, b: Vec2) -> List[UInt8]:
    var img = List[UInt8]()
    for y in range(300):
        for x in range(600):
            var u = Float32(x*4+2)
            var v = Float32(y*4+2)
            img.append(UInt8(255 if u>a.x and u<b.x and v>b.y and v<a.y else 0))
    return img^

def validate() raises:
    if not inspect_mesh_topology(bolster()).watertight:
        raise Error("bolster seam")
    var pillow=sham()
    if not inspect_mesh_topology(pillow).watertight:
        raise Error("open pillow seam")
    var base: List[NativeMesh]=[block(Vec3(0,0.456,0),Vec3(0.72,0.912,2.91)),
        block(Vec3(0,0.946,-0.481),Vec3(0.79,0.068,2.018)),
        block(Vec3(0,0.986,0),Vec3(0.58,0.012,0.72))]
    var components: List[String]=["cabinet","counter","hob"]
    var joints: List[MatingContract]=[MatingContract.flush("cabinet","counter"),MatingContract.flush("counter","hob")]
    var fitted=check_assembly_mating(base,components,joints,True,3.01)
    print("Kitchen",fitted.to_json(),"closed sham",pillow.vertex_count())
    if not fitted.passed:
        raise Error("kitchen mating failed")
    # The 8.356 m town bays support a recessed glass back and two iron stiles.
    var shop:List[NativeMesh]=[block(Vec3(0,1.612,0.012),Vec3(6.963,2.504,0.097)),
        block(Vec3(0,1.586,0.071),Vec3(6.831,2.417,0.021)),
        block(Vec3(0,1.558,0.173),Vec3(0.087,2.692,0.204))]
    var store_names:List[String]=["recess","display","stile"]
    var store_checks:List[MatingContract]=[MatingContract.flush("recess","display"),MatingContract.flush("display","stile")]
    var storefront=check_assembly_mating(shop,store_names,store_checks,True,8.37)
    if not storefront.passed:
        raise Error("storefront envelope")
    print("Street",storefront.to_json())
    # Rectified study of the Cooper street elevation, 13 bays and four floors.
    # The reference plate uses a 2:1 pinhole at 10px/m. These are design checks,
    # not camera calibration claims about the hotel's oblique photographs.
    var lens=solve_camera_from_vanishing_points(Vec2(0,600),Vec2(2400,600),2400,1200)
    var c=lens[1]
    c.eye=Vec3(0,6.4,149.2)
    c.yaw_deg=0
    var a=project_world_to_pixel(c,Vec3(-39.8,0,29.2))[1]
    var b=project_world_to_pixel(c,Vec3(39.8,12.8,29.2))[1]
    var iou=score_silhouette_masks(mask(a,b),mask(Vec2(802,664),Vec2(1598,536)),600,300,List[QaRoi]()).global_silhouette.iou_pct
    if not lens[0] or iou<98:
        raise Error("Cooper envelope")
    print("Rectified blockout IoU %",iou)
    var parts: List[NativeMesh]=[block(Vec3(0,-0.1,20),Vec3(79.6,0.2,18.4)),
        block(Vec3(3.2,1.5,24.6),Vec3(0.16,3,9.2)),block(Vec3(0,3.1,20),Vec3(79.6,0.2,18.4))]
    var names: List[String]=["floor","core","ceiling"]
    var checks: List[MatingContract]=[MatingContract.flush("floor","core"),MatingContract.flush("core","ceiling")]
    var rep=check_assembly_mating(parts,names,checks,True,80)
    print(rep.to_json())
    if not rep.passed:
        raise Error("core mating failed")
    var walk: List[Vec3]=[Vec3(0,0,39),Vec3(0,0,20),Vec3(0,0,8),Vec3(-9,0,8)]
    var walls: List[NativeMesh]=[block(Vec3(-1.95,1.5,17.6),Vec3(2,3,2.1)),block(Vec3(2.1,1.5,16),Vec3(1.6,3,5.2))]
    var labels:List[String]=["elevator","stair"]
    if not audit_walk_clearance(walk,walls,labels,WalkClearanceConfig(0.24,0.12,1.94,0.10)).passed:
        raise Error("core clearance")

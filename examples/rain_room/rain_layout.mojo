"""Survey-driven layout and metre-scale collision envelope for the Rain Room."""
from std.math import abs, round
from flint.assets.model import NativeMesh
from flint.assets.mesh_kit import weld_positions
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import MatingContract, check_assembly_mating, translate_mesh
from flint.procedural.shapes import box
from flint.core.math import Vec2, Vec3
from flint.render.qa_score import score_silhouette_masks, QaRoi
from flint.render.unrender_fit import audit_walk_clearance, WalkClearanceConfig, solve_camera_from_vanishing_points, project_world_to_pixel
from flint.render.multiview_project import Survey, read_survey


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


struct Layout(Movable):
    var left: Float32
    var right: Float32
    var back: Float32
    var front: Float32
    var top: Float32
    var sill: Float32
    var lintel: Float32
    var lo: Float32
    var hi: Float32
    var divider: Float32
    var rack: Float32
    var bounds: List[Vec3]
    var names: List[String]

    def __init__(out self, path: String) raises:
        var s = read_survey(path)
        s.solve()
        var max_err = Float32(0)
        for i in range(len(s.labels)):
            for j in range(len(s.checks[i])):
                max_err = max(max_err, s.check_error(i,j))
        var lens = solve_camera_from_vanishing_points(Vec2(0,600), Vec2(2400,600),2400,1200)
        if not lens[0] or abs(lens[1].focal_px - s.cams[0].focal_px) > 0.1 or max_err > 1.0:
            raise Error("reference lens or check-view error")
        self.left = mm(s.point("west").x)
        self.right = mm(s.point("east").x)
        self.back = mm(s.point("west").z)
        self.front = mm(s.point("entry").z)
        self.top = mm(s.point("crown").y)
        self.divider = mm(s.point("spine").x)
        self.rack = mm(s.point("screen").x)
        self.lo = mm(s.point("bay_left").x)
        self.sill = mm(s.point("bay_left").y)
        self.hi = mm(s.point("bay_right").x)
        self.lintel = mm(s.point("bay_right").y)
        self.bounds = List[Vec3]()
        self.names = List[String]()
        var a = project_world_to_pixel(s.cams[3],Vec3(self.lo,self.sill,self.back))[1]
        var b = project_world_to_pixel(s.cams[3],Vec3(self.hi,self.lintel,self.back))[1]
        var iou = score_silhouette_masks(mask(a,b),mask(Vec2(600,879),Vec2(1395,534)),600,300,List[QaRoi]()).global_silhouette.iou_pct
        if iou < 99 or abs(self.top-3.18)>0.01 or abs(self.front-self.back-7.3)>0.01 or abs(self.right-self.left-8.9)>0.01:
            raise Error("survey envelope outside design tolerance")
        print("Survey: max check error px", max_err, "window IoU %", iou)
        self.add("divider",self.divider,-1.87,0.16,3.56,self.top)
        self.add("listening wall",self.rack+0.24,-1.61,0.74,3.0,2.8)
        self.add("sofa",-3.67,-0.78,1.11,3.15,0.87)
        self.add("table",-1.66,-0.76,0.96,1.64,0.41)
        self.add("bamboo",-3.72,-2.98,0.64,0.67,1.7)
        self.add("standard lamp",-3.99,1.03,0.48,0.48,1.65)
        self.add("sideboard",-4.11,2.29,0.64,1.68,1.08)
        self.add("bed",3.28,-2.28,1.94,2.35,0.9)
        self.add("nightstand",2.13,-2.98,0.44,0.64,0.67)
        self.add("galley",2.26,3.32,4.34,0.66,2.5)
        self.add("island",2.36,1.47,2.55,0.71,1.0)
        self.add("stool",1.73,0.92,0.44,0.44,0.73)
        self.add("stool2",2.91,0.92,0.44,0.44,0.73)
        self.add("bookcase",-2.05,3.43,3.52,0.44,2.75)

    def add(mut self,name: String,x: Float32,z: Float32,w: Float32,d: Float32,h: Float32):
        self.bounds.append(Vec3(x,h*0.5,z))
        self.bounds.append(Vec3(w,h,d))
        self.names.append(name)

    def verify(self) raises:
        var parts = List[NativeMesh]()
        for i in range(len(self.names)):
            parts.append(block(self.bounds[i*2],self.bounds[i*2+1]))
        var route: List[Vec3] = [Vec3(-0.51,0,2.76),Vec3(-0.51,0,-2.72),Vec3(-2.65,0,-2.72),
            Vec3(-2.65,0,1.66),Vec3(0.45,0,1.66),Vec3(0.45,0,2.4),Vec3(3.96,0,2.4),
            Vec3(3.96,0,-0.49),Vec3(2.13,0,-0.49)]
        var walk = audit_walk_clearance(route,parts,self.names,WalkClearanceConfig(0.225,0.12,1.9,0.12))
        print("Route:",walk.to_json())
        if not walk.passed:
            raise Error("walk route blocked")
        var floor = block(Vec3(0,-0.075,0),Vec3(self.right-self.left,0.15,self.front-self.back))
        var wall = block(Vec3(self.divider,self.top*0.5,-1.87),Vec3(0.16,self.top,3.56))
        var ceiling = block(Vec3(0,self.top+0.07,0),Vec3(self.right-self.left,0.14,self.front-self.back))
        var shell: List[NativeMesh] = [floor^,wall^,ceiling^]
        var labels: List[String] = ["floor","screen","ceiling"]
        var rules: List[MatingContract] = [MatingContract.flush("floor","screen"), MatingContract.flush("screen","ceiling")]
        var rep = check_assembly_mating(shell,labels,rules,True,10)
        print("Shell:",rep.to_json())
        if not rep.passed:
            raise Error("shell seams failed")

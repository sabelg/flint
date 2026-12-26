"""Author Bell Crossing in Blender. Run blender -b -P build.py to export the GLBs.

Coordinates below are Flint's Y-up metres. Each mesh is painted with vertex
colours and shares a single material, so each moving part costs one draw.
"""
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
rng = random.Random(1949)
TAU = 2 * math.pi

LARCH = (0.29, 0.135, 0.052)
CUT = (0.48, 0.27, 0.106)
GRAIN = (0.16, 0.078, 0.035)
IRON = (0.069, 0.09, 0.087)
ROPE = (0.42, 0.30, 0.138)
GOLD = (0.71, 0.40, 0.095)
PATINA = (0.087, 0.24, 0.19)
STONE = (0.24, 0.29, 0.26)
MOSS = (0.165, 0.255, 0.095)


def tint(rgb, factor):
    return tuple(min(1, max(0, channel * factor)) for channel in rgb)


class Mesh:
    def __init__(self):
        self.verts = []
        self.faces = []
        self.colours = []

    def vert(self, point):
        x, y, z = point
        self.verts.append((x, -z, y))
        return len(self.verts) - 1

    def face(self, points, colour):
        self.faces.append(tuple(points))
        self.colours.append(colour)

    def beam(self, a, b, width, depth, colour, bevel=0.13):
        # Eight-sided chamfered section with a light-catching arris at every corner.
        a, b = Vector(a), Vector(b)
        axis = (b - a).normalized()
        up = Vector((0, 1, 0)) if abs(axis.y) < 0.94 else Vector((0, 0, 1))
        u = axis.cross(up).normalized() * width * 0.5
        v = axis.cross(u).normalized() * depth * 0.5
        k = 1.0 - bevel
        profile = [(k, -1), (1, -k), (1, k), (k, 1),
                   (-k, 1), (-1, k), (-1, -k), (-k, -1)]
        rings = [[self.vert(p + x * u + y * v) for x, y in profile] for p in (a, b)]
        self.face(reversed(rings[0]), tint(colour, 0.8))
        self.face(rings[1], tint(colour, 0.9))
        self.join(*rings, colour)

    def join(self, ring, next_ring, colour):
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            self.face((ring[i], ring[j], next_ring[j], next_ring[i]), colour)

    def rod(self, a, b, radius, colour, sides=8, end_radius=None):
        a, b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        up = Vector((0, 1, 0)) if abs(axis.y) < 0.95 else Vector((0, 0, 1))
        u = axis.cross(up).normalized()
        v = axis.cross(u)
        rings = []
        for p, r in ((a, radius), (b, radius if end_radius is None else end_radius)):
            rings.append([self.vert(p + r*(u*math.cos(i*TAU/sides)+v*math.sin(i*TAU/sides))) for i in range(sides)])
        self.face(reversed(rings[0]), colour)
        self.face(rings[1], colour)
        self.join(*rings, colour)

    def profile(self, x, z, levels, sides):
        # Each level's colour covers the band from that level to the next.
        rings = []
        for y, radius, colour in levels:
            rings.append([self.vert((x+radius*math.cos(i*TAU/sides), y,
                                     z-radius*math.sin(i*TAU/sides))) for i in range(sides)])
        self.face(reversed(rings[0]), levels[0][2])
        self.face(rings[-1], levels[-1][2])
        for i, ring in enumerate(rings[:-1]):
            self.join(ring, rings[i+1], levels[i][2])

    def ribbon(self, coords, widths, colour):
        # Taper a hand-drawn stroke in the horizontal plane, following its tangent.
        last = None
        for i, (x,y,z) in enumerate(coords):
            before = coords[max(0,i-1)]
            after = coords[min(i+1,len(coords)-1)]
            dx, dz = after[0]-before[0], after[2]-before[2]
            length = max(.0001,math.hypot(dx,dz))
            side = widths[i]/(2*length)
            pair = (self.vert((x+dz*side,y,z-dx*side)),self.vert((x-dz*side,y,z+dx*side)))
            if last:
                self.face((last[0],last[1],pair[1],pair[0]),colour)
            last = pair

    def grass(self, x, y, z, h, colour):
        for i in range(5):
            angle = i*2.4
            dx, dz = math.cos(angle)*0.24*h, math.sin(angle)*0.24*h
            a = self.vert((x+dz*.2, y, z-dx*.2))
            b = self.vert((x-dz*.2, y, z+dx*.2))
            tip = self.vert((x+dx, y+h*rng.uniform(.65,1.0), z+dz))
            self.face((a,b,tip), tint(colour, .75+.06*i))

    def stone(self, x, z, rx, rz, h, colour):
        sides = 7
        top = self.vert((x+.09*rx,h,z-.1*rz))
        rings = []
        angle = rng.uniform(0, TAU)
        distort = [rng.uniform(.78, 1.1) for _ in range(sides)]
        for y, width in ((-.1,.91),(.29*h,1),(.72*h,.7)):
            rings.append([self.vert((x+rx*width*distort[i]*math.cos(angle-i*TAU/sides), y,
                                     z+rz*width*distort[i]*math.sin(angle-i*TAU/sides))) for i in range(sides)])
        self.join(rings[0],rings[1],tint(colour,.65))
        self.join(rings[1],rings[2],colour)
        for i in range(sides):
            self.face((rings[-1][i], rings[-1][(i+1)%sides],top),tint(colour,rng.uniform(.95,1.2)))

    def export(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        mesh.update()
        paint = mesh.color_attributes.new(name="Paint",type='BYTE_COLOR',domain='CORNER')
        for poly, colour in zip(mesh.polygons,self.colours):
            for index in poly.loop_indices:
                paint.data[index].color = (*colour,1.0)
        material = bpy.data.materials.new(name+" finish")
        material.use_nodes = True
        node = material.node_tree.nodes.new("ShaderNodeVertexColor")
        node.layer_name = "Paint"
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = .75
        material.node_tree.links.new(node.outputs["Color"],shader.inputs["Base Color"])
        mesh.materials.append(material)
        obj = bpy.data.objects.new(name,mesh)
        bpy.context.collection.objects.link(obj)
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        # Keep a single authored mesh with origin at the gameplay pivot.
        bpy.ops.export_scene.gltf(filepath=str(OUT/(name+".glb")),export_format='GLB',
                                  use_selection=True,export_animations=False,export_yup=True,
                                  export_vertex_color='MATERIAL')


def lashing(mesh, x, y, z, thickness, wraps=3):
    for i in range(wraps):
        h = y + i*.034
        mesh.rod((x,h,z),(x,h+.026,z),thickness,ROPE,10)


def deck():
    mesh = Mesh()
    for x in (-.72,.72):
        mesh.beam((x,-.115,-.04),(x,-.115,4.05),.19,.20,GRAIN)
    for i in range(15):
        z = .12+i*.269
        width = rng.uniform(1.78,1.86)
        colour = tint(CUT,rng.uniform(.70,1.20))
        mesh.beam((-width/2,.053,z),(width/2,.053,z),.263,.10,colour)
        # The grain and nail heads are geometry so they survive on the phone at any texture LOD.
        for j in range(2):
            start = rng.uniform(-.76,-.12)
            length = rng.uniform(.16,.64)
            offset = rng.uniform(-.085,.07)
            mesh.beam((start,.105,z+offset),(start+length,.105,z+offset+.009),.009,.002,tint(colour,.61))
        for side in (-1,1):
            x = side*.71
            mesh.rod((x,.104,z),(x,.114,z),.023,IRON,6)
    # Iron hinge knuckles and hammered flat straps at both ends.
    for x in (-.77,.77):
        mesh.rod((x-.12,.12,0),(x+.12,.12,0),.093,IRON,12)
        for z in (.46,3.62):
            mesh.beam((x,.113,z-.17),(x,.113,z+.17),.105,.012,IRON)
            for offset in (-.10,.10):
                mesh.rod((x,.119,z+offset),(x,.13,z+offset),.023,tint(IRON,1.65),8)
    return mesh


def stream():
    mesh = Mesh()
    # Shallows and currents run the length of the water with an uninterrupted surface
    # behind them. All water is opaque to keep Flint's mobile depth pass stable.
    rows = [-2.21,-1.8,-1.35,-.8,-.2,.45,1.0,1.5,1.85,2.20]
    water = [(0.18,.36,.29),(.091,.29,.27),(.054,.23,.24),(.032,.185,.204),
             (.037,.20,.205),(.047,.215,.228),(.079,.26,.24),(.10,.29,.23),(.18,.36,.27)]
    prev = []
    for ix in range(61):
        x = ix-30
        bend = .13*math.sin(x*.69)+.10*math.sin(x*.32)
        strip = []
        for j, z in enumerate(rows):
            wave=(math.sin(.38*x+1.7*j)*.04 + bend) * (.45+abs(z)/4)
            strip.append(mesh.vert((x,.017+.002*math.sin(.7*x+j),z+wave)))
        if prev:
            for j in range(len(rows)-1):
                mesh.face((prev[j],prev[j+1],strip[j+1],strip[j]),tint(water[j],1+.032*math.sin(ix*.37+j)))
        prev=strip
    for i in range(190):
        x,z = rng.uniform(-28,28),rng.uniform(-1.85,1.85)
        s=rng.uniform(.15,.95)
        w=rng.uniform(.014,.036)
        mesh.face([mesh.vert(p) for p in ((x-s,.027,z),(x-.2*s,.027,z+w),(x+s,.027,z+.025),
                                          (x+.12*s,.027,z-w*.25))],rng.choice([(.19,.40,.36),(.09,.29,.30),(.27,.48,.39)]))
    for side in (-1,1):
        for i in range(58):
            x=rng.uniform(-29,29)
            if abs(x)<1.05: continue
            z=side*(rng.uniform(1.65,2.38)+.12*math.sin(.69*x))
            scale=rng.uniform(.12,.49)
            colours=[STONE,(.24,.31,.27),(.30,.31,.27),(.18,.25,.24),(.18,.235,.16)]
            mesh.stone(x,z,scale,scale*rng.uniform(.56,1.25),scale*rng.uniform(.35,.83),rng.choice(colours))
            if i%3==0:
                for j in range(2):
                    length=scale*(1.4+j*.65)
                    if abs(z)>2.09: continue
                    points=[(x+length*t,.033,z-side*(.12+scale*(.25+.63*math.sin((t+.35)*math.pi/1.9)))) for t in (-.35,0,.45,1,1.5)]
                    mesh.ribbon(points,[.004,.027,.043,.025,.002],(.31,.49,.38))
            if i%2==0:
                mesh.grass(x+.15,.035,side*(abs(z)+.30),rng.uniform(.23,.62),rng.choice([MOSS,(.30,.36,.105)]))
        # Broken low shelves of silt, glossy with water at the edge; ochre at the lip.
        for segment in range(22):
            x = -29+segment*2.75+rng.uniform(-.4,.4)
            if abs(x)<2: continue
            z = side*(2.08+.11*math.sin(x*.69))
            span=rng.uniform(.48,1.7)
            mesh.ribbon([(x-span,.025,z),(x-.28*span,.039,z+side*.055),
                         (x+.25*span,.044,z+side*.14),(x+span,.025,z+side*.09)],
                        [.02,.30,.34,.03],rng.choice([(.27,.23,.12),(.32,.30,.17),(.22,.29,.13)]))
            for j in range(3):
                xx=x+rng.uniform(-span,span); zz=z+side*rng.uniform(.12,.30)
                mesh.grass(xx,.04,zz,rng.uniform(.2,.56),rng.choice([MOSS,(.25,.32,.11),(.31,.34,.12)]))
    return mesh


def plate():
    mesh = Mesh()
    for i in range(7):
        z = (i-3)*.20
        mesh.beam((-.69,.075,z),(.69,.075,z),.192,.14,tint(LARCH,.8+.12*(i%3)))
    corners = [(-.56,.157,0),(0,.157,-.55),(.56,.157,0),(0,.157,.55)]
    for i, corner in enumerate(corners):
        mesh.beam(corner,corners[(i+1)%4],.035,.012,GOLD)
    return mesh


def winch():
    mesh = Mesh()
    for x in (-.73,.73):
        mesh.beam((x,.09,-.72),(x,.09,.74),.10,.17,IRON)
    for x in (-.47,.47):
        mesh.beam((x,0,.87),(x,.91,.87),.19,.22,LARCH)
        lashing(mesh,x,.66,.87,.145)
    # Elevated reeving post, with a fixed line returning to the winch axle.
    mesh.beam((1.27,0,1),(1.27,4.65,1),.19,.20,LARCH)
    mesh.beam((1.27,.1,.04),(1.27,1.8,1),.14,.13,CUT)
    mesh.rod((1.11,4.65,1),(1.42,4.65,1),.14,IRON,14)
    mesh.rod((.1,.8,.87),(1.27,4.65,1),.027,ROPE,7)
    return mesh


def drum():
    mesh=Mesh()
    mesh.rod((-.77,0,0),(.80,0,0),.093,IRON,12)
    for i in range(10):
        x=-.34+i*.067
        mesh.rod((x,0,0),(x+.06,0,0),.17,tint(ROPE,.85+.1*(i%2)),12)
    mesh.rod((.78,0,0),(.78,.32,.16),.033,IRON)
    mesh.rod((.75,.32,.16),(1.0,.32,.16),.056,CUT)
    return mesh


# Dimensions in metres. The axle sits on the downstream edge of the inlet.
WHEEL_RADIUS = 1.38
AXLE_HEIGHT = 1.32
AXLE_X = 3.20  # Relative to the mill's -6.4 world X.
AXLE_Z = -3.55


def creek_wheel():
    mesh = Mesh()
    radial = lambda angle, radius, depth: (radius * math.cos(angle),
                                            radius * math.sin(angle), depth)
    for i in range(14):
        angle = i * TAU / 14
        end = (i + 1) * TAU / 14
        for depth in (-.27, .27):
            mesh.beam(radial(angle, 1.12, depth), radial(end, 1.12, depth),
                      .105, .15, tint(LARCH, .83 + .07 * (i % 4)))
            mesh.beam(radial(angle, 1.19, depth), radial(end, 1.19, depth),
                      .028, .098, IRON)
            if i % 2 == 0:
                mesh.beam(radial(angle, .14, depth), radial(angle, 1.13, depth),
                          .10, .125, CUT)
                pin = radial(angle, 1.105, depth)
                mesh.rod(pin, (pin[0], pin[1], depth + math.copysign(.076, depth)),
                         .031, GOLD, 6)
        # Painted outer tips catch light even edge-on. Cut bevels frame the wet blades.
        for inner, outer, colour in ((1.01, 1.28, GRAIN), (1.28, WHEEL_RADIUS, CUT)):
            ends = [[mesh.vert(radial(angle + delta, r, depth))
                     for r, delta in ((inner, -.012), (outer, -.103),
                                      (outer, -.075), (inner, .016))]
                    for depth in (-.39, .39)]
            mesh.face(reversed(ends[0]), tint(colour, .80))
            mesh.face(ends[1], colour)
            mesh.join(*ends, colour)
        mesh.beam(radial(angle - .09, WHEEL_RADIUS, -.4),
                  radial(angle - .09, WHEEL_RADIUS, .4), .055, .065, CUT)
    mesh.rod((0, 0, -.49), (0, 0, .49), .25, LARCH, 14)
    for depth in (-.475, .475):
        mesh.rod((0, 0, depth - .045), (0, 0, depth + .045), .255, IRON, 14)
    mesh.rod((0, 0, -.77), (0, 0, .93), .11, tint(IRON, 1.3), 12)
    return mesh


def wet_pier(mesh, x, z, top):
    # Stain belongs to stationary timber. The capillary fringe remains level
    # while the wheel turns through it. Each band has the same chamfered section.
    for base, end, colour in ((-.12, .11, (.052, .067, .044)),
                              (.11, .18, (.10, .12, .071)),
                              (.18, .26, (.16, .125, .065)),
                              (.26, top, LARCH)):
        mesh.beam((x, base, z), (x, end, z), .18, .20, colour)
    mesh.rod((x, top - .16, z), (x, top - .10, z), .14, IRON, 8)


def mill():
    mesh=Mesh()
    # Along Z from the ball latch, the joined wooden rails fall to the pressure plate.
    for i in range(13):
        z=i*.23
        mesh.beam((-.43,1.02-z*.31,z),(.43,1.02-z*.31,z),.235,.06,tint(CUT,.76+.1*(i%3)))
    for x in (-.43,.43):
        mesh.beam((x,1.13,-.10),(x,.19,3.00),.10,.12,LARCH)
        mesh.beam((x,0,0),(x,1.02,0),.15,.16,GRAIN)
    for i in range(6):
        z=3.25+i*.16
        mesh.beam((-.57,.075,z),(.57,.075,z),.16,.14,CUT)
    mesh.rod((-.6,.2,4.15),(.6,.2,4.15),.1,IRON)
    # The last building has a distinctive slate awning over a narrower sluice.
    for x in (-1.07,1.07):
        for z in (4.65,6.45):
            mesh.stone(x,z,.37,.36,.24,STONE)
            mesh.beam((x,.18,z),(x,2.5,z),.22,.24,LARCH)
            lashing(mesh,x,2.12,z,.16)
        mesh.beam((x,2.44,4.38),(x,2.44,6.72),.2,.21,CUT)
    for i in range(12):
        z=4.30+i*.23
        for side in (-1,1):
            mesh.beam((0,3.15,z),(side*1.33,2.49,z),.236,.09,tint(PATINA,.65+.13*(i%4)))
    # Head race and split-bearing trestles share the mill mesh. Keep their
    # supports inside the stream, clear of the playable approach on both banks.
    for setback in (-.72, .84):
        z = AXLE_Z + setback
        for dx in (-.92, .92):
            wet_pier(mesh, AXLE_X + dx, z, AXLE_HEIGHT - .13)
        mesh.beam((AXLE_X - 1.04, AXLE_HEIGHT - .17, z),
                  (AXLE_X + 1.04, AXLE_HEIGHT - .17, z), .20, .16, CUT)
        mesh.rod((AXLE_X, AXLE_HEIGHT, z - .08), (AXLE_X, AXLE_HEIGHT, z + .08),
                 .185, IRON, 12)
    for dz in (-.26, .26):
        z = AXLE_Z + dz
        for dx in (-3.9, -2.4, -1.48):
            wet_pier(mesh, AXLE_X + dx, z, .62)
        mesh.beam((AXLE_X - 4.05, .58, z), (AXLE_X - 1.31, .55, z), .12, .17, CUT)
    for lane in range(3):
        z = AXLE_Z - .11 + lane * .107
        mesh.ribbon([(AXLE_X - 4, .56, z), (AXLE_X - 2.5, .535, z),
                     (AXLE_X - 1.34, .525, z), (AXLE_X - 1.24, .20, z),
                     (AXLE_X - 1.16, .032, z)], [.08, .10, .10, .075, .02],
                    (.16, .46, .41) if lane != 1 else (.31, .60, .50))
    # Pale markers curve along the far bank toward the mill; visible in either direction.
    for i in range(8):
        x=1+i*.72
        z=-1.58+.034*(i-3)**2
        mesh.stone(x,z,.24,.15,.11,tint(STONE,1.25))
        mesh.grass(x+.21,0,z,.24,MOSS)
    return mesh


def sluice():
    mesh=Mesh()
    for i in range(7):
        x=(i-3)*.26
        mesh.beam((x,.10,0),(x,1.98,0),.254,.14,tint(CUT,.68+.09*(i%3)))
    for h in (.47,1.55):
        mesh.beam((-.99,h,0),(.99,h,0),.18,.12,IRON)
    mesh.rod((-.09,1.99,0),(.09,1.99,0),.08,GOLD)
    return mesh


def ball():
    mesh=Mesh()
    levels=[]
    for i in range(13):
        phase=math.pi*i/12
        levels.append((-.29*math.cos(phase),max(.006,.29*math.sin(phase)),GOLD if i in (5,6) else PATINA))
    mesh.profile(0,0,levels,16)
    return mesh


def overlook():
    mesh=Mesh()
    for i in range(35):
        z=.12+i*.245
        h=.16*min(z,6)
        mesh.beam((-1.36,h-.055,z),(1.36,h-.055,z),.243,.11,tint(CUT,.69+.06*(i%5)))
        for x in (-1.16,1.16):
            mesh.rod((x,h,z),(x,h+.008,z),.025,IRON,6)
    for side in (-1,1):
        for i in range(5):
            z=i*2
            h=.16*min(z,6)
            mesh.beam((side*1.38,-.04,z),(side*1.38,h+.74,z),.10,.11,LARCH)
            if i:
                mesh.rod((side*1.38,.16*min(z-2,6)+.65,z-2),(side*1.38,h+.65,z),.026,ROPE)
    return mesh


def ripple():
    mesh=Mesh()
    for i in range(24):
        a=i*TAU/24;b=(i+1)*TAU/24
        mesh.beam((math.cos(a),0,math.sin(a)),(math.cos(b),0,math.sin(b)),.029,.012,(.48,.76,.70))
    return mesh


def belfry():
    mesh=Mesh()
    for x in (-.95,.95):
        mesh.stone(x,0,.42,.43,.38,STONE)
        mesh.beam((x,.14,0),(x,3.07,0),.245,.27,LARCH)
        mesh.beam((x,.28,.66),(x,1.54,0),.14,.16,CUT)
        mesh.beam((x,2.34,0),(x*.42,2.92,0),.17,.19,CUT)
        lashing(mesh,x,2.48,0,.182)
        lashing(mesh,x,.42,0,.18,2)
        mesh.rod((x,2.79,-.14),(x,2.79,.15),.05,IRON,10)
    mesh.beam((-1.27,2.95,0),(1.27,2.95,0),.31,.26,CUT)
    mesh.beam((-1.29,3.09,0),(1.29,3.09,0),.35,.055,tint(LARCH,.9))
    for x in (-1.10,1.10):
        mesh.rod((x,2.82,0),(x,3.15,0),.038,IRON)
    # A little shelter shades the bell. The two rows of shingles have staggered,
    # split ends and amber cut edges. Roof planes are pitched toward the river.
    for side in (-1,1):
        for i in range(11):
            x = (i-5)*.255
            length = rng.uniform(.34,.39)
            mesh.beam((x,3.32,0),(x,3.07,side*length),.248,.061,
                      tint((.34,.115,.047),rng.uniform(.76,1.22)))
    mesh.beam((-1.43,3.34,0),(1.43,3.34,0),.14,.10,tint(CUT,.91))
    for x in (-1.18,1.18):
        # Two swallowtails hang clear of the pull cord.
        flap = mesh.vert((x,2.93,-.16))
        outer = mesh.vert((x+.20,2.93,-.16))
        hem = mesh.vert((x+.25,2.55,-.22))
        slit = mesh.vert((x+.12,2.63,-.22))
        inner = mesh.vert((x+.06,2.51,-.19))
        mesh.face((flap,outer,hem,slit,inner),(.047,.16,.20))
        for y in (2.84,2.78):
            mesh.beam((x+.015,y,-.176),(x+.20,y,-.176),.01,.011,GOLD)
    # Lathed brass body including the shadowed underside, turned lip and verdigris bands.
    mesh.profile(0,0,[(1.40,.042,GRAIN),(1.51,.077,IRON),(1.57,.053,IRON),
                      (1.64,.055,(.22,.13,.04)),(1.66,.405,(.32,.18,.055)),
                      (1.70,.447,GOLD),(1.745,.459,tint(GOLD,1.23)),(1.79,.427,GOLD),
                      (1.83,.391,PATINA),(1.86,.378,GOLD),(1.96,.316,GOLD),
                      (2.13,.263,tint(GOLD,.91)),(2.27,.249,GOLD),(2.32,.235,PATINA),
                      (2.35,.218,GOLD),(2.39,.14,GOLD),(2.414,.079,IRON)],28)
    mesh.rod((0,2.40,0),(0,2.81,0),.058,IRON,10)
    # A little pull hangs in front, facing the player on the approaching path.
    path=[(.15,2.74,-.02),(.30,2.51,-.11),(.33,2.16,-.18),(.35,1.49,-.22),(.32,1.04,-.22)]
    for a,b in zip(path,path[1:]):
        mesh.rod(a,b,.019,ROPE,6)
    mesh.profile(.32,-.22,[(.88,.027,GRAIN),(.9,.055,CUT),(.99,.049,CUT),(1.04,.034,ROPE)],8)
    # Crocus-purple flowers and amber centres mark the far bank at foot level.
    for side in (-1,1):
        for i in range(9):
            x=side*rng.uniform(.61,1.38);z=rng.uniform(-.48,.32);h=rng.uniform(.13,.34)
            mesh.grass(x,0,z,h,MOSS)
            mesh.profile(x,z,[(h-.055,.015,(.26,.16,.36)),(h,.048,(.49,.31,.53)),(h+.015,.014,GOLD)],5)
    return mesh


def route_belfry():
    mesh = belfry()
    # Lift the lintel and bell on long split-oak posts; keep footings and
    # flowers grounded. The gameplay belfry has its own silhouette and pull.
    for i, (x, depth, height) in enumerate(mesh.verts):
        lift = min(1, max(0, (height - .35) / .7)) * 1.64
        mesh.verts[i] = (x, depth, height + lift)
    mesh.rod((.32, 1.08, -.22), (.32, 2.27, -.22), .021, ROPE, 6)
    mesh.profile(.32, -.22, [(.94, .035, GRAIN), (.96, .065, CUT),
                              (1.045, .055, CUT), (1.08, .025, ROPE)], 8)
    # The copper wind vane breaks the roofline from the creek and mill.
    mesh.rod((0, 4.98, 0), (0, 5.64, 0), .048, PATINA, 8)
    mesh.profile(0, 0, [(5.45, .06, GOLD), (5.54, .115, GOLD),
                         (5.62, .07, GOLD), (5.65, .03, PATINA)], 8)
    mesh.beam((-.53, 5.30, 0), (.54, 5.30, 0), .052, .055, GOLD)
    tail = [mesh.vert(v) for v in ((-.55,5.48,0),(-.22,5.34,0),
                                     (-.22,5.27,0),(-.55,5.17,0))]
    mesh.face(tail, PATINA)
    return mesh


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    targets = set(sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else set()
    for label, build in (("stream",stream),("deck",deck),("winch",winch),("belfry",belfry),("plate",plate),("drum",drum),("mill",mill),("sluice",sluice),("ball",ball),("ripple",ripple),("overlook",overlook),("creek-wheel",creek_wheel),("route-belfry",route_belfry)):
        mesh = build()
        if not targets or label in targets:
            mesh.export(label)

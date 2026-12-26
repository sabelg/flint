"""Render the Hilux finish-reference take with Blender Cycles for a visual comparison."""
import base64
from pathlib import Path
import re
import struct
import sys
import zlib

import bpy
from mathutils import Vector

page, panorama, output = map(Path, sys.argv[sys.argv.index('--')+1:])
html = page.read_text()
data = zlib.decompress(base64.b64decode(re.search(r'<script id="take"[^>]*>(.*?)</script>',html,re.S)[1]))
cursor = 0

def read(fmt):
    global cursor
    value = struct.unpack_from('<'+fmt,data,cursor)
    cursor += struct.calcsize('<'+fmt)
    return value

def uint():
    return read('I')[0]

version, _, count = read('3I')
assert version == 7 and count == 1
eye, target, (fov, ortho) = read('3f'), read('3f'), read('2f')
assert not ortho
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x = 640
scene.render.resolution_y = 360
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = 'AgX'
scene.render.filepath = str(output.resolve())

# The Flint camera is left-handed. Map +X to screen left and +Y to Blender up.
def position(v):
    return Vector((-v[0],-v[2],v[1]))

meshes = []
for _ in range(uint()):
    flags = uint()
    xyz = read(f'{uint()}f')
    normals_raw = read(f'{uint()}{"h" if (flags & 1) else "f"}')
    if flags & 1:
        normals = []
        for i in range(0, len(normals_raw), 2):
            ox = normals_raw[i] / 32767.0
            oy = normals_raw[i + 1] / 32767.0
            oz = 1.0 - abs(ox) - abs(oy)
            if oz < 0.0:
                ox, oy = (1.0 - abs(oy)) * (-1.0 if ox < 0.0 else 1.0), (1.0 - abs(ox)) * (-1.0 if oy < 0.0 else 1.0)
            ln = (ox * ox + oy * oy + oz * oz) ** 0.5 or 1.0
            normals.extend((ox / ln, oy / ln, oz / ln))
    else:
        normals = normals_raw
    uv = read(f'{uint()}{"e" if (flags & 2) else "f"}')
    read(f'{uint()}s')
    idx_cnt = uint()
    indices = read(f'{idx_cnt}{"H" if (flags & 4) else "I"}')
    if (flags & 4) and (idx_cnt & 1):
        read('H')
    read(f'{uint()}{"e" if (flags & 2) else "f"}')
    mesh = bpy.data.meshes.new("Reference surface")
    mesh.from_pydata([position(xyz[i:i+3]) for i in range(0,len(xyz),3)], [],
                     [indices[i:i+3][::-1] for i in range(0,len(indices),3)])
    mesh.update()
    uv_map = mesh.uv_layers.new()
    for loop in mesh.loops:
        j = 2*loop.vertex_index
        uv_map.data[loop.index].uv = (uv[j],uv[j+1])
    for poly in mesh.polygons:
        poly.use_smooth = True
    if normals:
        mesh.normals_split_custom_set_from_vertices([position(normals[i:i+3]) for i in range(0,len(normals),3)])
    meshes.append(mesh)

images = [None]
for i in range(uint()):
    w,h = read('2I')
    rgba = read(f'{4*w*h}s')[0]
    images.append((w,h,rgba))
assert uint()==1
dim, levels = read('2I')
read('27f')
cursor += sum(6*8*(dim>>level)**2 for level in range(levels))
sun, sun_color, (strength, exposure) = read('3f'),read('3f'),read('2f')
read('3I')
assert uint() == 0

world = scene.world = bpy.data.worlds.new("Workshop")
world.use_nodes=True
nodes=world.node_tree.nodes
link=world.node_tree.links.new
env=nodes.new('ShaderNodeTexEnvironment')
env.image=bpy.data.images.load(str(panorama.resolve()))
# Flint u=.5+atan2(z,x)/(2*pi). Blender's environment samples the
# flipped-longitude latlong basis. Feed the transformed world direction.
tex=nodes.new('ShaderNodeTexCoord')
sep=nodes.new('ShaderNodeSeparateXYZ')
combine=nodes.new('ShaderNodeCombineXYZ')
link(tex.outputs['Generated'],sep.inputs[0])
for channel,sign in [('X',-1),('Y',1),('Z',1)]:
    mult=nodes.new('ShaderNodeMath')
    mult.operation='MULTIPLY'
    mult.inputs[1].default_value=sign
    link(sep.outputs[channel],mult.inputs[0])
    link(mult.outputs[0],combine.inputs[channel])
link(combine.outputs[0],env.inputs['Vector'])
back=nodes['Background']
link(env.outputs[0],back.inputs['Color'])
back.inputs['Strength'].default_value=strength
camera_ray=nodes.new('ShaderNodeLightPath')
solid=nodes.new('ShaderNodeBackground')
solid.inputs['Color'].default_value=(.10,.10,.10,1)
mix=nodes.new('ShaderNodeMixShader')
link(camera_ray.outputs['Is Camera Ray'],mix.inputs[0])
link(back.outputs[0],mix.inputs[1]);link(solid.outputs[0],mix.inputs[2]);link(mix.outputs[0],nodes['World Output'].inputs[0])

light=bpy.data.lights.new("Sun",'SUN')
light.energy=max(sun_color)
light.color=[v/light.energy for v in sun_color]
lamp=bpy.data.objects.new("Sun",light)
scene.collection.objects.link(lamp)
lamp.rotation_euler=(-position(sun)).to_track_quat('-Z','Y').to_euler()
camera=bpy.data.cameras.new("Reference camera")
obj=bpy.data.objects.new("Reference camera",camera);scene.collection.objects.link(obj)
scene.camera=obj
obj.location=position(eye);obj.rotation_euler=(position(target)-obj.location).to_track_quat('-Z','Y').to_euler()
from math import radians
camera.sensor_fit='VERTICAL';camera.angle_y=radians(fov)

def decode_image(slot,role):
    w,h,rgba=images[slot]
    image=bpy.data.images.new(role,width=w,height=h,alpha=True,float_buffer=True)
    image.colorspace_settings.name='Non-Color'
    values=[]
    for idx,x in enumerate(rgba):
        v=x/255
        if role=='albedo' and idx%4<3:
            v=v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4
        values.append(v)
    image.pixels.foreach_set(values)
    image.update()
    return image

for label in ("Enamel","Glazing","Chrome"):
    if label == "Enamel":
        assert uint() == 3
    _, _, mesh_id, _ = read('4I')
    matrix = read('16f')
    color, emission, (rough,metal,opacity,cutoff), uv_scale, (coat,coat_rough)=read('3f'),read('3f'),read('4f'),read('2f'),read('2f')
    blend=uint()
    maps=read('4I')
    read('I5f')
    if version >= 7:
        uint()
    mesh=meshes[mesh_id].copy()
    obj=bpy.data.objects.new(label,mesh);scene.collection.objects.link(obj)
    obj.location=position(matrix[12:15])
    material=bpy.data.materials.new(label)
    mesh.materials.append(material);material.use_nodes=True
    nodes=material.node_tree.nodes;link=material.node_tree.links.new
    surf=nodes['Principled BSDF']
    for k,v in [('Base Color',(*color,1)),('Roughness',rough),('Metallic',metal),
                ('Coat Weight',coat),('Coat Roughness',coat_rough),('Alpha',opacity)]:
        surf.inputs[k].default_value=v
    if any(maps):
        scale=nodes.new('ShaderNodeVectorMath');scale.operation='MULTIPLY';scale.inputs[1].default_value=(*uv_scale,1)
        link(nodes.new('ShaderNodeTexCoord').outputs['UV'],scale.inputs[0])
    if maps[0]:
        tex=nodes.new('ShaderNodeTexImage');tex.image=decode_image(maps[0],'albedo');link(scale.outputs[0],tex.inputs[0])
        col=nodes.new('ShaderNodeMixRGB');col.blend_type='MULTIPLY';col.inputs[0].default_value=1
        col.inputs[1].default_value=(*color,1)
        link(tex.outputs['Color'],col.inputs[2]);link(col.outputs[0],surf.inputs['Base Color'])
        if blend:
            a=nodes.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=opacity
            link(tex.outputs['Alpha'],a.inputs[0]);link(a.outputs[0],surf.inputs['Alpha'])
    if maps[1]:
        tex=nodes.new('ShaderNodeTexImage');tex.image=decode_image(maps[1],'normal');link(scale.outputs[0],tex.inputs[0])
        normal=nodes.new('ShaderNodeNormalMap');link(tex.outputs['Color'],normal.inputs['Color']);link(normal.outputs[0],surf.inputs['Normal'])
bpy.ops.render.render(write_still=True)

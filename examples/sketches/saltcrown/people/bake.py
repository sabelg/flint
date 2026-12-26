"""Run with Blender from the Flint root to rebuild the posed, shared crowd meshes."""
import math
from pathlib import Path

import bpy
from mathutils import Matrix

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / 'three_rivers' / 'people'
bpy.ops.wm.read_factory_settings(use_empty=True)

def resident(source, clip, frame, height, label):
    before = set(bpy.data.objects)
    actions = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE / (source + '.glb')))
    imported = set(bpy.data.objects) - before
    actor = next(o for o in imported if o.type == 'MESH' and o.parent)
    rig = actor.parent
    action = next(a for a in set(bpy.data.actions)-actions if a.name.split('.')[0] == clip)
    anim = rig.animation_data_create()
    for track in anim.nla_tracks:
        track.mute = True
    anim.action = action
    anim.action_slot = action.slots[0]
    bpy.context.scene.frame_set(frame)
    simplify = actor.modifiers.new('Silhouette budget', 'DECIMATE')
    simplify.ratio = .26
    graph = bpy.context.evaluated_depsgraph_get()
    posed = actor.evaluated_get(graph)
    mesh = bpy.data.meshes.new_from_object(posed, preserve_all_data_layers=True, depsgraph=graph)
    mesh.name = label
    mesh.transform(posed.matrix_world)
    bottom = min(v.co.z for v in mesh.vertices)
    scale = height / (max(v.co.z for v in mesh.vertices)-bottom)
    mesh.transform(Matrix.Scale(scale,4) @ Matrix.Translation((0,0,-bottom)))
    mesh.update()
    for o in imported:
        bpy.data.objects.remove(o,do_unlink=True)
    return mesh

def place(mesh,x,y,z,heading,scale=1):
    o=bpy.data.objects.new(mesh.name,mesh)
    bpy.context.scene.collection.objects.link(o)
    o.location=(x,-z,y)
    o.rotation_euler.z=math.radians(-heading)
    o.scale=(scale,)*3
    return o

def export(objects,path):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path),use_selection=True,export_animations=False,
                              export_cameras=False,export_lights=False,export_image_format='JPEG',
                              export_image_quality=87,export_texcoords=True)

poses=[
    resident('gardener','Idle',29,1.68,'Salt raker'),
    resident('carpenter','Walk',10,1.78,'Porter'),
    resident('cook','Idle',36,1.64,'Market cook'),
    resident('gardener','Gather',14,1.55,'Basket seller'),
    resident('carpenter','Carry',8,1.73,'Carrier'),
    resident('cook','Walk',4,1.65,'Kitchen hand'),
]
deckhand=place(poses[0],0,0,0,0)
export([deckhand],OUT/'deckhand.glb')
bpy.data.objects.remove(deckhand,do_unlink=True)
crowd=[]
def person(index,x,y,z,heading):
    crowd.append(place(poses[index%len(poses)],x,y,z,heading,.97+.012*(len(crowd)%6)))

for row,side in enumerate((-1,1)):
    for i in range(8):
        z=49-i*7
        # One seller behind the counter and a visitor at selected market stalls.
        person((3,2,0)[(i+row)%3],side*7.6,4.01,z,side*85)
        if (i+row)%3!=1:
            person((1,5,0)[i%3],side*(3.1+.35*(i%2)),4.01,z+1.61,side*(-76))
    for i in range(4):
        person(i+row,side*(24+i*12),4.01,59,i*54)
    for i in range(3):
        person(i+2*row,side*(1.2+.54*(i%2)),4.01,68+i*10,145*row+19*i)
    # Palace terrace, above the last step.
    person(1+row,side*7,6.02,-28.75,142+row*78)
export(crowd,OUT/'quay-residents.glb')

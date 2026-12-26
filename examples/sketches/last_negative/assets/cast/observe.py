"""The photographer settles her shoulders and looks from the focus scale to her subject."""
from math import radians
from mathutils import Matrix

def build_observation_rig(collection, head_parts, instrument_parts):
    def pivot(name, center):
        node = bpy.data.objects.new(name, None)
        collection.objects.link(node)
        node.location = pos(center)
        node.empty_display_size = .055
        return node

    stance = pivot("Ione • grounded stance", (0, 0, 0))
    neck = pivot("Ione • neck pivot", (0, 1.64, 0))
    shoulders = pivot("Ione • camera balance", (0, 1.45, 0))
    neck.parent = stance
    shoulders.parent = stance
    for part in list(collection.objects):
        if part.type != "MESH":
            continue
        parent = neck if part in head_parts else shoulders if part in instrument_parts else stance
        part.parent = parent
        part.matrix_parent_inverse = Matrix.Translation(-parent.location)
    scene = bpy.context.scene
    scene.name = "Observe"
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, 145
    # Quiet anticipation, glance down at the controls, then back toward the bird.
    for f, tilt, turn, lift, level in [
        (1, 0, 0, 0, 0), (27, -1.2, 2.0, .001, -.7), (55, .4, .6, .003, .2),
        (80, 5.1, -2.7, -.003, 1.7), (94, 5.3, -2.2, -.002, 1.6),
        (118, -.8, 1.1, .002, -.4), (145, 0, 0, 0, 0),
    ]:
        neck.rotation_euler = (0, radians(tilt), radians(turn))
        neck.keyframe_insert(data_path='rotation_euler',frame=f)
        shoulders.rotation_euler = (0, radians(level), 0)
        shoulders.location.z = 1.45 + lift
        shoulders.keyframe_insert(data_path='rotation_euler',frame=f)
        shoulders.keyframe_insert(data_path='location',frame=f)
    for ob in head_parts:
        keys = ob.data.shape_keys if ob.type == 'MESH' else None
        blink = keys.key_blocks.get('Blink') if keys else None
        if blink is None:
            continue
        for frame,value in [(1,0),(39,0),(41,1),(44,0),(103,0),(105,1),(108,0),(145,0)]:
            blink.value=value
            blink.keyframe_insert(data_path='value',frame=frame)
    scene.frame_set(1)
    return stance

def export_photographer(collection, path):
    # Keep the named sculpt pieces in the editable scene. Batch rigid pieces
    # only in the runtime copy, preserving lid morphs and the two moving pivots.
    rigid = {}
    for part in list(collection.objects):
        if part.type == 'MESH' and not part.data.shape_keys:
            rigid.setdefault(part.parent, []).append(part)
    for parent, parts in rigid.items():
        bpy.ops.object.select_all(action='DESELECT')
        for part in parts:
            part.select_set(True)
        bpy.context.view_layer.objects.active=parts[0]
        bpy.ops.object.join()
        bpy.context.object.name=parent.name + ' surface'
    bpy.ops.object.select_all(action='DESELECT')
    for part in collection.objects:
        part.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', use_selection=True,
        export_yup=True, export_vertex_color='ACTIVE', export_animations=True,
        export_animation_mode='SCENE',export_anim_scene_split_object=False,
        export_frame_range=True,export_morph=True,export_morph_animation=True)

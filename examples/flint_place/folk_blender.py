# blender -b --python folk_blender.py -- DIR OUT : six walking people, one step cycle each, as plain numbers
import bpy, sys, json, numpy as np
D, OUT = sys.argv[sys.argv.index('--') + 1:][:2]; res = {}
for name, an in (('Female_Adult_04', 'f_walk_neutral'), ('Female_Adult_09', 'f_walk_neutral_01'), ('Female_Adult_14', 'f_walk_neutral'), ('Male_Adult_04', 'm_walk_neutral'), ('Male_Adult_05', 'm_walk_neutral_01'), ('Male_Adult_12', 'm_walk_neutral')):
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=f'{D}/{name}.fbx', automatic_bone_orientation=False)
    arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]; ms = [o for o in bpy.data.objects if o.type == 'MESH']; hi = max(ms, key=lambda o: len(o.data.polygons)); print('MESHES', name, [(o.name, len(o.data.polygons)) for o in ms], 'bones', len(arm.data.bones), arm.scale[:], [m.name for m in hi.data.materials])
    bpy.context.view_layer.objects.active = hi; dm = hi.modifiers.new('few', 'DECIMATE'); dm.ratio = .42; bpy.ops.object.modifier_move_to_index(modifier='few', index=0); bpy.ops.object.modifier_apply(modifier='few')
    for o in ms:
        if o is not hi: o.hide_viewport = True
    P = []; g = name[0].lower()
    for an_, N, part in ((an, 12, 1.), (g + '_sit_chair_idle_look_around', 5, .5), (g + '_gestic_talk_relaxed_02', 7, .16), (g + '_cell_phone_textmessage', 3, .3)):  # walking is a loop; the others go to and fro
        before = set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=f'{D}/{an_}.max.fbx'); new = [o for o in bpy.data.objects if o not in before]; a2 = [o for o in new if o.type == 'ARMATURE'][0]
        for b in arm.pose.bones:
            for c in list(b.constraints): b.constraints.remove(c)
            if b.name in a2.pose.bones: c = b.constraints.new('COPY_ROTATION'); c.target = a2; c.subtarget = b.name
            if b.name.endswith('Pelvis') or b.name == 'Bip01': c = b.constraints.new('COPY_LOCATION'); c.target = a2; c.subtarget = b.name
        act = a2.animation_data.action; f0, f1 = [int(v) for v in act.frame_range]; sc = bpy.context.scene; st = f0 if part == 1 else f0 + (f1 - f0) * .30; ln = (f1 - f0) * part; print(an_, f0, f1)
        for q in range(N):
            t = st + ln * q / (N if part == 1 else N - 1); sc.frame_set(int(t), subframe=t - int(t)); dg = bpy.context.evaluated_depsgraph_get(); e = hi.evaluated_get(dg); me = e.to_mesh(); co = np.empty(len(me.vertices) * 3, 'f4'); me.vertices.foreach_get('co', co); M = np.array(e.matrix_world); P.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]); e.to_mesh_clear()
        for o in new: bpy.data.objects.remove(o, do_unlink=True)
    me = hi.data; me.calc_loop_triangles(); T = np.array([t.loops[:] for t in me.loop_triangles]); lv = np.array([l.vertex_index for l in me.loops]); uv = np.array([d.uv[:] for d in me.uv_layers[0].data]); mt = np.array([t.material_index for t in me.loop_triangles]); np.savez(f'{OUT}/{name}.npz', P=np.array(P), T=T, lv=lv, uv=uv, mt=mt, mats=np.array([m.name for m in me.materials])); print('DONE', name, np.array(P).shape, P[0].min(0), P[0].max(0), flush=True)

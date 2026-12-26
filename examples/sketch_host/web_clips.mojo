"""Sample skeletal palettes, shape weights and moving mesh frames from the native pose."""
from std.math import ceil
from flint.anim.pose import invert_affine_mat4
from flint.core.math import Mat4, Vec3
from flint.render.plugin import MeshRendererComponent
from flint.sketch.objects import _compute_world_matrix
from flint.core.serial import BlobWriter
from flint.platform.os import write_bytes
from flint.render.render_world import ScalableRenderer
from flint.sketch.stage import Stage3D


def bake_skin_clips(mut stage: Stage3D, path: String) -> Bool:
    var records = BlobWriter()
    var models = 0
    for i in range(len(stage._state().models.instances)):
        ref instance = stage._state().models.instances[i]
        if len(instance.pose.animations) == 0:
            continue
        var root = instance.root
        var names = List[String]()
        var durations = List[Float32]()
        for clip in instance.pose.animations:
            names.append(clip.name)
            durations.append(clip.duration)
        # Every drawable can select its model's clips. Drawables beneath an
        # animated TRS node also get a track (including accessories attached
        # by the author after importing the model).
        var animated = List[Int]()
        for clip in instance.pose.animations:
            for channel in clip.channels:
                if channel.path < 3 and 0 <= channel.node < len(instance.handles):
                    var h = instance.handles[channel.node]
                    if h >= 0 and h not in animated:
                        animated.append(h)
        var owners = List[Int]()
        var depth = List[Int]()
        var moving = List[Int]()
        var inverse_bind = List[Mat4]()
        var pending = List[Int]()
        pending.append(root)
        while len(pending):
            var h = pending.pop()
            var children = stage.children(h)
            for child in children:
                pending.append(child)
            var entity = stage.entity_of(h)
            if not stage.app.world.get_ptr[MeshRendererComponent](entity):
                continue
            var ancestor = h
            var follows = False
            var levels = 0
            while ancestor >= 0 and ancestor != root:
                if ancestor in animated:
                    follows = True
                ancestor = stage.parent_of(ancestor)
                levels += 1
            owners.append(h)
            depth.append(levels)
            if follows:
                moving.append(h)
                inverse_bind.append(invert_affine_mat4(_compute_world_matrix(stage.app.world,entity)))
        records.u32(UInt32(len(owners)))
        for k in range(len(owners)):
            records.u32(UInt32(owners[k]))
            records.u32(UInt32(depth[k]))
        records.u32(UInt32(len(moving)))
        for h in moving:
            records.u32(UInt32(h))
        records.u32(UInt32(len(instance.skins)))
        for k in range(len(instance.skins)):
            ref part = instance.skins[k]
            var id = part.entry.mesh_entry.mesh_id
            ref ren = stage.app.resources.get_ptr[ScalableRenderer]().value()[]
            ref mesh = ren.cpu_meshes[id]
            var bind = ren.cpu_skin_bind_positions.get(id)
            if not bind:
                print("[Flint Web] Missing bind pose for animated mesh.")
                return False
            records.u32(UInt32(stage.handle_for(part.entity)))
            records.u32(UInt32(len(part.previous) if part.skin >= 0 else 0))
            records.u32(UInt32(mesh.vertex_count()))
            records.u32(UInt32(mesh.morph_count))
            for v in bind.value():
                records.f32(v)
            for v in mesh.normals:
                records.f32(v)
            if part.skin >= 0:
                for joint in mesh.joints:
                    records.u32(UInt32(joint))
                for w in mesh.weights:
                    records.f32(w)
            for v in mesh.morph_positions:
                records.f32(v)
            for v in mesh.morph_normals:
                records.f32(v)
        records.u32(UInt32(len(names)))
        for c in range(len(names)):
            var duration = durations[c]
            var steps = max(1, Int(ceil(duration * 24)))
            records.text(names[c])
            records.f32(duration)
            records.u32(UInt32(steps + 1))
            if not stage.play_clip(root, names[c], loop=False):
                return False
            for frame in range(steps + 1):
                if not stage.seek_clip(root, duration * Float32(frame) / Float32(steps)):
                    return False
                for k in range(len(moving)):
                    var world = _compute_world_matrix(stage.app.world,stage.entity_of(moving[k]))
                    var local = inverse_bind[k].multiply(world)
                    for column in range(4):
                        for row in range(3):
                            records.f32(local.at(row,column))
                for k in range(len(stage._state().models.instances[i].skins)):
                    ref sampled = stage._state().models.instances[i].skins[k]
                    if sampled.skin >= 0:
                        for bone in sampled.previous:
                            var origin = bone.transform_point(Vec3())
                            records.vec3(bone.transform_point(Vec3(1, 0, 0)) - origin)
                            records.vec3(bone.transform_point(Vec3(0, 1, 0)) - origin)
                            records.vec3(bone.transform_point(Vec3(0, 0, 1)) - origin)
                            records.vec3(origin)
                    var mesh_id = sampled.entry.mesh_entry.mesh_id
                    var node_index = sampled.node
                    var morphs = stage.app.resources.get_ptr[ScalableRenderer]().value()[].cpu_meshes[mesh_id].morph_count
                    ref node = stage._state().models.instances[i].pose.nodes[node_index]
                    for w in range(morphs):
                        records.f32(node.morph_weights[w] if w < len(node.morph_weights) else 0)
        models += 1
    var result = BlobWriter()
    result.u32(2)
    result.u32(UInt32(models))
    result.data.extend(records.data.copy())
    return write_bytes(path, result.data)

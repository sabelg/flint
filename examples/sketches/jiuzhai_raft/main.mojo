"""Jiuzhai raft. FLINT_RAFT_VIEW selects a calibrated view or the modeled craft."""
from flint.assets.glb_native import load_native_glb
from flint.core.math import Vec3
from flint.platform.os import env_value
from flint.procedural.textures import mat_pbr
from flint.render.material_graph import MAT_DOMAIN_UNLIT_UI, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D

def main() raises:
    var view = env_value("FLINT_RAFT_VIEW")
    if view.byte_length() == 0:
        view = "reach"
    var fov: Float32 = 54.972
    if view == "raft":
        fov = 53.066
    elif view == "cormorant":
        fov = 19.887
    elif view == "rain":
        fov = 58.045
    elif view != "reach" and view != "craft":
        raise Error("Use reach, raft, cormorant, rain or craft for FLINT_RAFT_VIEW")
    var lake = Stage3D("Jiuzhai · Bamboo raft", width=1440, height=605, mood="overcast_studio")
    lake.set_background(Vec3(.067, .108, .094))
    var model = load_native_glb("examples/sketches/jiuzhai_raft/" + view + ".glb")
    if len(model.meshes) == 0 or len(model.textures) == 0:
        raise Error("Could not read the raft's geometry and texture")
    ref image = model.textures[0]
    var slot = lake.upload_procedural_texture(image.pixels, image.width, image.height, 0)
    if slot < 0:
        raise Error("Could not upload the raft texture")
    var surface = mat_pbr(Vec3(1, 1, 1), roughness=.85, albedo_tex=slot)
    if view != "craft":
        surface.asset.domain = MAT_DOMAIN_UNLIT_UI
    surface.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    for i in range(len(model.meshes)):
        ref mesh = model.meshes[i]
        if view == "craft" and mesh.name == "Deployed reed rain mat" and env_value("FLINT_RAFT_SHELTER") != "1":
            continue
        # The native Vulkan camera has +Z forward. Convert the glTF geometry once.
        for j in range(mesh.vertex_count()):
            mesh.positions[3*j+2] = -mesh.positions[3*j+2]
            if len(mesh.normals) >= 3*j+3:
                mesh.normals[3*j+2] = -mesh.normals[3*j+2]
        for j in range(0, len(mesh.indices), 3):
            var a = mesh.indices[j+1]
            mesh.indices[j+1] = mesh.indices[j+2]
            mesh.indices[j+2] = a
        if lake.add(mesh, surface, cast_shadows=view=="craft", name=mesh.name) < 0:
            raise Error("Could not add the raft surface " + mesh.name)
    if view == "craft":
        lake.sun(azimuth_deg=135, elevation_deg=46, color=Vec3(1,.94,.84), intensity=2.65)
        lake.set_camera(Vec3(-3.2,3.45,-4.1),Vec3(0,.48,0),fov_deg=43)
    else:
        lake.set_exposure(2.8)
        lake.set_camera(Vec3(0, 0, 0), Vec3(0, 0, 3), fov_deg=fov)
    lake.run()

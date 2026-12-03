"""Reconstructed farm ground with photo-aligned land use and height support."""
from std.math import max, min
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.platform.os import read_bytes
from flint.sketch import Stage3D
from terrain import ASSETS, FarmTerrain


def main() raises:
    var farm = FarmTerrain(ASSETS + "terrain.grid")
    ref ground = farm.ground
    var stage = Stage3D("Farm terrain", width=1200, height=780, mood="overcast_studio")
    stage.set_camera(Vec3(14, 89, 64), Vec3(), fov_deg=48)
    stage.set_background(Vec3(.09, .12, .11))
    stage.sun(azimuth_deg=-45, elevation_deg=58, intensity=1.7)
    stage.set_environment_intensity(1.7)
    stage.set_exposure(2.0)
    var photo = stage.load_texture(ASSETS + "aerial.jpg")
    var material = mat_pbr(Vec3(1, 1, 1), roughness=1, albedo_tex=photo)

    # Each draw shares the aerial texture. Split by use, height support, and
    # row stripe so the browser can change a field without changing its collider.
    var tiles = List[MeshBuilder]()
    for _ in range(32):
        tiles.append(MeshBuilder())
    var nx = ground.nx
    var nz = ground.nz
    var normals = List[Vec3]()
    for z in range(nz):
        for x in range(nx):
            var dx = ground.height_at_grid(max(0, x - 1), z) - ground.height_at_grid(min(nx - 1, x + 1), z)
            var dz = ground.height_at_grid(x, max(0, z - 1)) - ground.height_at_grid(x, min(nz - 1, z + 1))
            normals.append(Vec3(dx, 2 * ground.cell_size, dz).normalized())
    for z in range(nz - 1):
        for x in range(nx - 1):
            var index = z * nx + x
            var land = Int(farm.land[index])
            var stripe = (x + z // 3) % 4 == 0 and land >= 1 and land <= 3
            var group = land * 4 + 2 * Int(farm.supported[index]) + Int(stripe)
            ref mesh = tiles[group]
            var start = mesh.mesh.vertex_count()
            for corner in range(4):
                var gx = x + corner % 2
                var gz = z + corner // 2
                var pos = ground.origin + Vec3(Float32(gx) * ground.cell_size,
                    ground.height_at_grid(gx, gz), Float32(gz) * ground.cell_size)
                _ = mesh.add_vertex(pos, normals[gz * nx + gx], Float32(gx) / Float32(nx - 1),
                                    Float32(gz) / Float32(nz - 1))
            # Use the same diagonal as HeightfieldCollider.sample_height_and_normal.
            mesh.add_tri(start, start + 2, start + 1)
            mesh.add_tri(start + 3, start + 1, start + 2)
    for group in range(len(tiles)):
        if tiles[group].mesh.vertex_count() > 0:
            _ = stage.add(tiles[group].mesh, material, name="Ground " + String(group))
    var cover = read_bytes(ASSETS + "cover.bin")
    var crowns = MeshBuilder()
    for i in range(len(cover) // 3):
        var gx = Int(cover[i * 3])
        var gz = Int(cover[i * 3 + 1])
        var radius = Float32(cover[i * 3 + 2]) / 16 * ground.cell_size
        var pos = ground.origin + Vec3(Float32(gx) * ground.cell_size,
            ground.height_at_grid(gx, gz) + radius * .55, Float32(gz) * ground.cell_size)
        crowns.add_ellipsoid(pos, Vec3(radius, radius * .85, radius), rings=5, segments=9)
    if crowns.mesh.vertex_count() > 0:
        _ = stage.add(crowns^.finish(), mat_pbr(Vec3(.13, .26, .09), roughness=1), name="Cover proxies")
    stage.run()

"""The named assembly tree used by both the native sketch and its browser controls."""
from std.collections import Dict
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D


struct Assembly(Movable):
    var left: Int
    var right: Int
    var center: Int
    var cutaway_center: Int
    var subsystems: Dict[String, Int]

    def __init__(out self, mut stage: Stage3D):
        var shell = stage.group("cutaway shell")
        self.left = stage.group("left bank", parent=shell)
        self.right = stage.group("right bank")
        self.center = stage.group("center")
        self.cutaway_center = stage.group("center", parent=shell)
        self.subsystems = Dict[String, Int]()

    def subsystem(mut self, mut stage: Stage3D, system: String, bank: Int) -> Int:
        var parent = self.center
        if bank < 0:
            parent = self.left
        elif bank > 0:
            parent = self.right
        elif system == "block" or system == "drive" or system == "intake":
            parent = self.cutaway_center
        var key = String(parent) + "/" + system
        var handle = self.subsystems.get(key, -1)
        if handle < 0:
            handle = stage.group(system, parent=parent)
            self.subsystems[key] = handle
        return handle


def put(mut stage: Stage3D, mut parts: Assembly, mesh: NativeMesh, material: StageMaterial,
        system: String, bank: Int = 0, pos: Vec3 = Vec3(0, 0, 0), rot: Vec3 = Vec3(0, 0, 0),
        scale: Vec3 = Vec3(1, 1, 1), name: String = ""):
    var parent = parts.subsystem(stage,system,bank)
    _ = stage.add(mesh, material, pos=pos, rot_deg=rot, scale=scale, parent=parent, name=name)

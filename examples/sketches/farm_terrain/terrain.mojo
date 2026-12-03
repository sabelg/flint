"""Load the farm surface and its working-area mask in the same local coordinates."""
from flint.core.math import Vec3
from flint.physics.shapes_v5 import HeightfieldCollider
from flint.platform.os import read_bytes

comptime ASSETS = "examples/sketches/farm_terrain/"


struct FarmTerrain(Movable):
    var ground: HeightfieldCollider
    var land: List[UInt8]
    var supported: List[UInt8]

    def __init__(out self, path: String) raises:
        var data = read_bytes(path)
        if len(data) < 4:
            raise Error("Missing terrain.grid. Run the sketch from the Flint repository root.")
        var nx = Int(data[0]) + 256 * Int(data[1])
        var nz = Int(data[2]) + 256 * Int(data[3])
        if nx < 2 or nz < 2 or len(data) != 4 + 4 * nx * nz:
            raise Error("Invalid farm terrain dimensions")
        var heights = List[Float32]()
        self.land = List[UInt8]()
        self.supported = List[UInt8]()
        for i in range(nx * nz):
            var j = 4 + 4 * i
            heights.append(Float32(Int(data[j]) + 256 * Int(data[j + 1]) - 32768) / 256)
            if data[j + 2] > 6 or data[j + 3] > 1:
                raise Error("Invalid terrain mask")
            self.land.append(data[j + 2])
            self.supported.append(data[j + 3])
        var cell = Float32(100) / Float32(nx - 1)
        self.ground = HeightfieldCollider.build(
            heights, nx, nz, Vec3(-50, 0, -Float32(nz - 1) * cell / 2), cell)

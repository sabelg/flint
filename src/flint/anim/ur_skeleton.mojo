"""Skeleton data shared by the rig compiler and UniRig inference."""
from std.math import sqrt

comptime UR_CLS_NONE: Int = 263

@fieldwise_init
struct UrVec3(Copyable, Movable, ImplicitlyCopyable):
    var x: Float32
    var y: Float32
    var z: Float32

    def __add__(self, o: UrVec3) -> UrVec3:
        return UrVec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: UrVec3) -> UrVec3:
        return UrVec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: Float32) -> UrVec3:
        return UrVec3(self.x * s, self.y * s, self.z * s)

    def dot(self, o: UrVec3) -> Float32:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def length(self) -> Float32:
        return sqrt(self.dot(self))


struct UrSkeleton(Copyable, Movable):
    """Joints (bone heads), tails and parents (-1 for the root), in the space they were made in."""
    var joints: List[UrVec3]
    var tails: List[UrVec3]
    var parents: List[Int]
    var names: List[String]
    var cls: Int
    var tokens: List[Int]

    def __init__(out self):
        self.joints = List[UrVec3]()
        self.tails = List[UrVec3]()
        self.parents = List[Int]()
        self.names = List[String]()
        self.cls = UR_CLS_NONE
        self.tokens = List[Int]()

    def num_bones(self) -> Int:
        return len(self.joints)

    def transformed(self, center: UrVec3, scale: Float32) -> UrSkeleton:
        """p * scale + center for every joint and tail (undoes the [-1, 1] normalisation)."""
        var s = self.copy()
        for i in range(len(s.joints)):
            s.joints[i] = s.joints[i] * scale + center
            s.tails[i] = s.tails[i] * scale + center
        return s^

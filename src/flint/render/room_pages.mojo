"""Spatial ownership for authoring editable rooms and separating fully enclosed detail."""
from std.math import abs
from flint.core.math import Vec3
from flint.core.serial import BlobWriter


@fieldwise_init
struct RoomCell(Copyable, ImplicitlyCopyable, Movable):
    var id: Int
    var center: Vec3
    var extent: Vec3

    def contains(self, p: Vec3, margin: Float32 = 0) -> Bool:
        var d=p-self.center
        return abs(d.x)+margin<self.extent.x/2 and abs(d.y)+margin<self.extent.y/2 and abs(d.z)+margin<self.extent.z/2


def owner_of(rooms: List[RoomCell], p: Vec3, margin: Float32 = 0) -> Int:
    """Keep ambiguous or boundary-crossing geometry in the common shell."""
    var id=0
    for room in rooms:
        if room.contains(p,margin):
            if id>0:
                return 0
            id=room.id
    return id


def classify_volume(size: Vec3, ceiling: Float32) -> Int:
    """A proposal on an axis-aligned volume, not a semantic label from an image."""
    if size.y>=0.79*ceiling:
        return 1 if min(size.x,size.z)<0.36 else 2
    if size.y<=0.01:
        return 0
    if max(size.x,size.z)>1.68 and min(size.x,size.z)>0.77 and size.y<0.72:
        return 3
    return 4


def shielded_from_window(room: RoomCell, end: Float32, p: Vec3, radius: Float32,
                         barriers: List[Vec3]) -> Bool:
    """Only stream a prop when its entire cone to the glazed wall crosses a partition.

    Barriers contain pairs of floor origins and axis-aligned sizes. Keep the full
    aperture rather than depending on the camera's current field of view.
    """
    var distance=abs(p.z-end)
    if distance<=radius or abs(p.x-room.center.x)+radius>=room.extent.x/2:
        return False
    var side=Float32(1 if end>p.z else -1)
    for j in range(0,len(barriers)-1,2):
        var anchor=barriers[j]
        var size=barriers[j+1]
        if abs(anchor.y-room.center.y+room.extent.y/2)>0.01 or size.y<room.extent.y-0.06:
            continue
        if size.x<0.5 or size.z>0.3 or not room.contains(anchor+Vec3(0,0.1,0)):
            continue
        var span=(anchor.z-p.z)*side
        if span<radius+0.08 or span>distance-0.18:
            continue
        var t=(span+radius)/(distance+radius)
        var reach=(abs(p.x-anchor.x)+radius)*(1-t)+(abs(room.center.x-anchor.x)+room.extent.x/2)*t
        if reach<size.x/2-0.02:
            return True
    return False


struct DetailIndex(Movable):
    var pages: BlobWriter
    var cells: List[RoomCell]
    var glazed_sides: List[Int]

    def __init__(out self):
        self.cells=List[RoomCell]()
        self.glazed_sides=List[Int]()
        self.pages=BlobWriter()
        self.pages.begin(0x58444D52,1)

    def add_cell(mut self, cell: RoomCell, glazed_side: Int = 0) raises:
        """Select the exterior Z face with +1 or -1. Zero keeps all window-sensitive detail."""
        if abs(glazed_side)>1:
            raise Error("invalid exterior wall direction")
        if cell.id<=0 or min(cell.extent.x,min(cell.extent.y,cell.extent.z))<=0:
            raise Error("room needs a positive ID and extents")
        for other in self.cells:
            if other.id==cell.id:
                raise Error("duplicate room")
        self.cells.append(cell)
        self.glazed_sides.append(glazed_side)

    def record_shielded(mut self, p: Vec3, size: Vec3, batch: Int, byte_offset: Int,
                        max_radius: Float32, barriers: List[Vec3]):
        var radius=max(size.length()*0.55,0.76*max(size.x,max(size.y,size.z)))
        if size.length()*0.55>max_radius:
            return
        for i in range(len(self.cells)):
            var cell=self.cells[i]
            if cell.contains(p,size.length()*0.55):
                var side=self.glazed_sides[i]
                if side==0:
                    return
                var end=cell.center.z+Float32(side)*cell.extent.z/2
                if shielded_from_window(cell,end,p,radius,barriers):
                    self.record(p,size,batch,byte_offset,max_radius)
                return

    def record(mut self, p: Vec3, size: Vec3, batch: Int, byte_offset: Int, max_radius: Float32):
        var radius=size.length()*0.55
        if radius>max_radius:
            return
        var owner=owner_of(self.cells,p,radius)
        if owner>0:
            self.pages.u32(UInt32(owner))
            self.pages.u32(UInt32(batch))
            self.pages.u32(UInt32(byte_offset))

    def describe(self, p: Vec3, size: Vec3, ceiling: Float32, mut output: BlobWriter):
        var center=p+Vec3(0,0.5*max(size.y,Float32(0.04)),0)
        var owner=owner_of(self.cells,center)
        output.u32(UInt32(owner))
        output.u32(UInt32(classify_volume(size,ceiling)))
        output.vec3(center)
        output.vec3(size)

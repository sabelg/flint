"""CPU texture slots for the portable sketch exporter."""
from std.collections import Dict
from flint.assets.model import NativeTexture


struct TextureBake(Movable):
    var enabled: Bool
    var images: List[NativeTexture]
    var revisions: List[Int]
    var shared: Dict[UInt64, Int]

    def __init__(out self):
        self.enabled = False
        self.images = List[NativeTexture]()
        self.revisions = List[Int]()
        self.shared = Dict[UInt64, Int]()

    def clear(mut self):
        self.images.clear()
        self.revisions.clear()
        self.shared.clear()

    def add(mut self, pixels: List[UInt32], w: Int, h: Int, editable: Bool = False) -> Int:
        if w < 1 or h < 1 or w > 16384 or h > 16384 or w > 40_000_000 // h or len(pixels) < w*h:
            return -1
        var key = UInt64(w) << 32 | UInt64(h)
        if not editable:
            for p in pixels:
                key = (key ^ UInt64(p)) * UInt64(1099511628211)
            var existing = self.shared.get(key)
            if existing:
                return existing.value()
        var slot = len(self.images)
        if slot > 254:
            return -1
        var texture = NativeTexture()
        texture.width = w
        texture.height = h
        texture.pixels = pixels.copy()
        self.images.append(texture^)
        self.revisions.append(0)
        if not editable:
            self.shared[key] = slot
        return slot

    def patch(mut self, slot: Int, x: Int, y: Int, w: Int, h: Int, pixels: List[UInt32]) -> Bool:
        if slot < 0 or slot >= len(self.images) or x < 0 or y < 0 or w <= 0 or h <= 0:
            return False
        ref image = self.images[slot]
        if x > image.width - w or y > image.height - h or len(pixels) != w*h:
            return False
        for row in range(h):
            for col in range(w):
                image.pixels[(row+y)*image.width+x+col] = pixels[row*w+col]
        self.revisions[slot] += 1
        return True

"""Facial animation clip and morph target name matching."""
from flint.platform.os import write_bytes

struct A2fClip(Movable):
    """Per-frame Audio2Face output at `fps`."""
    var fps: Int
    var frames: Int
    var skin_names: List[String]     # ARKit-52 (bs_skin.npz poseNames order)
    var tongue_names: List[String]   # 16 tongue poses
    var skin: List[Float32]          # [frames, len(skin_names)]
    var tongue: List[Float32]        # [frames, len(tongue_names)]
    var jaw: List[Float32]           # [frames, 16] column-major lower-teeth transform
    var eyes: List[Float32]          # [frames, 6]: right (x, y, 0), left (x, y, 0), degrees
    var net: List[Float32]           # [frames, 301] raw network output (kept for checks)

    def __init__(out self):
        self.fps = 30
        self.frames = 0
        self.skin_names = List[String]()
        self.tongue_names = List[String]()
        self.skin = List[Float32]()
        self.tongue = List[Float32]()
        self.jaw = List[Float32]()
        self.eyes = List[Float32]()
        self.net = List[Float32]()

    def skin_count(self) -> Int:
        return len(self.skin_names)

    def seconds(self) -> Float64:
        return Float64(self.frames) / Float64(self.fps) if self.fps > 0 else 0.0

    def skin_weight(self, frame: Int, pose: Int) -> Float32:
        return self.skin[frame * len(self.skin_names) + pose]

    def pose_index(self, name: String) -> Int:
        for i in range(len(self.skin_names)):
            if self.skin_names[i] == name:
                return i
        return -1

    def sample_skin(self, t: Float64) -> List[Float32]:
        """ARKit weights at time t seconds (linear between frames, clamped)."""
        var n = len(self.skin_names)
        var out = List[Float32](length=n, fill=0.0)
        if self.frames == 0:
            return out^
        var f = t * Float64(self.fps)
        if f <= 0:
            f = 0
        var i0 = Int(f)
        if i0 >= self.frames - 1:
            for j in range(n):
                out[j] = self.skin[(self.frames - 1) * n + j]
            return out^
        var u = Float32(f - Float64(i0))
        for j in range(n):
            out[j] = self.skin[i0 * n + j] * (1 - u) + self.skin[(i0 + 1) * n + j] * u
        return out^

    def append(mut self, other: A2fClip):
        if len(self.skin_names) == 0:
            self.skin_names = other.skin_names.copy()
            self.tongue_names = other.tongue_names.copy()
            self.fps = other.fps
        self.frames += other.frames
        for v in other.skin:
            self.skin.append(v)
        for v in other.tongue:
            self.tongue.append(v)
        for v in other.jaw:
            self.jaw.append(v)
        for v in other.eyes:
            self.eyes.append(v)
        for v in other.net:
            self.net.append(v)

    def csv(self) -> String:
        """time, the 52 skin weights, the 16 tongue weights, eyes (4 angles); one row per frame."""
        var s = String("time")
        for nm in self.skin_names:
            s += "," + nm
        for nm in self.tongue_names:
            s += "," + nm
        s += ",eyeRightX,eyeRightY,eyeLeftX,eyeLeftY\n"
        var ns = len(self.skin_names)
        var nt = len(self.tongue_names)
        for f in range(self.frames):
            s += String(Float64(f) / Float64(self.fps))
            for j in range(ns):
                s += "," + String(self.skin[f * ns + j])
            for j in range(nt):
                s += "," + String(self.tongue[f * nt + j])
            s += "," + String(self.eyes[f * 6 + 0]) + "," + String(self.eyes[f * 6 + 1])
            s += "," + String(self.eyes[f * 6 + 3]) + "," + String(self.eyes[f * 6 + 4]) + "\n"
        return s^

    def write_csv(self, path: String) -> Bool:
        var b = List[UInt8](self.csv().as_bytes())
        return write_bytes(path, b)


# ----------------------------------------------------------------------------- morph targets

def _lower(s: String) -> String:
    var out = String()
    for i in range(s.byte_length()):
        var c = s[byte=i]
        var o = ord(c)
        if o >= 65 and o <= 90:
            out += chr(o + 32)
        else:
            out += c
    return out^


def _is_alnum(c: String) -> Bool:
    var o = ord(c)
    return (o >= 48 and o <= 57) or (o >= 65 and o <= 90) or (o >= 97 and o <= 122)


def morph_name_matches(morph: String, pose: String) -> Bool:
    """`morph` names ARKit pose `pose`: equal ignoring case, or ends with it after a separator
    (`blendShape1.jawOpen`, `ARKit_jawOpen`, `Face:jawOpen`)."""
    var m = _lower(morph)
    var p = _lower(pose)
    if m == p:
        return True
    var ml = m.byte_length()
    var pl = p.byte_length()
    if ml <= pl or not m.endswith(p):
        return False
    return not _is_alnum(String(m[byte=ml - pl - 1]))

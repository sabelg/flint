"""Named reference cameras, pixel tracks and independent check views."""
from flint.core.math import Vec2, Vec3
from flint.core.json_write import json_quote
from flint.platform.os import read_bytes
from flint.render.unrender_fit import UnrenderCamera, project_world_to_pixel
from flint.render.multiview_fit import PixelMatch, LandmarkFit, fit_reference_camera, triangulate_landmark, _check


def _idx(names: List[String], name: String) -> Int:
    for i in range(len(names)):
        if names[i] == name:
            return i
    return -1


def _xyz(p: Vec3) -> String:
    return "[" + String(p.x) + "," + String(p.y) + "," + String(p.z) + "]"


struct Survey(Copyable, Movable):
    var views: List[String]
    var cams: List[UnrenderCamera]
    var anchors: List[List[Vec3]]
    var pixels: List[List[Vec2]]
    var labels: List[String]
    var tracks: List[List[PixelMatch]]
    var checks: List[List[PixelMatch]]
    var fits: List[LandmarkFit]

    def __init__(out self):
        self.views = List[String]()
        self.cams = List[UnrenderCamera]()
        self.anchors = List[List[Vec3]]()
        self.pixels = List[List[Vec2]]()
        self.labels = List[String]()
        self.tracks = List[List[PixelMatch]]()
        self.checks = List[List[PixelMatch]]()
        self.fits = List[LandmarkFit]()

    def point(self, name: String) raises -> Vec3:
        var k = _idx(self.labels, name)
        if k < 0 or k >= len(self.fits) or self.fits[k].reason != "":
            raise Error("no usable landmark: " + name)
        return self.fits[k].position

    def check_error(self, i: Int, j: Int) raises -> Float32:
        var obs = self.checks[i][j]
        var pred = project_world_to_pixel(self.cams[obs.view], self.point(self.labels[i]))
        if not pred[0]:
            raise Error("landmark behind check camera: " + self.labels[i])
        return (pred[1] - obs.xy).length()

    def solve(mut self, tolerance: Float32 = 3) raises:
        self.fits.clear()
        if len(self.cams) < 2 or len(self.labels) == 0:
            raise Error("need multiple cameras and at least one landmark")
        for i in range(len(self.cams)):
            if len(self.anchors[i]) > 0:
                self.cams[i] = fit_reference_camera(self.cams[i], self.anchors[i], self.pixels[i], tolerance)
        for i in range(len(self.labels)):
            self.fits.append(triangulate_landmark(self.cams, self.tracks[i], tolerance))

    def to_json(self) raises -> String:
        var s = String('{"units":"m","cameras":{')
        for i in range(len(self.views)):
            var c = self.cams[i]
            if i > 0:
                s += ","
            s += json_quote(self.views[i]) + ':{"eye":' + _xyz(c.eye) + ',"yaw_pitch_roll":'
            s += _xyz(Vec3(c.yaw_deg,c.pitch_deg,c.roll_deg)) + ',"fov_y":' + String(c.fov_y_deg)
            s += ',"size":[' + String(c.width) + "," + String(c.height) + "]}"
        s += '},"landmarks":{'
        for i in range(len(self.labels)):
            ref f = self.fits[i]
            if i > 0:
                s += ","
            s += json_quote(self.labels[i]) + ":{"
            if f.reason != "":
                s += '"error":' + json_quote(f.reason) + "}"
                continue
            s += '"xyz":' + _xyz(f.position) + ',"rms_px":' + String(f.rms_px) + ',"views":{'
            for j in range(len(self.tracks[i])):
                if j > 0:
                    s += ","
                var a = self.tracks[i][j]
                var yes = False
                for k in range(len(f.accepted)):
                    yes = yes or f.accepted[k] == j
                s += json_quote(self.views[a.view]) + ':{"error_px":' + String(f.errors_px[j])
                s += ',"inlier":' + String("true" if yes else "false") + "}"
            s += '},"held_out_px":{'
            for j in range(len(self.checks[i])):
                if j > 0:
                    s += ","
                s += json_quote(self.views[self.checks[i][j].view]) + ":" + String(self.check_error(i,j))
            s += "}}"
        return s + "}}"


def read_survey(path: String) raises -> Survey:
    var s = Survey()
    var raw = read_bytes(path)
    for b in raw:
        if b >= 128 or b == 0:
            raise Error("survey uses ASCII names and numbers")
    var text = String(unsafe_from_utf8=raw)
    var n = 0
    for line in text.split("\n"):
        n += 1
        var w = line.split()
        if len(w) == 0 or w[0].startswith("#"):
            continue
        var command = String(w[0])
        var err = "invalid survey row " + String(n)
        if command == "camera" and len(w) == 11:
            var name = String(w[1])
            if _idx(s.views,name) >= 0:
                raise Error("duplicate camera: " + name)
            var data = List[Float32]()
            for j in range(4,11):
                data.append(Float32(Float64(String(w[j]))))
            var c = UnrenderCamera(Int(String(w[2])),Int(String(w[3])),data[0],
                    Vec3(data[1],data[2],data[3]), data[4],data[5],data[6])
            _check(c,Vec2())
            s.views.append(name)
            s.cams.append(c)
            s.anchors.append(List[Vec3]())
            s.pixels.append(List[Vec2]())
        elif command == "anchor" and len(w) == 7:
            var k = _idx(s.views,String(w[1]))
            if k < 0:
                raise Error(err)
            s.anchors[k].append(Vec3(Float32(Float64(String(w[2]))),Float32(Float64(String(w[3]))),Float32(Float64(String(w[4])))))
            s.pixels[k].append(Vec2(Float32(Float64(String(w[5]))),Float32(Float64(String(w[6])))))
        elif (command == "mark" or command == "check") and len(w) == 5:
            var k = _idx(s.views,String(w[2]))
            if k < 0:
                raise Error(err)
            var i = _idx(s.labels,String(w[1]))
            if i < 0:
                i = len(s.labels)
                s.labels.append(String(w[1]))
                s.tracks.append(List[PixelMatch]())
                s.checks.append(List[PixelMatch]())
            var o = PixelMatch(k, Vec2(Float32(Float64(String(w[3]))),Float32(Float64(String(w[4])))))
            _check(s.cams[k],o.xy)
            for j in range(len(s.tracks[i])):
                if s.tracks[i][j].view == k:
                    raise Error("duplicate or leaked check observation: " + err)
            for j in range(len(s.checks[i])):
                if s.checks[i][j].view == k:
                    raise Error("duplicate or leaked check observation: " + err)
            if command == "mark":
                s.tracks[i].append(o)
            else:
                s.checks[i].append(o)
        else:
            raise Error(err)
    return s^

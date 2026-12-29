"""Solve a survey and optionally rectify ordered quadrilaterals from its images into a GLB."""
from std.sys import argv
from flint.render.multiview_project import read_survey
from flint.render.multiview_surface import select_surface_view, add_survey_panel
from flint.assets.jpeg import decode_image_auto
from flint.platform.os import read_bytes
from flint.assets.glb_writer import write_native_glb
from flint.assets.model import NativeModel


def main() raises:
    var args = argv()
    if len(args)!=2 and len(args)!=3 and len(args)!=6:
        raise Error("usage: multiview project.views [inlier_pixels [panels images output.glb]]")
    var survey = read_survey(String(args[1]))
    survey.solve(Float32(Float64(String(args[2]))) if len(args) >= 3 else Float32(3))
    if len(args)==6:
        var model=NativeModel()
        var bytes=read_bytes(String(args[3]))
        for b in bytes:
            if b==0 or b>=128:
                raise Error("ASCII panel rows required")
        var text=String(unsafe_from_utf8=bytes)
        for line in text.split("\n"):
            var a=line.split()
            if len(a)==0 or a[0].startswith("#"):
                continue
            if len(a)!=6:
                raise Error("expected panel_name camera_or_star tl tr br bl")
            var names: List[String]=[String(a[2]),String(a[3]),String(a[4]),String(a[5])]
            var cam=select_surface_view(survey,names,String(a[1]))
            var name=survey.views[cam]
            for ch in name.as_bytes():
                if ch==47 or ch==92 or ch==58:
                    raise Error("invalid camera file stem")
            var base=String(args[4])+"/"+name
            var raw=List[UInt8]()
            for ext in [String(".jpg"),String(".png"),String(".jpeg"),String(".webp")]:
                raw=read_bytes(base+ext)
                if len(raw)>0:
                    break
            if len(raw)==0:
                raise Error("missing image for "+name)
            var img=decode_image_auto(raw,maximum_size=8192)
            add_survey_panel(model,survey,String(a[0]),names,cam,img)
        if len(model.meshes)==0 or not write_native_glb(String(args[5]),model):
            raise Error("unable to write panel mesh")
    print(survey.to_json())

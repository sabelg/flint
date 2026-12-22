"""Evaluate plan coverage and color residuals independently. No live reference images shipped."""
from std.sys import argv
from flint.platform.os import read_bytes
from flint.render.qa_score import score_silhouette_masks, QaRoi
from flint.render.unrender_fit import rank_image_residuals

def main() raises:
    var base=String(argv()[1])
    var rois=List[QaRoi]()
    for name in ["club","housing"]:
        var model=read_bytes(base+"/"+name+".model")
        var measured=read_bytes(base+"/"+name+".mapped")
        if len(model)!=800*600 or len(measured)!=len(model):raise Error("mask dimensions")
        var score=score_silhouette_masks(model,measured,800,600,rois)
        print(name,score.to_json(False))
    for loc in ["pond","terrace","shop"]:
        var view=read_bytes(base+"/"+loc+".view")
        var photo=read_bytes(base+"/"+loc+".reference")
        if len(view)!=320*200*4 or len(photo)!=len(view):raise Error("image dimensions")
        print(loc,rank_image_residuals(view,photo,320,200,5,4).to_json(2))

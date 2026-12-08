"""Build a photographed surface from RGB stereo and keep triangles near stereo support."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh
from controls_sfm import BASE, OUT, write_json
from surface import View,choose,estimate_center,texture


def main():
    out=OUT/"honda-stereo";ply=out/"rgb-stereo.ply";dest=out/"rgb-stereo.glb"
    with (out/"mesher.log").open("w") as log:
        subprocess.run(["colmap","poisson_mesher","--input_path",str(ply),"--output_path",str(out/"poisson.ply"),"--PoissonMeshing.depth","8","--PoissonMeshing.trim","7","--PoissonMeshing.num_threads","2"],check=True,stdout=log,stderr=log)
    mesh=trimesh.load(out/"poisson.ply");cloud=trimesh.load(ply)
    # Reject long extrapolations by distance to oriented multi-pair RGB samples.
    near=cKDTree(cloud.vertices).query(mesh.vertices)[0] <= .065
    mesh.update_faces(near[mesh.faces].all(axis=1));mesh.remove_unreferenced_vertices()
    root=BASE/"experiments/capture-honda"
    records=json.loads((root/"cameras.json").read_text())
    train=[View(root,r) for i,r in enumerate(records) if i%10!=4]
    selected=choose(train,24,estimate_center(train))
    texture(mesh,selected,dest)
    write_json(out/"mesh.json",{"source":"rgb-stereo.ply","triangles":len(mesh.faces),"vertices":len(mesh.vertices),"atlas_training":[v.name for v in selected],"support_trim_m":.065,"bytes":dest.stat().st_size})
    from validate import evaluate
    evaluate(dest,"stereo")
if __name__=="__main__":main()

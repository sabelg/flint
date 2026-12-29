"""Native COLMAP controls. Each configuration has a content-addressed workspace."""
import argparse
import hashlib
import json
import pathlib
import sqlite3
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

BASE = pathlib.Path.cwd()
OUT = BASE / "experiments/controls"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def audit_db(db):
    with sqlite3.connect(db) as conn:
        keys = dict(conn.execute("select name, rows from images join keypoints using(image_id)"))
        raw = conn.execute("select count(*), sum(rows) from matches").fetchone()
        verified = conn.execute("select config,count(*),sum(rows),max(rows) from two_view_geometries group by config").fetchall()
        edges = conn.execute("select pair_id, rows from two_view_geometries where rows>0 order by rows desc").fetchall()
        names = dict(conn.execute("select image_id,name from images"))
        cameras = [{"model_enum": model, "size": [w, h], "params": np.frombuffer(p, np.float64).tolist(), "prior_focal_length": prior} for model,w,h,p,prior in conn.execute("select model,width,height,params,prior_focal_length from cameras")]
        return {"keypoints": keys, "raw_pairs": raw[0], "raw_matches": raw[1], "verified_configs": verified,
                "verified_pairs": len(edges), "verified_observations": sum(n for _,n in edges),
                "edges": [[names[p//2147483647], names[p%2147483647], n] for p,n in edges], "camera_db":cameras}


def poses_from_txt(path):
    img_rows = [l for l in (path/"images.txt").read_text().splitlines() if not l.startswith("#")]
    poses = {}
    for line in img_rows[::2]:
        p=line.split()
        if not p: continue
        R=Rotation.from_quat(np.array(p[1:5],float),scalar_first=True).as_matrix()
        poses[p[9]] = -R.T @ np.array(p[5:8],float)
    return poses


def collect_model(path, truth):
    poses=poses_from_txt(path)
    points=[line.split() for line in (path/"points3D.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
    d={"registered":len(poses),"names":sorted(poses),"points":len(points),"mean_reprojection_px":float(np.mean([float(p[7]) for p in points])) if points else None,
       "mean_track_length":float(np.mean([(len(p)-8)/2 for p in points])) if points else None}
    if truth and len(poses)>=3:
        a=np.array(list(poses.values())); b=np.array([truth[k]["center"] for k in poses])
        am=a-a.mean(0); bm=b-b.mean(0); U,S,Vt=np.linalg.svd(am.T@bm)
        sign=np.array([1,1,np.sign(np.linalg.det(U@Vt))])
        rot=U@np.diag(sign)@Vt; scale=(S*sign).sum()/(am**2).sum()
        err=np.linalg.norm(scale*am@rot-bm,axis=1)
        d.update(sim3_center_rmse=float(np.sqrt(np.mean(err**2))),sim3_center_max=float(err.max()))
    return d


def execute(dataset, mask=False, sequential=False, guided=False, max_size=1280, features=2000):
    images=dataset/"images"; masks=dataset/"masks"; meta=json.loads((dataset/"meta.json").read_text())
    key={"masked":mask,"matcher":"sequential" if sequential else "exhaustive", "guided":guided, "max_size":max_size,"max_features":features,"inputs":{}}
    for p in sorted(images.iterdir()):
        key["inputs"][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        if mask: key["inputs"][p.name+".mask"]=hashlib.sha256((masks/(p.name+".png")).read_bytes()).hexdigest()
    key["metadata"]=hashlib.sha256((dataset/"meta.json").read_bytes()).hexdigest()
    key["runner"]=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    w=dataset/hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:12];w.mkdir(exist_ok=True)
    report=w/"result.json"
    if report.exists():return json.loads(report.read_text())
    commands=[]
    def cmd(name, args):
        arg=["colmap",name,*map(str,args)]
        start=time.monotonic()
        with (w/"log.txt").open("a") as f:
            f.write("\n"+" ".join(arg)+"\n"); f.flush(); res=subprocess.run(arg,stdout=f,stderr=f)
        commands.append({"command":arg,"seconds":round(time.monotonic()-start,2),"status":res.returncode})
        return res.returncode
    db=w/"database.db"; base=["--database_path",db]; cam=meta.get("camera")
    opts=["--ImageReader.camera_model","PINHOLE" if cam else "SIMPLE_RADIAL","--ImageReader.single_camera","1"]
    if cam:opts+=["--ImageReader.camera_params",",".join(map(str,cam[2:]))]
    if mask:opts+=["--ImageReader.mask_path",masks]
    if cmd("feature_extractor",base+["--image_path",images,"--FeatureExtraction.use_gpu","0","--FeatureExtraction.num_threads","2","--FeatureExtraction.max_image_size",max_size,"--SiftExtraction.max_num_features",features]+opts):raise RuntimeError(w)
    opts=["--SequentialMatching.overlap","4","--SequentialMatching.quadratic_overlap","0"] if sequential else []
    if cmd(key["matcher"]+"_matcher",base+["--FeatureMatching.use_gpu","0","--FeatureMatching.num_threads","2","--SiftMatching.cpu_brute_force_matcher","1","--FeatureMatching.guided_matching",int(guided)]+opts):raise RuntimeError(w)
    sparse=w/"automatic";sparse.mkdir(exist_ok=True)
    opts=["--Mapper.num_threads","2","--Mapper.random_seed","23"]
    if cam: opts+=["--Mapper.ba_refine_focal_length","0","--Mapper.ba_refine_extra_params","0"]
    cmd("mapper",base+["--image_path",images,"--output_path",sparse]+opts)
    truth=meta.get("frames")
    def read_model(path):
        dest=w/(path.parent.name+"-"+path.name+"-txt");dest.mkdir(exist_ok=True)
        if cmd("model_converter",["--input_path",path,"--output_path",dest,"--output_type","TXT"]):raise RuntimeError(w)
        return collect_model(dest,truth)
    automatic=[read_model(p) for p in sorted(sparse.iterdir()) if p.is_dir()]
    known=None
    if truth:
        prior=w/"prior";prior.mkdir(exist_ok=True); fixed=w/"fixed";fixed.mkdir(exist_ok=True)
        (prior/"cameras.txt").write_text("1 PINHOLE "+" ".join(map(str,cam))+"\n")
        lines=[]
        with sqlite3.connect(db) as conn:
            for i,name in conn.execute("select image_id,name from images"):
                f=truth[name];q=Rotation.from_matrix(f["R"]).as_quat(scalar_first=True)
                lines.append(" ".join(map(str,[i,*q,*f["t"],1,name]))+"\n\n")
        (prior/"images.txt").write_text("".join(lines));(prior/"points3D.txt").touch()
        status=cmd("point_triangulator",base+["--image_path",images,"--input_path",prior,"--output_path",fixed,"--Mapper.num_threads","2","--Mapper.tri_ignore_two_view_tracks","0"])
        if not status: known=read_model(fixed)
    result={"dataset":dataset.name,"dir":str(w.relative_to(BASE)),"configuration":key,"db":audit_db(db),"automatic":automatic,"fixed":known,"commands":commands}
    write_json(report,result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("datasets",nargs="+"); p.add_argument("--mask",action="store_true");p.add_argument("--sequential",action="store_true");p.add_argument("--guided",action="store_true")
    args=p.parse_args()
    for name in args.datasets:
        d=execute(OUT/name,args.mask,args.sequential,args.guided)
        print(name,d["dir"],d["automatic"],d["fixed"],flush=True)

"""Paired C/D native COLMAP experiments sharing feature extraction and the camera split.

C triangulates with the scanner poses. D receives calibrated intrinsics, RGB masks and
the ordered subset only. Neither the scan nor scanner camera poses enter D's mapper.
"""
import argparse
import hashlib
import itertools
import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from surface import choose, estimate_center
from controls_sfm import BASE, OUT, audit_db, collect_model, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-features",action="store_true",help="Allow static background features for camera estimation")
    args=parser.parse_args()
    source=BASE/"experiments/capture-honda"
    data=json.loads((source/"cameras.json").read_text())
    missing=[r['mask'] for r in data if not (source/r['mask']).exists()]
    if missing:raise RuntimeError(f"{len(missing)} masks still missing")
    digest=hashlib.sha256((source/"cameras.json").read_bytes()+Path(__file__).read_bytes())
    for r in data:
        for field in ["image","mask"]:digest.update(hashlib.sha256((source/r[field]).read_bytes()).digest())
    out=OUT/("honda-scene" if args.scene_features else "honda")/digest.hexdigest()[:12];out.mkdir(parents=True,exist_ok=True)
    log=out/"pipeline.log";timings=[]
    def run(name,*args):
        full=["colmap",name,*map(str,args)]; timer=time.perf_counter()
        with log.open('a') as f:
            f.write("\n"+" ".join(full)+"\n");f.flush()
            code=subprocess.run(full,stdout=f,stderr=f).returncode
        timings.append({"argv":full,"seconds":round(time.perf_counter()-timer,2),"status":code})
        return code
    held=data[4::10]; train=[r for i,r in enumerate(data) if i%10!=4]
    imgs=out/"images";masks=out/"masks";imgs.mkdir(exist_ok=True);masks.mkdir(exist_ok=True)
    views=[];truth={};calib={}
    for r in train:
        name=Path(r["image"]).name;mask=cv2.imread(str(source/r["mask"]),0)
        h,w=mask.shape
        pose=np.array(r["c2w"]); K=np.array(r["K"])
        views.append(SimpleNamespace(name=name,pose=pose,K=K,center=pose[:3,3],mask=mask))
        calib[name]=[w,h,K[0,0],K[1,1],K[0,2],K[1,2]]
        world2cam=np.linalg.inv(pose)
        truth[name]={"center":pose[:3,3].tolist(),"R":world2cam[:3,:3].tolist(),"t":world2cam[:3,3].tolist()}
        for src,dst in [(source/r["image"], imgs/name),(source/r["mask"],masks/(name+".png"))]:
            if not dst.exists():os.link(src,dst)
    center=estimate_center(views)
    counts=sorted({min(n,len(views)) for n in (6,12,24,48,96,100000)})
    selections={n:sorted(v.name for v in choose(views,n,center)) for n in counts}
    del views
    pairs={}
    for n,names in selections.items():
        if n<=12:
            pairs[n]=set(itertools.combinations(names,2))
        else:
            pairs[n]={tuple(sorted((a,names[(i+d)%n]))) for i,a in enumerate(names) for d in [1,2,3]}
    allpairs=sorted(set.union(*pairs.values()))
    txt=out/"pairs.txt";txt.write_text("".join(f"{a} {b}\n" for a,b in allpairs))
    master=out/"master.db"; shared_path=out/"shared.json"
    if not shared_path.exists():
        mask_args=[] if args.scene_features else ["--ImageReader.mask_path",masks]
        status=run("feature_extractor","--database_path",master,"--image_path",imgs,*mask_args,"--ImageReader.camera_model","PINHOLE","--ImageReader.single_camera_per_image",1,"--FeatureExtraction.use_gpu",0,"--FeatureExtraction.num_threads",2,"--FeatureExtraction.max_image_size",800,"--SiftExtraction.max_num_features",1300)
        if status:raise RuntimeError(log)
        with sqlite3.connect(master) as c:
            for name,cid in c.execute("select name,camera_id from images").fetchall():
                c.execute("update cameras set params=?,prior_focal_length=1 where camera_id=?",(np.array(calib[name][2:],np.float64).tobytes(),cid))
        status=run("matches_importer","--database_path",master,"--match_list_path",txt,"--match_type","pairs","--FeatureMatching.use_gpu",0,"--FeatureMatching.num_threads",3,"--SiftMatching.cpu_brute_force_matcher",1)
        if status:raise RuntimeError(log)
        write_json(shared_path,{"timings":timings,"held_out":[r['image'] for r in held],"pair_count":len(allpairs),"center":center.tolist(),"selections":selections})
    for n,names in selections.items():
        work=out/str(n);work.mkdir(exist_ok=True)
        report=work/"result.json"
        if report.exists():continue
        timings.clear();db=work/"database.db"
        if db.exists(): db.unlink()
        with sqlite3.connect(master) as orig, sqlite3.connect(db) as c:orig.backup(c)
        with sqlite3.connect(db) as c:
            ids={name:(i,cid) for name,i,cid in c.execute("select name,image_id,camera_id from images")}
            keep_pairs={min(ids[a][0],ids[b][0])*2147483647+max(ids[a][0],ids[b][0]) for a,b in pairs[n]}
            for table in ("matches","two_view_geometries"):
                c.executemany(f"delete from {table} where pair_id=?",[(i,) for (i,) in c.execute(f"select pair_id from {table}").fetchall() if i not in keep_pairs])
            for name,(i,cid) in ids.items():
                if name in names:continue
                for table in ("keypoints","descriptors","images"):
                    c.execute(f"delete from {table} where image_id=?",(i,))
                c.execute("delete from frames where frame_id in (select frame_id from frame_data where data_id=?)",(i,))
                c.execute("delete from frame_data where data_id=?",(i,))
        known=work/"prior";known.mkdir(exist_ok=True);fixed=work/"fixed";fixed.mkdir(exist_ok=True)
        lines=[];cameras=[]
        for name in names:
            i,cid=ids[name];f=truth[name];q=Rotation.from_matrix(f["R"]).as_quat(scalar_first=True)
            lines.append(" ".join(map(str,[i,*q,*f["t"],cid,name]))+"\n\n")
            cameras.append(f"{cid} PINHOLE "+" ".join(map(str,calib[name]))+"\n")
        (known/"cameras.txt").write_text("".join(cameras));(known/"images.txt").write_text("".join(lines));(known/"points3D.txt").write_text("")
        common=["--database_path",db,"--image_path",imgs,"--Mapper.num_threads",2,"--Mapper.random_seed",9]
        def stats(path):
            tx=work/(path.name+"-txt");tx.mkdir(exist_ok=True)
            if run("model_converter","--input_path",path,"--output_path",tx,"--output_type","TXT"):raise RuntimeError(log)
            return collect_model(tx,truth)
        status=run("point_triangulator",*common,"--input_path",known,"--output_path",fixed,"--Mapper.tri_ignore_two_view_tracks",0)
        fixed_stats=None if status else stats(fixed)
        auto=work/"auto";auto.mkdir(exist_ok=True)
        run("mapper",*common,"--output_path",auto,"--Mapper.ba_refine_focal_length",0,"--Mapper.ba_refine_extra_params",0)
        autos=[stats(p) for p in sorted(auto.iterdir()) if p.is_dir()]
        result={"n":n,"names":names,"held_out":[r["image"] for r in held],"fixed":fixed_stats,"automatic":autos,"db":audit_db(db),"commands":timings}
        write_json(report,result); print(n, result["db"]["verified_pairs"],fixed_stats and fixed_stats["points"],[(d['registered'],d['points']) for d in autos],flush=True)
if __name__=="__main__":main()

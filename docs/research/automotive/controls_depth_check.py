"""Compare independently triangulated points to synthetic optical depth at their observed pixels."""
import json
from pathlib import Path
import numpy as np
from controls_sfm import OUT,write_json


def evaluate(report):
    run=report.parent; root=run.parent
    meta=json.loads((root/"meta.json").read_text())
    txt=next(run.glob("*-fixed-txt"))
    rows=[s for s in (txt/"images.txt").read_text().splitlines() if not s.startswith("#")]
    imgs={}
    for a,b in zip(rows[::2],rows[1::2]):
        s=a.split();name=s[9];pose=meta["frames"][name]; depth=np.load(root/"depth"/(name+".npz"))["depth"]
        obs=np.array(b.split(),float).reshape(-1,3)
        imgs[int(s[0])]=(np.array(pose["R"])[2],pose["t"][2],depth,obs)
    errs=[];points=0
    for row in (txt/"points3D.txt").read_text().splitlines():
        if row.startswith("#") or not row:continue
        fields=row.split();p=np.array(fields[1:4],float);point_err=[]
        for img,k in np.array(fields[8:],int).reshape(-1,2):
            axis,t,d,obs=imgs[img]; x,y=np.floor(obs[k,:2]).astype(int)
            if 0<=x<d.shape[1] and 0<=y<d.shape[0] and d[y,x]>0:
                point_err.append(abs(axis@p+t-d[y,x]))
        if point_err:errs.append(np.median(point_err));points+=1
    output={"evaluated_points":points,"median_abs_depth_m":float(np.median(errs)),"p90_abs_depth_m":float(np.quantile(errs,.9)),"within_5cm":float(np.mean(np.array(errs)<.05)),
        "method":"For each SfM point, median absolute optical-axis error at contributing keypoint pixels vs independently rendered z-buffer. Summaries across points, in source GLB units."}
    write_json(run/"depth-validation.json",output);print(root.name,run.name,output)
if __name__=="__main__":
    for report in OUT.glob("spectral-calibrated*/*/result.json"):evaluate(report)

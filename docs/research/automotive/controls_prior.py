"""Audit historical RGB captures, recover their export camera and rerun calibration."""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from controls_sfm import BASE, OUT, audit_db, execute, write_json


def audit(name):
    source=BASE/"experiments"/name
    dataset=OUT/(name+"-calibrated");images=dataset/"images";images.mkdir(parents=True,exist_ok=True)
    frames={};areas=[];exif_counts=[];modes=set();color_profiles=set()
    reflect=np.diag([-1.,1.,1.])
    for pose in json.loads((source/"capture.json").read_text())["captures"]:
        p=source/"sfm-images"/pose["name"]
        if not p.exists():continue
        with Image.open(p) as im:
            width,height=im.size; modes.add(im.mode);color_profiles.add(bool(im.info.get("icc_profile"))); exif_counts.append(len(im.getexif()))
            areas.append(np.count_nonzero(np.asarray(im.getchannel("A"))>127)/(width*height))
        shutil.copy2(p,images/p.name)
        eye=np.array(pose["eye"]);forward=np.array(pose["target"])-eye;forward/=np.linalg.norm(forward)
        conventional=np.cross(forward,[0,1,0]);conventional/=np.linalg.norm(conventional)
        down=np.cross(forward,conventional)
        R=np.vstack([-conventional,down,forward])@reflect; center=reflect@eye
        assert np.isclose(np.linalg.det(R),1)
        frames[p.name]={"R":R.tolist(),"t":(-R@center).tolist(),"center":center.tolist()}
    focal=height/(2*np.tan(np.deg2rad(45/2)))
    write_json(dataset/"meta.json",{"camera":[width,height,focal,focal,width/2,height/2],"frames":frames,
        "source":str(source.relative_to(BASE)), "axes":"Original Flint take v7 without explicit camera_basis uses leftwards right vector; reflect world X to express it as proper COLMAP camera rotation.","vertical_fov_deg":45})
    d={"source":str(source.relative_to(BASE)), "db":audit_db(source/"database.db"),"rgb_dimensions":[width,height],"mode":sorted(modes),"icc_profiles_present":sorted(color_profiles),
        "number_with_exif":sum(n>0 for n in exif_counts),"foreground_fraction_min_median_max":list(map(float,np.quantile(areas,[0,.5,1]))),
        "calibrated_pinhole_focal":focal,"existing_solution_text":(source/"sparse-text/cameras.txt").read_text().splitlines()[-1],"previous_report":str((source/"sfm-report.json").relative_to(BASE))}
    write_json(dataset/"legacy-audit.json",d)
    print(name,execute(dataset)["automatic"],flush=True)
if __name__=="__main__":
    for name in ("spectral-synthetic","car-concept-synthetic"):audit(name)

"""D without ARKit intrinsics OR extrinsics. Reverify the original descriptor matches."""
import argparse
import json
import sqlite3
import subprocess
import time
from pathlib import Path
import numpy as np
from controls_sfm import BASE, OUT, audit_db, collect_model, write_json


def main():
    cli=argparse.ArgumentParser();cli.add_argument("parent",type=Path);a=cli.parse_args();a.parent=a.parent.resolve()
    captures=json.loads((BASE/"experiments/capture-honda/cameras.json").read_text())
    truth={Path(r["image"]).name:{"center":np.array(r['c2w'])[:3,3]} for r in captures}
    for record in sorted(a.parent.glob("*/result.json"),key=lambda p:int(p.parent.name)):
        source=record.parent; out=source/"blind";out.mkdir(exist_ok=True);report=out/"result.json"
        if report.exists():continue
        db=out/"database.db"
        if db.exists():db.unlink()
        with sqlite3.connect(source/"database.db") as orig, sqlite3.connect(db) as c:orig.backup(c)
        with sqlite3.connect(db) as c:
            w,h=c.execute("select width,height from cameras limit 1").fetchone()
            c.execute('delete from two_view_geometries')
            c.execute('delete from pose_priors')
            c.execute('update images set camera_id=1');c.execute('update frames set rig_id=1');c.execute("update frame_data set sensor_id=1")
            c.execute('delete from rig_sensors');c.execute('delete from rigs where rig_id<>1')
            c.execute('delete from cameras where camera_id<>1')
            # COLMAP SIMPLE_RADIAL (f,cx,cy,k); optimize shared focal length & distortion.
            c.execute('update cameras set model=2, params=?,prior_focal_length=0',(np.array([1.2*max(w,h),w/2,h/2,0],np.float64).tobytes(),))
        logs=[]
        def run(*arguments):
            cmd=['colmap',*map(str,arguments)]; start=time.perf_counter()
            with (out/"pipeline.log").open('a') as f:
                f.write(' '.join(cmd)+'\n');f.flush();s=subprocess.run(cmd,stdout=f,stderr=f).returncode
            logs.append({'command':cmd,'seconds':round(time.perf_counter()-start,2),'status':s})
            return s
        if run('geometric_verifier','--database_path',db,'--num_threads',2):raise RuntimeError(out)
        model=out/'sparse';model.mkdir(exist_ok=True)
        run('mapper','--database_path',db,'--image_path',a.parent/'images','--output_path',model,'--Mapper.num_threads',2,'--Mapper.random_seed',9)
        stats=[]
        for path in sorted(model.iterdir()):
            txt=out/(path.name+"-txt");txt.mkdir(exist_ok=True)
            if run("model_converter","--input_path",path,"--output_path",txt,"--output_type","TXT"):raise RuntimeError(out)
            stats.append(collect_model(txt,truth))
        write_json(report,{'input':str(record.relative_to(BASE)),'n':int(source.name),'db':audit_db(db),'automatic':stats,'commands':logs})
        print(source.name,[(d['registered'],d['points']) for d in stats],flush=True)

if __name__=='__main__':main()

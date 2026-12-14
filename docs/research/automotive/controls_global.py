"""Controlled comparison of incremental and global cameras on identical RGB scene matches."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from controls_sfm import BASE,collect_model,write_json

def main():
    cli=argparse.ArgumentParser();cli.add_argument('database',type=Path);args=cli.parse_args()
    db=args.database.resolve();root=db.parent
    while not (root/"shared.json").exists() and root!=root.parent:root=root.parent
    if not (root/"shared.json").exists():raise ValueError("Missing shared feature extraction")
    out=db.parent/'global';out.mkdir(exist_ok=True)
    report=out/'result.json'
    if report.exists():return
    raw=BASE/'experiments/capture-honda/cameras.json'
    truth={Path(r['image']).name:{'center':[row[3] for row in r['c2w'][:3]]} for r in json.loads(raw.read_text())}
    cmd=['colmap','global_mapper','--database_path',str(db),'--image_path',str(root/'images'),'--output_path',str(out),'--GlobalMapper.num_threads','2','--GlobalMapper.random_seed','9']
    start=time.perf_counter()
    with (out/'pipeline.log').open('w') as f:code=subprocess.run(cmd,stdout=f,stderr=f).returncode
    results=[]
    for p in out.glob('*/images.bin'):
        txt=out/(p.parent.name+'-txt');txt.mkdir(exist_ok=True)
        subprocess.run(['colmap','model_converter','--input_path',str(p.parent),'--output_path',str(txt),'--output_type','TXT'],check=True)
        results.append(collect_model(txt,truth))
    write_json(report,{'database':str(db.relative_to(BASE)),'command':cmd,'status':code,'seconds':time.perf_counter()-start,'automatic':results})
    print([(d['registered'],d['points'],d.get('sim3_center_rmse')) for d in results])
if __name__=='__main__':main()

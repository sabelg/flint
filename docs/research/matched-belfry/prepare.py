"""Prepare a self-contained browser benchmark from a pinned local Three.js package."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def prepare(three,output):
    version=json.loads((three/'package.json').read_text())['version']
    if version!='0.187.0':raise ValueError('The matched fixture was verified with three@0.187.0')
    output.mkdir(parents=True,exist_ok=True)
    subprocess.run(['bash','tools/flint.sh','sketch',str(HERE/'main.mojo'),'--release','--web','--out',str(output/'flint.html')],cwd=ROOT,check=True)
    for name in ['three.html','index.html','compare.mjs']:shutil.copyfile(HERE/name,output/name)
    for name in ['LICENSE','build/three.module.js','build/three.core.js','examples/jsm/loaders/GLTFLoader.js',
                 'examples/jsm/utils/BufferGeometryUtils.js','examples/jsm/utils/SkeletonUtils.js']:
        target=output/'three'/name
        if target.exists() and target.samefile(three/name):raise ValueError('Use an output directory separate from the installed package')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(three/name,target)
    shutil.copyfile(ROOT/'examples/sketches/maroon_glade/crossing/belfry.glb',output/'belfry.glb')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--three',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'build/art-gallery/renderer-lab')
    a=p.parse_args();prepare(a.three.resolve(),a.out.resolve())

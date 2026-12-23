"""Fit all supplied calibrated views after validation. No held-out scores exist for this fit."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh
from surface import View, carve, choose, estimate_center, texture

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('cameras',type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--reference', type=Path)
a=p.parse_args()
frames=[View(a.cameras.parent,r) for r in json.loads(a.cameras.read_text())]
a.destination.mkdir(parents=True,exist_ok=True)
start=time.perf_counter()
center=estimate_center(frames)
rough=carve(frames,center-3.5,center+3.5,.13)
surface=carve(frames,rough.bounds[0]-.18,rough.bounds[1]+.18,.035)
texture(surface,choose(frames,24,center),a.destination/'photo.glb')
report=dict(training=[v.name for v in frames],held_out=[],triangles=len(surface.faces),
            seconds=time.perf_counter()-start,bytes=(a.destination/'photo.glb').stat().st_size)
if a.reference:
    reference=trimesh.load(a.reference,force='mesh',process=False)
    sample=lambda m:trimesh.sample.sample_surface(m,150000,seed=42)[0]
    d=cKDTree(sample(surface)).query(sample(reference))[0]
    report.update(median_ref_to_surface_cm=100*float(np.median(d)),ref_within_5cm=float(np.mean(d<=.05)))
(a.destination/'metrics.json').write_text(json.dumps(report,indent=2))
print(len(frames),{k:v for k,v in report.items() if k!='training'})

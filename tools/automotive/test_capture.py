"""Offline regression for camera conventions, supplied masks, held-out split and GLB export."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import trimesh

from prepare import prepare
from export_geometry import align_glb
from gaussian import export


class CaptureTests(unittest.TestCase):
    def test_calibrated_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, masks, prepared = [root / name for name in ('raw','masks','prepared')]
            raw.mkdir()
            masks.mkdir()
            k = np.array([[85.,0.,48.],[0.,85.,36.],[0.,0.,1.]])
            corners = np.asarray(list(product([-1.,1.],[-.5,.5],[-.65,.65])))
            for i,angle in enumerate(np.arange(12)*np.pi/6):
                eye = np.array([4*np.sin(angle), 1.1, 4*np.cos(angle)])
                forward = -eye/np.linalg.norm(eye)
                right = np.cross(forward,[0.,1.,0.])
                right /= np.linalg.norm(right)
                pose = np.eye(4)
                pose[:3,:3] = np.stack([right,np.cross(forward,right),forward],axis=1)
                pose[:3,3] = eye
                xy = (corners-eye) @ pose[:3,:3] @ k.T
                polygon = cv2.convexHull(np.rint(xy[:,:2]/xy[:,2:]).astype('int32'))
                mask = np.zeros((72,96),'uint8')
                cv2.fillConvexPoly(mask,polygon,255)
                name = f'frame_{i:03}'
                Image.fromarray(mask).save(masks/(name+'.png'))
                Image.fromarray(np.dstack([mask//2,mask//3,mask])).save(raw/(name+'.jpg'))
                metadata = dict(intrinsics=k.tolist(),cameraPoseARFrame=(pose@np.diag([1,-1,-1,1])).tolist())
                (raw/(name+'.json')).write_text(json.dumps(metadata))
            prepare(raw,prepared,96,masks)
            cmd = [sys.executable,str(Path(__file__).with_name('process.py')),str(prepared/'cameras.json'),
                   '--id','regression','--credit','Generated fixture','--license','CC0-1.0',
                   '--work',str(root/'work'),'--export-root',str(root/'web'),'--views','8']
            subprocess.run(cmd,check=True,capture_output=True)
            collection, = (root/'web').rglob('collection.json')
            asset = collection.with_name('photo.glb')
            info = json.loads(collection.read_text())
            self.assertEqual(len(info['validation']['held_out']),1)
            self.assertGreater(info['validation']['mask_iou'],.7)
            self.assertEqual(info['model_sha256'],hashlib.sha256(asset.read_bytes()).hexdigest())
            mesh = trimesh.load_scene(asset).to_geometry()
            self.assertGreater(len(mesh.faces),200)
            self.assertIsNotNone(mesh.visual.material.baseColorTexture)
            matrix=np.eye(4)
            matrix[0,3]=2
            aligned=root/'aligned.glb'
            align_glb(asset,matrix,aligned)
            np.testing.assert_allclose(trimesh.load_scene(aligned).bounds,mesh.bounds+[2,0,0],atol=1e-4)
            marker, = (root/'work').rglob('metrics.json')
            stamp = marker.stat().st_mtime_ns
            subprocess.run(cmd,check=True,capture_output=True)
            self.assertEqual(stamp,marker.stat().st_mtime_ns)

    def test_gaussian_record(self):
        from plyfile import PlyElement, PlyData
        fields=['x','y','z','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2','opacity']
        data=np.zeros(3,dtype=[(field,'<f4') for field in fields])
        data['x']=[1,2,3]
        data['rot_0']=1
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.ply'
            PlyData([PlyElement.describe(data,'vertex')]).write(str(path))
            out=path.with_suffix('.splat')
            export(path,out)
            records=np.frombuffer(out.read_bytes(),dtype='u1').reshape(3,32)
            self.assertEqual(records[0,24:].tolist(),[128,128,128,128,255,128,128,128])
            np.testing.assert_array_equal(records[:,:24].copy().view('<f4')[:,0],data['x'])


if __name__=='__main__':
    unittest.main()

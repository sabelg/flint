"""Recover local camera movements from matching features on each reconstructed surface."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

TIMES = {"reach": 0, "raft": 20, "cormorant": 98, "rain": 79}
SIZE = (1200, 504)


def features(detector, image):
    points, descriptors = detector.detectAndCompute(cv.resize(image, SIZE), None)
    return np.float32([p.pt for p in points]), descriptors


def track(video, roots, shot, stamp):
    with np.load(roots / shot / "geometry.npz") as geometry:
        z = geometry["depth_m"]
        k = geometry["K_normalized"] * np.array([[SIZE[0]], [SIZE[1]], [1]])
    detector = cv.SIFT_create(nfeatures=3500, contrastThreshold=.015)
    matcher = cv.BFMatcher()
    def capture(t):
        video.set(cv.CAP_PROP_POS_MSEC, t*1000)
        ok, im = video.read()
        if not ok: raise ValueError(f"No frame at {t}")
        return cv.cvtColor(im[72:1146], cv.COLOR_BGR2GRAY)
    raw, base = features(detector,capture(stamp))
    uv = raw/np.array(SIZE)
    depth = z[(uv[:,1]*z.shape[0]).astype(int), (uv[:,0]*z.shape[1]).astype(int)]
    points = np.column_stack([(raw[:,0]-k[0,2])/k[0,0], (raw[:,1]-k[1,2])/k[1,1], np.ones(len(raw))])*depth[:,None]
    frames=[]
    for dt in np.arange(0,3.001,.125):
        pix, desc = features(detector,capture(stamp+dt))
        pairs=matcher.knnMatch(base,desc,k=2)
        pairs=[p for p,q in pairs if p.distance<.74*q.distance and np.isfinite(points[p.queryIdx]).all()]
        if len(pairs)<35: break
        x=np.float64([points[p.queryIdx] for p in pairs])
        y=np.float64([pix[p.trainIdx] for p in pairs])
        train=np.arange(len(x))%4!=0
        ok,r,t,ins=cv.solvePnPRansac(x[train],y[train],k,None,iterationsCount=700,reprojectionError=3,flags=cv.SOLVEPNP_EPNP)
        if not ok or len(ins)<25: break
        ref, _=cv.projectPoints(x[~train],r,t,k,None)
        residual=np.linalg.norm(ref[:,0,:]-y[~train],axis=1)
        if np.mean(residual<4)<.32: break
        # Cap travel at the point where newly exposed surfaces leave the reconstruction.
        displacement=float(np.linalg.norm(t)/np.nanmedian(depth))
        if np.linalg.norm(r)>.13 or displacement>.17: break
        frames.append(dict(t=round(float(dt),3),r=r.ravel().tolist(),p=t.ravel().tolist(),
                           support=int(len(ins)),holdoutWithin4px=float(np.mean(residual<4)),
                           holdoutMedianPx=float(np.median(residual))))
    return frames


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("inputs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    cv.setNumThreads(3)
    cv.setRNGSeed(53)
    vid=cv.VideoCapture(str(args.video))
    tracks={n:track(vid,args.inputs,n,t) for n,t in TIMES.items()}
    vid.release()
    args.output.write_text(json.dumps(tracks,separators=(",",":"))+"\n")
    for n,s in tracks.items():print(n,len(s),s[-1] if s else None)

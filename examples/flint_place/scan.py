"""The City's laser scan of 2024 as height maps of 25 cm, one per tile: python scan.py PLACE -> PLACE/scan/NAME.npz (h: top of roofs in cm above low, 0 nothing; g: ground; k: how much of the cell is building)"""
import sys, os, glob, json, numpy as np, las
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); low = json.load(open(f'{P}/web/world.json'))['low']; G = .25; os.makedirs(f'{P}/scan', exist_ok=True)
for f in sorted(glob.glob(f'{P}/raw/las/*.las')):
    o = f'{P}/scan/{os.path.basename(f)[:-4]}.npz'
    if os.path.exists(o): continue
    x, z, y, c, r, q, i = las.points(f, C); x0, z0 = np.floor(x.min()), np.floor(z.min()); N = int(np.ceil((z.max() - z0) / G)) + 1, int(np.ceil((x.max() - x0) / G)) + 1; ix = ((x - x0) / G).astype('i4'); iz = ((z - z0) / G).astype('i4'); cm = np.clip((y - low) * 100, 1, 65000)
    def top(m): a = np.zeros(N[0] * N[1], 'f4'); np.maximum.at(a, iz[m].astype('i8') * N[1] + ix[m], cm[m].astype('f4')); return a.reshape(N).astype('u2')
    b = np.bincount(iz[c == 6].astype('i8') * N[1] + ix[c == 6], minlength=N[0] * N[1]).reshape(N); np.savez_compressed(o, h=top((c == 6) | ((c == 1) & (r == 1))), b=top(c == 6), g=top(c == 2), k=np.minimum(b, 255).astype('u1'), o=[x0, z0]); print(o, N, 'building points', int((c == 6).sum()))

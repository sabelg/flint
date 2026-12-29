"""The camera path for the bicycle ride: bike.bin (one view every 22.5 cm), bike.json (what the player needs), bikemeter.bin (every 25th view)."""
import os, struct, json, numpy as np
from scipy import ndimage as nd
T = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'); z = np.load(T + 'ride.npz'); C, side = z['C'], z['side']; STEP = .225; s = np.arange(22., 270., STEP); q = s / .5; g = lambda A: np.stack([np.interp(q, np.arange(len(A)), A[:, k]) for k in range(3)], 1)
fine = np.arange(0, 330, .05); F = np.stack([np.interp(fine / .5, np.arange(len(C)), C[:, k]) for k in range(3)], 1); F = nd.gaussian_filter1d(F, 1.8 / .05, axis=0, mode='nearest'); at = lambda d: np.stack([np.interp(s + d, fine, F[:, k]) for k in range(3)], 1); off = g(side) * .30
eye = at(0) + off + [0, 1.56, 0]; aim = at(13.) + off * .4 + [0, .62, 0]; f = aim - eye; yaw = np.unwrap(np.arctan2(f[:, 0], -f[:, 2])); pitch = np.arcsin(f[:, 1] / np.linalg.norm(f, axis=1)); pitch = nd.gaussian_filter1d(pitch, 8); d = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], 1); aim = eye + d * 10
v = open(T + 'views.bin', 'rb').read(); FOV = 52.


def save(name, idx):
    b = v[:24] + struct.pack('<I', len(idx))
    for i in idx: e, a = eye[i], aim[i]; r = (e[0], e[1], -e[2], a[0], a[1], -a[2]); b += struct.pack('<15f', *r, FOV, 9., 0., *r)
    open(T + name, 'wb').write(b)


save('bike.bin', range(len(s))); save('bikemeter.bin', range(0, len(s), 25)); curv = nd.gaussian_filter1d(np.gradient(yaw, STEP), 6); slope = nd.gaussian_filter1d(np.gradient(eye[:, 1], STEP), 6)
json.dump(dict(step=STEP, fov=FOV, n=len(s), yaw=[round(float(x), 4) for x in yaw], curv=[round(float(x), 5) for x in curv], slope=[round(float(x), 4) for x in slope]), open(T + 'bike.json', 'w')); print(len(s), 'views, yaw range', np.degrees([yaw.min(), yaw.max()]).round(), 'max bend', np.abs(curv).max().round(3), 'pitch', np.degrees([pitch.min(), pitch.max()]).round(1))

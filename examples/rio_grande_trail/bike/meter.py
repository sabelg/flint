import numpy as np, struct, sys
sys.path.insert(0, '.'); import grade as g
from scipy.ndimage import gaussian_filter1d as gf
v = open('bikemeter.bin', 'rb').read(); n = struct.unpack_from('<I', v, 24)[0]; m = np.array([g.meter(*g.load(f'out/shot-{i}.f32', 640, 360)) for i in range(n)]); print(m.round(2)); e = gf(np.log(m), 1.6, mode='nearest'); ev = np.exp(np.interp(np.arange(1103), np.arange(n) * 25, e)); ev = np.clip(2.15 * (ev / 2.15) ** .75, 1.7, 2.7); np.save('bike_ev.npy', ev); print(ev[::100].round(2))

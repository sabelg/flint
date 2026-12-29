"""Develop film frames as they arrive. python film.py W H N [ev.npy]"""
import sys, os, time, struct
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
import grade as g
W, H, N = map(int, sys.argv[1:4]); EV = np.load(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != '-' else None; START = int(sys.argv[5]) if len(sys.argv) > 5 else 0
v = open(g.GP + 'film.bin', 'rb').read(); az, el, st, *tone, n = struct.unpack_from('<6fI', v, 0); a, e = np.radians(az), np.radians(el); SD = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def one(i):
    f = g.GP + f'out/shot-{i}.f32'; t = 0
    while not (os.path.exists(f) and os.path.getsize(f) == W * H * 16):
        time.sleep(1); t += 1
        if t > 7200: return i, 0.
    time.sleep(.2); im, z = g.load(f, W, H); m = g.meter(im, z); c = struct.unpack_from('<9f', v, 28 + 60 * i); o = g.develop(im, z, (c[:3], c[3:6], c[6]), np.array(tone) * st, SD, float(EV[i]) if EV is not None else 2.2, seed=i, grain=.8); cv2.imwrite(g.GP + f'frames/{i:04d}.png', o[..., ::-1], [16, 1]); os.remove(f); return i, m


if __name__ == '__main__':
    os.makedirs(g.GP + 'frames', exist_ok=True); [os.remove(g.GP + 'frames/' + f) for f in os.listdir(g.GP + 'frames')]; ms = np.zeros(START + N)
    with ProcessPoolExecutor(5) as ex:
        for i, m in ex.map(one, range(START, START + N)): ms[i] = m
    np.save('meter.npy', ms); print('finished', ms.min(), ms.max())

"""Develop ride frames as they arrive: color and nearness, for the player. python frames.py W H FIRST LAST"""
import sys, os, time, struct
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
T = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'); D = os.environ.get('SRC', 'bikeframes'); sys.path.insert(0, T); import grade as g
W, H, A, B = map(int, sys.argv[1:5]); v = open(T + os.environ.get('RIDE', 'bike.bin'), 'rb').read(); az, el, st, *tone, n = struct.unpack_from('<6fI', v, 0); a, e = np.radians(az), np.radians(el); SD = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); EV = np.load(T + os.environ.get('EV', 'bike_ev.npy'))


def one(i):
    cv2.setNumThreads(2); f = T + f'out/shot-{i}.f32'; t = 0; o_ = T + f'{D}/{i:04d}'
    if os.path.exists(o_ + '.png'): return i
    while not (os.path.exists(f) and os.path.getsize(f) == W * H * 16):
        time.sleep(1); t += 1
        if t > 30000: return i
    time.sleep(.2); im, z = g.load(f, W, H); c = struct.unpack_from('<9f', v, 28 + 60 * i); o = g.develop(im, z, (c[:3], c[3:6], c[6]), np.array(tone) * st, SD, float(EV[i]), seed=i, grain=0., vig=0.); q = np.sqrt(np.clip(.8 / np.maximum(z, .8), 0, 1)); q = cv2.dilate(np.uint8(q * 255 + .5), np.ones((3, 3), 'u1')); q = cv2.GaussianBlur(cv2.resize(q, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (0, 0), .8); cv2.imwrite(o_ + '_z.png', q); cv2.imwrite(o_ + '.png', o[..., ::-1], [16, 1]); os.remove(f); return i


if __name__ == '__main__':
    os.makedirs(T + D, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for i in ex.map(one, range(A, B)): pass
    print('finished')

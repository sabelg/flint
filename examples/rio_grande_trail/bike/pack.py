"""One picture per ride frame for the player: colour, nearness, what lies behind the near things and its nearness, frame number.
python pack.py FIRST LAST [N] -> look/bike/ride-FIRST.tar   (N: how many frames exist, for looking ahead)"""
import numpy as np, cv2, sys, os, tarfile, io
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'bike'); import hidden as hd
A, B = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else B; O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'look/bike/'); SRC = os.environ.get('SRC', 'bikeframes'); W = 1280 if len(sys.argv) < 5 else int(sys.argv[4]); K = W / 1280; _c = {}


def load(j):
    if j not in _c:
        if len(_c) > 45: _c.pop(next(iter(_c)))
        _c[j] = cv2.resize(cv2.imread(f'{SRC}/{j:04d}.png'), (W // 2, int(360 * K)), interpolation=cv2.INTER_AREA).astype('f4'), cv2.resize(cv2.imread(f'{SRC}/{j:04d}_z.png', 0), (W // 2, int(360 * K)), interpolation=cv2.INTER_AREA).astype('f4') / 255
    return _c[j]


def one(i):
    cv2.setNumThreads(1); s = lambda v: int(round(v * K)); a = np.zeros((s(1264), W, 3), 'u1'); c, q = load(i); a[:s(720)] = cv2.imread(f'{SRC}/{i:04d}.png'); a[s(720):s(1080), :W // 2] = np.uint8(q * 255 + .5)[..., None]; h, o, b = hd.hidden(i, c, q, load, N, W // 2, s(360)); f, qb, _ = hd.fill(h, o, b, c, q); a[s(720):s(1080), W // 2:] = f; a[s(1080):s(1260), :s(320)] = np.uint8(np.clip(cv2.resize(qb.astype('f4'), (s(320), s(180)), interpolation=cv2.INTER_AREA), 0, 1) * 255 + .5)[..., None]
    for k in range(12): a[s(1084):s(1140), s(340 + 64 * k):s(340 + 64 * k + 56)] = 255 * (i >> k & 1)
    return i, cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111])[1].tobytes()


if __name__ == '__main__':
    with tarfile.open(O + f'ride-{A:04d}.tar.part', 'w') as t, ProcessPoolExecutor(6) as ex:
        for i, b in ex.map(one, range(A, B), chunksize=8): h = tarfile.TarInfo(f'{i:04d}.jpg'); h.size = len(b); t.addfile(h, io.BytesIO(b))
    os.rename(O + f'ride-{A:04d}.tar.part', O + f'ride-{A:04d}.tar'); print(os.path.getsize(O + f'ride-{A:04d}.tar') / 1e6, 'MB')

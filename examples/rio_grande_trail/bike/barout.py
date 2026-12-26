"""Cut the handlebar pictures out of their background and pack them: bars.png (4096 wide, 2 columns)"""
import numpy as np, cv2, struct, sys, json
sys.path.insert(0, '.'); import grade as g
from concurrent.futures import ThreadPoolExecutor
W, H, N = 2560, 1440, 23; v = open('bar.view', 'rb').read(); az, el, st, *tone, n = struct.unpack_from('<6fI', v, 0); a, e = np.radians(az), np.radians(el); SD = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); c = struct.unpack_from('<9f', v, 28)
Y0 = 1080; CW, CH, COLS, ROWS = 2040, round((H - Y0) * 2040 / W), 2, 12


def one(k):
    r = np.fromfile(f'bar/o{k:02d}/shot-0.f32', '<f4').reshape(H, W, 4); d = r[..., 3]; bg = d[100, 100]; z = np.clip(d, 0, .9999); al = np.clip((bg - d) / (bg - .0030), 0, 1); al = np.where(al > .992, 1, al); al = np.where(al < .012, 0, al)
    im = r[..., :3]; B = im[H - 30, 4] if al[H - 30, 4] == 0 else im[900, 4]; fg = np.maximum(im - (1 - al[..., None]) * B, 0) / np.maximum(al, .08)[..., None]
    o = g.develop(fg, np.full((H, W), .6), (c[:3], c[3:6], c[6]), np.array(tone) * st, SD, 2.1, grain=0., vig=0., bloom=0., haze=0.).astype('f4') / 255; p = np.dstack([o[..., ::-1] * al[..., None], al])[Y0:]; q = cv2.resize(p, (CW, CH), interpolation=cv2.INTER_AREA); return k, q, np.where(al.max(1) > 0)[0].min()


A = np.zeros((ROWS * (CH + 4), COLS * (CW + 8), 4), 'f4')
with ThreadPoolExecutor(3) as ex:
    for k, q, y in ex.map(one, range(N)):
        cy, cx = k // COLS * (CH + 4) + 2, k % COLS * (CW + 8) + 4; A[cy:cy + CH, cx:cx + CW] = q; print(k, y, end=' ')
al = A[..., 3:]; S = np.dstack([A[..., :3] / np.maximum(al, 1e-3), al]); cv2.imwrite('bar/bars.png', np.uint8(np.clip(S, 0, 1) * 255 + .5)); cv2.imwrite('look/bike/bars.png', np.uint8(np.clip(S, 0, 1) * 255 + .5)); json.dump(dict(w=A.shape[1], h=A.shape[0], cw=CW, ch=CH, cols=COLS, rows=ROWS, n=N, high=(H - Y0) / H, max=22), open('look/bike/bars.json', 'w')); print(A.shape)

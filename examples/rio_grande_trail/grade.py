"""Turn a raw frame into a photograph: air, lens, film. python grade.py N [exposure] -> look/N.jpg"""
import sys, json
import numpy as np, cv2
GP = (os.path.dirname(os.path.abspath(__file__)) + '/')
lin2 = lambda y: np.clip(y, 0, 1) ** (1 / 2.2)


def load(path, w, h): a = np.fromfile(path, '<f4').reshape(h, w, 4); return a[..., :3].copy(), 300 * a[..., 3] / np.maximum(1 - a[..., 3], 1e-5)


def rays(cam, w, h):
    e, t, fv = np.array(cam[0], 'f8'), np.array(cam[1], 'f8'), cam[2]; f = t - e; f /= np.linalg.norm(f); s = np.cross(f, [0, 1, 0]); s /= np.linalg.norm(s); u = np.cross(s, f); k = np.tan(np.radians(fv) / 2); x = (np.arange(w) + .5) / w * 2 - 1; y = 1 - (np.arange(h) + .5) / h * 2; X, Y = np.meshgrid(x * k * w / h, y * k); d = f + X[..., None] * s + Y[..., None] * u; return d / np.linalg.norm(d, axis=-1, keepdims=True), (f, s, u, k)


def curve(x):
    """Filmic response: soft toe, long shoulder (Hable-like fit, white at 9)."""
    a, b, c, d, e, f = .22, .30, .10, .26, .012, .30; g = lambda v: (v * (a * v + c * b) + d * e) / (v * (a * v + b) + d * f) - e / f; return g(x) / g(9.)


def develop(im, z, cam, sun, sund, ev=1., haze=1., seed=0, grain=1., bloom=1., sat=1.06, vig=1.):
    h, w = im.shape[:2]; D, (f, s, u, k) = rays(cam, w, h); cs = np.clip(D @ sund, -1, 1); sky = z > 6e4; zz = np.minimum(z, 3e4)
    # air between: blue scatter everywhere, warm glow towards the sun
    beta = np.array([1.0, 1.55, 2.5]) * 1.15e-5 * haze + 2.6e-5 * haze; T = np.exp(-zz[..., None] * beta); ph = .06 + .35 * np.exp(-(1 - cs) * 5.5) + .5 * np.exp(-(1 - cs) * 30); air = (np.array([.42, .60, .88]) * .42 + ph[..., None] * sun * .22); im = np.where(sky[..., None], im, im * T + air * (1 - T))
    mist = 1 - np.exp(-np.minimum(zz, 260) * 0.75e-4 * haze); im = im * (1 - mist[..., None] * .55) + mist[..., None] * .55 * ph[..., None] * sun * .55  # valley air, lit by the low sun
    im = np.nan_to_num(np.maximum(im, 0)) * ev
    # lens: glow around bright things, light falls off to the corners
    b = np.minimum(im, 14).astype('f4'); g = sum(cv2.GaussianBlur(b, (0, 0), w * q) * v for q, v in ((.0025, .45), (.010, .30), (.035, .17), (.09, .08))); im = im * (1 - .075 * bloom) + g * .075 * bloom
    if f @ sund > .2:  # veil from a sun just outside or inside the frame
        c = np.array([sund @ s, sund @ u]) / max(sund @ f, 1e-3) / k; X, Y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2); q = np.hypot(X * w / h - c[0], Y - c[1]); im += (.016 * np.exp(-q * .9) * sun * ev * bloom)[..., None] if np.ndim(sun) == 0 else (.006 * bloom * ev * np.exp(-q * 1.1))[..., None] * sun
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h)); im *= (1 - .20 * vig * np.clip((X ** 2 + (Y * h / w) ** 2), 0, 1.4) ** 1.3)[..., None]
    # film: response in a slightly mixed space so that bright yellows stay yellow, then a warm/cool split
    M = np.array([[.90, .08, .02], [.05, .90, .05], [.02, .08, .90]]); y = curve(np.maximum(im @ M.T, 0) * 1.75); y = np.clip(y @ np.linalg.inv(M).T, 0, 1); l = y @ [.2126, .7152, .0722]; y = l[..., None] + (y - l[..., None]) * sat; y = y * (1 + np.array([.030, .004, -.035]) * np.clip(l * 1.6 - .3, 0, 1)[..., None]) + np.array([-.0015, .001, .0045]) * np.clip(1 - l * 3, 0, 1)[..., None]; o = lin2(y); o = np.clip((o - .018) / .982, 0, 1); k_ = 5.2; q_ = lambda v: 1 / (1 + np.exp(-k_ * (v - .46))); s_ = (q_(o) - q_(0)) / (q_(1) - q_(0)); o = o * .45 + s_ * .55
    r = np.random.default_rng(seed); n = cv2.GaussianBlur(r.normal(size=(h, w, 3)).astype('f4'), (0, 0), .7 * w / 1920 + .25); n = n * .35 + n.mean(-1, keepdims=True) * .65; o += n / n.std() * .0055 * grain * (1 - .6 * np.abs(o * 2 - 1)); return np.uint8(np.clip(o, 0, 1) * 255 + .5)


def meter(im, z, key=.108):
    l = im @ [.2126, .7152, .0722]; l = l[int(len(l) * .15):]; e = key / np.exp(np.log(np.maximum(l, 1e-3)).mean()); return float(min(2.05 * (e / 2.05) ** .55, 1.15 / max(np.percentile(l, 93), .05) * 2.2))


if __name__ == '__main__':
    import struct; import os; v = open(os.environ.get('VIEWS', GP + 'views.bin'), 'rb').read(); az, el, st, *tone, n = struct.unpack_from('<6fI', v, 0); a, e = np.radians(az), np.radians(el); sund = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); w, h = int(sys.argv[1]), int(sys.argv[2])
    for i in sys.argv[3].split(','):
        c = struct.unpack_from('<9f', v, 28 + 60 * int(i)); im, z = load(GP + f'out/shot-{i}.f32', w, h); ev = meter(im, z) * float(sys.argv[4] if len(sys.argv) > 4 else 1); print(i, 'ev', round(ev, 3), 'median distance', np.median(z)); o = develop(im, z, (c[:3], c[3:6], c[6]), np.array(tone) * st, sund, ev); cv2.imwrite(f'look/ride-{i}.jpg', o[..., ::-1], [1, 93])

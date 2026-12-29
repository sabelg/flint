"""A clear high-altitude sky from first principles: Rayleigh, haze and ozone, one bounce plus a soft second one."""
import numpy as np, cv2
from scipy import ndimage as nd
RG, RT = 6360e3, 6440e3; BR = np.array([5.8e-6, 13.5e-6, 33.1e-6]); OZ = np.array([.65e-6, 1.88e-6, .085e-6])


def depth(h, mu, haze):
    """Optical depth to the top of the air from height h along direction cosine mu."""
    r = RG + h; b = r * mu; L = -b + np.sqrt(np.maximum(b * b - r * r + RT * RT, 0)); t = (np.arange(24) + .5) / 24; t2 = t ** 2; dt = 2 * t / 24
    q = L[..., None] * t2; hh = np.maximum(np.sqrt(r[..., None] ** 2 + q * q + 2 * r[..., None] * mu[..., None] * q) - RG, 0); w = L[..., None] * dt; f = lambda H: (np.exp(-hh / H) * w).sum(-1); oz = (np.maximum(0, 1 - np.abs(hh - 25e3) / 15e3) * w).sum(-1)
    return f(8e3)[..., None] * BR + f(1.2e3)[..., None] * haze * 1.1 + oz[..., None] * OZ


def air(dirs, sun, haze=3e-6, h0=2400., g=.78):
    """Radiance per unit sunlight above the air, for unit directions (y up)."""
    sh = dirs.shape[:-1]; d = dirs.reshape(-1, 3); mu = np.maximum(d[:, 1], .004); nu = d @ sun; r = RG + h0; b = r * mu; L = -b + np.sqrt(b * b - r * r + RT * RT); n = 28; t = (np.arange(n) + .5) / n; out = np.zeros((len(d), 3)); tau = np.zeros((len(d), 3))
    PR = 3 / (16 * np.pi) * (1 + nu ** 2); PM = 3 / (8 * np.pi) * (1 - g * g) * (1 + nu ** 2) / ((2 + g * g) * (1 + g * g - 2 * g * nu) ** 1.5)
    for i in range(n):
        s = L * t[i] ** 2; w = L * 2 * t[i] / n; rr = np.sqrt(r * r + s * s + 2 * r * mu * s); h = rr - RG; ms = np.clip((r * sun[1] + s * nu) / rr, .001, 1); a, m = np.exp(-h / 8e3)[:, None] * BR, (np.exp(-h / 1.2e3) * haze)[:, None]; oz = np.maximum(0, 1 - np.abs(h - 25e3) / 15e3)[:, None] * OZ; e = (a + m * 1.1 + oz) * w[:, None]; T = np.exp(-tau - e / 2 - depth(h, ms, haze)); out += T * (a * PR[:, None] + m * PM[:, None]) * w[:, None]
        out += np.exp(-tau - e / 2) * np.exp(-depth(h, np.full_like(ms, max(sun[1], .15)), haze) * .6) * (a + m) * w[:, None] * .055; tau += e  # light scattered before
    return out.reshape(*sh, 3)


def make(out, az, el, haze=3e-6, strength=6., cirrus=.0, W=2048, sign=1, off=0.):
    """Equirectangular sky. Returns the sun's colour and strength at the ground, in the same units."""
    ce = np.cos(np.radians(el)); sun = np.array([np.sin(np.radians(az)) * ce, np.sin(np.radians(el)), np.cos(np.radians(az)) * ce]); w, h = 256, 128; u = (np.arange(w) + .5) / w; v = (np.arange(h) + .5) / h * np.pi / 2
    th = (u - .5) * 2 * np.pi; T, V = np.meshgrid(th, v); D = np.stack([np.cos(T) * np.sin(V), np.cos(V), np.sin(T) * np.sin(V)], -1); L = air(D, sun, haze); E = np.exp(-depth(np.array([2400.]), np.array([sun[1]]), haze))[0]; k = strength / E.mean(); a = cv2.resize(np.concatenate([L[:, -4:], L, L[:, :4]], 1).astype('f4'), (W + W // 32, W // 4), interpolation=cv2.INTER_CUBIC)[:, W // 64:-(W // 64)] * k
    T, V = np.meshgrid((np.arange(W) + .5) / W * 2 * np.pi - np.pi, (np.arange(W // 4) + .5) / (W // 4) * np.pi / 2)
    if cirrus:  # thin ice cloud on a plane 7 km up
        r = np.random.default_rng(11); N = 2048; F = np.fft.fftfreq(N); fx, fy = np.meshgrid(F, F); c, s = np.cos(.5), np.sin(.5); q = np.hypot((fx * c + fy * s) * 3.2, (-fx * s + fy * c) * .9) + 1e-4; f = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(N, N))) * q ** -1.75)); f = (f - f.mean()) / f.std(); f2 = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(N, N))) * (q + .002) ** -1.9)); f2 = (f2 - f2.mean()) / f2.std()
        R_ = np.tan(np.minimum(V, 1.50)) * 7.; X, Y = np.cos(T) * R_, np.sin(T) * R_; c = nd.map_coordinates(f, [Y * 18 % N, X * 18 % N], order=1, mode='wrap'); c2 = nd.map_coordinates(f2, [Y * 7 % N, X * 7 % N], order=1, mode='wrap'); den = np.clip(c * .55 + c2 * .75 - .35, 0, 2.2) * cirrus * np.clip((1.50 - V) * 5, 0, 1); D = np.stack([np.cos(T) * np.sin(V), np.cos(V), np.sin(T) * np.sin(V)], -1); nu = D @ sun; g = .7; ph = (1 - g * g) / (1 + g * g - 2 * g * nu) ** 1.5 / 12.57 + .06; al = (1 - np.exp(-den))[..., None]; a = a * (1 - al * .6) + al * (ph[..., None] * E * k * .8 + .10 * k * np.array([.9, .95, 1.]) * E.mean())
    a = np.minimum(a, 30.); hor = a[-6:].mean((0, 1)); gr = np.broadcast_to(hor * .5 * np.array([1., .9, .7]), a.shape); full = np.concatenate([a, gr], 0).astype('f4'); cv2.imwrite(out, full[..., ::-1]); return E * k, a


if __name__ == '__main__':
    e, a = make('/tmp/sky_test.hdr', 243, 20, cirrus=.35); print('sun', e, 'zenith', a[2, 0], 'horizon mean', a[-20:].mean((0, 1))); y = 1 - np.exp(-a * 1.4); cv2.imwrite('look/sky.jpg', np.uint8(np.clip(y[..., ::-1], 0, 1) ** (1 / 2.2) * 255))

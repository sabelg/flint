"""Geometry and texture helpers that write the prepared scene read by shoot.mojo.

World frame while building: x east, y up, z south, metres from the club. Flint is x, y, -z.
"""
import os
import struct
import cv2
import numpy as np

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'art', '')  # pictures named without a full path


def lin(c):
    return np.power(np.clip(c, 0, 1), 2.2)


def srgb(c):
    return np.power(np.clip(c, 0, 1), 1 / 2.2)


def hexlin(c):
    c = np.asarray(c, dtype=np.int64)
    return lin(np.stack([(c >> 16) & 255, (c >> 8) & 255, c & 255], -1) / 255.)


def pix(rgb, a=None):
    """sRGB 0..1 image to 0xAARRGGBB."""
    q = np.uint32(np.clip(rgb, 0, 1) * 255 + .5)
    al = np.uint32(255) if a is None else np.uint32(np.clip(a, 0, 1) * 255 + .5)
    return (al << 24 | q[..., 0] << 16 | q[..., 1] << 8 | q[..., 2]).astype('<u4')


def picture(name, size=None):
    im = cv2.imread(name if name[0] == '/' else ART + name, cv2.IMREAD_UNCHANGED)
    if size:
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    a = im[..., 3] / 255. if im.shape[-1] == 4 else None
    return im[..., 2::-1] / 255., a


class Pack:
    def __init__(self):
        self.mats, self.names, self.meshes, self.tris, self.inst = [], {}, [], 0, 0  # P.inst

    def mat(self, name, rough=.8, metal=0., glow=(0, 0, 0), cut=0., glass=None, albedo=None, alpha=None, normal=None, orm=None):
        """glass is (tint rgb, ior, density). albedo and normal are images 0..1, orm holds roughness."""
        tint, ior, dens = glass if glass else ((1, 1, 1), 1.5, 0)
        b = struct.pack('<12f', rough, metal, *glow, cut, 1. if glass else 0., *tint, ior, dens)
        for m in (None if albedo is None else pix(albedo, alpha), None if normal is None else pix(normal),
                  None if orm is None else pix(np.stack([np.ones_like(orm), orm, np.ones_like(orm) if metal else np.zeros_like(orm) + 1], -1))):
            b += struct.pack('<II', 0, 0) if m is None else struct.pack('<II', m.shape[1], m.shape[0]) + m.tobytes()
        self.names[name] = len(self.mats)
        self.mats.append(b)

    def add(self, name, pos, nrm, uv, col, idx, places=None):
        """col linear rgb per vertex. places are 4x4 row-major matrices in the building frame."""
        pos = np.asarray(pos, 'f4').reshape(-1, 3).copy(); nrm = np.asarray(nrm, 'f4').reshape(-1, 3).copy()
        idx = np.asarray(idx, 'i8').reshape(-1, 3)
        if not len(idx):
            return
        n = len(pos)
        uv = np.zeros((n, 2), 'f4') if uv is None else np.asarray(uv, 'f4').reshape(-1, 2)
        col = np.broadcast_to(np.asarray(col, 'f4'), (n, 3))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        pos[:, 2] *= -1; nrm[:, 2] *= -1
        a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
        f = np.cross(b - a, c - a)
        keep = (f * f).sum(1) > 1e-14
        flip = (f * (nrm[idx[:, 0]] + nrm[idx[:, 1]] + nrm[idx[:, 2]])).sum(1) < 0
        idx = np.where(flip[:, None], idx[:, [0, 2, 1]], idx)[keep]
        rgba = np.concatenate([np.uint8(srgb(col) * 255 + .5), np.full((n, 1), 255, 'u1')], 1)
        cap = 58000
        at = 0
        while at < len(idx):
            end = min(len(idx), at + cap // 3 if n > cap else len(idx))
            if n > cap:  # take as many triangles as fit
                end = min(len(idx), at + 100000)
                while len(np.unique(idx[at:end])) > cap:
                    end = at + int((end - at) * .7)
            sub = idx[at:end]; used, inv = np.unique(sub, return_inverse=True)
            m = np.zeros((0, 4, 4), 'f4')
            if places is not None:
                m = np.asarray(places, 'f8').reshape(-1, 4, 4).copy()
                m[:, 2, :] *= -1; m[:, :, 2] *= -1
            self.meshes.append(b''.join([struct.pack('<4I', self.names[name], len(used), sub.size, len(m)), pos[used].astype('<f4').tobytes(),
                                         nrm[used].astype('<f4').tobytes(), uv[used].astype('<f4').tobytes(), rgba[used].tobytes(),
                                         inv.astype('<u4').tobytes(), np.transpose(m, (0, 2, 1)).astype('<f4').tobytes()]))
            self.inst += max(1, len(m)); assert np.isfinite(pos).all() and np.isfinite(m).all()
            self.tris += len(sub) * max(1, len(m)); at = end

    def save(self, path):
        with open(path, 'wb') as f:
            f.write(struct.pack('<II', 0x314B4246, len(self.mats)))
            for m in self.mats: f.write(m)
            f.write(struct.pack('<I', len(self.meshes)))
            for m in self.meshes: f.write(m)
        print('packed', len(self.mats), 'materials', len(self.meshes), 'meshes', self.tris, 'triangles', self.inst, 'objects')
        assert self.inst < 16000


def place(x, y, z, yaw=0., sx=1., sy=None, sz=None):
    """Matrices for upright copies. Yaw turns x towards z."""
    x, y, z, yaw, sx = np.broadcast_arrays(*[np.asarray(v, 'f8') for v in (x, y, z, yaw, sx)])
    sy = sx if sy is None else np.broadcast_to(sy, sx.shape); sz = sx if sz is None else np.broadcast_to(sz, sx.shape)
    m = np.zeros(x.shape + (4, 4)); c, s = np.cos(yaw), np.sin(yaw)
    m[..., 0, 0] = c * sx; m[..., 0, 2] = -s * sz; m[..., 2, 0] = s * sx; m[..., 2, 2] = c * sz
    m[..., 1, 1] = sy; m[..., 0, 3] = x; m[..., 1, 3] = y; m[..., 2, 3] = z; m[..., 3, 3] = 1
    return m.reshape(-1, 4, 4)


def views(path, sun, tone, cams):
    """cams: (eye xyz, target xyz, fov, key)."""
    b = struct.pack('<6fI', *sun, *tone, len(cams))
    for e, t, f, k in cams:
        b += struct.pack('<8f', e[0], e[1], -e[2], t[0], t[1], -t[2], f, k)
    open(path, 'wb').write(b)


def make_sky(src, out, sun_u, gain):
    """The tour's morning hemisphere as a full panorama, with its solar disc removed (Flint adds its own sun)."""
    import gzip
    q = np.frombuffer(gzip.open(ART + src).read(), '<u4').reshape(512, 2048); e = np.power(2., (q >> 27).astype('f4') - 24)
    a = np.stack([q & 511, (q >> 9) & 511, (q >> 18) & 511], -1).astype('f4') * e[..., None] * gain; a = cv2.resize(a, (1024, 512), interpolation=cv2.INTER_AREA)
    lum = a.mean(-1); a *= np.minimum(1, 2.6 / np.maximum(lum, 1e-4))[..., None]
    a = np.roll(a, int(round((sun_u) * 1024)), axis=1)
    hor = a[-14:].mean((0, 1)); t = np.clip(np.arange(512) / 60., 0, 1)[:, None, None]; ground = (hor * .85 * (1 - t) + hor * np.array([.42, .47, .30]) * t).repeat(1024, 1).astype('f4')
    full = np.concatenate([a, ground], 0)
    cv2.imwrite(out, full[..., ::-1])

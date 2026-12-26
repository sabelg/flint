"""The last step of pack.sh. python pack.py FOLDER : heights and map light as differences to the row above as well (smaller, nothing lost), and a stamp for every big file in index.html, so that a phone asks only for what has changed"""
import sys, os, json, struct, zlib, hashlib, numpy as np
L = sys.argv[1]
for f, pick in (('land.bin', (0,)), ('near.bin', (6,)), ('nears.bin', (6,))):
    b = open(f'{L}/{f}', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; H, B = [], []
    for i in range(n):
        r, c = struct.unpack_from('<II', b, 4 + i * 8); d = b[p:p + c]; p += c
        if i in pick and not r >> 31:
            a = np.frombuffer(zlib.decompress(d), 'u1'); w = int(round(a.size ** .5)); m = a.reshape(-1, C) if (C := json.load(open(f'{L}/world.json'))['wide'] // 2) and a.size % C == 0 else None; g = m.copy(); g[1:] = m[1:] - m[:-1]; z = zlib.compress(g.tobytes(), 9)
            if len(z) < c: assert (np.cumsum(g, axis=0, dtype='u1') == m).all(); r, d = r | 1 << 31, z
        H.append((r, len(d))); B.append(d)
    open(f'{L}/{f}', 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(B))
V = {f: hashlib.md5(open(f'{L}/{f}', 'rb').read()).hexdigest()[:8] for f in sorted(os.listdir(L)) if f.endswith(('.bin', '.webp', '.wasm')) or f in ('world.json', 'trees_near.json')}
# the big files start to come while the page is still asking for the graphics card; the scripts all at once
MODS = [f for f in sorted(os.listdir(L)) if f.endswith('.js') and f != 'speed.js']
EARLY = "if(navigator.gpu&&!/[?&]noearly/.test(location.search)){const t=matchMedia('(pointer:coarse)').matches||/[?&]touch/.test(location.search);window.EARLY={};for(const f of ['world.json','land.bin','build.bin','trees.bin','far.bin','trees_near.bin','props.bin','leaves.webp','tint.webp',...(t?['nears.bin','tree_colors.webp','tree_shapes.webp','handss.webp','peakss.webp','details.webp','mids.webp']:[])]){const c=new AbortController();EARLY[f]=fetch(f+'?v='+STAMP[f],{signal:c.signal,cache:'force-cache'});EARLY[f].stop=c;EARLY[f].catch(()=>0)}}"
s = open(f'{L}/index.html').read(); a = s.index('<script'); s = s[:a] + '<script>window.STAMP=' + json.dumps(V, separators=(',', ':')) + '</script>\n' + '<script>' + EARLY + '</script>\n' + ''.join(f'<link rel="modulepreload" href="{f}">' for f in MODS) + '\n' + s[a:]; open(f'{L}/index.html', 'w').write(s)
print('stamped', len(V), 'files; for a phone', round(sum(os.path.getsize(f'{L}/{f}') for f in ('land.bin', 'nears.bin', 'build.bin', 'trees.bin', 'world.json')) / 1e6, 1), 'MB of map')

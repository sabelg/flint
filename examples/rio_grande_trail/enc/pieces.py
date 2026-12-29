"""Write ../flint_place/trail_ride/trail.js style data for the player from the finished films: python enc/pieces.py OLD_TRAIL_JS OUT
Reads long.json (written by bike/path_long.py) and enc/{h,s,q,l,m}0-7.mp4. The handlebar layout is kept from the old file."""
import json, os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L = json.load(open('long.json')); S = [0, 160, 444, 728, 1012, 1296, 1580, 1864]; N = [(S[i + 1] if i < 7 else 2135) - S[i] + 12 for i in range(8)]
bars = json.loads(open(sys.argv[1]).read().split('=', 1)[1].rstrip().rstrip(';'))['bars']
sets = {n: [dict(file=f'{c}{i}.mp4', first=S[i], frames=N[i], bytes=os.path.getsize(f'enc/{c}{i}.mp4')) for i in range(8)] for n, c in (('hd', 'h'), ('sd', 's'), ('std', 'q'), ('low', 'l'), ('stdlow', 'm'))}
R = dict(step=L['step'], fov=L['fov'], fps=30, lead=10, river=900, n=L['n'], sets=sets, bars=bars, curv=L['curv'], slope=L['slope'])
open(sys.argv[2], 'w').write('const TRAIL=' + json.dumps(R, separators=(',', ':')) + ';')

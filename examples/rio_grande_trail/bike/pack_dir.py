"""python bike/pack_dir.py FIRST LAST N WIDTH OUT : like pack.py, one jpg a frame in OUT, skipping what is there (needs 45 frames ahead unless LAST is N)"""
import sys, os
a = sys.argv; OUT = a[5]; sys.argv = [a[0], a[1], a[2], a[3], a[4]]; sys.path.insert(0, 'bike'); import pack
from concurrent.futures import ProcessPoolExecutor
os.makedirs(OUT, exist_ok=True); L = [i for i in range(int(a[1]), int(a[2])) if not os.path.exists(f'{OUT}/{i:04d}.jpg')]


def go(i):
    _, b = pack.one(i); open(f'{OUT}/{i:04d}.part', 'wb').write(b); os.rename(f'{OUT}/{i:04d}.part', f'{OUT}/{i:04d}.jpg'); return i


if __name__ == '__main__':
    with ProcessPoolExecutor(8) as ex:
        for i in ex.map(go, L, chunksize=8): pass
    print('done', len(L))

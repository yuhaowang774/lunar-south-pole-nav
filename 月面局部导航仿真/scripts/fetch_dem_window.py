# -*- coding: utf-8 -*-
"""Download a sub-window of LDEM_875S_20M.IMG (LOLA 20 m/px south-polar DEM) via HTTP Range."""
import os, math, sys, time
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor

URL = 'http://imbrium.mit.edu/DATA/LOLA_GDR/POLAR/IMG/LDEM_875S_20M.IMG'
N = 7584
ROW_BYTES = N * 2
OFFSET = 3791.5
PIX_KM = 0.02
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'dem')
os.makedirs(OUT, exist_ok=True)

half = int(sys.argv[1]) if len(sys.argv) > 1 else 900
c = OFFSET
i0 = max(0, int(math.floor(c - half)))
i1 = min(N, int(math.ceil(c + half)) + 1)
j0 = max(0, int(math.floor(c - half)))
j1 = min(N, int(math.ceil(c + half)) + 1)
print('window rows', i0, i1, 'cols', j0, j1, 'shape', i1 - i0, j1 - j0)

sess = requests.Session()
sess.headers.update({'User-Agent': 'Mozilla/5.0'})

def fetch_row(i):
    start = i * ROW_BYTES + j0 * 2
    end = start + (j1 - j0) * 2 - 1
    for attempt in range(5):
        try:
            r = sess.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=60)
            if r.status_code == 206 and len(r.content) == (j1 - j0) * 2:
                return i, r.content
        except Exception as e:
            time.sleep(1 + attempt)
    raise RuntimeError(f'row {i} failed')

arr = np.empty((i1 - i0, j1 - j0), dtype=np.int16)
t0 = time.time()
with ThreadPoolExecutor(max_workers=24) as ex:
    for k, (i, content) in enumerate(ex.map(fetch_row, range(i0, i1))):
        arr[i - i0] = np.frombuffer(content, dtype='<i2')
        if (k + 1) % 300 == 0:
            print(f'  {k+1}/{i1-i0} rows, {time.time()-t0:.0f}s')
np.save(os.path.join(OUT, 'shackleton_20m.npy'), arr)
np.savez(os.path.join(OUT, 'shackleton_20m_meta.npz'), row0=i0, col0=j0, n=N,
         offset=OFFSET, pix_km=PIX_KM, radius_km=1737.4)
print('saved', arr.shape, 'min/max DN', arr.min(), arr.max(), 'nulls', int(np.sum(arr == -32768)), 'elapsed %.0fs' % (time.time() - t0))

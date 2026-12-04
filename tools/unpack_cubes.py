"""Convert the compressed monthly cubes (*.npz) shipped in data/processed back to the .npy files the notebooks read.
Run once from the tools folder:  python unpack_cubes.py"""
import numpy as np
from pathlib import Path
P = Path(__file__).resolve().parent.parent/'data'/'processed'
for v in ['pdsi', 'tmax', 'ndvi', 'burnfrac']:
    z = P/f'{v}_monthly.npz'
    if z.exists() and not (P/f'{v}_monthly.npy').exists():
        np.save(P/f'{v}_monthly.npy', np.load(z)[v]); print('unpacked', v)

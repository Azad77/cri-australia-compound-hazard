"""Union of all daily Operational Bushfire Boundary snapshots (EMSINA/GA, Jan-May 2020) rasterised at 0.01 deg.
Runs incrementally (time budget per call) and stores progress in data/raw/bushfire_tmp."""
import pyogrio, numpy as np, time, json, sys
from pathlib import Path
from rasterio.features import rasterize
from rasterio.transform import from_origin
gdb = Path('../data/raw/Operational_Bushfire_Boundaries.gdb')   # EMSINA / Geoscience Australia snapshots, see README
tmp = Path('../data/raw/bushfire_tmp')
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150
t0 = time.time()
layers = [l[0] for l in pyogrio.list_layers(gdb) if l[0].startswith('Operational_Bushfire_Boundaries_2')]
# one snapshot per day (the last of the day)
byday = {}
for l in sorted(layers): byday[l.split('_')[3]] = l
todo = sorted(byday.values())
done_f = tmp/'done.json'; done = set(json.load(open(done_f))) if done_f.exists() else set()
mask_f = tmp/'burn_mask_001deg.npy'
T = from_origin(112, -10, 0.01, 0.01); shape = (3400, 4200)
mask = np.load(mask_f) if mask_f.exists() else np.zeros(shape, 'uint8')
states = json.load(open(tmp/'states.json')) if (tmp/'states.json').exists() else {}
n = 0
for l in todo:
    if l in done: continue
    if time.time()-t0 > budget: break
    g = pyogrio.read_dataframe(gdb, layer=l).to_crs(4326)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    for s in g['State'].unique(): states[s] = states.get(s, 0)+1
    if len(g): mask |= rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=T, fill=0, dtype='uint8')
    done.add(l); n += 1
np.save(mask_f, mask); json.dump(sorted(done), open(done_f, 'w')); json.dump(states, open(tmp/'states.json', 'w'))
print(f'processed {n}, done {len(done)}/{len(todo)}, burned 0.01deg cells {int(mask.sum())}, states {states}')

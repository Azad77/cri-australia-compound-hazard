# %% [markdown]
# # 01 · Data acquisition and preprocessing (2001–2024)
#
# Builds a land-only, 0.25° (~25 km) monthly data cube for mainland Australia and Tasmania:
#
# | Indicator | Source | Native res. | Access |
# |---|---|---|---|
# | Palmer Drought Severity Index (PDSI) | TerraClimate (Abatzoglou et al., 2018) | 1/24° monthly | HTTP range requests |
# | Maximum air temperature (Tmax) | TerraClimate | 1/24° monthly | HTTP range requests |
# | NDVI | MODIS Terra MOD13A1 v061 | 500 m, 16-day | Microsoft Planetary Computer |
# | Burned area | MODIS MCD64A1 v061 | 500 m monthly | Microsoft Planetary Computer |
# | Population | WorldPop 2020 (1 km, unconstrained) | 1 km | data.worldpop.org |
# | Socio-economic disadvantage | ABS SEIFA 2021 IRSD (SA2) | SA2 polygons | abs.gov.au |
#
# **Fixes relative to the original pipeline**: ocean cells are excluded (no `nan→0`), burned fraction is computed as burned / valid-land pixels (unburned pixels counted as 0), and every layer is stored on one explicit land mask.
#
# All downloads are cached in `../data/raw`, so re-running is cheap. No Google Earth Engine account is needed.

# %%
import os, json, time, zipfile, io, warnings
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, requests
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize
import geopandas as gpd
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')

BASE = Path('..').resolve()
RAW, PROC = BASE/'data'/'raw', BASE/'data'/'processed'
for p in [RAW, PROC, RAW/'terraclimate']: p.mkdir(parents=True, exist_ok=True)

# Analysis grid: 0.25 deg, 112–154 E, 44–10 S
RES = 0.25; LON0, LON1, LAT0, LAT1 = 112.0, 154.0, -44.0, -10.0
NCOL, NROW = int((LON1-LON0)/RES), int((LAT1-LAT0)/RES)
TRANSFORM = from_origin(LON0, LAT1, RES, RES)
YEARS = list(range(2001, 2025)); NMON = 12*len(YEARS)
MONTHS = pd.date_range(f'{YEARS[0]}-01-01', periods=NMON, freq='MS')
lon_c = LON0 + RES*(np.arange(NCOL)+0.5); lat_c = LAT1 - RES*(np.arange(NROW)+0.5)
print(NROW, NCOL, NMON)

def save_tif(path, arr, nodata=np.nan):
    arr = np.asarray(arr, dtype='float32')
    prof = dict(driver='GTiff', height=NROW, width=NCOL, count=1 if arr.ndim==2 else arr.shape[0],
                dtype='float32', crs='EPSG:4326', transform=TRANSFORM, nodata=nodata, compress='deflate')
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(arr if arr.ndim==3 else arr[None])

# %% [markdown]
# ## 1. Land mask (Natural Earth 1:10m, Australia incl. Tasmania; cells with ≥ 10 % land)

# %%
ne = RAW/'ne_10m_admin_0_countries.shp'   # Natural Earth 1:10m Admin 0 – Countries (download from naturalearthdata.com)
aus = gpd.read_file(ne)
aus = aus[aus['ADMIN']=='Australia'].explode(index_parts=False)
aus = aus[aus.geometry.bounds.minx > 110]                 # drop external territories
# land fraction from a 0.01-degree rasterisation; a cell is 'land' if >= 10 % of it is land
# (keeps coastal cities such as Sydney whose 0.25-degree cell centre falls in the sea)
f01 = rasterize([(g,1) for g in aus.geometry], out_shape=(NROW*25, NCOL*25), transform=from_origin(LON0, LAT1, 0.01, 0.01), fill=0, dtype='uint8')
land_frac = f01.reshape(NROW, 25, NCOL, 25).mean((1, 3)); del f01
land = land_frac >= 0.10
np.save(PROC/'land_fraction.npy', land_frac.astype('float32'))
# cell area (km2) on the sphere
R = 6371.0072
cell_km2 = (np.pi/180)*R**2*RES*np.abs(np.sin(np.radians(lat_c+RES/2))-np.sin(np.radians(lat_c-RES/2)))
AREA = np.repeat(cell_km2[:,None], NCOL, 1)
print('land cells:', land.sum(), ' land area (M km2):', round(AREA[land].sum()/1e6, 3))
np.save(PROC/'land_mask.npy', land); np.save(PROC/'cell_area_km2.npy', AREA)
save_tif(PROC/'land_mask.tif', land.astype('float32'))

# %% [markdown]
# ## 2. TerraClimate PDSI and Tmax (monthly, 2001–2024)
# The yearly global NetCDF4 files are read remotely with HTTP byte-range requests (only the chunks covering Australia are transferred), scaled, and block-averaged (6×6) from 1/24° to 0.25°. Subsets are cached as `.npy`.

# %%
import fsspec, h5py
TC_URL = 'https://climate.northwestknowledge.net/TERRACLIMATE-DATA/TerraClimate_{v}_{y}.nc'
def tc_subset(var, yr):
    f = RAW/'terraclimate'/f'{var}_{yr}.npy'
    if f.exists(): return np.load(f)
    for k in range(5):
        try:
            with fsspec.open(TC_URL.format(v=var, y=yr), block_size=2**21).open() as fh, h5py.File(fh, 'r') as h:
                d = h[var]; lat = h['lat'][:]; lon = h['lon'][:]
                i0, i1 = np.searchsorted(-lat, -LAT1), np.searchsorted(-lat, -LAT0)
                j0, j1 = np.searchsorted(lon, LON0), np.searchsorted(lon, LON1)
                a = d[:, i0:i1, j0:j1].astype('float32')
                fill = d.attrs.get('_FillValue', [None])[0]
                if fill is not None: a[a == fill] = np.nan
                a = a*float(d.attrs.get('scale_factor', [1.0])[0]) + float(d.attrs.get('add_offset', [0.0])[0])
            assert a.shape == (12, NROW*6, NCOL*6), a.shape
            np.save(f, a); return a
        except Exception as e:
            print('retry', var, yr, repr(e)[:120]); time.sleep(20)
    raise RuntimeError(f'failed {var} {yr}')

def tc_to_grid(var):
    out = np.full((NMON, NROW, NCOL), np.nan, 'float32')
    for i, yr in enumerate(YEARS):
        a = tc_subset(var, yr).reshape(12, NROW, 6, NCOL, 6)
        out[12*i:12*i+12] = np.nanmean(a, axis=(2, 4))
    out[:, ~land] = np.nan
    return out

t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    list(ex.map(lambda a: tc_subset(*a).shape, [(v, y) for v in ['PDSI', 'tmax'] for y in YEARS]))
print('TerraClimate subsets ready in', round((time.time()-t0)/60, 1), 'min')
pdsi = tc_to_grid('PDSI'); tmax = tc_to_grid('tmax')
np.save(PROC/'pdsi_monthly.npy', pdsi); np.save(PROC/'tmax_monthly.npy', tmax)
print('PDSI range', np.nanmin(pdsi), np.nanmax(pdsi), ' Tmax range', np.nanmin(tmax), np.nanmax(tmax))

# %% [markdown]
# ## 3. MODIS tiles → 0.25° grid
# MODIS sinusoidal pixel centres are converted to lon/lat analytically and binned into the analysis grid (sum and count), so no resampling artefacts are introduced.

# %%
import pystac_client, planetary_computer as pc
CAT = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=pc.sign_inplace)
T_SIZE, R_SIN = 1111950.5197665554, 6371007.181
_idx_cache = {}
def tile_index(tile, n):
    """Flat 0.25-degree grid index (or -1) for each pixel of MODIS tile 'hXXvYY' read at n x n."""
    key = (tile, n)
    if key not in _idx_cache:
        h, v = int(tile[1:3]), int(tile[4:6]); ps = T_SIZE/n
        x = -20015109.354 + h*T_SIZE + (np.arange(n)+0.5)*ps
        y = 10007554.677 - v*T_SIZE - (np.arange(n)+0.5)*ps
        lat = np.degrees(y/R_SIN)[:, None]
        lon = np.degrees(x[None, :]/(R_SIN*np.cos(np.radians(lat))))
        col = np.floor((lon-LON0)/RES).astype(np.int32); row = np.floor((LAT1-lat)/RES).astype(np.int32)
        row = np.broadcast_to(row, col.shape)
        ok = (col >= 0) & (col < NCOL) & (row >= 0) & (row < NROW)
        idx = np.where(ok, row*NCOL+col, -1).astype(np.int16)
        _idx_cache[key] = idx
    return _idx_cache[key]

def search(collection, start, end, prefix):
    its = CAT.search(collections=[collection], bbox=[LON0, LAT0, LON1, LAT1], datetime=f'{start}/{end}').item_collection()
    return [i for i in its if i.id.startswith(prefix)]

def bin_sum(idx, vals, mask):
    m = mask & (idx >= 0)
    return (np.bincount(idx[m].astype(np.int64), weights=vals[m], minlength=NROW*NCOL),
            np.bincount(idx[m].astype(np.int64), minlength=NROW*NCOL))

# %% [markdown]
# ### 3a. Burned area (MCD64A1, full 500 m resolution)
# For each cell and month: burned fraction = burned pixels / valid land pixels (Burn_Date ≥ 0). Unburned pixels count as 0; water (−2) and unmapped (−1) pixels are excluded.

# %%
def burned_month(t):
    f = RAW/'mcd64'/f'{t:%Y%m}.npz'; f.parent.mkdir(exist_ok=True)
    if f.exists(): return
    its = search('modis-64A1-061', f'{t:%Y-%m}-01', f'{(t+pd.offsets.MonthEnd(0)):%Y-%m-%d}', 'MCD64A1')
    b = np.zeros(NROW*NCOL); v = np.zeros(NROW*NCOL)
    def one(it):
        for k in range(4):
            try:
                with rasterio.open(pc.sign(it.assets['Burn_Date'].href)) as s: a = s.read(1)
                idx = tile_index(it.id.split('.')[2], a.shape[0])
                return bin_sum(idx, (a > 0).astype('float64'), a >= 0)
            except Exception as e:
                time.sleep(5)
        raise RuntimeError(it.id)
    with ThreadPoolExecutor(8) as ex:
        for s_, c_ in ex.map(one, its): b += s_; v += c_
    np.savez_compressed(f, burned=b, valid=v, n_tiles=len(its))

t0 = time.time()
for t in MONTHS:
    burned_month(t)
print('MCD64A1 done in', round((time.time()-t0)/60, 1), 'min')
bcnt = np.zeros((NMON, NROW, NCOL), 'float32'); vcnt = np.zeros_like(bcnt)
for i, t in enumerate(MONTHS):
    z = np.load(RAW/'mcd64'/f'{t:%Y%m}.npz'); bcnt[i] = z['burned'].reshape(NROW, NCOL); vcnt[i] = z['valid'].reshape(NROW, NCOL)
burn_frac_m = np.where(vcnt > 0, bcnt/np.maximum(vcnt, 1), np.nan).astype('float32'); burn_frac_m[:, ~land] = np.nan
np.save(PROC/'burnfrac_monthly.npy', burn_frac_m)
# sanity check: Black Summer (Sep 2019 - Feb 2020) burned area within the analysis grid
sel = (MONTHS >= '2019-09-01') & (MONTHS <= '2020-02-29')
ba = np.nansum(burn_frac_m[sel]*AREA, axis=0)
print('Burned area Sep2019-Feb2020 (M ha, all Australia):', round(np.nansum(ba)/1e4, 1))

# %% [markdown]
# ### 3b. NDVI (MOD13A1 v061, Terra only)
# The 8× internal overview (~4 km) of each 16-day composite is used; fill values (−3000) and implausible values are excluded. Composites are assigned to the month of their start date.

# %%
def ndvi_month(t):
    f = RAW/'mod13'/f'{t:%Y%m}.npz'; f.parent.mkdir(exist_ok=True)
    if f.exists(): return
    its = search('modis-13A1-061', f'{t:%Y-%m}-01', f'{(t+pd.offsets.MonthEnd(0)):%Y-%m-%d}', 'MOD13A1')
    its = [i for i in its if pd.Timestamp(i.properties['start_datetime'][:10]).month == t.month]
    s = np.zeros(NROW*NCOL); c = np.zeros(NROW*NCOL)
    def one(it):
        for k in range(4):
            try:
                with rasterio.open(pc.sign(it.assets['500m_16_days_NDVI'].href)) as src:
                    a = src.read(1, out_shape=(300, 300)).astype('float64')
                v = a*1e-4; idx = tile_index(it.id.split('.')[2], 300)
                return bin_sum(idx, v, (a != -3000) & (v > -0.2) & (v <= 1.0))
            except Exception:
                time.sleep(5)
        raise RuntimeError(it.id)
    with ThreadPoolExecutor(8) as ex:
        for s_, c_ in ex.map(one, its): s += s_; c += c_
    np.savez_compressed(f, s=s, c=c, n=len(its))

t0 = time.time()
for t in MONTHS:
    ndvi_month(t)
print('MOD13A1 done in', round((time.time()-t0)/60, 1), 'min')
ndvi = np.full((NMON, NROW, NCOL), np.nan, 'float32')
for i, t in enumerate(MONTHS):
    z = np.load(RAW/'mod13'/f'{t:%Y%m}.npz'); s, c = z['s'].reshape(NROW, NCOL), z['c'].reshape(NROW, NCOL)
    ndvi[i] = np.where(c > 0, s/np.maximum(c, 1), np.nan)
ndvi[:, ~land] = np.nan
np.save(PROC/'ndvi_monthly.npy', ndvi)
print('NDVI land coverage (share of land cell-months with data):', round(np.isfinite(ndvi[:, land]).mean(), 3))

# %% [markdown]
# ## 4. Exposure: WorldPop 2020 population (1 km)
# The national 1 km raster is cropped to the analysis window and every 1 km pixel is assigned to its 0.25° cell (memory-efficient integer indexing).

# %%
import gc
_idx_cache.clear(); del bcnt, vcnt; gc.collect()
wp = RAW/'aus_ppp_2020_1km_Aggregated.tif'
if not wp.exists():
    r = requests.get('https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/AUS/aus_ppp_2020_1km_Aggregated.tif', timeout=900)
    wp.write_bytes(r.content)
from rasterio.windows import from_bounds
with rasterio.open(wp) as s:
    win = from_bounds(LON0, LAT0, LON1, LAT1, s.transform).round_offsets().round_lengths()
    pop1k = s.read(1, window=win).astype('float32'); wtr = s.window_transform(win)
pop1k[~np.isfinite(pop1k) | (pop1k < 0)] = 0
lon1 = wtr.c + (np.arange(pop1k.shape[1])+0.5)*wtr.a; lat1 = wtr.f + (np.arange(pop1k.shape[0])+0.5)*wtr.e
gc_ = np.floor((lon1-LON0)/RES).astype(np.int32); gr_ = np.floor((LAT1-lat1)/RES).astype(np.int32)
gidx = (gr_[:, None]*NCOL + gc_[None, :]).astype(np.int32)
gidx[(gr_[:, None] < 0) | (gr_[:, None] >= NROW) | (gc_[None, :] < 0) | (gc_[None, :] >= NCOL)] = -1
okg = gidx >= 0
pop = np.bincount(gidx[okg], weights=pop1k[okg], minlength=NROW*NCOL).reshape(NROW, NCOL)
pop[~land] = np.nan
popdens = pop/AREA
np.save(PROC/'population_2020.npy', pop); np.save(PROC/'popdens_2020.npy', popdens)
print('1 km window:', pop1k.shape, ' total population on land grid (M):', round(np.nansum(pop)/1e6, 2))

# %% [markdown]
# ## 5. Vulnerability: ABS SEIFA 2021 Index of Relative Socio-economic Disadvantage (IRSD), SA2
# SA2 IRSD scores are assigned to every 1 km WorldPop pixel and averaged **population-weighted** to the 0.25° grid, so the score reflects where people actually live.

# %%
seifa_x = RAW/'SEIFA_2021_SA2.xlsx'; sa2_zip = RAW/'SA2_2021_AUST_SHP_GDA2020.zip'
if not seifa_x.exists():
    seifa_x.write_bytes(requests.get('https://www.abs.gov.au/statistics/people/people-and-communities/socio-economic-indexes-areas-seifa-australia/2021/Statistical%20Area%20Level%202%2C%20Indexes%2C%20SEIFA%202021.xlsx', timeout=600).content)
if not sa2_zip.exists():
    sa2_zip.write_bytes(requests.get('https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/digital-boundary-files/SA2_2021_AUST_SHP_GDA2020.zip', timeout=900).content)
t1 = pd.read_excel(seifa_x, sheet_name='Table 1', header=None).iloc[6:, [0, 2]]
t1.columns = ['SA2_CODE21', 'IRSD']; t1 = t1[pd.to_numeric(t1['IRSD'], errors='coerce').notna()]
t1['SA2_CODE21'] = t1['SA2_CODE21'].astype(str).str.split('.').str[0]; t1['IRSD'] = t1['IRSD'].astype(float)
sa2 = gpd.read_file(f'zip://{sa2_zip}').to_crs('EPSG:4326')
sa2 = sa2[sa2.geometry.notna()].merge(t1, on='SA2_CODE21', how='left').reset_index(drop=True)
sa2.to_file(PROC/'sa2_2021_irsd.gpkg', driver='GPKG')
print('SA2 polygons:', len(sa2), ' with IRSD:', sa2['IRSD'].notna().sum(), ' IRSD range:', sa2['IRSD'].min(), sa2['IRSD'].max())
sa2_idx = rasterize([(g, i) for i, g in enumerate(sa2.geometry)], out_shape=pop1k.shape, transform=wtr, fill=-1, dtype='int32')
irsd_lut = sa2['IRSD'].values.astype('float32')
irsd1k = np.where(sa2_idx >= 0, irsd_lut[np.maximum(sa2_idx, 0)], np.nan).astype('float32')
ok = okg & np.isfinite(irsd1k) & (pop1k > 0)
num = np.bincount(gidx[ok], weights=(pop1k*irsd1k)[ok], minlength=NROW*NCOL)
den = np.bincount(gidx[ok], weights=pop1k[ok], minlength=NROW*NCOL)
irsd_g = np.where(den > 0, num/np.maximum(den, 1e-9), np.nan).reshape(NROW, NCOL); irsd_g[~land] = np.nan
np.save(PROC/'irsd_popweighted.npy', irsd_g)
np.savez_compressed(PROC/'grid_1km.npz', sa2_idx=sa2_idx, gidx=gidx, pop1k=pop1k, transform=np.array(wtr)[:6])
print('cells with IRSD:', np.isfinite(irsd_g).sum())

# %% [markdown]
# ## 6. Summary of the processed cube

# %%
meta = dict(grid=dict(res_deg=RES, lon=[LON0, LON1], lat=[LAT0, LAT1], nrow=NROW, ncol=NCOL, crs='EPSG:4326'),
            years=[YEARS[0], YEARS[-1]], land_cells=int(land.sum()), land_area_km2=float(AREA[land].sum()),
            pdsi_valid_share=float(np.isfinite(pdsi[:, land]).mean()), tmax_valid_share=float(np.isfinite(tmax[:, land]).mean()),
            ndvi_valid_share=float(np.isfinite(ndvi[:, land]).mean()), burn_valid_share=float(np.isfinite(burn_frac_m[:, land]).mean()),
            population_total=float(np.nansum(pop)), irsd_cells=int(np.isfinite(irsd_g).sum()))
json.dump(meta, open(PROC/'cube_metadata.json', 'w'), indent=2); print(json.dumps(meta, indent=2))

# %% [markdown]
# # 02 · Compound Climate Hazard Index (CCHI) and Climate Risk construction
#
# **Framework (IPCC AR6):** risk = f(hazard, exposure, vulnerability).
#
# **Hazard indicators** (2017–2024, each relative to the cell's own 2001–2016 climatology, so arid areas are not penalised for being arid):
#
# | Code | Indicator | Definition |
# |---|---|---|
# | D | Drought frequency | share of months with PDSI ≤ −2 (moderate drought or worse) |
# | T | Heat frequency | share of months with Tmax standardized anomaly ≥ +1 σ (vs same calendar month, 2001–2016) |
# | V | Vegetation-stress frequency | share of months with NDVI standardized anomaly ≤ −1 σ |
# | F | Fire activity | mean annual burned fraction of the cell (MCD64A1) |
#
# **Exposure (E):** WorldPop 2020 population density (log). **Vulnerability (S):** population-weighted ABS SEIFA 2021 IRSD (inverted: lower score = more disadvantaged).
#
# Hazard is aggregated with several weighting schemes, and a Monte Carlo analysis propagates uncertainty in weights, normalisation and aggregation (OECD/JRC, 2008). Risk = geometric mean of H, E and S, so a cell with no people cannot be high-risk.

# %%
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.transform import from_origin
from rasterio.features import rasterize
from scipy import stats
import matplotlib.pyplot as plt, matplotlib as mpl
warnings.filterwarnings('ignore')
BASE = Path('..').resolve(); PROC = BASE/'data'/'processed'; RAW = BASE/'data'/'raw'
FIG = BASE/'results'/'figures'; TAB = BASE/'results'/'tables'; MAPS = BASE/'results'/'maps'
for p in [FIG, TAB, MAPS]: p.mkdir(parents=True, exist_ok=True)
meta = json.load(open(PROC/'cube_metadata.json'))
RES = meta['grid']['res_deg']; LON0, LON1 = meta['grid']['lon']; LAT0, LAT1 = meta['grid']['lat']
NROW, NCOL = meta['grid']['nrow'], meta['grid']['ncol']; TRANSFORM = from_origin(LON0, LAT1, RES, RES)
YEARS = np.arange(meta['years'][0], meta['years'][1]+1); NY = len(YEARS)
land = np.load(PROC/'land_mask.npy'); AREA = np.load(PROC/'cell_area_km2.npy')*np.load(PROC/'land_fraction.npy')   # effective land area per cell
BASEY = YEARS <= 2016; STUDY = (YEARS >= 2017) & (YEARS <= 2024)
mpl.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110, 'savefig.dpi': 300})
CAT = {'D': '#2a78d6', 'T': '#eb6834', 'V': '#1baf7a', 'F': '#eda100'}
NAMES = {'D': 'Drought frequency', 'T': 'Heat frequency', 'V': 'Vegetation stress', 'F': 'Fire activity'}
EXT = [LON0, LON1, LAT0, LAT1]
def save_tif(path, arr):
    with rasterio.open(path, 'w', driver='GTiff', height=NROW, width=NCOL, count=1, dtype='float32', crs='EPSG:4326',
                       transform=TRANSFORM, nodata=np.nan, compress='deflate') as d: d.write(np.asarray(arr, 'float32')[None])
def L(a): return a[land]          # land-cell vector
def to_grid(v):
    g = np.full((NROW, NCOL), np.nan, 'float32'); g[land] = v; return g

# %% [markdown]
# ## 1. Monthly anomalies and annual indicators

# %%
pdsi = np.load(PROC/'pdsi_monthly.npy'); tmax = np.load(PROC/'tmax_monthly.npy')
ndvi = np.load(PROC/'ndvi_monthly.npy'); burn = np.load(PROC/'burnfrac_monthly.npy')
def std_anom(x):
    x = x.reshape(NY, 12, NROW, NCOL)
    mu = np.nanmean(x[BASEY], axis=0); sd = np.nanstd(x[BASEY], axis=0, ddof=1)
    sd = np.where(sd > 1e-6, sd, np.nan)
    return ((x-mu)/sd)                                        # (NY,12,NROW,NCOL)
tz = std_anom(tmax); nz = std_anom(ndvi)
def freq(cond, valid):
    c = np.where(valid, cond, np.nan).astype('float32')
    n = valid.sum(1); out = np.nansum(c, 1)/np.where(n >= 6, n, np.nan)   # require >= 6 valid months per year
    return out
P = pdsi.reshape(NY, 12, NROW, NCOL)
ann = {'D': freq(P <= -2, np.isfinite(P)),
       'T': freq(tz >= 1, np.isfinite(tz)),
       'V': freq(nz <= -1, np.isfinite(nz)),
       'F': np.clip(np.nansum(burn.reshape(NY, 12, NROW, NCOL), 1), 0, 1)}
ann['F'][:, ~land] = np.nan
ann['F'] = np.where(np.isfinite(burn.reshape(NY, 12, NROW, NCOL)).sum(1) >= 6, ann['F'], np.nan)
for k in ann: ann[k][:, ~land] = np.nan
np.savez_compressed(PROC/'annual_indicators.npz', years=YEARS, **ann)
for k, a in ann.items():
    print(k, 'baseline mean %.3f  study mean %.3f' % (np.nanmean(a[BASEY][:, land]), np.nanmean(a[STUDY][:, land])))

# %% [markdown]
# ## 2. Study-period (2017–2024) hazard indicators, exposure and vulnerability

# %%
per = {k: np.nanmean(ann[k][STUDY], 0) for k in ann}
pop = np.load(PROC/'population_2020.npy'); popd = np.load(PROC/'popdens_2020.npy'); irsd = np.load(PROC/'irsd_popweighted.npy')
ok = land & np.all([np.isfinite(per[k]) for k in per], 0)
print('land cells:', land.sum(), ' cells with all 4 hazard indicators:', ok.sum())
land = ok                                                       # analysis domain from here on
for k in per: save_tif(MAPS/f'indicator_{k}_2017_2024.tif', np.where(land, per[k], np.nan))
Xh = pd.DataFrame({k: L(per[k]) for k in 'DTVF'})
Xh.describe().round(3).to_csv(TAB/'T1_indicator_descriptives.csv'); Xh.describe().round(3)

# %% [markdown]
# ### Correlation structure with spatial block-bootstrap confidence intervals
# Spearman ρ on land cells; 95% CIs from 1,000 bootstrap resamples of 2°×2° blocks, which respects spatial autocorrelation (naive p-values with n ≈ 10⁴ cells would be meaningless).

# %%
rr, cc = np.indices((NROW, NCOL)); block = ((rr//8)*100 + cc//8)[land]
Xc = Xh.assign(E=np.log10(1+L(popd)), S=-L(irsd))
ub = np.unique(block); rng = np.random.default_rng(1)
rho = Xc.corr('spearman'); boots = []
for b in range(1000):
    pick = rng.choice(ub, ub.size, replace=True)
    idx = np.concatenate([np.flatnonzero(block == u) for u in pick])
    boots.append(Xc.iloc[idx].corr('spearman').values)
boots = np.array(boots); lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
tab = pd.DataFrame([[f'{rho.values[i,j]:.2f} [{lo[i,j]:.2f}, {hi[i,j]:.2f}]' for j in range(6)] for i in range(6)], index=rho.index, columns=rho.columns)
tab.to_csv(TAB/'T2_spearman_blockbootstrap.csv'); tab

# %% [markdown]
# ## 3. Weighting schemes
# * **Equal**: 0.25 each.
# * **Expert**: D 0.30, T 0.30, V 0.20, F 0.20 (sums to 1).
# * **PCA (OECD/JRC procedure)**: standardised indicators; components with eigenvalue > 1 (or the first two if only one) are varimax-rotated; each indicator is assigned to the component on which it loads most; weight = squared loading (scaled to unity within the component) × the component's share of retained variance (Nardo et al., 2008).
# * **Validation-calibrated** weights are estimated in notebook 03 against independent fire outcomes and are *not* used for the main map.

# %%
def varimax(Phi, gamma=1.0, q=50, tol=1e-6):
    p, k = Phi.shape; Rm = np.eye(k); d = 0
    for _ in range(q):
        d_old = d; Lam = Phi@Rm
        u, s, vh = np.linalg.svd(Phi.T@(Lam**3 - (gamma/p)*Lam@np.diag(np.diag(Lam.T@Lam))))
        Rm = u@vh; d = s.sum()
        if d_old != 0 and d/d_old < 1+tol: break
    return Phi@Rm
Z = (Xh-Xh.mean())/Xh.std()
ev, evec = np.linalg.eigh(np.corrcoef(Z.T.values)); order = ev.argsort()[::-1]; ev, evec = ev[order], evec[:, order]
k = max(2, int((ev > 1).sum())); load = varimax(evec[:, :k]*np.sqrt(ev[:k]))
sq = load**2; sq = sq/sq.sum(0); comp = np.abs(load).argmax(1)
var_share = (load**2).sum(0)/(load**2).sum()
w_pca = np.array([sq[i, comp[i]]*var_share[comp[i]] for i in range(4)]); w_pca /= w_pca.sum()
W = {'Equal': np.full(4, .25), 'Expert': np.array([.3, .3, .2, .2]), 'PCA (OECD)': w_pca}
pca_tab = pd.DataFrame(load, index=list('DTVF'), columns=[f'RC{i+1}' for i in range(k)]).round(3)
pca_tab['eigenvalues (unrotated)'] = np.r_[ev[:4]].round(3)
pca_tab['weight'] = w_pca.round(3)
pca_tab.to_csv(TAB/'T3_pca_loadings_weights.csv'); print(pca_tab)
pd.DataFrame(W, index=list('DTVF')).round(3).to_csv(TAB/'T4_weights.csv'); pd.DataFrame(W, index=list('DTVF')).round(3)

# %% [markdown]
# ## 4. Hazard index (main specification: percentile-rank normalisation, arithmetic aggregation)

# %%
def normalise(M, how):
    if how == 'rank': return np.apply_along_axis(lambda c: stats.rankdata(c)/len(c), 0, M)
    if how == 'minmax': return (M-M.min(0))/(M.max(0)-M.min(0))
    if how == 'zscore':
        z = np.clip((M-M.mean(0))/M.std(0), -3, 3); return (z+3)/6
def aggregate(N, w, how):
    if how == 'arith': return N@w
    return np.exp((np.log(np.clip(N, 1e-3, 1))*w).sum(1))
Mh = Xh[list('DTVF')].values
Nmain = normalise(Mh, 'rank')
HZ = {name: aggregate(Nmain, w, 'arith') for name, w in W.items()}
p90 = {n: np.percentile(h, 90) for n, h in HZ.items()}
areaL = L(AREA)
rows = []
for n, h in HZ.items():
    hi = h >= p90[n]
    rows.append({'Scheme': n, 'P90 threshold': round(p90[n], 3), 'High-hazard cells': int(hi.sum()),
                 'High-hazard area (M km2)': round(areaL[hi].sum()/1e6, 3),
                 'Population in high-hazard cells (M)': round(np.nansum(L(pop)[hi])/1e6, 2),
                 'Jaccard overlap with Equal': round((hi & (HZ['Equal'] >= p90['Equal'])).sum()/(hi | (HZ['Equal'] >= p90['Equal'])).sum(), 2)})
    save_tif(MAPS/f'CCHI_{n.split()[0].lower()}_2017_2024.tif', to_grid(h))
T5 = pd.DataFrame(rows); T5.to_csv(TAB/'T5_weighting_scheme_comparison.csv', index=False); T5

# %% [markdown]
# ## 5. Monte Carlo uncertainty analysis (N = 1,000)
# Each run draws (i) weights from a flat Dirichlet(1,1,1,1), (ii) a normalisation (rank, min–max, z-score) and (iii) an aggregation rule (arithmetic, geometric). For every cell we record its percentile and whether it falls in the national top decile.

# %%
rng = np.random.default_rng(42); NMC = 1000
pct = np.zeros((NMC, Mh.shape[0]), 'float32'); top = np.zeros(Mh.shape[0])
norms = {h: normalise(Mh, h) for h in ['rank', 'minmax', 'zscore']}
for r in range(NMC):
    w = rng.dirichlet(np.ones(4)); nh = rng.choice(list(norms)); ag = rng.choice(['arith', 'geom'])
    h = aggregate(norms[nh], w, ag); pr = stats.rankdata(h)/len(h); pct[r] = pr; top += pr >= 0.9
p_top = top/NMC; med = np.median(pct, 0); width = np.percentile(pct, 95, 0)-np.percentile(pct, 5, 0)
robust = p_top >= 0.8
mc = pd.DataFrame({'Metric': ['Cells with P(top decile) >= 0.8 (robust hotspots)', 'Robust hotspot area (M km2)',
                              'Median 90% percentile-interval width', 'Spearman(main Equal, MC median)'],
                   'Value': [int(robust.sum()), round(areaL[robust].sum()/1e6, 3), round(float(np.median(width)), 3),
                             round(stats.spearmanr(HZ['Equal'], med)[0], 3)]})
mc.to_csv(TAB/'T6_monte_carlo_summary.csv', index=False)
for nm, v in [('MC_median_percentile', med), ('MC_prob_top_decile', p_top), ('MC_interval_width', width)]: save_tif(MAPS/f'{nm}.tif', to_grid(v))
mc

# %% [markdown]
# ## 6. Exposure, vulnerability and risk
# E = percentile rank of log10(1 + persons km⁻²); S = percentile rank of −IRSD (higher = more disadvantaged). Risk = (H · E · S)^(1/3) on populated cells with an IRSD value (persons km⁻² ≥ 0.1).

# %%
popL, popdL, irsdL = L(pop), L(popd), L(irsd)
inh = (popdL >= 0.1) & np.isfinite(irsdL)
H = HZ['Equal']
Hr = stats.rankdata(H[inh])/inh.sum(); Er = stats.rankdata(np.log10(1+popdL[inh]))/inh.sum(); Sr = stats.rankdata(-irsdL[inh])/inh.sum()
risk = np.full(H.shape, np.nan); risk[inh] = (Hr*Er*Sr)**(1/3)
Eg = np.full(H.shape, np.nan); Eg[inh] = Er; Sg = np.full(H.shape, np.nan); Sg[inh] = Sr
save_tif(MAPS/'Exposure_rank.tif', to_grid(Eg)); save_tif(MAPS/'Vulnerability_rank.tif', to_grid(Sg)); save_tif(MAPS/'Risk_2017_2024.tif', to_grid(risk))
print('inhabited cells:', inh.sum(), ' population covered (M):', round(popL[inh].sum()/1e6, 2))
r90 = np.nanpercentile(risk, 90); hr = risk >= r90
print('high-risk cells (top decile of inhabited):', np.nansum(hr), ' population (M):', round(popL[hr].sum()/1e6, 2))
print('Spearman(H, risk) on inhabited cells:', round(stats.spearmanr(H[inh], risk[inh])[0], 3))

# %% [markdown]
# ## 7. State summaries (states from ABS SA2 2021 boundaries)

# %%
sa2 = gpd.read_file(PROC/'sa2_2021_irsd.gpkg')
states = sa2.dissolve('STE_NAME21').reset_index()
states = states[states['STE_NAME21'].isin(['New South Wales', 'Victoria', 'Queensland', 'South Australia', 'Western Australia', 'Tasmania', 'Northern Territory', 'Australian Capital Territory'])]
sid = rasterize([(g, i) for i, g in enumerate(states.geometry)], out_shape=(NROW, NCOL), transform=TRANSFORM, fill=-1, dtype='int32')
sidL = L(sid); hh = HZ['Equal'] >= p90['Equal']
rows = []
for i, st in enumerate(states['STE_NAME21']):
    m = sidL == i
    if m.sum() == 0: continue
    rows.append({'State/Territory': st, 'Cells': int(m.sum()), 'Mean hazard (Equal)': round(H[m].mean(), 3),
                 'High-hazard area share (%)': round(100*areaL[m & hh].sum()/areaL[m].sum(), 1),
                 'Robust-hotspot area share (%)': round(100*areaL[m & robust].sum()/areaL[m].sum(), 1),
                 'Mean D': round(Xh['D'][m].mean(), 3), 'Mean T': round(Xh['T'][m].mean(), 3), 'Mean V': round(Xh['V'][m].mean(), 3), 'Mean F': round(Xh['F'][m].mean(), 3),
                 'Population in top-decile risk cells (k)': round(np.nansum(popL[m & (risk >= r90)])/1e3, 1)})
T7 = pd.DataFrame(rows).sort_values('Mean hazard (Equal)', ascending=False); T7.to_csv(TAB/'T7_state_summary.csv', index=False); T7

# %% [markdown]
# ## 8. SA2-level risk ranking (policy units)
# Hazard is averaged population-weighted over each SA2 using the 1 km WorldPop grid; exposure = SA2 population density; vulnerability = SA2 IRSD.

# %%
g1 = np.load(PROC/'grid_1km.npz'); sa2_idx, gidx, pop1k = g1['sa2_idx'], g1['gidx'], g1['pop1k']
Hg = to_grid(H).ravel(); h1k = np.where(gidx >= 0, Hg[np.maximum(gidx, 0)], np.nan)
m = (sa2_idx >= 0) & np.isfinite(h1k) & (pop1k > 0)
nS = len(sa2)
num = np.bincount(sa2_idx[m], weights=(pop1k*h1k)[m], minlength=nS); den = np.bincount(sa2_idx[m], weights=pop1k[m], minlength=nS)
sa2['hazard_popw'] = np.where(den > 0, num/np.maximum(den, 1e-9), np.nan)
sa2['pop2020'] = np.bincount(sa2_idx[sa2_idx >= 0], weights=pop1k[sa2_idx >= 0], minlength=nS)
sa2['area_km2'] = sa2.to_crs('EPSG:3577').area/1e6
sa2['popdens'] = sa2['pop2020']/sa2['area_km2']
v = sa2.dropna(subset=['hazard_popw', 'IRSD']).query('pop2020 >= 100').copy()
v['H_r'] = v['hazard_popw'].rank(pct=True); v['E_r'] = np.log10(1+v['popdens']).rank(pct=True); v['S_r'] = (-v['IRSD']).rank(pct=True)
v['risk'] = (v['H_r']*v['E_r']*v['S_r'])**(1/3)
v[['SA2_CODE21', 'SA2_NAME21', 'STE_NAME21', 'pop2020', 'popdens', 'IRSD', 'hazard_popw', 'H_r', 'E_r', 'S_r', 'risk']].sort_values('risk', ascending=False).to_csv(TAB/'T8_SA2_risk_all.csv', index=False)
top20 = v.sort_values('risk', ascending=False).head(20)[['SA2_NAME21', 'STE_NAME21', 'pop2020', 'IRSD', 'hazard_popw', 'risk']].round(3)
top20.to_csv(TAB/'T8_SA2_risk_top20.csv', index=False)
g_out = v[['SA2_CODE21', 'SA2_NAME21', 'STE_NAME21', 'pop2020', 'IRSD', 'hazard_popw', 'risk', 'geometry']].copy()
g_out['geometry'] = g_out.geometry.simplify(0.002, preserve_topology=True)   # ~200 m tolerance keeps the file small
g_out.to_file(MAPS/'SA2_risk_2017_2024.gpkg', driver='GPKG')
print('SA2s ranked:', len(v)); top20

# %% [markdown]
# ## 9. Temporal evolution 2001–2024 (annual hazard index)
# Annual indicators are percentile-ranked within the pooled 2001–2024 cell-year distribution so that years are comparable; the annual index uses equal weights. Trends: Theil–Sen slope with Mann–Kendall (Kendall τ) test.

# %%
A = np.stack([ann[k][:, land] for k in 'DTVF'], -1)          # (NY, cells, 4)
flat = A.reshape(-1, 4); Nr = np.full_like(flat, np.nan)
for j in range(4):
    okj = np.isfinite(flat[:, j]); Nr[okj, j] = stats.rankdata(flat[okj, j])/okj.sum()
Hy = np.nanmean(Nr, 1).reshape(NY, -1)
thr = np.nanpercentile(Hy, 90)
wts = areaL/areaL.sum()
ts = pd.DataFrame({'year': YEARS, 'hazard_mean': np.nansum(Hy*wts, 1),
                   'area_high_pct': 100*np.nansum((Hy >= thr)*wts, 1),
                   **{f'{k}_mean': np.nansum(np.nan_to_num(ann[k][:, land])*wts, 1) for k in 'DTVF'}})
ts.round(4).to_csv(TAB/'T9_annual_timeseries.csv', index=False)
trend = []
for col in ts.columns[1:]:
    s = stats.theilslopes(ts[col], ts['year']); tau = stats.kendalltau(ts['year'], ts[col])
    trend.append({'Series': col, 'Theil-Sen slope /decade': round(10*s[0], 4), 'Kendall tau': round(tau[0], 3), 'p': round(tau[1], 4)})
T10 = pd.DataFrame(trend); T10.to_csv(TAB/'T10_trends.csv', index=False)
print(ts.round(3).to_string(index=False)); T10

# %% [markdown]
# ## 10. Figures

# %%
outline = states.copy()
def mapax(ax, grid, title, cmap='Oranges', vmin=None, vmax=None, label='', cbar=True):
    m = np.ma.masked_invalid(grid)
    im = ax.imshow(m, extent=EXT, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    outline.boundary.plot(ax=ax, color='#52514e', linewidth=0.35)
    ax.set_xlim(112, 154.5); ax.set_ylim(-44, -10); ax.set_title(title, loc='left', fontsize=9.5)
    ax.set_xticks([115, 125, 135, 145, 155][:-1]); ax.set_yticks([-40, -30, -20])
    ax.set_xticklabels([f'{x}°E' for x in [115, 125, 135, 145]]); ax.set_yticklabels([f'{-y}°S' for y in [-40, -30, -20]])
    ax.tick_params(labelsize=7, length=2); ax.set_xlabel(''); ax.set_ylabel('')
    if cbar:
        cb = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.02); cb.set_label(label, fontsize=8); cb.ax.tick_params(labelsize=7)
    return im

# Figure 1 – study area and population density
fig, ax = plt.subplots(figsize=(7, 5.2))
pdg = np.where(land, np.log10(1+popd), np.nan)
mapax(ax, pdg, 'Study area: analysis grid (0.25°) and population density (WorldPop 2020)', cmap='Blues', label='log10(1 + persons km$^{-2}$)')
for nm, (x, y) in {'Sydney': (151.21, -33.87), 'Melbourne': (144.96, -37.81), 'Brisbane': (153.03, -27.47), 'Perth': (115.86, -31.95),
                   'Adelaide': (138.6, -34.93), 'Darwin': (130.84, -12.46), 'Hobart': (147.33, -42.88), 'Alice Springs': (133.88, -23.7)}.items():
    ax.plot(x, y, 'o', ms=3, color='#0b0b0b'); ax.annotate(nm, (x, y), xytext=(3, 3), textcoords='offset points', fontsize=7)
fig.tight_layout(); fig.savefig(FIG/'Fig1_study_area.png'); plt.close(fig)

# Figure 3 – the four hazard indicators
fig, axs = plt.subplots(2, 2, figsize=(10, 7.6))
lab = {'D': 'share of months PDSI ≤ −2', 'T': 'share of months Tmax z ≥ +1', 'V': 'share of months NDVI z ≤ −1', 'F': 'mean annual burned fraction'}
for ax, k, cm, l in zip(axs.flat, 'DTVF', ['Blues', 'Oranges', 'Greens', 'Reds'], 'abcd'):
    g = np.where(land, per[k], np.nan); vmax = np.nanpercentile(g, 99)
    mapax(ax, g, f'({l}) {NAMES[k]} (2017–2024)', cmap=cm, vmin=0, vmax=vmax, label=lab[k])
fig.tight_layout(); fig.savefig(FIG/'Fig3_hazard_indicators.png'); plt.close(fig)

# Figure 4 – CCHI (equal weights) and Monte Carlo robustness
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
mapax(axs[0], to_grid(HZ['Equal']), '(a) Compound Climate Hazard Index, equal weights', cmap='Oranges', vmin=0, vmax=1, label='CCHI (0–1)')
mapax(axs[1], to_grid(p_top), '(b) Probability of top-decile hazard (1,000 MC runs)', cmap='Purples', vmin=0, vmax=1, label='P(top 10 %)')
fig.tight_layout(); fig.savefig(FIG/'Fig4_CCHI_and_uncertainty.png'); plt.close(fig)

# Figure 5 – weighting schemes
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, (n, h), l in zip(axs, HZ.items(), 'abc'):
    mapax(ax, to_grid(h), f'({l}) {n} weights', cmap='Oranges', vmin=0, vmax=1, label='CCHI', cbar=(l == 'c'))
    hi = to_grid((h >= p90[n]).astype(float)); ax.contour(np.where(np.isfinite(hi), hi, 0), levels=[0.5], extent=[LON0, LON1, LAT1, LAT0], colors='#0b0b0b', linewidths=0.6, origin='upper')
fig.tight_layout(); fig.savefig(FIG/'Fig5_weighting_schemes.png'); plt.close(fig)

# Figure 6 – exposure, vulnerability, risk
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
mapax(axs[0], to_grid(Eg), '(a) Exposure (rank)', cmap='Blues', vmin=0, vmax=1, label='percentile')
mapax(axs[1], to_grid(Sg), '(b) Vulnerability: SEIFA IRSD disadvantage (rank)', cmap='Purples', vmin=0, vmax=1, label='percentile')
mapax(axs[2], to_grid(risk), '(c) Climate risk = (H·E·S)$^{1/3}$', cmap='Reds', vmin=0, vmax=1, label='risk')
fig.tight_layout(); fig.savefig(FIG/'Fig6_exposure_vulnerability_risk.png'); plt.close(fig)

# Figure 7 – temporal evolution
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for k in 'DTVF':
    y = ts[f'{k}_mean']; axs[0].plot(ts['year'], y, color=CAT[k], lw=2)
    axs[0].annotate(NAMES[k], (ts['year'].iloc[-1], y.iloc[-1]), xytext=(4, 0), textcoords='offset points', fontsize=7.5, color='#0b0b0b', va='center')
axs[0].set_xlim(2000.5, 2029); axs[0].set_ylabel('area-weighted national mean'); axs[0].set_title('(a) Hazard indicators, 2001–2024', loc='left', fontsize=9.5)
axs[0].axvspan(2016.5, 2024.5, color='#e6e6e3', zorder=0)
axs[1].bar(ts['year'], ts['area_high_pct'], color='#eb6834', width=0.7)
axs[1].axhline(10, color='#52514e', lw=0.8, ls='--'); axs[1].set_ylabel('% of land area in high hazard (pooled P90)')
axs[1].set_title('(b) Extent of high compound hazard', loc='left', fontsize=9.5)
for ax in axs: ax.grid(axis='y', color='#e6e6e3', lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG/'Fig7_timeseries.png'); plt.close(fig)
print(sorted(p.name for p in FIG.glob('*.png')))

# %%
# Save objects needed by notebook 03
np.savez_compressed(PROC/'index_outputs.npz', land_analysis=land, H_equal=to_grid(HZ['Equal']), H_expert=to_grid(HZ['Expert']), H_pca=to_grid(HZ['PCA (OECD)']),
                    p_top=to_grid(p_top), risk=to_grid(risk), w_pca=w_pca)

# %%
# Figure 2 – workflow
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis('off')
def box(x, y, w, h, txt, fc='#f3f3f1'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec='#52514e', lw=0.8))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=7.6, wrap=True)
def arrow(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', color='#52514e', lw=0.8))
inputs = [('TerraClimate PDSI\n(monthly, 1/24°)', '#dbe8f8'), ('TerraClimate Tmax\n(monthly, 1/24°)', '#fbe1d6'), ('MODIS MOD13A1 NDVI\n(16-day, 500 m)', '#d4f0e4'),
          ('MODIS MCD64A1\nburned area (500 m)', '#fbecc6'), ('WorldPop 2020\npopulation (1 km)', '#e6e6e3'), ('ABS SEIFA 2021 IRSD\n(SA2)', '#e6e6e3')]
for i, (t, c) in enumerate(inputs): box(0.1+i*1.65, 5.2, 1.5, 0.8, t, c)
box(0.1, 4.0, 6.5, 0.75, 'Land-only 0.25° grid (2001–2024) · standardized monthly anomalies vs 2001–2016 climatology')
box(6.85, 4.0, 3.05, 0.75, 'Exposure E = log population density\nVulnerability S = population-weighted IRSD')
for i in range(4): arrow(0.85+i*1.65, 5.2, 0.85+i*1.65, 4.75)
for i in [4, 5]: arrow(0.85+i*1.65, 5.2, 0.85+i*1.65 if i == 5 else 7.6, 4.75)
box(0.1, 2.8, 6.5, 0.75, 'Hazard indicators 2017–2024: D (PDSI ≤ −2), T (Tmax z ≥ 1), V (NDVI z ≤ −1), F (burned fraction)')
arrow(3.35, 4.0, 3.35, 3.55)
box(0.1, 1.55, 3.15, 0.85, 'Compound Climate Hazard Index\nequal · expert · PCA (OECD) weights')
box(3.45, 1.55, 3.15, 0.85, 'Monte Carlo uncertainty (N = 1,000)\nweights · normalisation · aggregation')
arrow(1.7, 2.8, 1.7, 2.4); arrow(5.0, 2.8, 5.0, 2.4)
box(6.85, 1.55, 3.05, 0.85, 'Risk = (H · E · S)$^{1/3}$\ngrid cells and SA2 ranking')
arrow(6.6, 1.97, 6.85, 1.97); arrow(8.4, 4.0, 8.4, 2.4)
box(0.1, 0.2, 9.8, 0.85, 'Independent validation: Black Summer 2019–20 (MODIS & agency perimeters, pre-season predictors) · every fire year 2004–2024 · RF / logistic regression with spatial block CV', '#ecebf7')
arrow(1.7, 1.55, 1.7, 1.05); arrow(5.0, 1.55, 5.0, 1.05)
fig.savefig(FIG/'Fig2_workflow.png', bbox_inches='tight'); plt.close(fig)

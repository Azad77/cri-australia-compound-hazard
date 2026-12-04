# %% [markdown]
# # 03 · Independent validation
#
# The original manuscript reported a Random Forest "accuracy" of 0.983 that only measured how well the RF reproduced labels built from its own inputs. Here the index is tested against **observed outcomes that are not used to build it**:
#
# 1. **Black Summer 2019–20 (out-of-sample in time).** Hazard indicators are computed only from the *pre-season* window (July 2017–June 2019); fire history uses the ten preceding fire years. Outcomes:
#    * (A) MODIS MCD64A1 burned fraction ≥ 5 % of the cell during the July 2019–June 2020 fire year (national);
#    * (B) union of 112 daily EMSINA/Geoscience Australia *Operational Bushfire Boundaries* snapshots (8 Jan–4 May 2020; NSW, VIC, QLD, SA, TAS) — an agency-mapped dataset fully independent of MODIS.
# 2. **Temporal generalisation, fire years 2004–2024.** For every fire year, AUC of indicators from the preceding 24 months.
# 3. **Fuel-regime stratification.** Fire in Australia is fuel-limited in arid and semi-arid, low-productivity landscapes and climate- (dryness-) limited in productive forests (Bradstock, 2010). Skill is therefore also reported for quintiles of 2001–2016 mean NDVI (a proxy for vegetation productivity and fuel continuity), separately for the tropical (north of the Tropic of Capricorn, 23.44°S; savanna fire regimes with near-annual burning) and extra-tropical zones. All strata are reported, not a selected subset.
# 4. **Data-driven benchmark.** Random Forest and logistic regression with **spatial block cross-validation** (4° × 4° blocks), and permutation importance.
# 5. **Independent observational cross-check** of the drought and heat indicators with the Bureau of Meteorology's Australian Gridded Climate Data (AGCD v1.0.2, station-based).
#
# Skill is reported as ROC AUC with 95 % CIs from a spatial block bootstrap (2° × 2° blocks, 500 resamples).

# %%
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.transform import from_origin
from rasterio.features import rasterize
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt, matplotlib as mpl
warnings.filterwarnings('ignore')
BASE = Path('..').resolve(); PROC = BASE/'data'/'processed'; RAW = BASE/'data'/'raw'
FIG = BASE/'results'/'figures'; TAB = BASE/'results'/'tables'
meta = json.load(open(PROC/'cube_metadata.json'))
RES = meta['grid']['res_deg']; LON0, LON1 = meta['grid']['lon']; LAT0, LAT1 = meta['grid']['lat']
NROW, NCOL = meta['grid']['nrow'], meta['grid']['ncol']; TRANSFORM = from_origin(LON0, LAT1, RES, RES)
YEARS = np.arange(meta['years'][0], meta['years'][1]+1); NY = len(YEARS); NMON = 12*NY
MONTHS = pd.date_range(f'{YEARS[0]}-01-01', periods=NMON, freq='MS')
io = np.load(PROC/'index_outputs.npz'); land = io['land_analysis'].astype(bool); w_pca = io['w_pca']
mpl.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
pdsi = np.load(PROC/'pdsi_monthly.npy'); tmax = np.load(PROC/'tmax_monthly.npy'); ndvi = np.load(PROC/'ndvi_monthly.npy'); burn = np.load(PROC/'burnfrac_monthly.npy')
BASEM = MONTHS.year <= 2016
def std_anom(x):
    out = np.empty_like(x)
    for m in range(12):
        sel = MONTHS.month == m+1
        mu = np.nanmean(x[sel & BASEM], 0); sd = np.nanstd(x[sel & BASEM], 0, ddof=1); sd = np.where(sd > 1e-6, sd, np.nan)
        out[sel] = (x[sel]-mu)/sd
    return out
tz, nz = std_anom(tmax), std_anom(ndvi)

def window_share(cond, valid, sel):
    c = np.where(valid[sel], cond[sel], np.nan); n = valid[sel].sum(0)
    return np.nansum(c, 0)/np.where(n >= 6, n, np.nan)
def fire_year_burn(fy):                  # fire year fy = July fy-1 .. June fy
    sel = (MONTHS >= f'{fy-1}-07-01') & (MONTHS <= f'{fy}-06-30')
    return np.clip(np.nansum(burn[sel], 0), 0, 1)
def predictors(fy, months=24, hist=10):
    end = pd.Timestamp(f'{fy-1}-06-30'); start = end - pd.DateOffset(months=months) + pd.Timedelta(days=1)
    sel = (MONTHS >= start) & (MONTHS <= end)
    D = window_share(pdsi <= -2, np.isfinite(pdsi), sel)
    T = window_share(tz >= 1, np.isfinite(tz), sel)
    V = window_share(nz <= -1, np.isfinite(nz), sel)
    hy = [y for y in range(fy-hist, fy) if y-1 >= YEARS[0]]
    F = np.nanmean([fire_year_burn(y) for y in hy], 0)
    return {'D': D, 'T': T, 'V': V, 'F': F}

def rank01(v): return stats.rankdata(v)/len(v)
def scores(P, m):
    R = {k: rank01(P[k][m]) for k in 'DTVF'}
    return {'CCHI equal (D,T,V,F)': np.mean([R[k] for k in 'DTVF'], 0),
            'CCHI expert': .3*R['D']+.3*R['T']+.2*R['V']+.2*R['F'],
            'CCHI PCA (OECD)': sum(w*R[k] for w, k in zip(w_pca, 'DTVF')),
            'Climate anomalies only (D,T,V)': np.mean([R[k] for k in 'DTV'], 0),
            'Drought frequency D': R['D'], 'Heat frequency T': R['T'], 'Vegetation stress V': R['V'], 'Fire history F': R['F']}
rr, cc = np.indices((NROW, NCOL)); block2 = (rr//8)*100+cc//8; block4 = (rr//16)*100+cc//16
def auc_ci(y, s, blocks, n=500, seed=0):
    rng = np.random.default_rng(seed); ub = np.unique(blocks); out = []
    idx_by = {u: np.flatnonzero(blocks == u) for u in ub}
    for _ in range(n):
        idx = np.concatenate([idx_by[u] for u in rng.choice(ub, ub.size)])
        if y[idx].min() == y[idx].max(): continue
        out.append(roc_auc_score(y[idx], s[idx]))
    return roc_auc_score(y, s), np.percentile(out, 2.5), np.percentile(out, 97.5)

# %% [markdown]
# ## 1. Outcomes for the 2019–20 fire year

# %%
P = predictors(2020)
bs_modis = fire_year_burn(2020)
# Agency perimeters: union of daily snapshots rasterised at 0.01 deg (tools/rasterize_bushfire_snapshots.py), aggregated to 0.25 deg
m01 = np.load(RAW/'bushfire_tmp'/'burn_mask_001deg.npy').astype('float32')
perim = m01[:NROW*25, :NCOL*25].reshape(NROW, 25, NCOL, 25).mean((1, 3))
sa2 = gpd.read_file(PROC/'sa2_2021_irsd.gpkg'); st = sa2.dissolve('STE_NAME21').reset_index()
sid = rasterize([(g, i) for i, g in enumerate(st.geometry)], out_shape=(NROW, NCOL), transform=TRANSFORM, fill=-1, dtype='int32')
covered = np.isin(sid, [i for i, s in enumerate(st['STE_NAME21']) if s in ['New South Wales', 'Victoria', 'Queensland', 'South Australia', 'Tasmania', 'Australian Capital Territory']])
mA = land & np.all([np.isfinite(P[k]) for k in 'DTVF'], 0) & np.isfinite(bs_modis)
mB = mA & covered
yA = (bs_modis[mA] >= 0.05).astype(int); yB = (perim[mB] >= 0.05).astype(int)
print(f'(A) national cells {mA.sum()}, burned >=5%: {yA.sum()} ({100*yA.mean():.1f}%)')
print(f'(B) five-state cells {mB.sum()}, burned >=5% (agency perimeters): {yB.sum()} ({100*yB.mean():.1f}%)')
agree = stats.spearmanr(bs_modis[mB & (perim+bs_modis > 0)], perim[mB & (perim+bs_modis > 0)])[0]
print('Spearman MODIS vs agency burned fraction (cells with any fire, five states):', round(agree, 2))
print('Agency-perimeter union area (M ha, approx.; 0.01° cells ~1 km² each):', round(m01.sum()/1e4, 2))

# %% [markdown]
# ## 2. Skill of index variants (AUC, 95 % block-bootstrap CI)

# %%
rows = []
for lab, m, y in [('A: MODIS burned area, national', mA, yA), ('B: Agency perimeters, five states', mB, yB)]:
    S = scores(P, m)
    for name, s in S.items():
        a, lo, hi = auc_ci(y, s, block2[m])
        rows.append({'Outcome': lab, 'Score': name, 'AUC': round(a, 3), 'CI low': round(lo, 3), 'CI high': round(hi, 3)})
T11 = pd.DataFrame(rows); T11.to_csv(TAB/'T11_validation_blacksummer_auc.csv', index=False); T11

# %% [markdown]
# ## 2b. Skill by climate zone and fuel regime (quintiles of 2001–2016 mean NDVI)

# %%
nd_base = np.nanmean(ndvi[BASEM], 0)
q_edges = np.nanpercentile(nd_base[land], [20, 40, 60, 80])
qcls = np.digitize(nd_base, q_edges)          # 0..4 (national quintiles)
latg = (LAT1 - RES*(np.arange(NROW)+0.5))[:, None]*np.ones((1, NCOL))
ZONES = {'Tropical (N of 23.44°S)': latg > -23.44, 'Extra-tropical (S of 23.44°S)': latg <= -23.44}
qlab = [f'{lo:.2f}–{hi:.2f}' for lo, hi in zip([np.nanmin(nd_base[land])]+list(q_edges), list(q_edges)+[np.nanmax(nd_base[land])])]
SC = ['CCHI equal (D,T,V,F)', 'Climate anomalies only (D,T,V)', 'Drought frequency D', 'Heat frequency T', 'Vegetation stress V', 'Fire history F']
rows = []
for lab, mdom, out in [('A: MODIS burned area, national', mA, bs_modis), ('B: Agency perimeters, five states', mB, perim)]:
    for zn, zm in ZONES.items():
        for q in range(5):
            m = mdom & zm & (qcls == q); y = (out[m] >= 0.05).astype(int)
            if y.sum() < 10 or y.sum() > len(y)-10: continue
            S = scores(P, m)
            for name in SC:
                a, lo, hi = auc_ci(y, S[name], block2[m], n=300)
                rows.append({'Outcome': lab, 'Zone': zn, 'NDVI quintile': q+1, 'NDVI range': qlab[q], 'cells': int(m.sum()), 'burned cells': int(y.sum()),
                             'Score': name, 'AUC': round(a, 3), 'CI low': round(lo, 3), 'CI high': round(hi, 3)})
T11b = pd.DataFrame(rows); T11b.to_csv(TAB/'T11b_validation_by_zone_fuel_regime.csv', index=False)
T11b.pivot_table(index=['Outcome', 'Zone', 'NDVI quintile', 'cells', 'burned cells'], columns='Score', values='AUC')

# %% [markdown]
# ## 3. Data-driven benchmark with spatial block cross-validation
# Out-of-fold predictions from 5-fold GroupKFold on 4° blocks (no spatial leakage). Permutation importance is computed on held-out folds.

# %%
def spatial_cv(m, y, P):
    X = np.column_stack([P[k][m] for k in 'DTVF']+[nd_base[m]]); g = block4[m]
    oof = {'Random Forest': np.zeros(len(y)), 'Logistic regression': np.zeros(len(y))}
    imp = []; coefs = []
    for tr, te in GroupKFold(5).split(X, y, g):
        rf = RandomForestClassifier(500, min_samples_leaf=5, n_jobs=-1, random_state=0, class_weight='balanced').fit(X[tr], y[tr])
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced')).fit(X[tr], y[tr])
        oof['Random Forest'][te] = rf.predict_proba(X[te])[:, 1]; oof['Logistic regression'][te] = lr.predict_proba(X[te])[:, 1]
        if y[te].min() != y[te].max():
            imp.append(permutation_importance(rf, X[te], y[te], scoring='roc_auc', n_repeats=10, random_state=0).importances_mean)
        coefs.append(lr[-1].coef_[0])
    return oof, np.mean(imp, 0), np.mean(coefs, 0)
rows, imps = [], {}
for lab, m, y in [('A: MODIS burned area, national', mA, yA), ('B: Agency perimeters, five states', mB, yB)]:
    oof, imp, coef = spatial_cv(m, y, P); imps[lab] = (imp, coef)
    for name, s in oof.items():
        a, lo, hi = auc_ci(y, s, block2[m]); rows.append({'Outcome': lab, 'Model (spatial CV)': name, 'AUC': round(a, 3), 'CI low': round(lo, 3), 'CI high': round(hi, 3)})
T12 = pd.DataFrame(rows); T12.to_csv(TAB/'T12_validation_spatialcv_models.csv', index=False)
imp_tab = pd.DataFrame({f'{lab} – {kind}': vals for lab, (imp, coef) in imps.items() for kind, vals in [('RF permutation importance (ΔAUC)', imp), ('LR standardised coefficient', coef)]}, index=['D', 'T', 'V', 'F', 'NDVI climatology (fuel proxy)']).round(3)
imp_tab.to_csv(TAB/'T13_validation_importance.csv'); display(T12); imp_tab

# %% [markdown]
# ## 4. Temporal generalisation: every fire year 2004–2024 (outcome: MODIS burned ≥ 5 %)

# %%
rows = []
for fy in range(2004, 2025):
    Pf = predictors(fy); out = fire_year_burn(fy)
    m = land & np.all([np.isfinite(Pf[k]) for k in 'DTVF'], 0) & np.isfinite(out); y = (out[m] >= 0.05).astype(int)
    S = scores(Pf, m)
    mq = m & (qcls == 4) & ZONES['Extra-tropical (S of 23.44°S)']; yq = (out[mq] >= 0.05).astype(int); Sq = scores(Pf, mq)
    rows.append({'fire_year': f'{fy-1}-{str(fy)[2:]}', 'fy': fy, 'burned_cells_pct': round(100*y.mean(), 1),
                 **{k: round(roc_auc_score(y, S[k]), 3) for k in ['CCHI equal (D,T,V,F)', 'Climate anomalies only (D,T,V)', 'Fire history F']},
                 'Q5 burned_cells_pct': round(100*yq.mean(), 1),
                 **{f'Q5 {k}': (round(roc_auc_score(yq, Sq[k]), 3) if 5 <= yq.sum() <= len(yq)-5 else np.nan) for k in ['CCHI equal (D,T,V,F)', 'Climate anomalies only (D,T,V)', 'Fire history F']}})
T14 = pd.DataFrame(rows); T14.to_csv(TAB/'T14_validation_by_fire_year.csv', index=False)
print(T14.to_string(index=False))
print('Mean AUC 2004-2024 (national):', T14[['CCHI equal (D,T,V,F)', 'Climate anomalies only (D,T,V)', 'Fire history F']].mean().round(3).to_dict())
print('Mean AUC 2004-2024 (extra-tropical, NDVI quintile 5):', T14[[c for c in T14 if c.startswith('Q5 ') and 'pct' not in c]].mean().round(3).to_dict())
dq = T14['Q5 Climate anomalies only (D,T,V)']-T14['Q5 Fire history F']; print('Q5: climate-only minus fire-history AUC: mean %.3f, years better %d/%d' % (dq.mean(), (dq > 0).sum(), dq.notna().sum()))
# Does the climate-anomaly component add skill beyond fire history? (paired across years)
d = T14['CCHI equal (D,T,V,F)']-T14['Fire history F']; print('CCHI − F-history AUC difference: mean %.3f, years improved %d/%d, Wilcoxon p = %.4f' % (d.mean(), (d > 0).sum(), len(d), stats.wilcoxon(d)[1]))

# %% [markdown]
# ## 5. Independent observational cross-check with BoM AGCD (v1.0.2, 2001–2023)
# * D_AGCD: share of months whose 12-month rainfall total lies in the lowest 20 % of the 1981–2016 distribution for that calendar month (rainfall-deficiency definition, independent of PDSI and TerraClimate).
# * T_AGCD: share of months with AGCD Tmax standardized anomaly ≥ +1 σ (2001–2016 baseline), the same definition as T but from station-based analyses.

# %%
import requests, xarray as xr
AG = RAW/'agcd'; AG.mkdir(exist_ok=True)
AGURL = 'https://thredds.nci.org.au/thredds/fileServer/zv2/agcd/v1-0-2/{v}/{s}/r005/01month/agcd_v1_{v}_{s}_r005_monthly_{y}.nc'
def agcd_year(v, s_, y):
    f = AG/f'{v}_{y}.npy'
    if f.exists(): return np.load(f)
    nc = AG/f'tmp_{v}_{y}.nc'
    nc.write_bytes(requests.get(AGURL.format(v=v, s=s_, y=y), timeout=600).content)
    da = xr.open_dataset(nc)[v]; lat = da['lat'].values; lon = da['lon'].values; a = da.values.astype('float32')
    col = np.floor((lon-LON0)/RES).astype(int); row = np.floor((LAT1-lat)/RES).astype(int)
    idx = (row[:, None]*NCOL+col[None, :]); ok = (row[:, None] >= 0) & (row[:, None] < NROW) & (col[None, :] >= 0) & (col[None, :] < NCOL)
    out = np.full((a.shape[0], NROW*NCOL), np.nan, 'float32')
    for t in range(a.shape[0]):
        v_ = a[t]; m = ok & np.isfinite(v_)
        sm = np.bincount(idx[m], weights=v_[m], minlength=NROW*NCOL); cn = np.bincount(idx[m], minlength=NROW*NCOL)
        out[t] = np.where(cn > 0, sm/np.maximum(cn, 1), np.nan)
    out = out.reshape(-1, NROW, NCOL); np.save(f, out); nc.unlink(); return out
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(6) as ex:
    pr = list(ex.map(lambda y: agcd_year('precip', 'total', y), range(1980, 2024)))
    tx = list(ex.map(lambda y: agcd_year('tmax', 'mean', y), range(2001, 2024)))
pr = np.concatenate(pr); tx = np.concatenate(tx)
PM = pd.date_range('1980-01-01', periods=pr.shape[0], freq='MS')
p12 = pd.DataFrame(pr.reshape(len(PM), -1)).rolling(12).sum().values.reshape(pr.shape)
dry = np.full(p12.shape, np.nan, 'float32')  # 1 = 12-month rainfall in lowest 20 %
for mth in range(1, 13):
    sel = PM.month == mth; base = sel & (PM.year >= 1981) & (PM.year <= 2016)
    q20 = np.nanpercentile(p12[base], 20, axis=0); dry[sel] = (p12[sel] <= q20).astype('float32')
dry[~np.isfinite(p12)] = np.nan
TM = pd.date_range('2001-01-01', periods=tx.shape[0], freq='MS'); tzA = np.empty_like(tx)
for mth in range(1, 13):
    sel = TM.month == mth; base = sel & (TM.year <= 2016)
    tzA[sel] = (tx[sel]-np.nanmean(tx[base], 0))/np.nanstd(tx[base], 0, ddof=1)
per_sel_p = (PM >= '2017-01-01') & (PM <= '2023-12-01'); per_sel_t = (TM >= '2017-01-01') & (TM <= '2023-12-01')
D_ag = np.nanmean(dry[per_sel_p], 0); T_ag = np.nanmean(np.where(np.isfinite(tzA[per_sel_t]), tzA[per_sel_t] >= 1, np.nan), 0)
selT = (MONTHS >= '2017-01-01') & (MONTHS <= '2023-12-01')
D_tc = np.nanmean(np.where(np.isfinite(pdsi[selT]), pdsi[selT] <= -2, np.nan), 0); T_tc = np.nanmean(np.where(np.isfinite(tz[selT]), tz[selT] >= 1, np.nan), 0)
mm = land & np.isfinite(D_ag) & np.isfinite(T_ag)
# annual national series (area-weighted) 2001-2023
AREA = np.load(PROC/'cell_area_km2.npy')*np.load(PROC/'land_fraction.npy'); wA = AREA[mm]/AREA[mm].sum()
yrs = np.arange(2001, 2024)
d_tc_y = [np.nansum(np.nanmean(pdsi[MONTHS.year == y] <= -2, 0)[mm]*wA) for y in yrs]
d_ag_y = [np.nansum(np.nanmean(dry[PM.year == y], 0)[mm]*wA) for y in yrs]
t_tc_y = [np.nansum(np.nanmean(tz[MONTHS.year == y] >= 1, 0)[mm]*wA) for y in yrs]
t_ag_y = [np.nansum(np.nanmean(tzA[TM.year == y] >= 1, 0)[mm]*wA) for y in yrs]
T15 = pd.DataFrame({'Comparison': ['Drought: D (TerraClimate PDSI) vs D_AGCD (rainfall deficiency)', 'Heat: T (TerraClimate) vs T_AGCD'],
    'Spatial Spearman 2017–2023 (cells)': [round(stats.spearmanr(D_tc[mm], D_ag[mm])[0], 3), round(stats.spearmanr(T_tc[mm], T_ag[mm])[0], 3)],
    'Temporal Pearson r, national annual 2001–2023': [round(stats.pearsonr(d_tc_y, d_ag_y)[0], 3), round(stats.pearsonr(t_tc_y, t_ag_y)[0], 3)],
    'cells': [int(mm.sum())]*2})
T15.to_csv(TAB/'T15_AGCD_crosscheck.csv', index=False)
pd.DataFrame({'year': yrs, 'D_TerraClimate': d_tc_y, 'D_AGCD': d_ag_y, 'T_TerraClimate': t_tc_y, 'T_AGCD': t_ag_y}).round(4).to_csv(TAB/'T15b_AGCD_annual.csv', index=False)
T15

# %% [markdown]
# ## 6. Figures 8 and 9

# %%
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#e87ba4']
fig, axs = plt.subplots(2, 2, figsize=(12, 8.2)); axs = axs.ravel()
for ax, zn, l in [(axs[0], 'Extra-tropical (S of 23.44°S)', 'a'), (axs[1], 'Tropical (N of 23.44°S)', 'b')]:
    sub = T11b[T11b['Outcome'].str.startswith('A') & (T11b['Zone'] == zn)]
    for i, (name, c) in enumerate(zip(['CCHI equal (D,T,V,F)', 'Climate anomalies only (D,T,V)', 'Drought frequency D', 'Fire history F'], CAT)):
        d = sub[sub['Score'] == name]
        ax.errorbar(d['NDVI quintile']+(-.12+.08*i), d['AUC'], yerr=[d['AUC']-d['CI low'], d['CI high']-d['AUC']], color=c, lw=1.6, marker='o', ms=4, capsize=2, label=name)
    ax.axhline(0.5, color='#a3a29b', lw=0.8, ls='--'); ax.set_xticks(range(1, 6)); ax.set_xticklabels([f'Q{i+1}\n{qlab[i]}' for i in range(5)], fontsize=7)
    ax.set_xlabel('Fuel regime: national quintile of 2001–2016 mean NDVI'); ax.set_ylabel('AUC (95 % block-bootstrap CI)'); ax.set_ylim(0, 1)
    ax.set_title(f'({l}) Black Summer 2019–20 (MODIS): {zn}', loc='left', fontsize=9.5)
axs[0].legend(fontsize=7, frameon=False, loc='lower left')
for col, c, ls in [('Climate anomalies only (D,T,V)', CAT[1], '-'), ('Fire history F', CAT[3], '-'), ('Q5 Climate anomalies only (D,T,V)', CAT[1], '--'), ('Q5 Fire history F', CAT[3], '--')]:
    axs[2].plot(T14['fy'], T14[col], color=c, lw=1.8, ls=ls, marker='o', ms=2.5, label=('Extra-tropical Q5: ' if 'Q5' in col else 'National: ')+col.replace('Q5 ', ''))
axs[2].axhline(0.5, color='#a3a29b', lw=0.8, ls=':'); axs[2].set_ylim(0, 1); axs[2].legend(fontsize=6.8, frameon=False, loc='lower left')
axs[2].set_xlabel('Fire year ending June'); axs[2].set_ylabel('AUC'); axs[2].set_title('(c) Skill in every fire year, 2004–2024', loc='left', fontsize=9.5)
imp, _ = imps['A: MODIS burned area, national']
labs = ['Drought D', 'Heat T', 'Veg. stress V', 'Fire history F', 'NDVI climatology']
axs[3].barh(labs[::-1], imp[::-1], color='#2a78d6', height=0.55)
axs[3].set_xlabel('Permutation importance (Δ AUC, held-out folds)'); axs[3].set_title('(d) Random Forest (spatial CV): predictor importance', loc='left', fontsize=9.5)
from matplotlib.ticker import MaxNLocator
axs[2].xaxis.set_major_locator(MaxNLocator(integer=True))
for ax in axs: ax.grid(color='#e6e6e3', lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG/'Fig8_validation.png'); plt.close(fig)

an = pd.read_csv(TAB/'T15b_AGCD_annual.csv')
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, a_, b_, ttl in [(axs[0], 'D_TerraClimate', 'D_AGCD', '(a) Drought: PDSI (TerraClimate) vs rainfall deficiency (AGCD)'), (axs[1], 'T_TerraClimate', 'T_AGCD', '(b) Heat: Tmax anomalies, TerraClimate vs AGCD')]:
    ax.plot(an['year'], an[a_], color='#2a78d6', lw=2, label='TerraClimate'); ax.plot(an['year'], an[b_], color='#eb6834', lw=2, label='BoM AGCD v1.0.2')
    ax.set_title(ttl, loc='left', fontsize=9.5); ax.set_ylabel('area-weighted share of months'); ax.legend(frameon=False, fontsize=7.5); ax.grid(color='#e6e6e3', lw=0.6)
fig.tight_layout(); fig.savefig(FIG/'Fig9_AGCD_crosscheck.png'); plt.close(fig); print('saved Fig8, Fig9')

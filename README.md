# Compound climate hazard, exposure and socio-economic disadvantage across Australia, 2001–2024

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24835891.svg)](https://doi.org/10.5281/zenodo.24835891)

Code, processed data and outputs for the manuscript

> **Compound climate hazard, exposure and socio-economic disadvantage across Australia, 2001–2024: an anomaly-based index with uncertainty analysis and independent validation.**
> Azad Rasul (under review).

The workflow builds four hazard indicators on a land-only 0.25° grid for mainland Australia and Tasmania, each expressed relative to the local 2001–2016 climatology:

| Code | Indicator | Definition | Source |
|---|---|---|---|
| D | Drought frequency | share of months with PDSI ≤ −2 | TerraClimate |
| T | Heat frequency | share of months with Tmax anomaly ≥ +1σ | TerraClimate |
| V | Vegetation-stress frequency | share of months with NDVI anomaly ≤ −1σ | MODIS MOD13A1 C6.1 |
| F | Fire activity | annual burned fraction | MODIS MCD64A1 C6.1 |

These are combined into a Compound Climate Hazard Index (CCHI) under equal, expert and PCA (OECD/JRC) weights, with 1,000 Monte Carlo realisations of weights, normalisation and aggregation. Risk is the geometric mean of hazard, exposure (WorldPop 2020) and vulnerability (ABS SEIFA 2021 IRSD), at grid and SA2 level. The index is validated against Bureau of Meteorology AGCD analyses, the 2019–20 Black Summer fires (MODIS and agency-mapped perimeters) and every fire year 2004–2024.

No Google Earth Engine account is needed.

## Repository structure

```
notebooks/   01_data_acquisition, 02_index_construction, 03_validation (.ipynb + identical .py source)
tools/       unpack_cubes.py, rasterize_bushfire_snapshots.py, py2nb.py
data/
  processed/ monthly cubes 2001–2024 (compressed .npz, 288 × 136 × 168), land mask/fraction,
             cell area, population, IRSD grid, annual indicators, index outputs, cube_metadata.json
  raw/       ABS SEIFA 2021 SA2 table; rasterised union of the 2019–20 bushfire perimeters
results/
  figures/   Figures 1–9 (300 dpi)
  maps/      GeoTIFFs (EPSG:4326, 0.25°) and SA2_risk_2017_2024.gpkg
  tables/    every number reported in the manuscript (T1–T15)
```

## Quick start (reproduce the results from the shipped data)

```bash
pip install -r requirements.txt
cd tools && python unpack_cubes.py && cd ..          # restores the .npy cubes from the .npz files
cd notebooks
jupyter nbconvert --to notebook --execute 02_index_construction.ipynb   # ~3 min, Figures 1–7, Tables T1–T10
jupyter nbconvert --to notebook --execute 03_validation.ipynb           # ~5 min, Figures 8–9, Tables T11–T15
```

Notebook 03 also needs the BoM AGCD v1.0.2 monthly rainfall and Tmax grids, which it downloads from NCI THREDDS on first run.

## Full rebuild from the original sources

`notebooks/01_data_acquisition.ipynb` downloads all inputs and rebuilds `data/processed` (about 1.5 h on first run; downloads are cached). Two inputs must be placed in `data/raw/` by hand:

- `ne_10m_admin_0_countries.shp` (and companion files): Natural Earth 1:10m Admin 0 – Countries, https://www.naturalearthdata.com/
- `Operational_Bushfire_Boundaries.gdb`: EMSINA / Geoscience Australia Operational Bushfire Boundaries (daily snapshots, 8 January–4 May 2020), via Digital Atlas of Australia. Rasterise with `cd tools && python rasterize_bushfire_snapshots.py` (runs incrementally; re-run until finished).

## Data sources

| Data set | Provider | Licence |
|---|---|---|
| TerraClimate PDSI and Tmax (Abatzoglou et al. 2018) | University of Idaho / Climatology Lab | CC0 |
| MODIS MOD13A1 and MCD64A1 Collection 6.1 | NASA LP DAAC, via Microsoft Planetary Computer | public domain |
| WorldPop 2020 unconstrained 1 km population | WorldPop, University of Southampton | CC BY 4.0 |
| SEIFA 2021 IRSD and ASGS 2021 SA2 boundaries | Australian Bureau of Statistics | CC BY 4.0 |
| AGCD v1.0.2 | Bureau of Meteorology (via NCI) | CC BY 4.0 |
| Operational Bushfire Boundaries | EMSINA / Geoscience Australia | CC BY 4.0 |
| Natural Earth 1:10m coastline/countries | Natural Earth | public domain |

## Licence

Code (`notebooks/`, `tools/`): MIT licence (see `LICENSE`). Derived data and results (`data/processed/`, `results/`): CC BY 4.0. Third-party inputs remain under their providers' licences listed above.

## Citation

If you use this material, please cite the article (details will be added on publication) and this repository: Rasul, A. (2026). *Compound climate hazard, exposure and socio-economic disadvantage across Australia, 2001–2024: code and data*. Zenodo. https://doi.org/10.5281/zenodo.24835891

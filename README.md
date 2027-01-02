# GlacierMonitor

An open, free-data research prototype for:
1. **Mapping glaciers** in the **Gangotri basin** (Uttarakhand), with special focus on debris-covered ice.
2. **Monitoring glacial lakes** (**Kedar Tal**, **Vasudhara Tal**, and a historical replay of **South Lhonak Lake**, Sikkim).
3. **Visualizing results** on a Streamlit dashboard reading precomputed files.
4. **Lake-watch alerts** via GitHub Actions and Telegram (research prototype — **not** an official early warning system).

## Repository Structure

```text
glaciermonitor/
├── .github/workflows/   # Scheduled lake-watch alert workflows (Phase 10)
├── dashboard/           # Streamlit app reading saved outputs (Phase 11)
├── data/
│   ├── labels/rgi7/     # RGI 7.0 outlines & hand-corrected test set (ignored)
│   ├── raw/             # Downloaded GeoTIFFs from GEE (ignored)
│   └── tiles/           # 256×256 train/val/test patches (ignored)
├── notebooks/           # Kaggle GPU training notebooks (Phase 7)
├── paper/references/    # Research paper draft & reference notes
├── results/
│   ├── figures/         # Charts & Grad-CAM overlays
│   ├── glaciers/        # Lightweight GeoJSON outlines & area/retreat CSVs
│   ├── lakes/           # Lake area time series & alert replay logs
│   └── models/          # IoU comparison & input-removal (ablation) tables
└── scripts/             # GEE exports, verification, data prep & alert scripts
```

## Progress

- [x] **Phase 0–1:** Scope, repo structure, GEE Community Tier & QGIS LTR setup
- [x] **Phase 2:** Gangotri post-monsoon 2025 Sentinel-2 + Cloud Score+ + Copernicus 30 m DEM exported (`data/raw/gangotri_2025.tif`, local only) and inspected in QGIS
- [x] **Phase 3:** Curated 10 core papers/datasets (+ 2 bonus) with verified DOIs & BibTeX in `paper/references/` *(PDF reading ongoing)*
- [x] **Phase 4:** RGI 7.0 (`G-14`, `G-15`) + 5 harmonized Gangotri optical/DEM epochs (`2000–2025`, all `3–6% NaN`) + 3 Sentinel-1 SAR epochs (`2016, 2020, 2025`) + 7 Himalayan training basins (`~2000`) downloaded & verified
- [x] **Phase 5:** Hand-corrected Gangotri 2025 test outline in QGIS (`data/labels/gangotri_2025_hand_corrected.gpkg`, valid geometry; 2 main glaciers edited: `00467` `−12.87 ha`, `00984` `−1.10 ha`)
- [x] **Phase 6:** Rasterized RGI 7.0 + 2025 test set into `1,048` clean `256×256` tiles (strict basin-level split: `902` train / `116` val / `30` Gangotri test; QGIS alignment verified)
- [x] **Phase 7:** Trained & evaluated 5 models + Ensemble on Kaggle Tesla T4 (`results/models/`): **Ensemble 0.7641 IoU / 0.8663 F1**, `U-Net` 0.7605, `SegFormer` 0.7557, `DeepLabV3+` 0.7467, `Random Forest` 0.6154, `NDSI > 0.4` 0.5832; ablation shows SWIR (`−0.095 IoU`) & DEM (`−0.022 IoU`) drive accuracy
- [x] **Phase 8:** Multi-year Gangotri Ensemble analysis (`2000–2025`, common `93.10%` valid footprint): `705.67 → 619.27 km²` (`−86.40 km²` / `−12.24%`), Gaumukh snout retreat `+90 m ± 30 m` (verified seasonal snow effect in `2010`: `NDSI>0.4` `64.04%` vs `30.07%` in `2020`); GeoJSONs & figures saved in `results/`
- [x] **Phase 9:** Visually verified & mapped Kedar Tal (`6.83 → 8.89 ha`), Vasudhara Tal (`45.7–51.6 ha`), and South Lhonak (`170.1 → 108.3 ha` SAR `VV < −16 dB`); proved `S1` outperforms optical `NDWI`/`MNDWI` post-burst
- [x] **Phase 10:** Causal South Lhonak Oct 2023 replay flags **RED** on BOTH orbits (`Oct 7: −36.3%`, `Oct 10: −39.6%`); false-alarm audit (`1.16%` South Lhonak, `2.21%` Kedar Tal, `15.07%` Vasudhara Tal due to multi-track orbit overlap); daily GitHub Actions + Telegram notifier added
- [x] **Phase 11:** Built 4-page dark-slate Streamlit dashboard (`dashboard/app.py`: Glacier Map, Change & Models, Glacial Lakes, About & Limits) with lean `requirements.txt` & `.streamlit/config.toml` ready for free Streamlit Community Cloud deploy
- [ ] **Phase 12:** Research paper draft & presentation

## Phase 2 Scripts

- [`scripts/gangotri_2025_export.js`](scripts/gangotri_2025_export.js) — Google Earth Engine script to build and export the 8-band Gangotri 2025 composite (`B2, B3, B4, B8, B11, B12, elev, slope`, 30 m, `EPSG:32644`).
- [`scripts/verify_export.py`](scripts/verify_export.py) — Local `rasterio` sanity check for band count, CRS, resolution, min/max values, and NaN percentage.

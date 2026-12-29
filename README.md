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
- [ ] **Phase 3:** Read & log 8–10 reference papers
- [ ] **Phase 4:** Download RGI 7.0 outlines & date-matched multi-year imagery
- [ ] **Phase 5:** Hand-correct Gangotri test set in QGIS
- [ ] **Phase 6:** Tile generation & glacier-ID train/val/test split
- [ ] **Phase 7:** Train & compare NDSI, Random Forest, U-Net, DeepLabV3+, SegFormer + ablation
- [ ] **Phase 8:** Multi-year glacier area loss & snout retreat analysis
- [ ] **Phase 9:** Glacial lake mapping & Zenodo inventory validation
- [ ] **Phase 10:** South Lhonak Oct 2023 replay, quiet-lake false-alarm test & daily Telegram alerts
- [ ] **Phase 11:** Streamlit dashboard & Community Cloud deployment
- [ ] **Phase 12:** Research paper draft & presentation

## Phase 2 Scripts

- [`scripts/gangotri_2025_export.js`](scripts/gangotri_2025_export.js) — Google Earth Engine script to build and export the 8-band Gangotri 2025 composite (`B2, B3, B4, B8, B11, B12, elev, slope`, 30 m, `EPSG:32644`).
- [`scripts/verify_export.py`](scripts/verify_export.py) — Local `rasterio` sanity check for band count, CRS, resolution, min/max values, and NaN percentage.

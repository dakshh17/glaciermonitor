# GlacierMonitor

Open remote-sensing pipeline for mapping debris-covered glaciers in the Gangotri basin (Uttarakhand) and monitoring water-area changes at three Himalayan glacial lakes (Kedar Tal, Vasudhara Tal, and South Lhonak Lake). All imagery, elevation data, rainfall records, glacier outlines, and compute used in this project are free and publicly accessible.

This is an academic research prototype. It is not an official or real-time flood early-warning system.

## Key Results

### Glacier Segmentation (Unseen Gangotri 2025 Test Set)

Models were trained on date-matched 1998-2002 Landsat 5 and pre-SLC-off Landsat 7 composites paired with RGI 7.0 glacier outlines (5 basins, 902 tiles), tuned on 2 held-out validation basins (116 tiles), and evaluated strictly on the unseen Gangotri 2025 Sentinel-2 composite (30 tiles, 345 polygons, 37.8% glacier pixels).

| Model | Encoder | Val IoU | Test IoU | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| NDSI > 0.4 | Rule baseline | - | 0.5832 | 0.6695 | 0.8191 | 0.7368 |
| Random Forest | 100 trees | - | 0.6154 | 0.9097 | 0.6555 | 0.7619 |
| DeepLabV3+ | resnet34 | 0.6483 | 0.7467 | 0.8867 | 0.8254 | 0.8550 |
| SegFormer | mit_b1 | 0.6574 | 0.7557 | 0.9266 | 0.8038 | 0.8609 |
| U-Net | resnet34 | 0.6508 | 0.7605 | 0.8984 | 0.8321 | 0.8640 |
| Ensemble (all 3) | Equal probability average | - | 0.7641 | 0.9118 | 0.8250 | 0.8663 |

The 3-model ensemble improves over the NDSI threshold baseline by +0.1809 IoU (+0.1295 F1) and over Random Forest by +0.1487 IoU (+0.1044 F1).

### Input-Removal Ablation (U-Net, Gangotri 2025)

| Input Configuration | Bands | Val IoU | Test IoU | Precision | Recall | F1 | Delta vs All 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 8 bands | 8 | 0.6534 | 0.7570 | 0.9040 | 0.8232 | 0.8617 | 0.0000 |
| No slope | 7 | 0.6297 | 0.7354 | 0.8777 | 0.8194 | 0.8476 | -0.0216 |
| No elevation and slope | 6 | 0.6155 | 0.7350 | 0.8657 | 0.8295 | 0.8472 | -0.0220 |
| No SWIR1 and SWIR2 | 6 | 0.6044 | 0.6620 | 0.9063 | 0.7107 | 0.7966 | -0.0950 |
| RGB and NIR only | 4 | 0.5680 | 0.5430 | 0.8873 | 0.5832 | 0.7038 | -0.2140 |

Removing shortwave infrared bands (SWIR1, SWIR2) produces the largest drop (-0.0950 IoU; recall falls from 0.8232 to 0.7107). Removing terrain inputs drops IoU by 0.0220. Using only RGB and NIR lowers Test IoU by 0.2140.

### Gangotri Multi-Year Area Change (2000-2025)

Ensemble inference was run across 5 harmonized post-monsoon composites (30 m, EPSG:32644) restricted to their common valid footprint (93.10% of the basin, 1,988,698 pixels). Uncertainty uses a conservative +/- 1 pixel (30 m) perimeter buffer.

| Year | Sensor | Area (km2) | +/- 1 px Unc. (km2) | Change vs 2000 | Snout Retreat | Raw Snow (NDSI > 0.4) |
|---|---|---:|---:|---:|---:|---:|
| 2000 | L5 + pre-2003 L7 | 705.67 | 91.77 | 0.00 (0.00%) | 0 m | 53.50% |
| 2010 | L5 (2009-2011) | 793.15 | 95.12 | +87.48 (+12.40%) | -67 m | 64.04% |
| 2015 | L8 (2014-2016) | 676.31 | 91.18 | -29.35 (-4.16%) | +30 m | 43.11% |
| 2020 | Sentinel-2 | 598.27 | 87.54 | -107.39 (-15.22%) | +60 m | 30.07% |
| 2025 | Sentinel-2 | 619.27 | 90.33 | -86.40 (-12.24%) | +90 m (+3.6 m/yr) | 47.18% |

Note on 2010: the apparent jump to 793.15 km2 coincides with heavy late-season snow (64.04% of pixels had NDSI > 0.4, mean green reflectance 0.500), compared with 30.07% in 2020 (mean green reflectance 0.269).

### Glacial Lake Monitoring and Outburst Replay

Lakes were visually centered in Google Earth Engine before extraction: Kedar Tal (30.912 N, 78.958 E, 700 m buffer), Vasudhara Tal (30.901 N, 79.755 E, 1,200 m buffer), and South Lhonak Lake (27.913 N, 88.196 E, 2,400 m buffer).

- Kedar Tal (Aug-Oct Sentinel-2 median): 6.83 ha (2017) to 8.89 ha (2025), roughly +30%. Sentinel-1 VV < -16 dB median in 2025: 10.5 ha.
- Vasudhara Tal (Aug-Oct Sentinel-2 median): stable at 45.7-51.6 ha (2017-2025). Sentinel-1 VV < -16 dB median in 2025: 36.3 ha.
- South Lhonak Lake, October 4, 2023 outburst (causal replay, past observations only):
  - ISRO NRSC reference: 167.4 ha (Sep 28) to 60.3 ha (Oct 4).
  - Sentinel-2 NDWI > 0.2: 162.56 ha (Sep 14) to 143.74 ha (Oct 6), only -11.6% because wet turbid silt remained optically water-like. MNDWI > 0.2 inflated to 342.57 ha due to fresh snow.
  - Sentinel-1 VV < -16 dB, slope < 10 deg:
    - Ascending: 170.06 ha (Sep 25, 1.6% from ISRO pre-burst) to 108.34 ha (Oct 7), -36.3% -> RED.
    - Descending: 181.06 ha (Sep 28) to 109.31 ha (Oct 10), -39.6% -> RED.

Quiet-period false RED rates (threshold: > 30% drop vs previous clear same-orbit pass):

| Lake | Quiet S1 Passes | False RED Alerts | False RED Rate | ORANGE Flags | WATCH Flags |
|---|---:|---:|---:|---:|---:|
| Kedar Tal | 136 | 3 | 2.21% | 24 | 5 |
| Vasudhara Tal | 272 | 41 | 15.07% | 58 | 2 |
| South Lhonak | 86 | 1 | 1.16% | 5 | 0 |

The elevated rate at Vasudhara Tal is driven by overlapping Sentinel-1 relative orbit tracks hitting steep terrain from slightly different viewing angles. Filtering by exact `relativeOrbitNumber_start` or requiring two-orbit confirmation addresses this.

## Dataset Design

- Input channels (8 bands, 30 m, optical reflectance scaled to 0-1): blue, green, red, NIR, SWIR1, SWIR2, Copernicus GLO-30 elevation (m), slope (deg).
- Ground truth: RGI 7.0 glacier polygons (Region 14 South Asia West and Region 15 South Asia East). In Gangotri, RGI source dates are 266 polygons from 2002 (including RGI2000-v7.0-G-15-00467), 67 from 1994, and 12 from 2000.
- Manual 2025 Gangotri edits (QGIS, false-colour SWIR1-NIR-Red): 345 polygons retained with valid geometry. Total area moved from 713.4671 km2 to 713.3274 km2 (-13.971 ha), updating RGI2000-v7.0-G-15-00467 (-12.871 ha) and RGI2000-v7.0-G-15-00984 (-1.100 ha). The other 343 smaller polygons keep their original RGI outlines.
- Tiling and strict basin-level split (1,048 tiles, 256x256 px, 4,509 glacier polygons; tiles with > 20% NaN dropped):
  - Train (902 tiles, stride 128, 22.77% glacier pixels): Chandra-Lahaul (214), Nanda Devi (224), Api-West Nepal (185), Khumbu/Everest (159), Zemu/Sikkim (120).
  - Val (116 tiles, stride 256, 11.80% glacier pixels): Spiti-Kinnaur (76), Langtang (40).
  - Test (30 tiles, stride 256, 37.79% glacier pixels): Gangotri 2025 only.
- Sentinel-1 dual-pol (VV+VH) archives exported for Gangotri (2016, 2020, 2025; 3.36% NaN each). Aug-Oct 2015 returned zero dual-pol IW scenes over Uttarakhand.

## Limitations

- Free satellites revisit every 5-12 days and optical sensors are blocked by clouds. Real-time warnings require ground sensors at the lake (for example, the Glacial Lake Early Warning System reported installed at Vasudhara Tal by CSIR-CBRI and WIHG with USDMA).
- Post-monsoon seasonal snow strongly affects automated optical glacier area totals (as seen in 2010 vs 2020).
- At 30 m pixel size, static valley walls cause automated terminus tracking (+90 m from 2000 to 2025) to underestimate published Gangotri retreat rates (~22.3 m/yr).
- Sentinel-1 SAR channels were not included in the 1998-2002 training stack because Sentinel-1 data start in 2014 (dual-pol from 2016 locally).
- Multi-track SAR viewing geometry raised false RED alerts at Vasudhara Tal (15.07%) prior to relative-orbit filtering.
- Only the two largest Gangotri glaciers were manually updated on 2025 imagery.

## Repository Structure

```text
glaciermonitor/
├── .github/workflows/daily_lake_watch.yml   Scheduled daily alert workflow (03:00 UTC)
├── .streamlit/config.toml                   Dashboard theme configuration
├── dashboard/app.py                         Deployable Streamlit web app (reads results/ only)
├── data/
│   ├── labels/                              RGI 7.0 clips and Gangotri 2025 GeoPackage
│   ├── raw/                                 Local GEE GeoTIFF exports (ignored by Git)
│   └── tiles/                               256x256 train/val/test patches (ignored) + tiles_index.csv
├── notebooks/                               Kaggle GPU training notebook
├── paper/references/                        Reading log, fact-check checklist, and BibTeX file
├── results/
│   ├── figures/                             Evaluation, change, snout, and replay figures
│   ├── glaciers/                            Area/retreat CSV and simplified WGS84 GeoJSONs
│   ├── lakes/                               Lake time series, 2023 replay, and false-alarm CSVs
│   └── models/                              Model comparison, ablation CSVs, and train norm stats
├── scripts/                                 GEE export, verification, tiling, inference, and alert scripts
└── requirements.txt                         Lean dashboard dependencies for Streamlit Cloud
```

## Reproduce Locally

Dashboard (reads precomputed files under `results/`; no Earth Engine or PyTorch required):

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Deployment on Streamlit Community Cloud (`https://share.streamlit.io`): connect `dakshh17/glaciermonitor`, branch `main`, main file path `dashboard/app.py`.

Optional Telegram alerts: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` under GitHub repository Settings -> Secrets and variables -> Actions. Without those secrets, `scripts/check_lake_alerts.py` runs safely in dry-run mode.

## Pipeline Scripts

- `scripts/gangotri_2025_export.js`, `scripts/verify_export.py` - initial Gangotri Sentinel-2 + DEM export and check.
- `scripts/phase4_export_multiyear.js`, `scripts/phase4_reexport_landsat_fix.js`, `scripts/phase4_reexport_cloudy_fix.js`, `scripts/gangotri_2000_ultra_clean.js` - harmonized multi-year optical exports (L5, pre-2003 L7, L8, S2).
- `scripts/phase4_export_sentinel1.js` - Gangotri Sentinel-1 VV/VH backscatter exports (2016, 2020, 2025).
- `scripts/phase4_export_training_basins.js`, `scripts/phase4_verify_exports.py` - 7 training basin exports and raster verification.
- `scripts/phase5_prepare_gangotri_gpkg.py` - RGI 7.0 clip and editable 2025 Gangotri GeoPackage setup.
- `scripts/phase6_make_tiles.py` - rasterization, basin-level split, and 256x256 tile generation.
- `notebooks/glaciermonitor-phase7-training.ipynb` - Kaggle Tesla T4 training, baselines, ensemble, and ablation.
- `scripts/phase8_change_analysis.py` - local 3-model ensemble sliding-window inference (2000-2025), snout tracking, GeoJSON export, and figures.
- `scripts/phase9_verify_lakes.js`, `scripts/phase9_export_lake_timeseries.js`, `scripts/phase9_check_lhonak_oct6.js`, `scripts/phase9_export_s1_vv16.js` - lake coordinate verification, S2/S1/GPM extraction, and radar threshold check.
- `scripts/phase9_10_lake_alerts_and_replay.py`, `scripts/check_lake_alerts.py` - causal South Lhonak replay, false-alarm audit, and Telegram alert notifier.

## Data Attribution

- Optical: USGS Landsat 5, 7, 8 Collection 2 Level-2; Copernicus Sentinel-2 SR Harmonized with Google Cloud Score+.
- Radar: Copernicus Sentinel-1 IW GRD.
- Elevation and rainfall: Copernicus GLO-30 DEM; NASA GPM IMERG V07.
- Glacier inventory: RGI Consortium (2023), Randolph Glacier Inventory Version 7.0 (`10.5067/F6JMOVY5NAVZ`).
- Lake references: ISRO NRSC South Lhonak satellite analysis (2023); Kumar and Vijay High Mountain Asia glacial lake inventory (`10.5281/zenodo.15324307`).

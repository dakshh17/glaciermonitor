# Which Free Data Sources Most Improve Debris-Covered Glacier Mapping in the Gangotri Basin, and Can the Same Open Pipeline Monitor Nearby Glacial Lakes?

**Author:** Daksh Mistry  
**Supervisor:** Dr. Dhatri Pandya  
**Repository:** https://github.com/dakshh17/glaciermonitor  
**Live Dashboard:** https://glaciermonitor.streamlit.app/  
**Status:** Working draft (V1 + Lake-Watch complete; V2 thermal 11-band placeholders marked `[TBD: V2]`)

---

## Abstract

Debris-covered glaciers across the Himalaya are difficult to map from free optical satellite imagery because supraglacial rock shares the spectral appearance of surrounding valley walls and lateral moraines. Using strictly free Earth observation archives (Landsat 5, 7, and 8; Sentinel-1 and Sentinel-2; Copernicus GLO-30 DEM; NASA GPM IMERG V07), Randolph Glacier Inventory Version 7.0 (RGI 7.0) outlines, and free Kaggle GPU compute, we evaluate which input bands most improve glacier segmentation on an unseen Gangotri test basin (Uttarakhand) and extend the same open pipeline to monitor three Himalayan glacial lakes (Kedar Tal, Vasudhara Tal, and South Lhonak Lake). Under a strict basin-level spatial split (902 training tiles across 5 basins, 116 validation tiles across 2 basins, 30 unseen Gangotri 2025 test tiles), a 3-model ensemble (U-Net, DeepLabV3+, and SegFormer) achieves 0.7641 IoU (0.8663 F1), improving over an NDSI threshold baseline (0.5832 IoU) by +0.1809 IoU and over Random Forest (0.6154 IoU) by +0.1487 IoU. Eight-view dihedral test-time augmentation nudges performance to 0.7643 IoU (0.8664 F1), while revealing a sharp generalization gap between clean ice (85.61% recall) and debris-covered/low-snow ice (67.96% recall). Input-removal ablation confirms shortwave infrared bands (SWIR1, SWIR2) drive the largest single optical gain (+0.0950 IoU), followed by elevation and slope (+0.0220 IoU). Across 2000-2025, automated ensemble mapping on a shared 93.10% valid footprint yields a net decrease from 705.67 +/- 91.77 km2 to 619.27 +/- 90.33 km2 (-12.24%), though seasonal snow differences strongly influence intermediate years (64.04% raw snow cover in 2010 versus 30.07% in 2020). For glacial lake monitoring, Sentinel-1 C-band radar (VV < -16 dB, slope < 10 deg) matches the ISRO NRSC pre-burst South Lhonak area within 1.6% (170.06 vs 167.4 ha) and flags the October 4, 2023 outburst as RED on both independent orbits (Oct 7: -36.3%; Oct 10: -39.6%), whereas optical NDWI remained elevated at 143.74 ha due to wet silt. Filtering radar passes by exact relative orbit (`relativeOrbitNumber_start`) cuts Vasudhara Tal's quiet-period false RED rate from 15.07% (41/272) to 4.41% (12/272), and requiring two-orbit confirmation reduces total false alarms across 494 quiet passes (3 lakes, 2017-2025) to 1 (0.20%).

---

## 1. Introduction

Glacial retreat in the Indian Himalaya alters downstream water supply and enlarges ice- and moraine-dammed glacial lakes capable of triggering Glacial Lake Outburst Floods (GLOFs). Published research from the Char Dham region reports that Gangotri Glacier retreated at approximately 22.3 m/yr between 1990 and 2020 (`chardham2025scirep`, verify exact DOI metadata before submission). Near the same basin, Kedar Tal expanded by a reported 53.71% between 1998 and 2025 (Sharma and Pathak, Springer volume), while the October 4, 2023 outburst of South Lhonak Lake in Sikkim drained roughly 105 ha of water surface area (from 167.4 ha on September 28 to 60.3 ha on October 4, 2023, per ISRO NRSC).

Automated satellite mapping faces two practical obstacles. First, free satellites cannot act as real-time flood sirens because revisit times span 5 to 12 days and monsoon clouds block optical sensors; live warnings require in-situ ground sensors such as the Glacial Lake Early Warning System (GLEWS) reported installed at Vasudhara Tal (Chamoli) by CSIR-CBRI and WIHG with USDMA (verify exact official installation date before submission). Second, lower glacier tongues in basins such as Gangotri are blanketed by rock debris that closely mimics adjacent valley slopes in visible wavelengths.

Rather than claiming to build a real-time warning siren or a "first AI GLOF system," this paper addresses a focused empirical question: **Which free data sources most improve debris-covered glacier mapping in the Gangotri basin, and can the same open pipeline monitor nearby glacial lakes with low false-alarm rates?**

---

## 2. Related Work

*(Action required before submission: verify full author lists, publication years, and exact metrics directly from each opened PDF listed in `paper/references/reading_log.csv`.)*

- **Deep learning for glacier segmentation:** Attention-enhanced U-Net and DeepLabV3+ architectures outperform spectral band ratios on complex terrain (`gao2022glacier`, `tian2022unet`). Recent multisource benchmarks confirm that combining optical, topographic, and ancillary cues improves supraglacial debris mapping (`gsdd2025srs`), though large benchmark datasets exceed the compute and label budgets of single-institution open projects.
- **Radar for debris-covered ice and clouds:** Sentinel-1 C-band backscatter and interferometric coherence help distinguish moving debris-covered ice from stable bedrock (`yao2022sentinel1`, `lippl2018insar`).
- **Regional inventories and prior GLOF work:** The Randolph Glacier Inventory Version 7.0 provides global glacier outlines largely centered near 2000 (`rgi7consortium2023`). High Mountain Asia lake inventories support open validation (`kumar_vijay_hma_lakes`). Recent multisource analyses of Himalayan outbursts, including South Lhonak (`southlhonak2024rs`) and the August 2024 Thame event in Nepal (`egusphere2025thame`), highlight the importance of combining radar and optical observations under cloud cover.

---

## 3. Study Area and Data

### 3.1 Study Sites
- **Gangotri Basin (main test and change-analysis site):** Bounding box `[78.85, 30.70, 79.35, 31.05]` in Uttarakhand, projected to UTM Zone 44N (`EPSG:32644`) at 30 m spatial resolution (1,617 x 1,321 px).
- **Training and Validation Basins (V1):** Seven disjoint Himalayan basins covering 4,164 RGI 7.0 polygons with zero spatial overlap with Gangotri: Chandra-Lahaul, Nanda Devi, Api-West Nepal, Khumbu/Everest, and Zemu/Sikkim (training); Spiti-Kinnaur and Langtang (validation).
- **V2 Expansion (`[TBD: V2]`):** Six additional basins (Zanskar, Karakoram-Hunza, Annapurna, Manaslu, Makalu, Bhutan) raising training tiles from 902 to 2,058 (6,477 training polygons) and adding Landsat thermal surface temperature (`ST_B6` / `ST_B10`).
- **Glacial Lakes:** Visually centered in Google Earth Engine prior to extraction:
  - Kedar Tal (Uttarakhand): 30.912 N, 78.958 E (700 m buffer; expanding local target inside Gangotri basin).
  - Vasudhara Tal (Chamoli): 30.901 N, 79.755 E (1,200 m buffer; stable control lake with installed GLEWS).
  - South Lhonak Lake (Sikkim): 27.913 N, 88.196 E (2,400 m buffer; historical October 4, 2023 outburst test).

### 3.2 Satellite Inputs and Temporal Alignment
A common pitfall in glacier segmentation is pairing RGI outlines (~2000) with recent satellite imagery (2020-2025). Inspecting the `src_date` attribute within the Gangotri RGI 7.0 clip (345 polygons) confirms that 266 polygons date from 2002 (including Gangotri Glacier itself, `RGI2000-v7.0-G-15-00467`), 67 from 1994, and 12 from 2000.

Accordingly, all training and validation basins use **date-matched Landsat 5 and pre-SLC-off Landsat 7** (strictly before May 1, 2003, avoiding scan-line gaps) post-monsoon composites (1998-2002). All optical bands are scaled to [0, 1] surface reflectance (`DN * 0.0000275 - 0.2` for Landsat C2 L2; `DN * 0.0001` for Sentinel-2 SR Harmonized) and stacked with Copernicus GLO-30 elevation (m) and slope (deg):

`[blue, green, red, nir, swir1, swir2, elev, slope]` (8 bands, V1).

For Gangotri multi-year analysis, five post-monsoon composites were exported (`2000`: 3.64% NaN; `2010`: 6.42% NaN; `2015`: 3.95% NaN; `2020`: 3.36% NaN; `2025`: 3.36% NaN). Sentinel-1 dual-pol (`VV + VH`) coverage in Aug-Oct 2015 returned zero scenes over Uttarakhand; local dual-pol archives begin cleanly in 2016 (`gangotri_s1_2016/2020/2025`, 3.36% NaN each).

### 3.3 Manual Test-Set Update
On the 2025 Sentinel-2 false-colour composite (SWIR1-NIR-Red), the untouched RGI 7.0 Gangotri clip (713.4671 km2 across 345 polygons) was inspected and manually adjusted in QGIS at the two largest glaciers: `RGI2000-v7.0-G-15-00467` (136.8683 to 136.7396 km2, -12.871 ha) and `RGI2000-v7.0-G-15-00984` (63.6081 to 63.5971 km2, -1.100 ha), totaling 713.3274 km2 (-13.971 ha). The remaining 343 smaller polygons retain original RGI outlines.

---

## 4. Methodology

### 4.1 Tiling and Leakage-Free Splitting
All rasters were tiled into 256 x 256 pixel patches (7.68 km x 7.68 km). Tiles exceeding 20% missing/cloudy pixels were discarded; 20% of pure-background training tiles were retained as hard negatives. Splitting strictly by **whole basin** yielded:
- **Train:** 902 tiles (stride 128, 22.77% glacier pixels, 3,110 polygons).
- **Validation:** 116 tiles (stride 256, 11.80% glacier pixels, 1,054 polygons).
- **Test (Gangotri 2025):** 30 tiles (stride 256, 37.79% glacier pixels, 345 polygons).

Channel-wise mean and standard deviation were computed strictly on training tiles (`results/models/norm_stats.json`).

### 4.2 Models and Training Settings
Two baselines (NDSI > 0.4; 100-tree Random Forest) were compared against three semantic segmentation architectures pretrained on ImageNet via `segmentation-models-pytorch`: U-Net (`resnet34`), DeepLabV3+ (`resnet34`), and SegFormer (`mit_b1`). Training ran on a Kaggle Tesla T4 GPU using AdamW (`lr = 1e-4`, weight decay `1e-4`), cosine annealing, equal Dice + binary cross-entropy loss, flips and 90-degree rotations, mixed precision, and early stopping on validation IoU (patience 8). An equal-probability 3-model ensemble was evaluated with and without 8-view dihedral test-time augmentation (TTA).

### 4.3 Glacial Lake Detection and Causal Alert Rules
Open-water time series were extracted for every usable pass during the August-October open-water season using Sentinel-2 (`NDWI > 0.2`, `slope < 12 deg`, Cloud Score+ `cs_cdf >= 0.6`, deduplicated by maximum clear fraction per date) and Sentinel-1 IW GRD (`VV < -16 dB`, `slope < 10 deg`). Daily precipitation was summed from NASA GPM IMERG V07.

Alert rules were evaluated strictly chronologically (past observations only):
- **RED:** Area drops > 30% versus the previous clear same-orbit Sentinel-1 pass.
- **ORANGE:** Area > 10% above historical August-October median baseline.
- **WATCH:** Five-day cumulative GPM rainfall >= 30 mm while area >= +5% above baseline.
- **GREEN:** Clear observation, no trigger.
- **UNKNOWN:** Clear fraction < 0.85; never displayed as safe.

---

## 5. Results

### 5.1 Glacier Segmentation Benchmark (V1, Unseen Gangotri 2025)

| Model | Val IoU | Test IoU | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| NDSI > 0.4 | - | 0.5832 | 0.6695 | 0.8191 | 0.7368 |
| Random Forest | - | 0.6154 | 0.9097 | 0.6555 | 0.7619 |
| DeepLabV3+ (`resnet34`) | 0.6483 | 0.7467 | 0.8867 | 0.8254 | 0.8550 |
| SegFormer (`mit_b1`) | 0.6574 | 0.7557 | 0.9266 | 0.8038 | 0.8609 |
| U-Net (`resnet34`) | 0.6508 | 0.7605 | 0.8984 | 0.8321 | 0.8640 |
| Ensemble (equal, t=0.50) | 0.6710 | 0.7641 | 0.9118 | 0.8250 | 0.8663 |
| **Ensemble + 8-view TTA** | **0.6767** | **0.7643** | **0.9132** | **0.8242** | **0.8664** |

Test IoU exceeds validation IoU because Gangotri test tiles contain 37.79% glacier pixels (larger contiguous bodies), whereas Spiti-Kinnaur and Langtang validation tiles contain 11.80% glacier pixels.

### 5.2 Input-Removal (Ablation) Study (U-Net, Gangotri 2025)

| Configuration | Bands | Val IoU | Test IoU | Precision | Recall | F1 | Delta vs All 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 8 bands | 8 | 0.6534 | 0.7570 | 0.9040 | 0.8232 | 0.8617 | 0.0000 |
| No slope | 7 | 0.6297 | 0.7354 | 0.8777 | 0.8194 | 0.8476 | -0.0216 |
| No elevation and slope | 6 | 0.6155 | 0.7350 | 0.8657 | 0.8295 | 0.8472 | -0.0220 |
| No SWIR1 and SWIR2 | 6 | 0.6044 | 0.6620 | 0.9063 | 0.7107 | 0.7966 | -0.0950 |
| RGB and NIR only | 4 | 0.5680 | 0.5430 | 0.8873 | 0.5832 | 0.7038 | -0.2140 |

### 5.3 Clean-Ice vs Debris-Covered Recall and Threshold Check
Evaluating the V1 Ensemble + 8-view TTA separately on high-NDSI clean ice (`NDSI >= 0.4`) versus low-NDSI debris-covered/shaded ice (`NDSI < 0.4`) within the Gangotri test mask exposes the primary bottleneck:
- **Clean-ice recall:** 85.61%
- **Debris-covered recall:** 67.96% (-17.65 percentage points)

Tuning the probability threshold strictly on validation raised `Val IoU` from 0.6769 to 0.6802 (`t = 0.60`), but **reduced** Gangotri `Test IoU` from 0.7627 to 0.7497 and lowered debris recall to 64.40%. Because the rock-dominated validation basins favored a conservative cutoff, leaving the threshold at 0.50 generalized substantially better.

### 5.4 V2 Thermal and Multi-Basin Upgrade (`[TBD: V2]`)
`[Insert V2 Kaggle table: U-Net-R50, DeepLabV3+-R50, SegFormer-B2, U-Net-R50 without thermal, and V2 Ensemble + TTA, comparing against V1 0.7643 IoU and 67.96% debris recall.]`

---

## 6. Gangotri Multi-Year Change Analysis (2000-2025)

Ensemble sliding-window inference (256 x 256 window, stride 128, overlap averaging) was executed across all five Gangotri epochs over their shared 93.10% valid pixel footprint (1,988,698 pixels), removing isolated patches under 0.05 km2 (55 pixels).

| Year | Area (km2) | +/- 1 px Unc. (km2) | Change vs 2000 | Snout Retreat | Raw Snow (NDSI > 0.4) |
|---|---:|---:|---:|---:|---:|
| 2000 | 705.67 | 91.77 | 0.00 (0.00%) | 0 m | 53.50% |
| 2010 | 793.15 | 95.12 | +87.48 (+12.40%) | -67 m | 64.04% |
| 2015 | 676.31 | 91.18 | -29.35 (-4.16%) | +30 m | 43.11% |
| 2020 | 598.27 | 87.54 | -107.39 (-15.22%) | +60 m | 30.07% |
| 2025 | 619.27 | 90.33 | -86.40 (-12.24%) | +90 m (+3.6 m/yr) | 47.18% |

Two critical diagnostics emerge from visual inspection (`results/figures/gangotri_change_2000_2025.png` and `gangotri_snout_zoom_2000_2025.png`):
1. **Seasonal snow drives inter-epoch swings:** The 2010 maximum (793.15 km2) aligns directly with 64.04% raw snow cover (`mean green = 0.500`), whereas 2020's minimum (598.27 km2) aligns with 30.07% snow cover (`mean green = 0.269`).
2. **Conservative terminus tracking:** Although the ensemble cleanly outlines Gangotri's debris-covered lower tongue, automated snout retreat (+90 m +/- 30 m, 3.6 m/yr) underestimates published recession (~22.3 m/yr) because static valley walls appear nearly invariant at 30 m resolution.

---

## 7. Glacial Lake Monitoring and Outburst Replay

- **Kedar Tal:** Open-water Sentinel-2 August-October medians expanded from 6.83 ha (2017) to 8.89 ha (2025), roughly +30%. Sentinel-1 VV < -16 dB median in 2025 was 10.5 ha.
- **Vasudhara Tal:** Open-water Sentinel-2 medians remained stable at 45.7-51.6 ha (2017-2025); Sentinel-1 2025 median was 36.3 ha.
- **South Lhonak October 4, 2023 Causal Replay:**
  - Sentinel-2 `NDWI > 0.2` measured 162.56 ha (Sep 14) and 143.74 ha (Oct 6, -11.6%), missing the RED threshold due to exposed wet silt/slush. `MNDWI > 0.2` inflated to 342.57 ha due to fresh snow.
  - Sentinel-1 `VV < -16 dB` (`slope < 10 deg`) recorded **170.06 ha** on Sep 25 (1.6% from ISRO's 167.4 ha) and plunged to **108.34 ha** on Oct 7 (Orbit 12 Ascending, -36.3%, **RED**) and **109.31 ha** on Oct 10 (Orbit 48 Descending, -39.6%, **RED**), producing a **2-orbit confirmed RED event on October 10, 2023**.

### False-Alarm Reduction via Relative-Orbit Tracking

| Lake | Distinct Orbits | Quiet Passes | Pass-Dir False RED | Rel-Orbit False RED | 2-Orbit Confirmed False |
|---|---:|---:|---:|---:|---:|
| Kedar Tal | 2 (63, 129) | 136 | 3 (2.21%) | 3 (2.21%) | **0** |
| Vasudhara Tal | 4 (56, 63, 129, 165) | 272 | 41 (15.07%) | 12 (4.41%) | **1 (0.37%)** |
| South Lhonak | 2 (12, 48) | 86 | 1 (1.16%) | 1 (1.16%) | **0** |

Grouping strictly by `relativeOrbitNumber_start` reduces Vasudhara Tal's false RED rate by 3.4x, and requiring two distinct orbits to confirm within 10 days reduces false alarms across all 494 quiet observations to **1 (0.20%)** while preserving detection of the real South Lhonak outburst.

---

## 8. Limitations

1. Satellite revisit gaps (5-12 days) and cloud cover prevent real-time flood warnings; ground sensors remain mandatory.
2. Post-monsoon seasonal snow introduces large uncertainty into automated multi-year optical area totals.
3. At 30 m resolution, automated terminus tracking underestimates fine debris-covered snout retreat.
4. Only the two largest Gangotri glaciers were manually updated on 2025 imagery; 343 smaller polygons retain RGI 1994-2002 borders.
5. V1 training excluded Sentinel-1 SAR because dual-pol imagery starts in 2016 over Uttarakhand.
6. Only one historical outburst (South Lhonak 2023) was replayed; additional documented GLOFs (e.g., Thame 2024) should be tested to assess threshold generality.

---

## 9. Conclusion

Combining open-access optical, shortwave infrared, and topographic data across disjoint Himalayan training basins yields strong, leakage-free glacier segmentation on unseen Gangotri imagery (0.7643 IoU, 0.8664 F1 with 8-view TTA). SWIR bands (+0.0950 IoU) and terrain elevation/slope (+0.0220 IoU) are the dominant free contributors, while low debris-covered recall (67.96% versus 85.61% clean ice) highlights the core remaining challenge addressed by the V2 thermal and multi-basin experiment. Applying Sentinel-1 C-band radar (`VV < -16 dB`) with exact relative-orbit tracking and two-orbit confirmation successfully detects the October 2023 South Lhonak outburst with only one false confirmed alert across 494 quiet passes, demonstrating a transparent, fully reproducible open-data workflow for Himalayan glacier and lake monitoring.

---

## Remaining Checks Before Submission
- [ ] Replace `[TBD: V2]` section with verified V2 Kaggle results (`v2_model_comparison.csv`).
- [ ] Open every cited PDF in `paper/references/` and verify complete author lists, DOIs, and exact Vasudhara Tal GLEWS install date.
- [ ] Validate lake areas quantitatively against the Zenodo HMA inventory (`10.5281/zenodo.15324307`).
- [ ] Export final figures with scale bars and north arrows where maps appear.

# Phase 3 — Literature Review & Fact-Checking Checklist

Goal: Read **8–10 real papers**, save PDFs in `paper/references/` (ignored by GitHub), and record verified details in [`reading_log.csv`](reading_log.csv).

## Golden Rules
1. **Never cite a paper you did not open and read.**
2. **Never let an AI invent a DOI, author list, year, or metric.**
3. **Copy exact quotes/numbers + page numbers** into `reading_log.csv` while reading.
4. Track **what existing papers miss** — that is your paper's positioning.

---

## Pre-Check of Key Claims (Verified via Web Search)

> **Important update on Vasudhara Tal!**
> Earlier notes said an early-warning system at Vasudhara Tal had reportedly not been installed yet. **Current reports indicate Uttarakhand's first Glacial Lake Early Warning System (GLEWS) has since been installed at Vasudhara Tal (Chamoli)** by **CSIR-CBRI (Roorkee)** and **Wadia Institute of Himalayan Geology (Dehradun)** with USDMA/NDRF/SDRF/ITBP — using water-level, weather, snow/subsurface, and ground-tilt sensors transmitted via satellite link. **Verify the exact installation date and official source before citing.**

| Claim | Status | What to locate & read |
|---|---|---|
| Gangotri retreat ~**22.3 m/yr** | Confirmed in search (1990–2020 *Scientific Reports* Char Dham study) | Find the exact article title, authors, DOI, and uncertainty bounds |
| Kedar Tal growth **53.71%** (1998–2025) | Confirmed in search (Springer / ResearchGate) | Open the primary paper to confirm exact dates, sensor, and method |
| Vasudhara Tal EWS status | **Updated** — GLEWS now reported installed | Cite the latest official/news date so your paper isn't outdated |
| South Lhonak **167.4 ha → 60.3 ha** (Sep 28 → Oct 4, 2023) | Confirmed in ISRO NRSC reporting | Save the official ISRO page URL and exact measurement dates |

---

## How to Read Each Paper Quickly (15–20 min per paper)
1. **Abstract & Conclusion** first (what did they find, on which region?).
2. **Data section** (which satellite, dates, resolution, ground-truth labels?).
3. **Results table** (IoU / F1 / retreat rate — copy **only** exact numbers).
4. **Limitations / Discussion** (where did their method struggle — debris cover? clouds? shadows?).
5. Fill one row in `reading_log.csv` and set `verified_by_me` to `Yes`.

## Target Reading List (8–10 papers)
- [ ] **#1** Gangotri retreat rate (*Scientific Reports*, 1990–2020 study)
- [ ] **#2** Kedar Tal lake growth (1998–2025)
- [ ] **#3** Vasudhara Tal GLEWS installation (latest official update)
- [ ] **#4** ISRO/NRSC South Lhonak Oct 2023 outburst report
- [ ] **#5** Debris-covered glacier mapping with deep learning (U-Net / DeepLabV3+)
- [ ] **#6** Sentinel-1 backscatter & coherence for glacier mapping
- [ ] **#7** RGI 7.0 documentation (note outline dates ~2000)
- [ ] **#8** High Mountain Asia glacial lake inventory (Zenodo, 2016–2017 & 2022–2024)
- [ ] **#9** Recent free-data GLOF lake risk study (Nepal/Himalaya)
- [ ] **#10** *(Optional)* SegFormer / foundation model for glacier segmentation

## Done when:
- At least **8 rows** in `reading_log.csv` have `verified_by_me = Yes`
- Every number you plan to quote in your Introduction & Related Work has a real URL/DOI
- You have written down 1–2 sentences explaining how your paper differs from prior work:
  > *"Which free data sources most improve debris-covered glacier mapping in the Gangotri basin, and can the same open pipeline monitor nearby lakes?"*

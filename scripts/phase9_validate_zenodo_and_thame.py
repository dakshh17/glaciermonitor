"""Phase 9/10 Validation: Zenodo HMA Lake Inventory + Thame 2024 GLOF Replay.

1. Compares our Kedar Tal, Vasudhara Tal, and South Lhonak S2/S1 areas against
   Kumar & Vijay (2025) Zenodo HMA Glacial Lake Inventory (doi:10.5281/zenodo.17948783):
     - Glacial_lakes_2016_2017_median.shp
     - Glacial_lakes_2022_2024_median.shp
2. Evaluates our untuned Lake-Watch detector (S1 VV < -16 dB by rel_orbit +
   S2 NDWI > 0.2) on a SECOND real Himalayan outburst: Thame / Ngole Cho,
   Nepal (August 16, 2024).
"""

from __future__ import annotations

from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent
ZEN_DIR = ROOT / "data" / "labels" / "zenodo_hma"
LAKES_DIR = ROOT / "results" / "lakes"

LAKES = [
    ("kedar_tal",     "Kedar Tal",     78.958, 30.912, 700,  "EPSG:32644"),
    ("vasudhara_tal", "Vasudhara Tal", 79.755, 30.901, 1200, "EPSG:32644"),
    ("south_lhonak",  "South Lhonak",  88.196, 27.913, 2400, "EPSG:32645"),
]


def query_zenodo_area_ha(shp_path: Path, lon: float, lat: float, buf_m: int, utm_crs: str) -> tuple[float, int]:
    pt_wgs = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")
    pt_utm = pt_wgs.to_crs(utm_crs)
    aoi_utm = pt_utm.buffer(buf_m)
    aoi_wgs = aoi_utm.to_crs("EPSG:4326").total_bounds

    sub = gpd.read_file(shp_path, bbox=tuple(aoi_wgs))
    if len(sub) == 0:
        return 0.0, 0
    sub_utm = sub.to_crs(utm_crs)
    sub_utm["geometry"] = sub_utm.geometry.make_valid()
    # Sum polygons whose centroid or significant overlap falls inside AOI box
    clipped = gpd.clip(sub_utm, gpd.GeoDataFrame(geometry=[aoi_utm.iloc[0]], crs=utm_crs))
    clipped = clipped[clipped.geometry.notnull() & ~clipped.geometry.is_empty]
    total_ha = float(clipped.geometry.area.sum() / 10000.0)
    return round(total_ha, 2), len(clipped)


def validate_zenodo() -> None:
    shp_16 = ZEN_DIR / "Glacial_lakes_2016_2017_median.shp"
    shp_22 = ZEN_DIR / "Glacial_lakes_2022_2024_median.shp"

    rows = []
    for lid, name, lon, lat, buf, crs in LAKES:
        s2_all = pd.read_csv(LAKES_DIR / f"{lid}_timeseries.csv")
        s2_all["dt"] = pd.to_datetime(s2_all["date"])
        s2 = (
            s2_all[(s2_all["sensor"] == "S2") & (s2_all["clear_frac"] >= 0.90) & (s2_all["dt"].dt.month.isin([8, 9, 10]))]
            .sort_values("clear_frac").drop_duplicates("date", keep="last")
        )
        s1 = pd.read_csv(LAKES_DIR / f"{lid}_s1_relorbit.csv")
        s1["dt"] = pd.to_datetime(s1["date"])
        s1 = s1[(s1["clear_frac"] >= 0.85) & (s1["dt"].dt.month.isin([8, 9, 10]))]

        for period, shp, y0, y1 in [
            ("2016-2017", shp_16, 2016, 2017),
            ("2022-2024", shp_22, 2022, 2024),
        ]:
            zen_ha, n_poly = query_zenodo_area_ha(shp, lon, lat, buf, crs)
            s2_sub = s2[(s2["dt"].dt.year >= y0) & (s2["dt"].dt.year <= y1)]
            s1_sub = s1[(s1["dt"].dt.year >= y0) & (s1["dt"].dt.year <= y1)]

            s2_med = round(float(s2_sub["area_ha"].median()), 2) if len(s2_sub) else None
            s1_med = round(float(s1_sub["area_ha"].median()), 2) if len(s1_sub) else None

            s2_diff = round(s2_med - zen_ha, 2) if (s2_med is not None and zen_ha > 0) else None
            s2_pct = round(100.0 * (s2_med - zen_ha) / zen_ha, 1) if (s2_med is not None and zen_ha > 0) else None
            s1_diff = round(s1_med - zen_ha, 2) if (s1_med is not None and zen_ha > 0) else None
            s1_pct = round(100.0 * (s1_med - zen_ha) / zen_ha, 1) if (s1_med is not None and zen_ha > 0) else None

            rows.append({
                "lake": name,
                "period": period,
                "zenodo_ha": zen_ha,
                "zenodo_polys": n_poly,
                "our_s2_ha": s2_med,
                "s2_err_pct": s2_pct,
                "our_s1_ha": s1_med,
                "s1_err_pct": s1_pct,
                "s2_diff_ha": s2_diff,
                "s1_diff_ha": s1_diff,
            })

    df = pd.DataFrame(rows)
    out = LAKES_DIR / "zenodo_validation.csv"
    df.to_csv(out, index=False)
    print("=== ZENODO HMA VALIDATION (doi:10.5281/zenodo.17948783) ===")
    print(df.to_string(index=False))

    s2_ok = df["s2_diff_ha"].dropna().abs()
    s1_ok = df["s1_diff_ha"].dropna().abs()
    print(f"\nOverall MAE vs Zenodo -> S2: {s2_ok.mean():.2f} ha | S1: {s1_ok.mean():.2f} ha")


def evaluate_thame() -> None:
    p = LAKES_DIR / "thame_ngole_cho_2024.csv"
    if not p.exists():
        print("\n[SKIP] Thame CSV missing")
        return

    df = pd.read_csv(p)
    df["dt"] = pd.to_datetime(df["date"])
    print("\n=== THAME / NGOLE CHO (AUG 16, 2024 GLOF) REPLAY ===")
    print("Rows by sensor:", df["sensor"].value_counts().to_dict())

    s2 = df[(df["sensor"] == "S2_NDWI") & (df["clear_frac"] >= 0.85)].sort_values("clear_frac").drop_duplicates("date", keep="last").sort_values("dt")
    s1 = df[(df["sensor"] == "S1_VV16") & (df["clear_frac"] >= 0.85)].sort_values(["rel_orbit", "dt"])

    print("\nS2 NDWI > 0.2 (clear >= 85%, Jul-Sep 2024):")
    w2 = s2[(s2["date"] >= "2024-07-01") & (s2["date"] <= "2024-10-15")]
    print(w2[["date", "area_ha", "clear_frac"]].to_string(index=False) if len(w2) else "  (no clear S2 passes in window!)")

    print("\nS1 VV < -16 dB by rel_orbit (Jul-Sep 2024):")
    w1 = s1[(s1["date"] >= "2024-07-01") & (s1["date"] <= "2024-10-15")].sort_values(["rel_orbit", "dt"])
    out_rows = []
    for orb, grp in s1.groupby("rel_orbit"):
        grp = grp[grp["dt"].dt.month.isin([6, 7, 8, 9, 10])].sort_values("dt")
        prev = np.nan
        for _, r in grp.iterrows():
            a = float(r["area_ha"])
            pct = 100.0 * (a - prev) / prev if (np.isfinite(prev) and prev > 0) else 0.0
            status = "RED" if (np.isfinite(prev) and pct <= -30.0) else "GREEN"
            out_rows.append({"date": r["date"], "rel_orbit": int(orb), "pass_dir": r["pass_dir"], "area_ha": round(a, 2), "pct_vs_prev": round(pct, 1), "status": status})
            prev = a
    ev = pd.DataFrame(out_rows).sort_values(["rel_orbit", "date"])
    ev.to_csv(LAKES_DIR / "thame_2024_replay.csv", index=False)
    ev_win = ev[(ev["date"] >= "2024-07-15") & (ev["date"] <= "2024-09-30")]
    print(ev_win.to_string(index=False) if len(ev_win) else "  (no S1 passes)")


def main() -> None:
    validate_zenodo()
    evaluate_thame()


if __name__ == "__main__":
    main()

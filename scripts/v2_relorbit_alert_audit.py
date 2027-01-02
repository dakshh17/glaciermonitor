"""Upgrade A verification: Per-relative-orbit S1 alert audit & 2-orbit confirmation.

Compares:
  - Old (pass_dir only: ASCENDING/DESCENDING)
  - New (exact relativeOrbitNumber_start)
  - New + 2-orbit confirmation (consecutive distinct orbits both drop > 30% within 10 days)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAKES_DIR = ROOT / "results" / "lakes"
LAKES = ["kedar_tal", "vasudhara_tal", "south_lhonak"]


def evaluate_by_group(df: pd.DataFrame, group_col: str, baseline_end_year: int) -> pd.DataFrame:
    rows = []
    for key, grp in df.groupby(group_col):
        grp = grp.sort_values("dt")
        open_w = grp[grp["dt"].dt.month.isin([8, 9, 10]) & (grp["clear_frac"] >= 0.85)].copy()
        hist = open_w[open_w["dt"].dt.year <= baseline_end_year]
        base_med = float(hist["area_ha"].median()) if len(hist) else np.nan
        prev_area = np.nan
        for _, r in open_w.iterrows():
            area = float(r["area_ha"])
            pct_prev = 100.0 * (area - prev_area) / prev_area if (np.isfinite(prev_area) and prev_area > 0) else 0.0
            status = "RED" if (np.isfinite(prev_area) and pct_prev <= -30.0) else "GREEN"
            rows.append({
                "date": r["date"],
                "dt": r["dt"],
                "group": str(key),
                "pass_dir": r["pass_dir"],
                "rel_orbit": int(r["rel_orbit"]),
                "area_ha": round(area, 2),
                "pct_vs_prev": round(pct_prev, 1),
                "base_med_ha": round(base_med, 2) if np.isfinite(base_med) else None,
                "status": status,
            })
            prev_area = area
    return pd.DataFrame(rows).sort_values(["dt", "group"])


def count_confirmed(ev: pd.DataFrame, max_gap_days: int = 10) -> tuple[int, list[str]]:
    reds = ev[ev["status"] == "RED"].sort_values("dt")
    confirmed_dates = []
    for i in range(1, len(reds)):
        dt_gap = (reds.iloc[i]["dt"] - reds.iloc[i - 1]["dt"]).days
        diff_orb = reds.iloc[i]["rel_orbit"] != reds.iloc[i - 1]["rel_orbit"]
        if diff_orb and 0 <= dt_gap <= max_gap_days:
            confirmed_dates.append(reds.iloc[i]["date"])
    return len(confirmed_dates), confirmed_dates


def main() -> None:
    summary = []
    for lid in LAKES:
        df = pd.read_csv(LAKES_DIR / f"{lid}_s1_relorbit.csv")
        df["dt"] = pd.to_datetime(df["date"])
        base_end = 2022 if lid == "south_lhonak" else 2021

        ev_old = evaluate_by_group(df, "pass_dir", base_end)
        ev_new = evaluate_by_group(df, "rel_orbit", base_end)

        def split_quiet(ev: pd.DataFrame) -> pd.DataFrame:
            if lid == "south_lhonak":
                return ev[~((ev["date"] >= "2023-10-04") & (ev["date"] <= "2023-10-31"))]
            return ev

        q_old = split_quiet(ev_old)
        q_new = split_quiet(ev_new)
        old_red = int((q_old["status"] == "RED").sum())
        new_red = int((q_new["status"] == "RED").sum())
        conf_n, conf_dates = count_confirmed(q_new)

        summary.append({
            "lake": lid,
            "n_orbits": df["rel_orbit"].nunique(),
            "quiet_passes": len(q_new),
            "old_false_red": old_red,
            "old_rate_pct": round(100.0 * old_red / len(q_old), 2),
            "relorbit_false_red": new_red,
            "relorbit_rate_pct": round(100.0 * new_red / len(q_new), 2),
            "confirmed_2orbit_false": conf_n,
        })

        if lid == "south_lhonak":
            ev_new.to_csv(LAKES_DIR / "south_lhonak_relorbit_replay.csv", index=False)
            w = ev_new[(ev_new["date"] >= "2023-09-10") & (ev_new["date"] <= "2023-10-25")]
            print("=== SOUTH LHONAK 2023 REL-ORBIT REPLAY ===")
            print(w[["date", "rel_orbit", "pass_dir", "area_ha", "pct_vs_prev", "status"]].to_string(index=False))
            c_all, c_dates = count_confirmed(ev_new)
            print(f"2-orbit confirmed RED event date(s): {c_dates}\n")

    out = pd.DataFrame(summary)
    out.to_csv(LAKES_DIR / "alert_false_alarm_v2_relorbit.csv", index=False)
    print("=== FALSE-ALARM AUDIT: OLD (pass_dir) vs NEW (rel_orbit + 2-orbit confirm) ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

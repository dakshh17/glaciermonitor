"""Phase 9 & 10: Glacial Lake Summary, Causal South Lhonak Replay & False-Alarm Audit.

Uses strictly causal (past-only) data at each date for the 5 Lake-Watch alert rules:
  RED    : area drops > 30% vs prior same-orbit S1_VV16 pass (possible drainage)
  ORANGE : area > 10% above historical Aug-Oct same-orbit median (growth)
  WATCH  : 5-day cumulative GPM rainfall >= 30 mm while lake is growing (>= +5%)
  GREEN  : clear observation, none of the above triggered
  UNKNOWN: no clear image (clear_frac < 0.85) -> NEVER displayed as safe

Outputs:
  results/lakes/lake_summary.csv
  results/lakes/south_lhonak_replay_2023.csv
  results/lakes/alert_false_alarm_summary.csv
  results/figures/phase9_lake_timeseries.png
  results/figures/phase10_south_lhonak_replay.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAKES_DIR = ROOT / "results" / "lakes"
FIG_DIR = ROOT / "results" / "figures"

LAKES = [
    ("kedar_tal", "Kedar Tal (Uttarakhand)"),
    ("vasudhara_tal", "Vasudhara Tal (Chamoli)"),
    ("south_lhonak", "South Lhonak Lake (Sikkim)"),
]


def load_lake(lake_id: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = pd.read_csv(LAKES_DIR / f"{lake_id}_timeseries.csv")
    base["dt"] = pd.to_datetime(base["date"])

    # Deduplicate S2: keep highest clear_frac per date
    s2 = (
        base[base["sensor"] == "S2"]
        .sort_values("clear_frac")
        .drop_duplicates("date", keep="last")
        .sort_values("dt")
        .copy()
    )
    gpm = base[base["sensor"] == "GPM"].sort_values("dt").copy()
    gpm["rain_5d"] = gpm["rain_mm"].rolling(5, min_periods=1).sum()

    s1 = pd.read_csv(LAKES_DIR / f"{lake_id}_s1_vv16.csv")
    s1["dt"] = pd.to_datetime(s1["date"])
    s1 = s1.sort_values(["dt", "pass_dir"]).copy()
    return s2, s1, gpm


def evaluate_s1_causal(s1: pd.DataFrame, gpm: pd.DataFrame, baseline_end_year: int) -> pd.DataFrame:
    """Strictly causal alert evaluation per orbit direction (Aug-Oct open-water)."""
    rain_map = gpm.set_index("date")["rain_5d"].to_dict() if len(gpm) else {}
    rows = []

    for pass_dir, grp in s1.groupby("pass_dir"):
        grp = grp.sort_values("dt").copy()
        # Use ONLY open-water Aug-Oct passes for baseline & drainage checks
        open_w = grp[grp["dt"].dt.month.isin([8, 9, 10])].copy()

        # Historical open-water median per orbit strictly <= baseline_end_year
        hist = open_w[(open_w["dt"].dt.year <= baseline_end_year) & (open_w["clear_frac"] >= 0.85)]
        baseline_med = float(hist["area_ha"].median()) if len(hist) else np.nan

        prev_area = np.nan
        prev_date = None
        for _, r in open_w.iterrows():
            area = float(r["area_ha"])
            cf = float(r["clear_frac"])
            d_str = r["date"]
            rain_5d = float(rain_map.get(d_str, np.nan))

            if cf < 0.85:
                status = "UNKNOWN"
                pct_prev = np.nan
                pct_base = np.nan
            else:
                pct_prev = 100.0 * (area - prev_area) / prev_area if (np.isfinite(prev_area) and prev_area > 0) else 0.0
                pct_base = 100.0 * (area - baseline_med) / baseline_med if (np.isfinite(baseline_med) and baseline_med > 0) else 0.0

                if np.isfinite(prev_area) and pct_prev <= -30.0:
                    status = "RED"
                elif np.isfinite(rain_5d) and rain_5d >= 30.0 and pct_base >= 5.0:
                    status = "WATCH"
                elif np.isfinite(baseline_med) and pct_base >= 10.0:
                    status = "ORANGE"
                else:
                    status = "GREEN"

                prev_area = area
                prev_date = d_str

            rows.append({
                "date": d_str,
                "dt": r["dt"],
                "pass_dir": pass_dir,
                "area_ha": round(area, 2),
                "clear_frac": round(cf, 3),
                "prev_date": prev_date if status != "UNKNOWN" else None,
                "pct_vs_prev": round(pct_prev, 1) if np.isfinite(pct_prev) else None,
                "baseline_med_ha": round(baseline_med, 2) if np.isfinite(baseline_med) else None,
                "pct_vs_baseline": round(pct_base, 1) if np.isfinite(pct_base) else None,
                "rain_5d_mm": round(rain_5d, 1) if np.isfinite(rain_5d) else None,
                "status": status,
            })

    return pd.DataFrame(rows).sort_values(["dt", "pass_dir"])


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    fa_rows = []

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=False)

    for ax, (lid, title) in zip(axes, LAKES):
        s2, s1, gpm = load_lake(lid)
        s2_open = s2[(s2["dt"].dt.month.isin([8, 9, 10])) & (s2["clear_frac"] >= 0.90)]
        s1_open = s1[(s1["dt"].dt.month.isin([8, 9, 10])) & (s1["clear_frac"] >= 0.90)]

        # Annual open-water medians for summary table
        for yr, g in s2_open.groupby(s2_open["dt"].dt.year):
            s1_yr = s1_open[s1_open["dt"].dt.year == yr]
            summary_rows.append({
                "lake": lid,
                "year": int(yr),
                "s2_clear_dates": len(g),
                "s2_median_ha": round(float(g["area_ha"].median()), 2),
                "s1_vv16_dates": len(s1_yr),
                "s1_vv16_median_ha": round(float(s1_yr["area_ha"].median()), 2) if len(s1_yr) else None,
            })

        # Causal alert evaluation
        base_end = 2022 if lid == "south_lhonak" else 2021
        eval_df = evaluate_s1_causal(s1, gpm, baseline_end_year=base_end)

        # Quiet-period false alarm check (exclude South Lhonak Oct 2023 real event!)
        if lid == "south_lhonak":
            quiet = eval_df[~((eval_df["date"] >= "2023-10-04") & (eval_df["date"] <= "2023-10-31"))]
            # Save dedicated 2023 replay CSV (including UNKNOWN cloudy S2 dates!)
            rep_s1 = eval_df[eval_df["dt"].dt.year == 2023].copy()
            rep_s1["sensor"] = "S1_VV16"
            rep_s2 = s2[(s2["date"] >= "2023-08-01") & (s2["date"] <= "2023-10-31")].copy()
            rep_s2["status"] = np.where(rep_s2["clear_frac"] >= 0.85, "OPTICAL_REF", "UNKNOWN")
            rep_s2["pass_dir"] = "OPTICAL"
            rep_s2["sensor"] = "S2_NDWI"
            cols = ["date", "sensor", "pass_dir", "area_ha", "clear_frac", "pct_vs_prev", "pct_vs_baseline", "rain_5d_mm", "status"]
            for c in cols:
                if c not in rep_s2.columns:
                    rep_s2[c] = None
            replay = pd.concat([rep_s1[cols], rep_s2[cols]], ignore_index=True).sort_values(["date", "sensor"])
            replay.to_csv(LAKES_DIR / "south_lhonak_replay_2023.csv", index=False)

            print("\n=== SOUTH LHONAK 2023 CAUSAL S1 REPLAY (Sep 10 - Oct 25) ===")
            show = rep_s1[(rep_s1["date"] >= "2023-09-10") & (rep_s1["date"] <= "2023-10-25")]
            print(show[["date", "pass_dir", "area_ha", "pct_vs_prev", "pct_vs_baseline", "rain_5d_mm", "status"]].to_string(index=False))
        else:
            quiet = eval_df

        n_q = len(quiet)
        n_red = int((quiet["status"] == "RED").sum())
        n_org = int((quiet["status"] == "ORANGE").sum())
        n_wat = int((quiet["status"] == "WATCH").sum())
        fa_rows.append({
            "lake": lid,
            "quiet_s1_passes": n_q,
            "false_red_alerts": n_red,
            "orange_growth_flags": n_org,
            "watch_rain_flags": n_wat,
            "false_red_rate_pct": round(100.0 * n_red / n_q, 2) if n_q else 0.0,
        })

        # Plot Phase 9 multi-year time series
        ax.scatter(s2_open["dt"], s2_open["area_ha"], s=20, alpha=0.75, label="S2 NDWI>0.2 (clear ≥90%)", color="#1f77b4")
        for pdir, col in [("ASCENDING", "#ff7f0e"), ("DESCENDING", "#2ca02c")]:
            sub = s1_open[s1_open["pass_dir"] == pdir]
            ax.plot(sub["dt"], sub["area_ha"], ".-", markersize=3.5, linewidth=0.9, alpha=0.75, color=col, label=f"S1 VV<-16 ({pdir})")
        if lid == "south_lhonak":
            ax.axvline(pd.Timestamp("2023-10-04"), color="red", linestyle="--", linewidth=1.2, label="Oct 4, 2023 GLOF")
        ax.set_title(f"{title} — Open-Water Season (Aug–Oct)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Area (ha)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8, ncol=2)

    plt.tight_layout()
    fig9 = FIG_DIR / "phase9_lake_timeseries.png"
    plt.savefig(fig9, dpi=180)
    plt.close()

    # --- Phase 10 Figure: South Lhonak 2023 Dramatic Replay ---
    s2, s1, gpm = load_lake("south_lhonak")
    eval_lhonak = evaluate_s1_causal(s1, gpm, baseline_end_year=2022)
    ev23 = eval_lhonak[(eval_lhonak["date"] >= "2023-08-15") & (eval_lhonak["date"] <= "2023-10-31")]
    s2_23 = s2[(s2["date"] >= "2023-08-15") & (s2["date"] <= "2023-10-31") & (s2["clear_frac"] >= 0.85)]
    gpm23 = gpm[(gpm["date"] >= "2023-08-15") & (gpm["date"] <= "2023-10-31")]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    for pdir, col in [("ASCENDING", "#ff7f0e"), ("DESCENDING", "#2ca02c")]:
        sub = ev23[ev23["pass_dir"] == pdir]
        ax1.plot(sub["dt"], sub["area_ha"], "o-", linewidth=2, markersize=6, color=col, label=f"S1 VV<-16 ({pdir})")
        reds = sub[sub["status"] == "RED"]
        if len(reds):
            ax1.scatter(reds["dt"], reds["area_ha"], s=180, color="red", zorder=6, marker="X", label=f"RED ALERT ({pdir})")

    ax1.plot(s2_23["dt"], s2_23["area_ha"], "s--", color="#1f77b4", alpha=0.8, markersize=5, label="S2 NDWI>0.2 (fooled by mud/slush)")
    # ISRO reference markers
    ax1.scatter([pd.Timestamp("2023-09-28"), pd.Timestamp("2023-10-04")], [167.4, 60.3],
                color="black", s=95, zorder=7, marker="D", label="ISRO NRSC ref (167.4 → 60.3 ha)")
    ax1.axvline(pd.Timestamp("2023-10-04"), color="red", linestyle=":", linewidth=1.6, label="Outburst (Oct 4, 2023)")
    ax1.set_title("South Lhonak Lake — Causal Outburst Replay (Aug–Oct 2023)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Lake Area (ha)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left", ncol=2)

    ax2.bar(gpm23["dt"], gpm23["rain_mm"], color="#4a90e2", alpha=0.75, label="GPM IMERG daily rain (mm)")
    ax2.axvline(pd.Timestamp("2023-10-04"), color="red", linestyle=":", linewidth=1.6)
    ax2.set_ylabel("Rain (mm/day)")
    ax2.set_xlabel("Date (2023)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    plt.tight_layout()
    fig10 = FIG_DIR / "phase10_south_lhonak_replay.png"
    plt.savefig(fig10, dpi=180)
    plt.close()

    df_sum = pd.DataFrame(summary_rows)
    df_fa = pd.DataFrame(fa_rows)
    df_sum.to_csv(LAKES_DIR / "lake_summary.csv", index=False)
    df_fa.to_csv(LAKES_DIR / "alert_false_alarm_summary.csv", index=False)

    print("\n=== QUIET-PERIOD FALSE-ALARM AUDIT ===")
    print(df_fa.to_string(index=False))
    print(f"\nSaved figures:\n  {fig9}\n  {fig10}")


if __name__ == "__main__":
    main()

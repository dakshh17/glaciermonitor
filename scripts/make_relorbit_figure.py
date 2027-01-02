"""Generate publication figure: Phase 10 false-alarm reduction via rel_orbit + 2-orbit confirmation."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "lakes" / "alert_false_alarm_v2_relorbit.csv"
OUT_FIG = ROOT / "results" / "figures" / "phase10_relorbit_comparison.png"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    labels = [x.replace("_", " ").title() for x in df["lake"]]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - w, df["old_false_red"], width=w, color="#DC2626", label="Pass direction only (ASC/DESC)")
    b2 = ax.bar(x, df["relorbit_false_red"], width=w, color="#D97706", label="Exact relative orbit (rel_orbit)")
    b3 = ax.bar(x + w, df["confirmed_2orbit_false"], width=w, color="#1976D2", label="2-orbit confirmation (<=10 days)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                        textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n({int(n)} quiet passes)" for lbl, n in zip(labels, df["quiet_passes"])], fontsize=10)
    ax.set_ylabel("False RED Alerts (count)", fontsize=11)
    ax.set_title("Quiet-Period False RED Alerts Before and After Relative-Orbit Filtering\n(South Lhonak Oct 2023 Real Outburst Retained: Confirmed 2023-10-10)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(df["old_false_red"]) * 1.2)
    ax.legend(fontsize=9.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=180)
    plt.close()
    print(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()

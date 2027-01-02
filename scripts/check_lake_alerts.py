"""Phase 10: Lake-Watch Alert Checker & Optional Telegram Notifier.

Reads precomputed status CSVs in results/lakes/ (never exposes GEE keys in CI).
If TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set as environment variables
(e.g. GitHub Actions Secrets), sends a formatted alert message to Telegram.
Otherwise runs safely in dry-run mode and prints the alert summary.

Research prototype only — NOT an official flood early-warning system.
"""

from __future__ import annotations

import os
import json
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAKES_DIR = ROOT / "results" / "lakes"

EMOJI = {
    "RED": "🔴",
    "ORANGE": "🟠",
    "WATCH": "🟡",
    "GREEN": "🟢",
    "UNKNOWN": "⚪",
}


def build_message() -> tuple[str, bool]:
    replay_path = LAKES_DIR / "south_lhonak_replay_2023.csv"
    fa_path = LAKES_DIR / "alert_false_alarm_summary.csv"
    sum_path = LAKES_DIR / "lake_summary.csv"

    lines = [
        "🏔️ GlacierMonitor — Lake Watch Status",
        "(Research prototype — NOT an official warning system)",
        "",
    ]
    has_urgent = False

    if sum_path.exists():
        df_sum = pd.read_csv(sum_path)
        for lake, grp in df_sum.groupby("lake"):
            latest = grp.sort_values("year").iloc[-1]
            s1_val = f"{latest['s1_vv16_median_ha']:.1f} ha" if pd.notna(latest["s1_vv16_median_ha"]) else "N/A"
            lines.append(
                f"• {lake.replace('_', ' ').title()} ({int(latest['year'])}): "
                f"S2={latest['s2_median_ha']:.1f} ha | S1={s1_val}"
            )

    if replay_path.exists():
        rep = pd.read_csv(replay_path)
        reds = rep[rep["status"] == "RED"]
        if len(reds) > 0:
            has_urgent = True
            first = reds.iloc[0]
            lines.extend([
                "",
                f"{EMOJI['RED']} South Lhonak 2023 Replay Flagged:",
                f"  {first['date']} ({first['pass_dir']}): {first['area_ha']:.1f} ha ({first['pct_vs_prev']:+.1f}% vs prev)",
                f"  Total RED passes in replay: {len(reds)}",
            ])

    if fa_path.exists():
        fa = pd.read_csv(fa_path)
        lines.append("")
        lines.append("Quiet-period false RED rates:")
        for _, r in fa.iterrows():
            lines.append(f"  - {r['lake']}: {int(r['false_red_alerts'])}/{int(r['quiet_s1_passes'])} ({r['false_red_rate_pct']:.2f}%)")

    return "\n".join(lines), has_urgent


def send_telegram(token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        print(f"Telegram response HTTP {resp.status}")


def main() -> None:
    msg, urgent = build_message()
    print(msg)

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    always_send = os.environ.get("TELEGRAM_ALWAYS_SEND", "false").lower() == "true"

    if token and chat_id and (urgent or always_send):
        send_telegram(token, chat_id, msg)
    elif not token or not chat_id:
        print("\n[DRY RUN] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set — skipped Telegram send.")


if __name__ == "__main__":
    main()

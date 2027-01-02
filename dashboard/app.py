"""GlacierMonitor: Alpine Glass Dashboard (NodeHQ-inspired, Streamlit Cloud ready).

Reads strictly from precomputed files inside results/.
Zero heavy ML/GIS dependencies required for deployment.
Run locally:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import folium
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent.parent
GLACIER_DIR = ROOT / "results" / "glaciers"
MODEL_DIR = ROOT / "results" / "models"
LAKE_DIR = ROOT / "results" / "lakes"
FIG_DIR = ROOT / "results" / "figures"

PAGES = [
    "Overview",
    "Glacier Map",
    "Models & Ablation",
    "Lake Watch",
    "Methodology",
]

st.set_page_config(
    page_title="GlacierMonitor | Gangotri Basin and Himalayan Lake Watch",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# NodeHQ-inspired frosted alpine glass styling + layered mountain backdrop
# ---------------------------------------------------------------------------
MOUNTAIN_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 380' preserveAspectRatio='none'>"
    "<path fill='%2388B8EA' fill-opacity='0.50' d='M0,250 L110,165 L220,220 L360,120 L510,210 L650,140 L790,230 L940,130 L1100,215 L1250,145 L1440,225 L1440,380 L0,380 Z'/>"
    "<path fill='%235B93D3' fill-opacity='0.55' d='M0,295 L150,215 L290,265 L430,175 L590,255 L740,190 L900,275 L1050,185 L1220,260 L1350,210 L1440,250 L1440,380 L0,380 Z'/>"
    "<path fill='%23336AB3' fill-opacity='0.60' d='M0,330 L190,260 L340,305 L520,230 L680,310 L860,245 L1020,315 L1190,255 L1340,300 L1440,280 L1440,380 L0,380 Z'/>"
    "</svg>"
)

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

      html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #0F172A;
      }}

      /* Hide Streamlit chrome and collapse sidebar completely */
      [data-testid="stHeader"] {{ background: transparent; height: 0; }}
      [data-testid="stSidebar"] {{ display: none; }}
      [data-testid="collapsedControl"] {{ display: none; }}
      #MainMenu, footer {{ visibility: hidden; }}

      /* Bright icy-sky backdrop with translucent alpine ridge silhouettes */
      [data-testid="stAppViewContainer"] {{
        background-color: #DCECFB;
        background-image:
          url("{MOUNTAIN_SVG}"),
          radial-gradient(1200px 600px at 18% 8%, rgba(255,255,255,0.92) 0%, rgba(226,240,254,0.35) 55%, rgba(169,206,245,0.20) 100%),
          linear-gradient(180deg, #EAF4FE 0%, #D4E8FC 52%, #A6CCF2 100%);
        background-position: bottom center, top left, center;
        background-repeat: no-repeat, no-repeat, no-repeat;
        background-size: 100% 270px, cover, cover;
        background-attachment: fixed;
      }}

      .block-container {{
        max-width: 1360px;
        padding-top: 1.15rem !important;
        padding-bottom: 3.5rem !important;
      }}

      /* Top brand bar */
      .topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        background: rgba(255, 255, 255, 0.72);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.92);
        border-radius: 999px;
        padding: 8px 18px 8px 10px;
        box-shadow: 0 8px 24px rgba(30, 80, 145, 0.08);
        margin-bottom: 1.4rem;
      }}
      .brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 700;
        font-size: 1.0rem;
        color: #0F172A;
        letter-spacing: -0.01em;
      }}
      .brand-mark {{
        width: 30px;
        height: 30px;
        border-radius: 9px;
        background: linear-gradient(135deg, #2580E0 0%, #1558A8 100%);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        font-weight: 700;
        box-shadow: 0 4px 10px rgba(25, 118, 210, 0.30);
      }}
      .topbar-pills {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
      }}
      .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(148, 190, 232, 0.55);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.77rem;
        font-weight: 600;
        color: #1E3A5F;
      }}
      .status-pill a {{ color: #1976D2; text-decoration: none; }}
      .status-pill a:hover {{ text-decoration: underline; }}
      .dot {{
        width: 7px; height: 7px; border-radius: 999px; display: inline-block;
      }}
      .dot-blue {{ background: #1976D2; }}
      .dot-green {{ background: #16A34A; }}
      .dot-amber {{ background: #D97706; }}
      .dot-red {{ background: #DC2626; }}
      .dot-grey {{ background: #64748B; }}

      /* Page header */
      .page-title {{
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0F172A;
        margin: 0 0 0.2rem 0;
        line-height: 1.15;
      }}
      .page-sub {{
        font-size: 0.96rem;
        color: #334E6E;
        margin: 0 0 0.9rem 0;
        text-align: justify;
        line-height: 1.6;
        max-width: 920px;
      }}

      /* Style Streamlit horizontal radio as NodeHQ segmented pill nav */
      div[data-testid="stRadio"] > div[role="radiogroup"] {{
        display: inline-flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 4px !important;
        background: rgba(255, 255, 255, 0.78) !important;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 999px !important;
        padding: 5px !important;
        box-shadow: 0 6px 20px rgba(30, 80, 145, 0.08) !important;
        margin-bottom: 1.15rem !important;
      }}
      div[data-testid="stRadio"] label {{
        background: transparent !important;
        border-radius: 999px !important;
        padding: 7px 18px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.16s ease !important;
      }}
      div[data-testid="stRadio"] label > div:first-child {{
        display: none !important;
      }}
      div[data-testid="stRadio"] label p {{
        font-size: 0.87rem !important;
        font-weight: 600 !important;
        color: #1E3A5F !important;
        margin: 0 !important;
      }}
      div[data-testid="stRadio"] label[data-checked="true"],
      div[data-testid="stRadio"] label:has(input:checked) {{
        background: linear-gradient(180deg, #2584E4 0%, #1668C1 100%) !important;
        box-shadow: 0 4px 12px rgba(25, 118, 210, 0.30) !important;
      }}
      div[data-testid="stRadio"] label[data-checked="true"] p,
      div[data-testid="stRadio"] label:has(input:checked) p {{
        color: #FFFFFF !important;
      }}
      div[data-testid="stRadio"] label:hover {{
        background: rgba(25, 118, 210, 0.08);
      }}

      /* Frosted glass card */
      .glass-card {{
        background: linear-gradient(160deg, rgba(255,255,255,0.88) 0%, rgba(226,240,254,0.74) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.96);
        border-radius: 22px;
        padding: 20px 22px;
        box-shadow: 0 10px 28px rgba(30, 80, 145, 0.10);
        margin-bottom: 16px;
      }}
      .card-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 10px;
      }}
      .status-inline {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.77rem;
        font-weight: 600;
        color: #334E6E;
      }}
      .tag {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.02em;
      }}
      .tag-blue {{ background: #1976D2; color: #FFFFFF; }}
      .tag-green {{ background: rgba(22, 163, 74, 0.14); color: #166534; border: 1px solid rgba(22, 163, 74, 0.35); }}
      .tag-amber {{ background: rgba(217, 119, 6, 0.14); color: #92400E; border: 1px solid rgba(217, 119, 6, 0.35); }}
      .tag-red {{ background: rgba(220, 38, 38, 0.14); color: #991B1B; border: 1px solid rgba(220, 38, 38, 0.35); }}
      .tag-grey {{ background: rgba(100, 116, 139, 0.16); color: #334155; border: 1px solid rgba(100, 116, 139, 0.35); }}

      .card-title {{
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.015em;
        margin: 0;
      }}
      .card-meta {{
        font-size: 0.78rem;
        color: #486581;
        margin: 2px 0 10px 0;
      }}
      .card-metric {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        color: #0F172A;
        line-height: 1.15;
      }}
      .card-metric-sub {{
        font-size: 0.78rem;
        color: #486581;
        margin: 3px 0 10px 0;
      }}
      .card-desc {{
        font-size: 0.85rem;
        color: #243B53;
        line-height: 1.62;
        text-align: justify;
        margin: 8px 0 0 0;
      }}
      .mono {{
        font-family: 'JetBrains Mono', monospace;
      }}
      .stat-row {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 8px 0;
        border-bottom: 1px solid rgba(148, 190, 232, 0.35);
        font-size: 0.84rem;
      }}
      .stat-row:last-child {{ border-bottom: none; }}
      .stat-k {{ color: #486581; font-weight: 500; }}
      .stat-v {{ color: #0F172A; font-weight: 700; font-family: 'JetBrains Mono', monospace; }}

      .prose-card {{
        background: rgba(255, 255, 255, 0.82);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.96);
        border-radius: 20px;
        padding: 20px 24px;
        box-shadow: 0 8px 24px rgba(30, 80, 145, 0.08);
        margin-bottom: 16px;
      }}
      .prose-card h3 {{
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 8px 0;
      }}
      .prose-card p, .prose-card li {{
        font-size: 0.89rem;
        color: #243B53;
        line-height: 1.68;
        text-align: justify;
      }}

      .notice-bar {{
        background: rgba(255, 251, 235, 0.88);
        border: 1px solid rgba(217, 119, 6, 0.42);
        border-radius: 14px;
        padding: 11px 16px;
        font-size: 0.85rem;
        color: #78350F;
        text-align: justify;
        line-height: 1.55;
        margin-bottom: 14px;
      }}

      .section-label {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #3B5F86;
        margin: 0.4rem 0 0.55rem 0;
      }}

      /* Chart & widget containers look crisp on frosted sky */
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(255, 255, 255, 0.96);
        border-radius: 20px;
        padding: 10px 14px;
        box-shadow: 0 8px 22px rgba(30, 80, 145, 0.08);
      }}
      iframe {{ border-radius: 18px; }}

      /* Clean select/slider labels */
      div[data-testid="stSelectbox"] label,
      div[data-testid="stSlider"] label,
      div[data-testid="stToggle"] label {{
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #1E3A5F !important;
      }}

      /* Subtle footer */
      .app-footer {{
        margin-top: 2rem;
        padding: 12px 18px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.88);
        font-size: 0.78rem;
        color: #334E6E;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders & Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_geojson(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sparkline_svg(values: list[float], stroke: str = "#1976D2", width: int = 230, height: int = 44) -> str:
    clean = [float(v) for v in values if pd.notna(v)]
    if len(clean) < 2:
        return ""
    vmin, vmax = min(clean), max(clean)
    span = (vmax - vmin) if vmax > vmin else 1.0
    pad = 4
    pts = []
    for i, v in enumerate(clean):
        x = pad + (width - 2 * pad) * i / (len(clean) - 1)
        y = (height - pad) - (height - 2 * pad) * (v - vmin) / span
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    fill_pts = f"{pts[0].split(',')[0]},{height - pad} " + poly + f" {pts[-1].split(',')[0]},{height - pad}"
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'style="display:block;margin:6px 0 4px 0;">'
        f'<polygon points="{fill_pts}" fill="{stroke}" fill-opacity="0.14"/>'
        f'<polyline points="{poly}" fill="none" stroke="{stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )


def plotly_glass_layout(fig: go.Figure, height: int = 360, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A", family="Inter, sans-serif")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.45)",
        font=dict(color="#1E3A5F", family="Inter, sans-serif", size=12),
        margin=dict(l=18, r=18, t=48 if title else 22, b=18),
        xaxis=dict(gridcolor="rgba(148,190,232,0.45)", linecolor="rgba(148,190,232,0.7)", zeroline=False),
        yaxis=dict(gridcolor="rgba(148,190,232,0.45)", linecolor="rgba(148,190,232,0.7)", zeroline=False),
    )
    return fig


def site_card_html(
    status_label: str,
    dot_class: str,
    tag_text: str,
    tag_class: str,
    title: str,
    meta: str,
    metric: str,
    metric_sub: str,
    spark_vals: list[float],
    spark_color: str,
    desc: str,
) -> str:
    spark = sparkline_svg(spark_vals, stroke=spark_color)
    return (
        f'<div class="glass-card">'
        f'  <div class="card-top">'
        f'    <span class="status-inline"><span class="dot {dot_class}"></span>{html.escape(status_label)}</span>'
        f'    <span class="tag {tag_class}">{html.escape(tag_text)}</span>'
        f'  </div>'
        f'  <h3 class="card-title">{html.escape(title)}</h3>'
        f'  <div class="card-meta">{html.escape(meta)}</div>'
        f'  <div class="card-metric">{html.escape(metric)}</div>'
        f'  <div class="card-metric-sub">{html.escape(metric_sub)}</div>'
        f'  {spark}'
        f'  <p class="card-desc">{html.escape(desc)}</p>'
        f'</div>'
    )


# Load precomputed datasets once
area_df = load_csv(str(GLACIER_DIR / "gangotri_area_change.csv"))
models_df = load_csv(str(MODEL_DIR / "model_comparison.csv"))
ablation_df = load_csv(str(MODEL_DIR / "ablation_results.csv"))
lake_sum_df = load_csv(str(LAKE_DIR / "lake_summary.csv"))
replay_df = load_csv(str(LAKE_DIR / "south_lhonak_replay_2023.csv"))
fa_df = load_csv(str(LAKE_DIR / "alert_false_alarm_summary.csv"))
lhonak_raw_df = load_csv(str(LAKE_DIR / "south_lhonak_timeseries.csv"))

# ---------------------------------------------------------------------------
# Persistent Top Bar + Segmented Pill Navigation
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
      <div class="brand">
        <span class="brand-mark">G</span>
        <span>GlacierMonitor</span>
      </div>
      <div class="topbar-pills">
        <span class="status-pill"><span class="dot dot-amber"></span>Research prototype</span>
        <span class="status-pill"><span class="dot dot-green"></span>Ensemble IoU 0.7641</span>
        <span class="status-pill"><span class="dot dot-blue"></span>Free open satellite data</span>
        <span class="status-pill"><a href="https://github.com/dakshh17/glaciermonitor" target="_blank">GitHub</a></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed")


# ===========================================================================
# PAGE 1: OVERVIEW
# ===========================================================================
if page == "Overview":
    st.markdown('<h1 class="page-title">Himalayan Observatory</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">'
        'GlacierMonitor is an open research dashboard that tracks two linked signals across the Indian Himalaya using only free satellite archives: '
        'long-term glacier change in the Gangotri basin (Uttarakhand), and water-area shifts at three high-altitude glacial lakes '
        '(Kedar Tal, Vasudhara Tal, and South Lhonak Lake). Use the top navigation bar to inspect interactive maps, model benchmarks, and lake alert replays.'
        '</p>',
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([2.15, 1], gap="medium")

    with left_col:
        r1c1, r1c2 = st.columns(2, gap="medium")

        g_vals = area_df.sort_values("year")["area_km2"].tolist()
        with r1c1:
            st.markdown(
                site_card_html(
                    status_label="Primary Study Basin",
                    dot_class="dot-blue",
                    tag_text="5 epochs",
                    tag_class="tag-blue",
                    title="Gangotri Basin",
                    meta="Uttarakhand | EPSG:32644 | 30 m",
                    metric="619.3 km2",
                    metric_sub="-86.4 km2 (-12.2%) from 2000 to 2025",
                    spark_vals=g_vals,
                    spark_color="#1976D2",
                    desc="Debris-covered glaciers mapped across 2000, 2010, 2015, 2020, and 2025 over a common 93.1% valid footprint. Seasonal snow caused a temporary high in 2010.",
                ),
                unsafe_allow_html=True,
            )

        k_vals = lake_sum_df[lake_sum_df["lake"] == "kedar_tal"].sort_values("year")["s2_median_ha"].tolist()
        with r1c2:
            st.markdown(
                site_card_html(
                    status_label="Monitoring Active",
                    dot_class="dot-amber",
                    tag_text="Growing",
                    tag_class="tag-amber",
                    title="Kedar Tal",
                    meta="Uttarakhand | 30.912 N, 78.958 E",
                    metric="8.9 ha",
                    metric_sub="Aug to Oct median (up from 6.8 ha in 2017)",
                    spark_vals=k_vals,
                    spark_color="#D97706",
                    desc="Proglacial lake inside the Gangotri basin. Open-water Sentinel-2 medians rose by roughly 30% between 2017 and 2025, with a 2.21% quiet-period false red rate.",
                ),
                unsafe_allow_html=True,
            )

        r2c1, r2c2 = st.columns(2, gap="medium")

        v_vals = lake_sum_df[lake_sum_df["lake"] == "vasudhara_tal"].sort_values("year")["s2_median_ha"].tolist()
        with r2c1:
            st.markdown(
                site_card_html(
                    status_label="Control Site",
                    dot_class="dot-green",
                    tag_text="GLEWS live",
                    tag_class="tag-green",
                    title="Vasudhara Tal",
                    meta="Chamoli | 30.901 N, 79.755 E",
                    metric="45.7 ha",
                    metric_sub="Stable range (45.7 to 51.6 ha, 2017 to 2025)",
                    spark_vals=v_vals,
                    spark_color="#16A34A",
                    desc="High-risk lake where Uttarakhand installed its first sensor-based early warning system. Used here to measure false alarms from overlapping radar orbit tracks.",
                ),
                unsafe_allow_html=True,
            )

        sl_rep = replay_df[
            (replay_df["sensor"] == "S1_VV16")
            & (replay_df["pass_dir"] == "ASCENDING")
            & (replay_df["date"] >= "2023-08-15")
            & (replay_df["date"] <= "2023-10-31")
        ].sort_values("date")["area_ha"].tolist()
        with r2c2:
            st.markdown(
                site_card_html(
                    status_label="Historical Burst Test",
                    dot_class="dot-red",
                    tag_text="RED replay",
                    tag_class="tag-red",
                    title="South Lhonak Lake",
                    meta="Sikkim | 27.913 N, 88.196 E",
                    metric="108.3 ha",
                    metric_sub="-36.3% on Oct 7, 2023 (from 170.1 ha)",
                    spark_vals=sl_rep,
                    spark_color="#DC2626",
                    desc="Burst on October 4, 2023. Sentinel-1 radar matched ISRO pre-burst area within 1.6% and triggered RED alerts on both ascending and descending orbits immediately after.",
                ),
                unsafe_allow_html=True,
            )

    with right_col:
        st.markdown(
            """
            <div class="glass-card">
              <div class="card-top">
                <span class="status-inline"><span class="dot dot-blue"></span>Model Summary</span>
                <span class="tag tag-blue">Phase 7</span>
              </div>
              <h3 class="card-title">Segmentation Pipeline</h3>
              <div class="card-meta">1,048 tiles | Basin-level split | Zero leakage</div>
              <div class="stat-row"><span class="stat-k">Ensemble (winner)</span><span class="stat-v">0.7641 IoU</span></div>
              <div class="stat-row"><span class="stat-k">U-Net (ResNet-34)</span><span class="stat-v">0.7605 IoU</span></div>
              <div class="stat-row"><span class="stat-k">SegFormer (MiT-B1)</span><span class="stat-v">0.7557 IoU</span></div>
              <div class="stat-row"><span class="stat-k">DeepLabV3+ (ResNet-34)</span><span class="stat-v">0.7467 IoU</span></div>
              <div class="stat-row"><span class="stat-k">Random Forest</span><span class="stat-v">0.6154 IoU</span></div>
              <div class="stat-row"><span class="stat-k">NDSI threshold (&gt; 0.4)</span><span class="stat-v">0.5832 IoU</span></div>
              <p class="card-desc">
                All deep learning models were trained on five Himalayan basins using date-matched imagery from 1998 to 2002 and tested strictly on the unseen Gangotri 2025 basin.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="glass-card">
              <div class="card-top">
                <span class="status-inline"><span class="dot dot-amber"></span>Alert Policy</span>
                <span class="tag tag-grey">Research only</span>
              </div>
              <div class="stat-row"><span class="stat-k">RED (drainage)</span><span class="stat-v">&lt; -30%</span></div>
              <div class="stat-row"><span class="stat-k">ORANGE (growth)</span><span class="stat-v">&gt; +10%</span></div>
              <div class="stat-row"><span class="stat-k">WATCH (rain)</span><span class="stat-v">&gt;= 30 mm / 5d</span></div>
              <div class="stat-row"><span class="stat-k">UNKNOWN (cloudy)</span><span class="stat-v">Never safe</span></div>
              <p class="card-desc">
                Free satellites revisit every 5 to 12 days and optical bands cannot pierce cloud cover. This system detects changes after an event; real-time warnings require ground sensors at the lake.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 2: GLACIER MAP
# ===========================================================================
elif page == "Glacier Map":
    st.markdown('<h1 class="page-title">Gangotri Basin Glacier Map</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">'
        'Move the year slider below to inspect how the three-model ensemble delineates both clean ice and rock-covered valley glaciers across the Gangotri basin. '
        'Enable the 2000 baseline toggle to compare any later year against the starting boundary directly on the map.'
        '</p>',
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.1, 1.1], gap="medium")
    with ctrl1:
        year = st.select_slider("Select observation year", options=[2000, 2010, 2015, 2020, 2025], value=2025)
    with ctrl2:
        basemap = st.selectbox("Map style", ["Light map (Positron)", "Satellite imagery (Esri)", "Dark map (CartoDB)"])
    with ctrl3:
        st.write("")
        show_2000 = st.toggle("Compare with 2000 outline", value=(year != 2000))

    row = area_df[area_df["year"] == year].iloc[0]
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    m1.markdown(
        f'<div class="glass-card" style="padding:14px 18px;">'
        f'<div class="card-meta" style="margin:0;">Mapped glacier area ({year})</div>'
        f'<div class="card-metric">{row["area_km2"]:.2f} km2</div>'
        f'<div class="card-metric-sub" style="margin:2px 0 0 0;">Buffer uncertainty: +/- {row["uncertainty_km2_1px"]:.2f} km2</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="glass-card" style="padding:14px 18px;">'
        f'<div class="card-meta" style="margin:0;">Change versus 2000</div>'
        f'<div class="card-metric">{row["change_vs_2000_km2"]:+.2f} km2</div>'
        f'<div class="card-metric-sub" style="margin:2px 0 0 0;">Relative change: {row["change_vs_2000_pct"]:+.2f}%</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="glass-card" style="padding:14px 18px;">'
        f'<div class="card-meta" style="margin:0;">Gaumukh snout position</div>'
        f'<div class="card-metric">{row["snout_retreat_vs_2000_m"]:+.0f} m</div>'
        f'<div class="card-metric-sub" style="margin:2px 0 0 0;">Average rate: {row["snout_retreat_rate_m_yr"]:+.1f} m/yr</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    m4.markdown(
        f'<div class="glass-card" style="padding:14px 18px;">'
        f'<div class="card-meta" style="margin:0;">Valid comparison footprint</div>'
        f'<div class="card-metric">{row["common_valid_pct"]:.1f}%</div>'
        f'<div class="card-metric-sub" style="margin:2px 0 0 0;">Shared cloud-free area across all 5 years</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if year == 2010:
        st.markdown(
            '<div class="notice-bar">'
            '<b>Seasonal snow note:</b> The 2010 Landsat 5 composite recorded 64.0% snow cover (NDSI above 0.4), compared with 30.1% in 2020. '
            'That late-season snow explains the temporary jump above 2000 rather than actual glacier growth.'
            '</div>',
            unsafe_allow_html=True,
        )

    tiles, attr = {
        "Light map (Positron)": ("CartoDB positron", None),
        "Dark map (CartoDB)": ("CartoDB dark_matter", None),
        "Satellite imagery (Esri)": (
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            "Tiles &copy; Esri",
        ),
    }[basemap]

    fmap = folium.Map(location=[30.875, 79.10], zoom_start=11, tiles=tiles, attr=attr)

    if show_2000 and year != 2000:
        gj_2000 = load_geojson(str(GLACIER_DIR / "gangotri_2000.geojson"))
        folium.GeoJson(
            gj_2000,
            name="2000 Baseline (Red)",
            style_function=lambda _: {"color": "#DC2626", "weight": 1.3, "fillOpacity": 0.08, "fillColor": "#EF4444"},
        ).add_to(fmap)

    gj_yr = load_geojson(str(GLACIER_DIR / f"gangotri_{year}.geojson"))
    folium.GeoJson(
        gj_yr,
        name=f"Glaciers {year} (Blue)",
        style_function=lambda _: {"color": "#1976D2", "weight": 1.5, "fillOpacity": 0.28, "fillColor": "#3B82F6"},
    ).add_to(fmap)

    snout_gj = load_geojson(str(GLACIER_DIR / "gangotri_snout_positions.geojson"))
    for feat in snout_gj["features"]:
        yr_f = feat["properties"]["year"]
        lon, lat = feat["geometry"]["coordinates"]
        is_sel = yr_f == year
        folium.CircleMarker(
            location=[lat, lon],
            radius=8 if is_sel else 4,
            color="#FFFFFF" if is_sel else "#92400E",
            fill=True,
            fill_color="#DC2626" if is_sel else "#F59E0B",
            fill_opacity=0.95,
            tooltip=f"Gaumukh snout ({yr_f}): {feat['properties']['retreat_vs_2000_m']:+.0f} m vs 2000",
        ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    st_folium(fmap, width=None, height=560, use_container_width=True, returned_objects=[])

    st.markdown(
        '<div class="prose-card" style="margin-top:14px;">'
        '<h3>How to read this map</h3>'
        '<p>Blue polygons outline glacier ice predicted by the ensemble (U-Net, DeepLabV3+, and SegFormer averaged equally) for the selected year. '
        'When the 2000 baseline toggle is active, red outlines show the 2000 boundary underneath so areas of visible pullback stand out immediately. '
        'The circular marker highlights the estimated Gaumukh snout tip, which sits at the lower end of the main debris-covered Gangotri valley tongue.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# PAGE 3: MODELS & ABLATION
# ===========================================================================
elif page == "Models & Ablation":
    st.markdown('<h1 class="page-title">Models, Change Analysis & Ablation</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">'
        'This page compares two classical baselines against three deep learning segmentation models and their ensemble, '
        'all scored on the unseen Gangotri 2025 test basin. The ablation experiment removes one group of satellite inputs at a time '
        'to answer which free data sources contribute the most accuracy on debris-covered Himalayan glaciers.'
        '</p>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.15, 1], gap="medium")

    with c1:
        fig_area = go.Figure()
        fig_area.add_trace(
            go.Scatter(
                x=area_df["year"],
                y=area_df["area_km2"],
                error_y=dict(type="data", array=area_df["uncertainty_km2_1px"], visible=True, color="#64748B", thickness=1.5),
                mode="lines+markers+text",
                text=[f"{v:.1f}" for v in area_df["area_km2"]],
                textposition="top center",
                textfont=dict(color="#0F172A", size=11),
                line=dict(color="#1976D2", width=3),
                marker=dict(size=9, color="#1976D2", line=dict(color="#FFFFFF", width=2)),
                name="Glacier Area (km2)",
            )
        )
        plotly_glass_layout(fig_area, height=370, title="Gangotri Basin Area, 2000 to 2025 (+/- 1 px uncertainty)")
        fig_area.update_xaxes(title="Year")
        fig_area.update_yaxes(title="Area (km2)")
        st.plotly_chart(fig_area, use_container_width=True)

    with c2:
        mod_sorted = models_df.sort_values("IoU")
        bar_colors = ["#1976D2" if "Ensemble" in m else "#60A5FA" for m in mod_sorted["Model"]]
        fig_mod = go.Figure(
            go.Bar(
                x=mod_sorted["IoU"],
                y=mod_sorted["Model"],
                orientation="h",
                marker=dict(color=bar_colors, line=dict(color="rgba(255,255,255,0.8)", width=1)),
                text=[f"{v:.4f}" for v in mod_sorted["IoU"]],
                textposition="outside",
            )
        )
        plotly_glass_layout(fig_mod, height=370, title="Model Test IoU on Unseen Gangotri 2025")
        fig_mod.update_xaxes(range=[0.45, 0.86], title="Intersection over Union (IoU)")
        st.plotly_chart(fig_mod, use_container_width=True)

    st.markdown('<div class="section-label">Input-Removal (Ablation) Experiment</div>', unsafe_allow_html=True)
    base_iou = float(ablation_df.loc[ablation_df["Config"] == "All 8 bands", "Test_IoU"].iloc[0])
    abl_plot = ablation_df.copy()
    abl_plot["Change_vs_All8"] = (abl_plot["Test_IoU"] - base_iou).round(4)
    abl_sorted = abl_plot.sort_values("Test_IoU")
    abl_colors = ["#1976D2" if c == "All 8 bands" else ("#DC2626" if d < -0.05 else "#60A5FA") for c, d in zip(abl_sorted["Config"], abl_sorted["Change_vs_All8"])]

    fig_abl = go.Figure(
        go.Bar(
            x=abl_sorted["Test_IoU"],
            y=abl_sorted["Config"],
            orientation="h",
            marker=dict(color=abl_colors),
            text=[f"{t:.4f}  ({d:+.4f})" for t, d in zip(abl_sorted["Test_IoU"], abl_sorted["Change_vs_All8"])],
            textposition="outside",
        )
    )
    plotly_glass_layout(fig_abl, height=320, title="U-Net Test IoU When Input Channels Are Removed")
    fig_abl.update_xaxes(range=[0.40, 0.90], title="Test IoU (Gangotri 2025)")
    st.plotly_chart(fig_abl, use_container_width=True)

    st.markdown(
        '<div class="prose-card">'
        '<h3>Interpretation of findings</h3>'
        '<p>Deep learning models substantially outperform classical baselines on the unseen Gangotri basin. '
        'The three-model ensemble reaches 0.7641 IoU (0.8663 F1), improving by 0.1809 IoU over the NDSI threshold rule and 0.1487 IoU over Random Forest. '
        'In the ablation study, removing shortwave infrared bands (SWIR1 and SWIR2) produces the largest drop (-0.0950 IoU), because ice absorbs strongly in shortwave infrared while bare rock reflects it. '
        'Removing elevation and slope costs 0.0220 IoU by allowing steep valley shadows to trigger false positives. Without both shortwave infrared and terrain inputs, performance falls by 0.2140 IoU.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.markdown('<div class="section-label">Model Benchmark Table</div>', unsafe_allow_html=True)
        st.dataframe(models_df, use_container_width=True, hide_index=True)
    with t2:
        st.markdown('<div class="section-label">Ablation Table</div>', unsafe_allow_html=True)
        st.dataframe(
            abl_plot[["Config", "Bands", "Val_IoU", "Test_IoU", "Precision", "Recall", "F1", "Change_vs_All8"]],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown('<div class="section-label" style="margin-top:0.9rem;">Visual Inspection Figures</div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2, gap="medium")
    p_grid = FIG_DIR / "gangotri_predictions_grid.png"
    p_snout = FIG_DIR / "gangotri_snout_zoom_2000_2025.png"
    if p_grid.exists():
        f1.image(Image.open(p_grid), caption="Qualitative predictions on unseen Gangotri 2025 test tiles (True colour, Ground truth, U-Net, SegFormer, Ensemble).", use_container_width=True)
    if p_snout.exists():
        f2.image(Image.open(p_snout), caption="Zoomed Gaumukh terminus contours (2000 to 2025) over false-colour SWIR1-NIR-Red 2025 imagery.", use_container_width=True)


# ===========================================================================
# PAGE 4: LAKE WATCH
# ===========================================================================
elif page == "Lake Watch":
    st.markdown('<h1 class="page-title">Glacial Lake Watch & Outburst Replay</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">'
        'Because glacial lakes can change rapidly under monsoon cloud cover, this module combines Sentinel-2 optical water indices with Sentinel-1 C-band radar '
        '(VV below -16 dB on slopes under 10 degrees) and daily NASA GPM IMERG rainfall. The replay below evaluates the October 4, 2023 South Lhonak outburst '
        'strictly in chronological order, using only observations available up to each pass.'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="notice-bar">'
        '<b>Safety notice:</b> Any date flagged <b>UNKNOWN</b> indicates cloud cover or missing satellite imagery and is never displayed as safe. '
        'Real-time flood warnings require in-situ water-level and tilt sensors installed directly at the lake.'
        '</div>',
        unsafe_allow_html=True,
    )

    rep = replay_df.copy()
    rep["dt"] = pd.to_datetime(rep["date"])
    s1_rep = rep[rep["sensor"] == "S1_VV16"]
    s2_rep = rep[(rep["sensor"] == "S2_NDWI") & (rep["clear_frac"] >= 0.85)]

    gpm23 = lhonak_raw_df[
        (lhonak_raw_df["sensor"] == "GPM")
        & (lhonak_raw_df["date"] >= "2023-08-15")
        & (lhonak_raw_df["date"] <= "2023-10-31")
    ].copy()
    gpm23["dt"] = pd.to_datetime(gpm23["date"])

    fig_rep = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.70, 0.30], vertical_spacing=0.09)
    for pdir, col in [("ASCENDING", "#D97706"), ("DESCENDING", "#16A34A")]:
        sub = s1_rep[(s1_rep["pass_dir"] == pdir) & (s1_rep["date"] >= "2023-08-15")]
        fig_rep.add_trace(
            go.Scatter(
                x=sub["dt"], y=sub["area_ha"],
                mode="lines+markers",
                name=f"Sentinel-1 VV < -16 ({pdir.title()})",
                line=dict(color=col, width=2.6),
                marker=dict(size=7),
            ),
            row=1, col=1,
        )
        reds = sub[sub["status"] == "RED"]
        if len(reds):
            fig_rep.add_trace(
                go.Scatter(
                    x=reds["dt"], y=reds["area_ha"],
                    mode="markers",
                    marker=dict(color="#DC2626", size=14, symbol="x", line=dict(width=2, color="#FFFFFF")),
                    name=f"RED Alert ({pdir.title()})",
                ),
                row=1, col=1,
            )

    fig_rep.add_trace(
        go.Scatter(
            x=s2_rep["dt"], y=s2_rep["area_ha"],
            mode="lines+markers",
            line=dict(color="#1976D2", width=2, dash="dash"),
            marker=dict(size=6),
            name="Sentinel-2 NDWI > 0.2 (fooled by mud/slush)",
        ),
        row=1, col=1,
    )
    fig_rep.add_trace(
        go.Scatter(
            x=[pd.Timestamp("2023-09-28"), pd.Timestamp("2023-10-04")],
            y=[167.4, 60.3],
            mode="markers",
            marker=dict(color="#0F172A", size=11, symbol="diamond"),
            name="ISRO NRSC reference (167.4 to 60.3 ha)",
        ),
        row=1, col=1,
    )
    fig_rep.add_trace(
        go.Bar(x=gpm23["dt"], y=gpm23["rain_mm"], name="GPM daily rain (mm)", marker_color="#3B82F6", opacity=0.75),
        row=2, col=1,
    )
    fig_rep.add_shape(type="line", x0="2023-10-04", x1="2023-10-04", y0=0, y1=1, xref="x", yref="y domain", line=dict(color="#DC2626", width=1.8, dash="dot"))
    fig_rep.add_shape(type="line", x0="2023-10-04", x1="2023-10-04", y0=0, y1=1, xref="x", yref="y2 domain", line=dict(color="#DC2626", width=1.8, dash="dot"))
    fig_rep.add_annotation(x="2023-10-04", y=1.03, xref="x", yref="y domain", text="Oct 4 outburst", showarrow=False, font=dict(color="#991B1B", size=11))

    plotly_glass_layout(fig_rep, height=520, title="South Lhonak Lake: Causal Outburst Replay (August to October 2023)")
    fig_rep.update_layout(legend=dict(orientation="h", y=-0.16, x=0))
    fig_rep.update_yaxes(title_text="Lake area (ha)", row=1, col=1, gridcolor="rgba(148,190,232,0.45)")
    fig_rep.update_yaxes(title_text="Rain (mm)", row=2, col=1, gridcolor="rgba(148,190,232,0.45)")
    fig_rep.update_xaxes(gridcolor="rgba(148,190,232,0.45)")
    st.plotly_chart(fig_rep, use_container_width=True)

    st.markdown(
        '<div class="prose-card">'
        '<h3>Why radar caught what optical imagery missed</h3>'
        '<p>Before the outburst, Sentinel-1 VV below -16 dB measured 170.1 ha on September 25, matching the ISRO NRSC reference of 167.4 ha within 1.6%. '
        'Immediately after the October 4 event, both independent orbits registered rapid shrinkage: ascending dropped 36.3% to 108.3 ha on October 7, and descending dropped 39.6% to 109.3 ha on October 10. '
        'By contrast, optical NDWI above 0.2 remained at 143.7 ha on October 6 because wet turbid silt left in the drained basin still resembles water optically, while MNDWI inflated to 342.6 ha due to fresh snow.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Multi-Year Open-Water History (August to October Medians)</div>', unsafe_allow_html=True)
    lake_choice = st.selectbox(
        "Choose a lake to inspect",
        [("kedar_tal", "Kedar Tal (Uttarakhand)"), ("vasudhara_tal", "Vasudhara Tal (Chamoli)"), ("south_lhonak", "South Lhonak Lake (Sikkim)")],
        format_func=lambda x: x[1],
    )
    sub_sum = lake_sum_df[lake_sum_df["lake"] == lake_choice[0]].sort_values("year")
    fig_lk = go.Figure()
    fig_lk.add_trace(go.Scatter(x=sub_sum["year"], y=sub_sum["s2_median_ha"], mode="lines+markers", name="Sentinel-2 NDWI > 0.2 median", line=dict(color="#1976D2", width=2.8), marker=dict(size=8)))
    fig_lk.add_trace(go.Scatter(x=sub_sum["year"], y=sub_sum["s1_vv16_median_ha"], mode="lines+markers", name="Sentinel-1 VV < -16 median", line=dict(color="#D97706", width=2.8), marker=dict(size=8)))
    plotly_glass_layout(fig_lk, height=340, title=f"{lake_choice[1]}: Annual Open-Water Median (ha)")
    fig_lk.update_xaxes(title="Year")
    fig_lk.update_yaxes(title="Area (ha)")
    st.plotly_chart(fig_lk, use_container_width=True)

    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        st.markdown('<div class="section-label">Quiet-Period False-Alarm Audit</div>', unsafe_allow_html=True)
        st.dataframe(fa_df, use_container_width=True, hide_index=True)
    with c_r:
        st.markdown(
            """
            <div class="prose-card" style="margin-top:22px;">
              <h3>Alert Rule Definitions</h3>
              <p><b>RED:</b> Area drops more than 30% versus the previous clear same-orbit Sentinel-1 pass (possible rapid drainage).</p>
              <p><b>ORANGE:</b> Area exceeds the same-season historical orbit median by more than 10% (unusual growth).</p>
              <p><b>WATCH:</b> Five-day cumulative GPM IMERG rainfall reaches at least 30 mm while lake area is above baseline.</p>
              <p><b>GREEN:</b> Clear observation with none of the warning thresholds exceeded.</p>
              <p><b>UNKNOWN:</b> Cloudy or missing observation. Never treated as safe.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 5: METHODOLOGY & LIMITS
# ===========================================================================
else:
    st.markdown('<h1 class="page-title">Methodology, Data Sources & Limits</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">'
        'This research project evaluates which free satellite inputs most improve debris-covered glacier mapping in the Gangotri basin, '
        'and tests whether the same open pipeline can monitor nearby Himalayan glacial lakes responsibly.'
        '</p>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="prose-card">
              <h3>Glacier Mapping Pipeline</h3>
              <p><b>1. Date-matched training:</b> Landsat 5 and pre-SLC-off Landsat 7 post-monsoon composites (1998 to 2002) were paired directly with RGI 7.0 glacier outlines (predominantly 2000 to 2002) across five separate Himalayan training basins, preventing temporal mismatch between retreated ice and older outlines.</p>
              <p><b>2. Harmonized 8-band stack:</b> Blue, green, red, NIR, SWIR1, and SWIR2 reflectance scaled to 0 through 1, combined with Copernicus GLO-30 elevation and terrain slope at 30 m resolution.</p>
              <p><b>3. Strict spatial validation:</b> Whole basins were held out for validation (Spiti-Kinnaur and Langtang, 116 tiles) and final testing (Gangotri 2025, 30 tiles). Neighboring tiles were never randomly shuffled across splits.</p>
              <p><b>4. Multi-year inference:</b> The winning ensemble (equal probability average of U-Net, DeepLabV3+, and SegFormer) was applied to 2000, 2010, 2015, 2020, and 2025 over their shared 93.1% valid footprint.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="prose-card">
              <h3>Open Data & Citations</h3>
              <ul>
                <li>Optical archives: USGS Landsat 5, 7, and 8 Collection 2 Level-2; Copernicus Sentinel-2 SR Harmonized with Cloud Score+.</li>
                <li>Radar archive: Copernicus Sentinel-1 IW GRD (VV and VH backscatter).</li>
                <li>Elevation and rainfall: Copernicus GLO-30 DEM and NASA GPM IMERG V07.</li>
                <li>Glacier inventory: RGI Consortium (2023), Randolph Glacier Inventory Version 7.0 (doi:10.5067/F6JMOVY5NAVZ).</li>
                <li>Lake references: ISRO NRSC South Lhonak report (2023) and Kumar &amp; Vijay High Mountain Asia glacial lake inventory (doi:10.5281/zenodo.15324307).</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="prose-card">
              <h3>Honest Scientific Limitations</h3>
              <p><b>No real-time flood siren:</b> Free satellites pass every 5 to 12 days and clouds frequently block optical sensors. Operational warnings require ground-based water-level, weather, and tilt sensors at the lake, such as the Glacial Lake Early Warning System (GLEWS) reported installed at Vasudhara Tal by CSIR-CBRI and WIHG with USDMA.</p>
              <p><b>Seasonal snow swings:</b> Post-monsoon snow cover varied strongly across epochs (64.0% NDSI above 0.4 in 2010 versus 30.1% in 2020), driving apparent rises and dips in automated basin-wide glacier area totals.</p>
              <p><b>Fine snout retreat:</b> Gangotri retreats at roughly 22 m per year in published literature, less than one 30 m Landsat pixel. Static valley walls cause the ensemble to under-estimate terminus pullback (+90 m automated estimate across 2000 to 2025).</p>
              <p><b>Multi-track SAR jitter:</b> Overlapping Sentinel-1 relative orbit tracks produced a 15.07% false red rate at Vasudhara Tal compared with 1.16% at South Lhonak and 2.21% at Kedar Tal. Filtering by exact relative orbit number or requiring two-orbit confirmation mitigates this.</p>
              <p><b>Partial manual test updates:</b> Only the two largest Gangotri glaciers (RGI2000-v7.0-G-15-00467 and 00984) were manually updated on 2025 imagery; the remaining 343 smaller polygons retain RGI 1994, 2000, or 2002 boundaries.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="prose-card">
              <h3>Reproducibility</h3>
              <p>All preprocessing scripts, Google Earth Engine exports, training notebooks, evaluation tables, GeoJSON outlines, and scheduled GitHub Actions alert checks are stored openly at <b>github.com/dakshh17/glaciermonitor</b>. This web application reads only lightweight precomputed files under <code>results/</code> and exposes no API keys or private credentials.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Footer
st.markdown(
    '<div class="app-footer">'
    '<span>GlacierMonitor | Open-data research prototype (not an official warning system)</span>'
    '<span>Gangotri Basin, Kedar Tal, Vasudhara Tal, and South Lhonak Lake</span>'
    '</div>',
    unsafe_allow_html=True,
)

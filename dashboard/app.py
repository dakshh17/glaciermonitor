"""GlacierMonitor — 4-Page Deployable Research Dashboard (Streamlit Community Cloud).

Reads ONLY lightweight precomputed files inside results/ (fast, zero GEE/PyTorch deps).
Run locally:
    streamlit run dashboard/app.py
Deploy free on https://share.streamlit.io -> Main file path: dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent.parent
GLACIER_DIR = ROOT / "results" / "glaciers"
MODEL_DIR = ROOT / "results" / "models"
LAKE_DIR = ROOT / "results" / "lakes"
FIG_DIR = ROOT / "results" / "figures"

st.set_page_config(
    page_title="GlacierMonitor — Gangotri & Himalayan Lake Watch",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Modern Dark-Glacier CSS ---
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px; }
      .kpi-card {
        background: linear-gradient(145deg, #131E35 0%, #0F172A 100%);
        border: 1px solid #243452;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        margin-bottom: 0.6rem;
      }
      .kpi-label {
        font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #94A3B8; font-weight: 600; margin-bottom: 4px;
      }
      .kpi-val { font-size: 1.65rem; font-weight: 700; color: #F8FAFC; line-height: 1.2; }
      .kpi-sub { font-size: 0.80rem; color: #38BDF8; margin-top: 4px; }
      .kpi-sub-neg { font-size: 0.80rem; color: #F87171; margin-top: 4px; }
      .kpi-sub-ok { font-size: 0.80rem; color: #34D399; margin-top: 4px; }
      .badge {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em;
      }
      .badge-red { background: rgba(239,68,68,0.18); color: #FCA5A5; border: 1px solid #EF4444; }
      .badge-orange { background: rgba(249,115,22,0.18); color: #FDBA74; border: 1px solid #F97316; }
      .badge-watch { background: rgba(234,179,8,0.18); color: #FDE047; border: 1px solid #EAB308; }
      .badge-green { background: rgba(16,185,129,0.18); color: #6EE7B7; border: 1px solid #10B981; }
      .badge-unknown { background: rgba(148,163,184,0.18); color: #CBD5E1; border: 1px solid #94A3B8; }
      .proto-banner {
        background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.5);
        border-radius: 10px; padding: 10px 14px; font-size: 0.88rem; color: #FDE68A;
        margin-bottom: 1rem;
      }
      #MainMenu { visibility: hidden; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str, tone: str = "info") -> str:
    cls = {"neg": "kpi-sub-neg", "ok": "kpi-sub-ok"}.get(tone, "kpi-sub")
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="{cls}">{sub}</div>'
        f'</div>'
    )


# --- Cached Loaders ---
@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_geojson(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("## 🏔️ GlacierMonitor")
    st.caption("Gangotri Basin & Himalayan Lake Watch")
    page = st.radio(
        "Navigate",
        ["🗺️ Glacier Map", "📈 Change & Models", "🌊 Glacial Lakes", "ℹ️ About & Limits"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        "**Prototype Notice**  \n"
        "Research tool built on free satellite data (Landsat, Sentinel-1/2, GPM IMERG). "
        "**Not** an official flood warning system."
    )
    st.divider()
    st.caption("Best model: **Ensemble 0.7641 IoU**")
    st.caption("[GitHub Repository](https://github.com/dakshh17/glaciermonitor)")

area_df = load_csv(str(GLACIER_DIR / "gangotri_area_change.csv"))
models_df = load_csv(str(MODEL_DIR / "model_comparison.csv"))
ablation_df = load_csv(str(MODEL_DIR / "ablation_results.csv"))
lake_sum_df = load_csv(str(LAKE_DIR / "lake_summary.csv"))
replay_df = load_csv(str(LAKE_DIR / "south_lhonak_replay_2023.csv"))
fa_df = load_csv(str(LAKE_DIR / "alert_false_alarm_summary.csv"))


# ============================================================
# PAGE 1: INTERACTIVE GLACIER MAP
# ============================================================
if page == "🗺️ Glacier Map":
    st.title("🗺️ Gangotri Basin Glacier Map (2000–2025)")
    st.caption("Predicted by the 3-model Ensemble (U-Net + DeepLabV3+ + SegFormer) over the common 93.1% valid footprint.")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        year = st.select_slider("Observation Year", options=[2000, 2010, 2015, 2020, 2025], value=2025)
    with c2:
        show_2000 = st.toggle("Overlay 2000 (red)", value=(year != 2000))
    with c3:
        basemap = st.selectbox("Basemap", ["Dark (CartoDB)", "Satellite (Esri)", "Light (CartoDB)"])

    row = area_df[area_df["year"] == year].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("Glacier Area", f"{row['area_km2']:.2f} km²", f"± {row['uncertainty_km2_1px']:.2f} km² (±1 px)"), unsafe_allow_html=True)
    delta_tone = "neg" if row["change_vs_2000_km2"] < 0 else "info"
    k2.markdown(kpi_card("Change vs 2000", f"{row['change_vs_2000_km2']:+.2f} km²", f"{row['change_vs_2000_pct']:+.2f}%", delta_tone), unsafe_allow_html=True)
    k3.markdown(kpi_card("Gaumukh Snout", f"{row['snout_retreat_vs_2000_m']:+.0f} m", f"{row['snout_retreat_rate_m_yr']:+.1f} m/yr vs 2000", "neg" if row["snout_retreat_vs_2000_m"] > 0 else "info"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Ensemble Test IoU", "0.7641", "F1 = 0.8663 (unseen Gangotri)", "ok"), unsafe_allow_html=True)

    if year == 2010:
        st.warning("Note: Raw 2010 Landsat 5 post-monsoon imagery had heavy seasonal snow (64.0% NDSI>0.4 vs 30.1% in 2020), inflating apparent glacier area.")

    tile_cfg = {
        "Dark (CartoDB)": ("CartoDB dark_matter", None),
        "Light (CartoDB)": ("CartoDB positron", None),
        "Satellite (Esri)": (
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            "Tiles &copy; Esri",
        ),
    }[basemap]

    m = folium.Map(location=[30.875, 79.10], zoom_start=11, tiles=tile_cfg[0], attr=tile_cfg[1])

    if show_2000 and year != 2000:
        gj_2000 = load_geojson(str(GLACIER_DIR / "gangotri_2000.geojson"))
        folium.GeoJson(
            gj_2000,
            name="2000 Baseline",
            style_function=lambda _: {"color": "#F87171", "weight": 1.3, "fillOpacity": 0.08, "fillColor": "#EF4444"},
        ).add_to(m)

    gj_yr = load_geojson(str(GLACIER_DIR / f"gangotri_{year}.geojson"))
    folium.GeoJson(
        gj_yr,
        name=f"Glaciers {year}",
        style_function=lambda _: {"color": "#38BDF8", "weight": 1.6, "fillOpacity": 0.28, "fillColor": "#0EA5E9"},
    ).add_to(m)

    snout_gj = load_geojson(str(GLACIER_DIR / "gangotri_snout_positions.geojson"))
    for feat in snout_gj["features"]:
        yr_f = feat["properties"]["year"]
        lon, lat = feat["geometry"]["coordinates"]
        is_sel = yr_f == year
        folium.CircleMarker(
            location=[lat, lon],
            radius=8 if is_sel else 4,
            color="#FFFFFF" if is_sel else "#FBBF24",
            fill=True,
            fill_color="#EF4444" if is_sel else "#F59E0B",
            fill_opacity=0.95,
            tooltip=f"Gaumukh snout ({yr_f}): {feat['properties']['retreat_vs_2000_m']:+.0f} m vs 2000",
        ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, width=None, height=560, use_container_width=True, returned_objects=[])


# ============================================================
# PAGE 2: CHANGE ANALYSIS & MODEL BENCHMARKS
# ============================================================
elif page == "📈 Change & Models":
    st.title("📈 Multi-Year Change & Model Performance")

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        fig_area = go.Figure()
        fig_area.add_trace(go.Scatter(
            x=area_df["year"],
            y=area_df["area_km2"],
            error_y=dict(type="data", array=area_df["uncertainty_km2_1px"], visible=True, color="#64748B"),
            mode="lines+markers+text",
            text=[f"{v:.1f}" for v in area_df["area_km2"]],
            textposition="top center",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=9),
            name="Ensemble Area (km²)",
        ))
        fig_area.update_layout(
            title="Gangotri Basin Glacier Area (2000–2025, ±1 px Uncertainty)",
            xaxis_title="Year", yaxis_title="Area (km²)",
            template="plotly_dark", height=390, margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_area, use_container_width=True)

    with col_b:
        fig_mod = px.bar(
            models_df.sort_values("IoU"),
            x="IoU", y="Model", orientation="h",
            color="IoU", color_continuous_scale="Blues",
            text=models_df.sort_values("IoU")["IoU"].map(lambda x: f"{x:.4f}"),
            title="Model Comparison (Unseen Gangotri 2025 Test IoU)",
            template="plotly_dark",
        )
        fig_mod.update_layout(height=390, showlegend=False, coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20))
        fig_mod.update_xaxes(range=[0.45, 0.85])
        st.plotly_chart(fig_mod, use_container_width=True)

    st.subheader("🧪 Input-Removal (Ablation) Study — U-Net on Gangotri 2025")
    base_iou = float(ablation_df.loc[ablation_df["Config"] == "All 8 bands", "Test_IoU"].iloc[0])
    abl_plot = ablation_df.copy()
    abl_plot["Drop"] = abl_plot["Test_IoU"] - base_iou
    fig_abl = px.bar(
        abl_plot.sort_values("Test_IoU"),
        x="Test_IoU", y="Config", orientation="h",
        color="Drop", color_continuous_scale="RdBu", range_color=[-0.22, 0.02],
        text=abl_plot.sort_values("Test_IoU").apply(lambda r: f"{r['Test_IoU']:.4f} ({r['Drop']:+.4f})", axis=1),
        title="Which Free Data Sources Matter Most?",
        template="plotly_dark",
    )
    fig_abl.update_layout(height=310, coloraxis_showscale=False, margin=dict(l=20, r=20, t=45, b=20))
    fig_abl.update_xaxes(range=[0.4, 0.88])
    st.plotly_chart(fig_abl, use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Model Benchmark Table**")
        st.dataframe(models_df, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("**Ablation Table**")
        st.dataframe(abl_plot[["Config", "Bands", "Val_IoU", "Test_IoU", "Precision", "Recall", "F1", "Drop"]], use_container_width=True, hide_index=True)

    st.subheader("🖼️ Paper Figures")
    f1, f2 = st.columns(2)
    p_grid = FIG_DIR / "gangotri_predictions_grid.png"
    p_snout = FIG_DIR / "gangotri_snout_zoom_2000_2025.png"
    if p_grid.exists():
        f1.image(Image.open(p_grid), caption="Qualitative Predictions on Unseen Gangotri 2025 Tiles", use_container_width=True)
    if p_snout.exists():
        f2.image(Image.open(p_snout), caption="Gaumukh Snout Progression (2000–2025, SWIR1-NIR-Red)", use_container_width=True)


# ============================================================
# PAGE 3: GLACIAL LAKES & SOUTH LHONAK 2023 REPLAY
# ============================================================
elif page == "🌊 Glacial Lakes":
    st.title("🌊 Glacial Lake Watch & South Lhonak Replay")
    st.markdown(
        '<div class="proto-banner">⚠️ <b>Important:</b> Grey <b>UNKNOWN</b> means no clear satellite pass was available — it is <b>never</b> treated as safe. Free satellites pass every few days; real flood sirens require ground sensors at the lake.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="kpi-card"><div class="kpi-label">Kedar Tal (Uttarakhand)</div>'
            '<div class="kpi-val">8.9 ha <span style="font-size:0.9rem;color:#94A3B8;">(S2 2025)</span></div>'
            '<div style="margin-top:8px;"><span class="badge badge-orange">GROWING (+30% vs 2017)</span></div>'
            '<div class="kpi-sub">False RED rate: 2.21% (3/136 passes)</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="kpi-card"><div class="kpi-label">Vasudhara Tal (Chamoli)</div>'
            '<div class="kpi-val">45.7 ha <span style="font-size:0.9rem;color:#94A3B8;">(S2 2025)</span></div>'
            '<div style="margin-top:8px;"><span class="badge badge-green">STABLE (GLEWS installed)</span></div>'
            '<div class="kpi-sub">False RED rate: 15.07% (multi-track SAR)</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="kpi-card"><div class="kpi-label">South Lhonak (Sikkim — Oct 2023 Replay)</div>'
            '<div class="kpi-val">108.3 ha <span style="font-size:0.9rem;color:#F87171;">(-36.3%)</span></div>'
            '<div style="margin-top:8px;"><span class="badge badge-red">RED DETECTED (Both Orbits)</span></div>'
            '<div class="kpi-sub">False RED rate: 1.16% (1/86 quiet passes)</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("🚨 Causal Replay — South Lhonak Oct 4, 2023 Outburst")
    rep = replay_df.copy()
    rep["dt"] = pd.to_datetime(rep["date"])
    s1_rep = rep[rep["sensor"] == "S1_VV16"]
    s2_rep = rep[(rep["sensor"] == "S2_NDWI") & (rep["clear_frac"] >= 0.85)]

    lhonak_raw = load_csv(str(LAKE_DIR / "south_lhonak_timeseries.csv"))
    gpm23 = lhonak_raw[(lhonak_raw["sensor"] == "GPM") & (lhonak_raw["date"] >= "2023-08-15") & (lhonak_raw["date"] <= "2023-10-31")].copy()
    gpm23["dt"] = pd.to_datetime(gpm23["date"])

    fig_rep = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.08)
    for pdir, col in [("ASCENDING", "#FB923C"), ("DESCENDING", "#34D399")]:
        sub = s1_rep[(s1_rep["pass_dir"] == pdir) & (s1_rep["date"] >= "2023-08-15")]
        fig_rep.add_trace(go.Scatter(x=sub["dt"], y=sub["area_ha"], mode="lines+markers", name=f"S1 VV<-16 ({pdir})", line=dict(color=col, width=2.5)), row=1, col=1)
        reds = sub[sub["status"] == "RED"]
        if len(reds):
            fig_rep.add_trace(go.Scatter(x=reds["dt"], y=reds["area_ha"], mode="markers", marker=dict(color="#EF4444", size=14, symbol="x"), name=f"RED ALERT ({pdir})"), row=1, col=1)

    fig_rep.add_trace(go.Scatter(x=s2_rep["dt"], y=s2_rep["area_ha"], mode="lines+markers", line=dict(color="#38BDF8", dash="dash"), name="S2 NDWI>0.2 (fooled by mud/slush)"), row=1, col=1)
    fig_rep.add_trace(go.Scatter(x=[pd.Timestamp("2023-09-28"), pd.Timestamp("2023-10-04")], y=[167.4, 60.3], mode="markers", marker=dict(color="#FFFFFF", size=11, symbol="diamond"), name="ISRO NRSC ref (167.4 → 60.3 ha)"), row=1, col=1)
    fig_rep.add_shape(type="line", x0="2023-10-04", x1="2023-10-04", y0=0, y1=1, xref="x", yref="y domain", line=dict(color="#EF4444", width=1.8, dash="dot"))
    fig_rep.add_shape(type="line", x0="2023-10-04", x1="2023-10-04", y0=0, y1=1, xref="x", yref="y2 domain", line=dict(color="#EF4444", width=1.8, dash="dot"))
    fig_rep.add_annotation(x="2023-10-04", y=1.02, xref="x", yref="y domain", text="Oct 4 GLOF", showarrow=False, font=dict(color="#FCA5A5", size=11))
    fig_rep.add_trace(go.Bar(x=gpm23["dt"], y=gpm23["rain_mm"], name="GPM daily rain (mm)", marker_color="#60A5FA"), row=2, col=1)

    fig_rep.update_layout(template="plotly_dark", height=510, margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=-0.16))
    fig_rep.update_yaxes(title_text="Area (ha)", row=1, col=1)
    fig_rep.update_yaxes(title_text="Rain (mm)", row=2, col=1)
    st.plotly_chart(fig_rep, use_container_width=True)

    st.subheader("📊 Multi-Year Open-Water History (Aug–Oct)")
    lake_choice = st.selectbox("Select Lake", [("kedar_tal", "Kedar Tal"), ("vasudhara_tal", "Vasudhara Tal"), ("south_lhonak", "South Lhonak Lake")], format_func=lambda x: x[1])
    lid = lake_choice[0]
    sub_sum = lake_sum_df[lake_sum_df["lake"] == lid]
    fig_lk = go.Figure()
    fig_lk.add_trace(go.Scatter(x=sub_sum["year"], y=sub_sum["s2_median_ha"], mode="lines+markers", name="S2 NDWI>0.2 median (ha)", line=dict(color="#38BDF8", width=2.5)))
    fig_lk.add_trace(go.Scatter(x=sub_sum["year"], y=sub_sum["s1_vv16_median_ha"], mode="lines+markers", name="S1 VV<-16 median (ha)", line=dict(color="#FB923C", width=2.5)))
    fig_lk.update_layout(title=f"{lake_choice[1]} — Annual Open-Water Median (Aug–Oct)", xaxis_title="Year", yaxis_title="Area (ha)", template="plotly_dark", height=350)
    st.plotly_chart(fig_lk, use_container_width=True)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("**Quiet-Period False-Alarm Audit**")
        st.dataframe(fa_df, use_container_width=True, hide_index=True)
    with c_r:
        st.markdown("**Alert Status Rules**")
        st.markdown(
            '- <span class="badge badge-red">RED</span> Area drops > 30% vs prior same-orbit SAR pass  \n'
            '- <span class="badge badge-orange">ORANGE</span> Area > 10% above seasonal median baseline  \n'
            '- <span class="badge badge-watch">WATCH</span> 5-day GPM rain ≥ 30 mm while lake grows  \n'
            '- <span class="badge badge-green">GREEN</span> Clear observation, no trigger  \n'
            '- <span class="badge badge-unknown">UNKNOWN</span> No clear image — **never shown as safe**',
            unsafe_allow_html=True,
        )


# ============================================================
# PAGE 4: ABOUT, METHODS & LIMITATIONS
# ============================================================
else:
    st.title("ℹ️ About GlacierMonitor")
    st.markdown(
        '<div class="proto-banner"><b>Research Prototype Disclaimer:</b> GlacierMonitor is an academic open-data demonstration built strictly on free satellite archives. It is <b>not</b> an official or real-time flood warning system.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### Research Question
        > *Which free data sources most improve debris-covered glacier mapping in the Gangotri basin, and can the same open pipeline monitor nearby glacial lakes?*

        ### Key Results
        - **Glacier Segmentation (unseen Gangotri 2025):** 3-model Ensemble (`U-Net + DeepLabV3+ + SegFormer`) achieves **0.7641 IoU / 0.8663 F1** (+18.1 pts over `NDSI > 0.4`, +14.9 pts over Random Forest).
        - **Ablation Finding:** Removing **SWIR1/SWIR2** loses `−0.0950` IoU; removing **DEM/slope** loses `−0.0220` IoU; **RGB+NIR only** drops `−0.2140` IoU.
        - **Glacier Change (2000–2025):** `705.67 ± 91.77 km²` → `619.27 ± 90.33 km²` (`−12.24%`) on the common 93.1% valid footprint.
        - **Lake-Watch Replay (South Lhonak Oct 2023):** Sentinel-1 SAR (`VV < −16 dB`) matched ISRO pre-burst area (`170.1` vs `167.4 ha`, 1.6% error) and triggered **RED** on both independent orbits (`Oct 7: −36.3%`, `Oct 10: −39.6%`).

        ### Honest Limitations
        1. **No real-time sirens:** Free satellites pass every 5–12 days and clouds block optical sensors. Ground-level water/tilt sensors (such as the GLEWS reported installed at **Vasudhara Tal**) are required for live warnings.
        2. **Seasonal snow:** Post-monsoon snow cover varied sharply across epochs (`64.0%` NDSI>0.4 in `2010` vs `30.1%` in `2020`), causing apparent jumps in automated optical area totals.
        3. **Debris-covered snouts:** At 30 m resolution, static valley walls limit automated snout retreat tracking (`+90 m` vs ~`22.3 m/yr` literature rate).
        4. **Multi-track SAR jitter:** Overlapping Sentinel-1 tracks raised false RED alarms at Vasudhara Tal (`15.07%`); filtering by `relativeOrbitNumber_start` or requiring 2-orbit confirmation addresses this.
        5. **Test-set edits:** Only the 2 largest Gangotri glaciers (`00467`, `00984`) were manually updated on 2025 Sentinel-2 imagery; the other 343 smaller polygons retain RGI 1994/2000/2002 outlines.

        ### Data Sources & Attribution
        - **Optical:** Landsat 5/7/8 C2 L2 (USGS) & Sentinel-2 SR Harmonized + Cloud Score+ (Copernicus/Google)
        - **Radar:** Sentinel-1 IW GRD (Copernicus)
        - **Terrain:** Copernicus GLO-30 DEM
        - **Precipitation:** NASA GPM IMERG V07
        - **Glacier Labels:** RGI Consortium (2023), RGI 7.0 (`10.5067/F6JMOVY5NAVZ`)
        - **Lake Reference:** ISRO NRSC South Lhonak report & Kumar & Vijay Zenodo HMA inventory (`10.5281/zenodo.15324307`)
        """
    )

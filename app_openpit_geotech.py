"""
app_openpit_geotech.py — Modul 21: Analisa Geoteknik Open Pit 2D & 3D
Trilaksana Mining Platform (Tahap 2 — Open Pit 3D Column LEM, Auto 2D LEM, Polar 0-360, & FEM 2D)

Author: Dr. Ir. Ahmad Raymond Trilaksana (ahmad.raymond@trilaksanamining.my.id)
"""

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.interpolate import RegularGridInterpolator
import streamlit as st

import importlib
import core.cloud_auth
import core.auth_portal
importlib.reload(core.cloud_auth)
importlib.reload(core.auth_portal)
from core.auth_portal import check_authentication, render_auth_sidebar
from pit_geotech_sample import generate_demo_openpit_data, load_integrated_modul20_modul08_data
from pit_slope_engine import (
    standardize_block_model,
    parse_dtm_file,
    parse_str_lines,
    clip_str_lines_to_roi,
    parse_roi_solid_file,
    prepare_roi_model,
    run_3d_lem_analysis,
    run_auto_2d_lem,
    run_independent_2d_search,
    build_multi_scale_summary,
    build_sensitivity_matrix,
    build_fem_12_grid_html,
    build_benched_pit_slope,
    build_benched_12_grid_html,
    _svg_fem_card,
    run_2d_fem_slope,
    export_slip_obj,
    export_slip_dxf,
    build_geotech_report_html,
    default_discontinuity_sets,
    build_hoek_brown_table,
    build_stereonet_svg,
)
from manual_2d_engine import (
    default_manual_2d_model,
    extract_manual_model_from_section,
    parse_2d_dxf_or_csv,
    evaluate_2d_manual_slip,
    run_manual_grid_radius_search,
    run_manual_entry_exit_search,
    run_manual_probabilistic_mc,
)
from project_io import serialize_m21art, deserialize_m21art

st.set_page_config(
    page_title="Modul 21: Open Pit Geotech 2D & 3D | Trilaksana",
    page_icon="⛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not check_authentication("Modul 21: Trilaksana Open Pit Geotech 2D & 3D"):
    st.stop()

st.markdown(
    """
    <style>
    .hero-21 {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 14px;
        color: #f8fafc;
    }
    .hero-21 h2 { margin: 0 0 4px 0; font-size: 1.45rem; color: #38bdf8; }
    .hero-21 p { margin: 0; font-size: 0.9rem; color: #cbd5e1; }
    .stTabs [data-baseweb="tab-list"] {
        flex-wrap: wrap;
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 6px 12px;
        border-radius: 8px;
        background-color: rgba(30, 41, 59, 0.55);
        border: 1px solid #334155;
        font-size: 0.86rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(14, 116, 144, 0.45) !important;
        border-color: #38bdf8 !important;
    }
    </style>
    <div class="hero-21">
      <h2>⛰️ Modul 21 — Analisa Geoteknik Lereng Open Pit 2D &amp; 3D</h2>
      <p>3D Solid ROI Clipping • 3D Limit Equilibrium Multi-Arah (0°–360°) • Auto Cross-Section 2D (Bishop/Janbu/Morgenstern-Price) • Prototipe FEM 2D</p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_auth_sidebar()

if "disc_sets_df" not in st.session_state:
    st.session_state["disc_sets_df"] = default_discontinuity_sets()
if "m2d_state" not in st.session_state:
    st.session_state["m2d_state"] = default_manual_2d_model()

with st.sidebar.expander("💾 Simpan / Buka Project (.m21art)", expanded=False):
    proj_name_in = st.text_input("Nama Project:", value=st.session_state.get("m21_proj_name", "Pit_Geotech_M21"), key="m21_proj_name")
    up_m21art = st.file_uploader("📂 Open Project (.m21art)", type=["m21art"], key="m21art_uploader")
    if up_m21art is not None:
        up_sig = f"{up_m21art.name}:{up_m21art.size}"
        if st.session_state.get("m21art_loaded_sig") != up_sig:
            try:
                loaded = deserialize_m21art(up_m21art.getvalue())
                man = loaded["manifest"]
                sb = man.get("sidebar", {})
                t6p = man.get("tab6_params", {})
                if loaded.get("disc_sets_df") is not None:
                    st.session_state["disc_sets_df"] = loaded["disc_sets_df"]
                if loaded.get("m2d_state"):
                    st.session_state["m2d_state"] = loaded["m2d_state"]
                if loaded.get("uploaded_data") is not None:
                    st.session_state["uploaded_proj_data"] = loaded["uploaded_data"]
                else:
                    st.session_state.pop("uploaded_proj_data", None)
                if loaded.get("bg_cache") is not None:
                    st.session_state["m21_bg_cache"] = loaded["bg_cache"]
                else:
                    st.session_state.pop("m21_bg_cache", None)
                for wk, wv in sb.items():
                    if wv is not None:
                        st.session_state[wk] = tuple(wv) if isinstance(wv, list) and wk in ("sb_rx", "sb_ry", "sb_rz") else wv
                for tk, tv in t6p.items():
                    if tv is not None:
                        st.session_state[tk] = tuple(tv) if isinstance(tv, list) else tv
                st.session_state["m21art_loaded_sig"] = up_sig
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal membuka .m21art: {exc}")

    _sb_export = {
        k: st.session_state.get(k)
        for k in [
            "sb_data_src", "sb_rx", "sb_ry", "sb_rz", "sb_kh", "sb_az_step", "sb_grid_n",
            "sb_gw_choice", "sb_ru", "sb_gw_depth", "sb_gw_elev", "sb_surcharge", "sb_surcharge_z",
            "sb_support", "sb_bolt_cap", "sb_bolt_sp", "sb_bolt_len", "sb_bolt_ang",
            "sb_anisotropy", "sb_az_mode", "sb_sel_az",
        ]
        if k in st.session_state
    }
    _t6_export = {
        k: st.session_state.get(k)
        for k in [
            "m2d_slip_mode", "m2d_kh", "m2d_tcd", "m2d_tcw", "m2d_ptl", "m2d_ptx",
            "m2d_sur_kpa", "m2d_sur_x",
            "m2d_gxc", "m2d_gzc", "m2d_grr", "m2d_ee_en", "m2d_ee_ex",
            "m2d_sup_en", "m2d_sup_cap", "m2d_sup_sp", "m2d_sup_len", "m2d_sup_ang",
            "m2d_prob_en", "m2d_cov_c", "m2d_cov_phi", "m2d_nsim",
        ]
        if k in st.session_state
    }
    _art_bytes = serialize_m21art(
        project_name=proj_name_in,
        data_src=str(st.session_state.get("sb_data_src", "Demo 1: Pit Multi-Bench & Block Model (Siap Pakai)")),
        sidebar_state=_sb_export,
        disc_sets_df=st.session_state["disc_sets_df"],
        m2d_state=st.session_state["m2d_state"],
        tab6_params=_t6_export,
        uploaded_data=st.session_state.get("uploaded_proj_data") if str(st.session_state.get("sb_data_src", "")).startswith("Upload") else None,
        bg_cache=st.session_state.get("m21_bg_cache"),
    )
    _safe_pname = "".join(c if c.isalnum() or c in "-_" else "_" for c in proj_name_in.strip()) or "Pit_Geotech_M21"
    st.download_button(
        "💾 Save Project (.m21art)",
        data=_art_bytes,
        file_name=f"{_safe_pname}.m21art",
        mime="application/octet-stream",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# SIDEBAR: DATA INPUT, 3D SOLID ROI, & PARAMETER ANALISA
# ---------------------------------------------------------------------------
st.sidebar.header("📂 1. Input Data Geoteknik")
data_src = st.sidebar.radio(
    "Sumber Data:",
    [
        "Demo 1: Pit Multi-Bench & Block Model (Siap Pakai)",
        "Demo 2: Terintegrasi Modul 20 (125 Bor) + Desain Pit 3D (Modul 08)",
        "Upload Block Model + DTM Sendiri",
    ],
    key="sb_data_src",
)

roi_solid_parsed = None
str_lines_df = None
if data_src.startswith("Demo 1"):
    demo = generate_demo_openpit_data(seed=42)
    dtm_df = demo["dtm_df"]
    bm_df = demo["block_model_df"]
    init_roi = demo["default_roi"]
elif data_src.startswith("Demo 2"):
    demo = load_integrated_modul20_modul08_data()
    dtm_df = demo["dtm_df"]
    str_lines_df = demo.get("str_df")
    bm_df = demo["block_model_df"]
    init_roi = demo["default_roi"]
else:
    up_bm = st.sidebar.file_uploader("Upload Block Model 3D (.csv dari Tahap 1)", type=["csv", "xlsx"])
    up_dtm = st.sidebar.file_uploader("Upload DTM / Desain Pit (.csv/.str/.dtm/.obj/.stl/.dxf)", type=["csv", "xlsx", "str", "dtm", "obj", "stl", "dxf"])
    up_roi = st.sidebar.file_uploader("Opsional: Upload 3D Solid ROI (.obj/.stl/.dxf)", type=["obj", "stl", "dxf"])

    saved_up = st.session_state.get("uploaded_proj_data")
    if up_bm and up_dtm:
        try:
            if up_bm.name.lower().endswith((".xlsx", ".xls")):
                bm_raw = pd.read_excel(up_bm)
            else:
                bm_raw = pd.read_csv(up_bm, sep=None, engine="python")
            bm_df = standardize_block_model(bm_raw)
            dtm_bytes = up_dtm.getvalue()
            dtm_df = parse_dtm_file(dtm_bytes, up_dtm.name)
            if up_dtm.name.lower().endswith((".str", ".dtm")):
                str_lines_df = parse_str_lines(dtm_bytes)
            if up_roi is not None:
                try:
                    roi_solid_parsed = parse_roi_solid_file(up_roi.getvalue(), up_roi.name)
                    st.sidebar.success(f"Solid ROI aktif: {up_roi.name}")
                except Exception as exc:
                    st.sidebar.warning(f"Solid ROI gagal dibaca ({exc}), memakai kotak ROI manual.")
            st.session_state["uploaded_proj_data"] = {
                "bm_df": bm_df, "dtm_df": dtm_df, "str_lines_df": str_lines_df, "roi_solid_parsed": roi_solid_parsed,
            }
        except Exception as exc:
            st.error(f"Gagal membaca file input: {exc}")
            st.stop()
    elif saved_up is not None:
        bm_df = saved_up["bm_df"]
        dtm_df = saved_up["dtm_df"]
        str_lines_df = saved_up.get("str_lines_df")
        roi_solid_parsed = saved_up.get("roi_solid_parsed")
        st.sidebar.info("📂 Data Block Model & DTM dipulihkan dari file project `.m21art`.")
    else:
        st.info(
            "📂 **Mode Upload Aktif.** Silakan unggah **Block Model Geoteknik 3D (`.csv` hasil ekspor Modul 20)** dan **DTM Topografi Pit (`.csv/.obj/.stl/.dxf`)** di panel sebelah kiri, atau pilih mode **Demo** untuk mencoba langsung."
        )
        st.stop()

    if roi_solid_parsed is not None:
        init_roi = {
            "x_min": roi_solid_parsed["x_min"], "x_max": roi_solid_parsed["x_max"],
            "y_min": roi_solid_parsed["y_min"], "y_max": roi_solid_parsed["y_max"],
            "z_min": roi_solid_parsed["z_min"], "z_max": roi_solid_parsed["z_max"],
        }
    else:
        init_roi = None

    if init_roi is None:
        x_lo, x_hi = float(dtm_df["X"].min()), float(dtm_df["X"].max())
        y_lo, y_hi = float(dtm_df["Y"].min()), float(dtm_df["Y"].max())
        z_lo, z_hi = float(bm_df["ZC"].min()), float(dtm_df["Z"].max())
        init_roi = {
            "x_min": x_lo + 0.15 * (x_hi - x_lo), "x_max": x_hi - 0.15 * (x_hi - x_lo),
            "y_min": y_lo + 0.15 * (y_hi - y_lo), "y_max": y_hi - 0.15 * (y_hi - y_lo),
            "z_min": z_lo, "z_max": z_hi + 5.0,
        }

st.sidebar.header("📦 2. 3D Solid ROI / Clipping Box")
x_all_min, x_all_max = float(dtm_df["X"].min()), float(dtm_df["X"].max())
y_all_min, y_all_max = float(dtm_df["Y"].min()), float(dtm_df["Y"].max())
z_all_min = float(min(bm_df["ZC"].min(), dtm_df["Z"].min()) - 10.0)
z_all_max = float(dtm_df["Z"].max() + 10.0)

rx = st.sidebar.slider(
    "Rentang Easting X (m):",
    min_value=x_all_min, max_value=x_all_max,
    value=(float(np.clip(init_roi["x_min"], x_all_min, x_all_max)), float(np.clip(init_roi["x_max"], x_all_min, x_all_max))),
    key="sb_rx",
)
ry = st.sidebar.slider(
    "Rentang Northing Y (m):",
    min_value=y_all_min, max_value=y_all_max,
    value=(float(np.clip(init_roi["y_min"], y_all_min, y_all_max)), float(np.clip(init_roi["y_max"], y_all_min, y_all_max))),
    key="sb_ry",
)
rz = st.sidebar.slider(
    "Rentang Elevasi Z (m):",
    min_value=z_all_min, max_value=z_all_max,
    value=(float(np.clip(init_roi["z_min"], z_all_min, z_all_max)), float(np.clip(init_roi["z_max"], z_all_min, z_all_max))),
    key="sb_rz",
)

roi_box = {
    "x_min": rx[0], "x_max": max(rx[0] + 20.0, rx[1]),
    "y_min": ry[0], "y_max": max(ry[0] + 20.0, ry[1]),
    "z_min": rz[0], "z_max": max(rz[0] + 10.0, rz[1]),
}

st.sidebar.header("⚙️ 3. Parameter Analisa 3D & 2D")
kh_val = st.sidebar.slider("Koefisien Seismik (kh, g):", 0.0, 0.30, 0.05, 0.01, key="sb_kh")
az_step = st.sidebar.selectbox("Step Azimuth Pencarian 3D (°):", [10, 15, 20, 30], index=1, key="sb_az_step")
grid_n = st.sidebar.selectbox("Resolusi Grid ROI (N×N):", [28, 36, 44], index=1, key="sb_grid_n")

st.sidebar.header("💧 4. Air Tanah, Beban & Ground Support")
gw_choice = st.sidebar.selectbox(
    "Model Air Tanah:",
    ["Pore Pressure Ratio (ru)", "Muka Air Tanah (Kedalaman dari DTM)", "Elevasi Muka Air Konstan (Z)"],
    key="sb_gw_choice",
)
ru_val = 0.15
gw_depth_m = 8.0
gw_elev_m = float(0.5 * (rz[0] + rz[1]))
if gw_choice.startswith("Pore"):
    gw_mode = "ru"
    ru_val = st.sidebar.slider("Pore Pressure Ratio (ru):", 0.0, 0.50, 0.15, 0.05, key="sb_ru")
elif gw_choice.startswith("Muka"):
    gw_mode = "depth"
    gw_depth_m = st.sidebar.slider("Kedalaman Muka Air di Bawah DTM (m):", 0.0, 40.0, 8.0, 1.0, key="sb_gw_depth")
else:
    gw_mode = "elev"
    gw_elev_m = st.sidebar.slider("Elevasi Muka Air Tanah Z (m):", float(rz[0]), float(rz[1]), float(0.5 * (rz[0] + rz[1])), 1.0, key="sb_gw_elev")

surcharge_kpa = st.sidebar.slider("Beban Luar / Surcharge (kPa, Truk/Stockpile):", 0.0, 200.0, 0.0, 10.0, key="sb_surcharge")
surcharge_elev_min = float(rz[0] + 0.65 * (rz[1] - rz[0]))
if surcharge_kpa > 0.0:
    surcharge_elev_min = st.sidebar.slider(
        "Zona Elevasi Beban (Z ≥ m):", float(rz[0]), float(rz[1]), surcharge_elev_min, 1.0, key="sb_surcharge_z",
    )

support_enabled = st.sidebar.checkbox("Aktifkan Ground Support (Rock Bolt / Soil Nail)", value=False, key="sb_support")
bolt_cap_kn, bolt_spacing_m, bolt_length_m, bolt_angle_deg = 150.0, 2.5, 12.0, 15.0
if support_enabled:
    bolt_cap_kn = st.sidebar.slider("Kapasitas Tarik Baut (kN):", 50.0, 400.0, 150.0, 25.0, key="sb_bolt_cap")
    bolt_spacing_m = st.sidebar.slider("Spasi Baut Sx = Sy (m):", 1.0, 5.0, 2.5, 0.5, key="sb_bolt_sp")
    bolt_length_m = st.sidebar.slider("Panjang Baut (m):", 4.0, 25.0, 12.0, 1.0, key="sb_bolt_len")
    bolt_angle_deg = st.sidebar.slider("Sudut Pasang Baut (°):", 0.0, 45.0, 15.0, 5.0, key="sb_bolt_ang")

st.sidebar.header("🧭 5. Struktur Geologi & Anisotropi")
if "disc_sets_df" not in st.session_state:
    st.session_state["disc_sets_df"] = default_discontinuity_sets()
anisotropy_enabled = st.sidebar.checkbox(
    "Aktifkan Kekuatan Anisotropik (Bidang Lemah)",
    value=False,
    help="Menurunkan c & phi searah bidang perlapisan/foliasi/sesar dari Tab 5.",
    key="sb_anisotropy",
)
disc_sets_records = st.session_state["disc_sets_df"].to_dict(orient="records")

cond_dict = {
    "gw_mode": gw_mode,
    "ru": ru_val,
    "gw_depth_m": gw_depth_m,
    "gw_elev_m": gw_elev_m,
    "surcharge_kpa": surcharge_kpa,
    "surcharge_elev_min": surcharge_elev_min,
    "support_enabled": support_enabled,
    "bolt_cap_kn": bolt_cap_kn,
    "bolt_spacing_m": bolt_spacing_m,
    "bolt_length_m": bolt_length_m,
    "bolt_angle_deg": bolt_angle_deg,
    "anisotropy_enabled": anisotropy_enabled,
    "disc_sets": disc_sets_records,
}


# ---------------------------------------------------------------------------
# CACHED COMPUTATION
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Memotong DTM & Block Model serta menjalankan 3D LEM Multi-Arah...")
def _run_3d_stage(dtm_df, bm_df, roi_box, grid_n, az_step, ru, kh, cond, _roi_solid=None, roi_solid_sig=""):
    roi_m = prepare_roi_model(dtm_df, bm_df, roi_box, roi_solid=_roi_solid, grid_n=grid_n)
    lem_3d = run_3d_lem_analysis(roi_m, azimuth_step=az_step, ru=ru, kh=kh, cond=cond)
    return roi_m, lem_3d


@st.cache_data(show_spinner=False)
def _run_2d_fem_stage(_roi_m, _crit, ru, kh, cond, cache_sig):
    s2d = run_auto_2d_lem(_roi_m, _crit, ru=ru, kh=kh, cond=cond)
    f2d = run_2d_fem_slope(_roi_m, s2d, kh=kh)
    return s2d, f2d


try:
    roi_sig = f"{len(roi_solid_parsed['verts'])}" if roi_solid_parsed is not None else "box"
    roi_m, lem_3d = _run_3d_stage(
        dtm_df, bm_df, roi_box, grid_n, az_step, ru_val, kh_val, cond_dict, _roi_solid=roi_solid_parsed, roi_solid_sig=roi_sig
    )
except Exception as exc:
    st.error(f"Gagal menjalankan analisa geoteknik: {exc}")
    st.stop()

avail_az = sorted(list(lem_3d["by_azimuth"].keys()))
az_mode = st.sidebar.radio(
    "Fokus Arah Gelincir (Azimuth):",
    ["Otomatis (Paling Kritis)", "Pilih Azimuth Manual (0°–360°)"],
    key="sb_az_mode",
)
if az_mode.startswith("Pilih") and len(avail_az) > 0:
    def _az_label(a: int) -> str:
        dirs = {0: "Utara", 45: "Timur Laut", 90: "Timur", 135: "Tenggara", 180: "Selatan", 225: "Barat Daya", 270: "Barat", 315: "Barat Laut"}
        d_txt = f" ({dirs[a]})" if a in dirs else ""
        sf_a = lem_3d["by_azimuth"][a]["sf_bishop"]
        return f"{a}°{d_txt} — SF {sf_a:.3f}"

    crit_az_int = int(lem_3d["critical"]["azimuth_deg"])
    def_idx = avail_az.index(crit_az_int) if crit_az_int in avail_az else 0
    sel_az = st.sidebar.selectbox("Pilih Arah Gelincir (°):", avail_az, index=def_idx, format_func=_az_label, key="sb_sel_az")
    crit = lem_3d["by_azimuth"][sel_az]
else:
    crit = lem_3d["critical"]

_fem_sig = (data_src, tuple(sorted(roi_box.items())), grid_n, az_step, roi_sig, int(crit["azimuth_deg"]))
sec_2d, fem_2d = _run_2d_fem_stage(roi_m, crit, ru=ru_val, kh=kh_val, cond=cond_dict, cache_sig=_fem_sig)
polar_df = lem_3d["polar_df"]

# ---------------------------------------------------------------------------
# KPI & ROI BOUNDARY WARNING
# ---------------------------------------------------------------------------
if crit["touches_roi"]:
    st.warning(
        "⚠️ **Peringatan Batas Solid ROI:** Bidang gelincir kritis 3D menyentuh tepi atau dasar 3D Solid ROI. "
        "Disarankan memperluas rentang X / Y / Z Solid ROI di sidebar untuk memastikan tidak ada pemotongan bidang longsor."
    )
else:
    st.success("✅ **Validasi ROI:** Seluruh bidang gelincir kritis 3D berada aman di dalam batas 3D Solid ROI.")

k1, k2, k3, k4, k5 = st.columns(5)
sf_status = "🔴 KRITIS" if crit["sf_bishop"] < 1.2 else ("🟡 WASPADA" if crit["sf_bishop"] < 1.5 else "🟢 AMAN")
k1.metric("SF Min (3D Bishop)", f"{crit['sf_bishop']:.3f}", sf_status)
k2.metric("SF 3D Janbu", f"{crit['sf_janbu']:.3f}")
k3.metric("Azimuth Longsor Kritis", f"{crit['azimuth_deg']:.0f}°")
k4.metric("Volume Potensi Longsor", f"{crit['volume_m3']:,.0f} m³")
k5.metric("Tonase Potensi Longsor", f"{crit['tonnage_ton']:,.0f} ton")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏔️ 1. 3D Pit & Slip",
    "📐 2. Sayatan 2D & Polar",
    "🔬 3. Desain Lereng & FEM",
    "📤 4. Ekspor & Laporan",
    "🧭 5. Stereonet & Hoek-Brown",
    "✏️ 6. Studio 2D Manual",
])

# ---------------------------------------------------------------------------
# TAB 1: 3D VIEWER
# ---------------------------------------------------------------------------
with tab1:
    c_opt1, c_opt2, c_opt3, c_opt4, c_opt5, c_opt6, c_opt7 = st.columns([1.2, 1.0, 0.9, 0.9, 0.9, 0.9, 0.8])
    surf_mode = c_opt1.selectbox(
        "Permukaan Lereng:",
        ["Litologi (Block Model)", "Heatmap Hazard (SF Zona)", "RMR89", "Elevasi Topografi (Z)"],
    )
    slip_color_mode = c_opt2.selectbox(
        "Warna Bidang Slip:",
        ["Base Normal Stress (MPa)", "Merah Polos"],
    )
    show_cutaway = c_opt3.checkbox("3D Cutaway Block", value=True)
    show_slip = c_opt4.checkbox("Bidang Slip 3D", value=True)
    show_arrow = c_opt5.checkbox("Vektor Longsor", value=True)
    show_str = c_opt6.checkbox("Garis (.STR)", value=True)
    z_scale = c_opt7.slider("Z-Scale:", 1.0, 3.0, 1.0, 0.2)
    show_roi_box = True

    # Palet warna diskrit Litologi yang konsisten antara permukaan atas & 4 dinding 3D Cutaway Block
    lith_palette = ["#92400e", "#dc2626", "#9333ea", "#15803d", "#ca8a04", "#0284c7", "#475569"]
    all_liths = roi_m.get("lith_list", ["Rock"])
    lith_to_id = roi_m.get("lith_to_id", {name: i for i, name in enumerate(all_liths)})
    n_l = max(1, len(all_liths))
    disc_cs = []
    for li, lname in enumerate(all_liths):
        col_hex = lith_palette[li % len(lith_palette)]
        lo = li / n_l
        hi = (li + 1) / n_l
        disc_cs.append([lo, col_hex])
        disc_cs.append([hi, col_hex])

    if surf_mode == "Litologi (Block Model)" or show_cutaway:
        badges = " ".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:12px;color:#e2e8f0;">'
            f'<span style="width:12px;height:12px;border-radius:2px;background:{lith_palette[i % len(lith_palette)]};display:inline-block;border:1px solid #fff;"></span>'
            f'{lname}</span>'
            for i, lname in enumerate(all_liths)
        )
        st.markdown(f'<div style="padding:4px 8px;background:#0f172a;border-radius:6px;border:1px solid #334155;margin-bottom:6px;"><b>Legenda Litologi 3D:</b> &nbsp;{badges}</div>', unsafe_allow_html=True)

    fig3d = go.Figure()
    gx, gy, z_dtm = roi_m["gx"], roi_m["gy"], roi_m["z_dtm"]
    vgx, vgy, vz_dtm = roi_m["vis_gx"], roi_m["vis_gy"], roi_m["vis_z_dtm"]

    if surf_mode == "Heatmap Hazard (SF Zona)":
        hz_interp = RegularGridInterpolator(
            (roi_m["ys"], roi_m["xs"]), lem_3d["hazard_sf"], bounds_error=False, fill_value=30.0
        )
        hz_vis = hz_interp(np.column_stack([vgy.ravel(), vgx.ravel()])).reshape(vgx.shape)
        hz = np.clip(hz_vis, 0.5, 2.5)
        colorscale = [
            [0.0, "#dc2626"],   # < 1.2 Kritis
            [0.35, "#ef4444"],
            [0.36, "#f59e0b"],  # 1.2 - 1.5 Waspada
            [0.50, "#fbbf24"],
            [0.51, "#22c55e"],  # >= 1.5 Aman
            [1.0, "#15803d"],
        ]
        fig3d.add_trace(go.Surface(
            x=vgx, y=vgy, z=vz_dtm, surfacecolor=hz,
            colorscale=colorscale, cmin=0.5, cmax=2.5,
            colorbar=dict(title="SF Lokal", x=1.02),
            name="Lereng (Hazard SF)", opacity=0.95,
            hovertemplate="X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}m<br>SF Min Lokal: %{surfacecolor:.2f}<extra></extra>",
        ))
    elif surf_mode == "Litologi (Block Model)":
        lith_grid = roi_m["vis_lith"]
        l_num = np.vectorize(lambda x: lith_to_id.get(x, 0))(lith_grid).astype(float)
        fig3d.add_trace(go.Surface(
            x=vgx, y=vgy, z=vz_dtm, surfacecolor=l_num,
            colorscale=disc_cs, cmin=0.0, cmax=float(max(1, n_l)), showscale=False,
            name="Lereng (Litologi)", opacity=0.95,
            text=lith_grid,
            hovertemplate="X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}m<br>Litologi: %{text}<extra></extra>",
        ))
    elif surf_mode == "RMR89":
        fig3d.add_trace(go.Surface(
            x=vgx, y=vgy, z=vz_dtm, surfacecolor=roi_m["vis_rmr"],
            colorscale="Viridis", colorbar=dict(title="RMR89", x=1.02),
            name="Lereng (RMR89)", opacity=0.95,
        ))
    else:
        fig3d.add_trace(go.Surface(
            x=vgx, y=vgy, z=vz_dtm, colorscale="Earth",
            colorbar=dict(title="Elev Z (m)", x=1.02),
            name="Lereng (Elevasi Z)", opacity=0.95,
        ))

    # 3D Cutaway Block Geologi: 4 dinding samping menutup lapisan litologi di bawah DTM
    if show_cutaway and "cutaway_walls" in roi_m:
        for w in roi_m["cutaway_walls"]:
            fig3d.add_trace(go.Surface(
                x=w["x"], y=w["y"], z=w["z"], surfacecolor=w["lid"],
                colorscale=disc_cs, cmin=0.0, cmax=float(max(1, n_l)), showscale=False,
                opacity=0.88, name=f"Cutaway {w['name']}", showlegend=False,
                text=w["lith"],
                hovertemplate="Dinding Cutaway<br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}m<br>Litologi: %{text}<extra></extra>",
            ))

    if show_str and str_lines_df is not None and len(str_lines_df) > 0:
        lx, ly, lz = clip_str_lines_to_roi(str_lines_df, roi_m["roi_box"])
        if len(lx) > 0:
            fig3d.add_trace(go.Scatter3d(
                x=lx, y=ly, z=[z + 0.35 if z is not None else None for z in lz],
                mode="lines", line=dict(color="#e2e8f0", width=2.2),
                name="Garis Jenjang & Ramp (.STR)",
            ))

    if show_slip:
        xc_c, yc_c, zc_c = crit["center"]
        r_m, r_t = crit["r_main"], crit["r_trans"]
        th_c = math.radians(crit["azimuth_deg"])
        ux_c, uy_c = math.sin(th_c), math.cos(th_c)
        tx_c, ty_c = math.cos(th_c), -math.sin(th_c)
        u_vis = (vgx - xc_c) * ux_c + (vgy - yc_c) * uy_c
        t_vis = (vgx - xc_c) * tx_c + (vgy - yc_c) * ty_c
        rad_vis = 1.0 - (u_vis / r_m) ** 2 - (t_vis / r_t) ** 2
        z_sl_vis = np.where(rad_vis > 0.0, zc_c - r_m * np.sqrt(np.maximum(0.0, rad_vis)), np.nan)
        z_sl_plot = np.where((z_sl_vis < vz_dtm - 0.15) & (z_sl_vis >= roi_m["roi_box"]["z_min"]), z_sl_vis, np.nan)

        if slip_color_mode.startswith("Base Normal") and "base_normal_mpa" in crit:
            bn_filled = np.where(np.isnan(crit["base_normal_mpa"]), 0.0, crit["base_normal_mpa"])
            bn_interp = RegularGridInterpolator(
                (roi_m["ys"], roi_m["xs"]), bn_filled, bounds_error=False, fill_value=0.0
            )
            bn_vis = bn_interp(np.column_stack([vgy.ravel(), vgx.ravel()])).reshape(vgx.shape)
            bn_vis = np.where(~np.isnan(z_sl_plot), bn_vis, np.nan)
            b_max = max(0.5, float(np.nanmax(bn_vis))) if np.any(~np.isnan(bn_vis)) else 1.5
            fig3d.add_trace(go.Surface(
                x=vgx, y=vgy, z=z_sl_plot, surfacecolor=bn_vis,
                colorscale="Jet", cmin=0.0, cmax=b_max,
                colorbar=dict(title="Base Normal<br>Stress (MPa)", x=-0.04),
                opacity=0.82,
                name=f"Bidang Gelincir (SF={crit['sf_bishop']:.2f})",
                hovertemplate="Base Normal Stress: %{surfacecolor:.3f} MPa<br>Z_slip: %{z:.1f}m<extra></extra>",
            ))
        else:
            fig3d.add_trace(go.Surface(
                x=vgx, y=vgy, z=z_sl_plot,
                colorscale=[[0, "#ef4444"], [1, "#991b1b"]],
                showscale=False, opacity=0.72,
                name=f"Bidang Gelincir Kritis (SF={crit['sf_bishop']:.2f})",
                contours=dict(
                    x=dict(show=True, color="#fecaca", width=1),
                    y=dict(show=True, color="#fecaca", width=1),
                ),
            ))

    if show_arrow:
        act = crit["active"]
        x_mid = float(np.mean(gx[act]))
        y_mid = float(np.mean(gy[act]))
        z_mid = float(np.mean(z_dtm[act])) + 5.0
        th = math.radians(crit["azimuth_deg"])
        arr_len = 45.0
        ux, uy = math.sin(th), math.cos(th)
        x_end, y_end, z_end = x_mid + arr_len * ux, y_mid + arr_len * uy, z_mid - 14.0

        fig3d.add_trace(go.Scatter3d(
            x=[x_mid, x_end], y=[y_mid, y_end], z=[z_mid, z_end],
            mode="lines", line=dict(color="#fef08a", width=8),
            name=f"Arah Longsor ({crit['azimuth_deg']:.0f}°)",
        ))
        fig3d.add_trace(go.Cone(
            x=[x_end], y=[y_end], z=[z_end],
            u=[ux * 18.0], v=[uy * 18.0], w=[-5.0],
            colorscale=[[0, "#facc15"], [1, "#ef4444"]],
            showscale=False, sizemode="absolute", sizeref=14,
            name="Vektor Kritis",
        ))

    if show_roi_box:
        rb = roi_m["roi_box"]
        bx0, bx1, by0, by1, bz0, bz1 = rb["x_min"], rb["x_max"], rb["y_min"], rb["y_max"], rb["z_min"], rb["z_max"]
        edges_x = [bx0, bx1, bx1, bx0, bx0, None, bx0, bx1, bx1, bx0, bx0, None, bx0, bx0, None, bx1, bx1, None, bx1, bx1, None, bx0, bx0]
        edges_y = [by0, by0, by1, by1, by0, None, by0, by0, by1, by1, by0, None, by0, by0, None, by0, by0, None, by1, by1, None, by1, by1]
        edges_z = [bz0, bz0, bz0, bz0, bz0, None, bz1, bz1, bz1, bz1, bz1, None, bz0, bz1, None, bz0, bz1, None, bz0, bz1, None, bz0, bz1]
        fig3d.add_trace(go.Scatter3d(
            x=edges_x, y=edges_y, z=edges_z,
            mode="lines", line=dict(color="#38bdf8", width=3, dash="dash"),
            name="3D Solid ROI Box",
        ))

    rb_vis = roi_m["roi_box"]
    span_vx = max(1.0, rb_vis["x_max"] - rb_vis["x_min"])
    span_vy = max(1.0, rb_vis["y_max"] - rb_vis["y_min"])
    span_vz = max(1.0, float(np.nanmax(vz_dtm) - np.nanmin(vz_dtm)))
    max_vxy = max(span_vx, span_vy)

    fig3d.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#0b1120",
        scene=dict(
            xaxis_title="East (X)", yaxis_title="North (Y)", zaxis_title="Elevasi (Z)",
            aspectmode="manual",
            aspectratio=dict(
                x=span_vx / max_vxy,
                y=span_vy / max_vxy,
                z=max(0.08, (span_vz / max_vxy) * z_scale),
            ),
            bgcolor="#0b1120",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, font=dict(color="#e2e8f0")),
    )
    st.plotly_chart(fig3d, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: AUTO CROSS-SECTION 2D & POLAR KOMPAS
# ---------------------------------------------------------------------------
with tab2:
    mode_2d = st.radio(
        "Mode Analisa 2D:",
        ["Pencarian 2D Mandiri (Single Bench / Inter-Ramp / Overall)", "Irisan dari Bidang Kritis 3D"],
        horizontal=True,
    )

    if mode_2d.startswith("Pencarian"):
        rb2 = roi_m["roi_box"]
        cx_def = 0.5 * (rb2["x_min"] + rb2["x_max"])
        cy_def = 0.5 * (rb2["y_min"] + rb2["y_max"])
        s2_c1, s2_c2, s2_c3, s2_c4 = st.columns([1.1, 1.0, 1.0, 1.0])
        scale_2d = s2_c1.selectbox("Skala Kegagalan:", ["Single Bench", "Inter-Ramp", "Overall Slope"], index=0)
        az_2d = s2_c2.slider("Azimuth Section A–A' (°):", 0, 355, int(crit["azimuth_deg"]) % 360, 5)
        off_x = s2_c3.slider("Geser Posisi X (m):", float(rb2["x_min"]), float(rb2["x_max"]), float(cx_def))
        off_y = s2_c4.slider("Geser Posisi Y (m):", float(rb2["y_min"]), float(rb2["y_max"]), float(cy_def))

        active_2d = run_independent_2d_search(
            roi_m, center_x=off_x, center_y=off_y, azimuth_deg=float(az_2d),
            scale_mode=scale_2d, ru=ru_val, kh=kh_val, cond=cond_dict,
        )
        sec_title = f"Analisa 2D Mandiri ({scale_2d} | Azimuth {az_2d}°)"
    else:
        active_2d = sec_2d
        sec_title = f"Auto Cross-Section 2D dari 3D (Azimuth {crit['azimuth_deg']:.0f}°)"

    col_sec, col_pol = st.columns([1.4, 1.0])

    with col_sec:
        st.subheader(sec_title)
        m1, m2, m3 = st.columns(3)
        m1.metric("2D Bishop", f"{active_2d['sf_bishop_2d']:.3f}")
        m2.metric("2D Janbu", f"{active_2d['sf_janbu_2d']:.3f}")
        m3.metric("2D Morgenstern-Price", f"{active_2d['sf_mp_2d']:.3f}")

        fig2d = go.Figure()
        dist = active_2d["dist"]
        zd = active_2d["z_dtm"]
        zs = active_2d["z_slip"]

        # Layer Litologi 2D jika mode Pencarian Mandiri
        if active_2d.get("geo_grid") is not None:
            gg = active_2d["geo_grid"]
            lith_arr = gg["lith"]
            uniq_lg = sorted(list(set(lith_arr.ravel())))
            l_pal = ["#334155", "#92400e", "#0d9488", "#ca8a04", "#4f46e5", "#64748b"]
            for idx_l, lname in enumerate(uniq_lg):
                m_l = (lith_arr == lname) & gg["mask"]
                if not np.any(m_l):
                    continue
                gd_l, gz_l = np.meshgrid(gg["d"], gg["z"], indexing="xy")
                fig2d.add_trace(go.Scatter(
                    x=gd_l[m_l], y=gz_l[m_l], mode="markers",
                    marker=dict(size=7, symbol="square", color=l_pal[idx_l % len(l_pal)], opacity=0.45),
                    name=f"Litologi: {lname}",
                ))

        fig2d.add_trace(go.Scatter(
            x=dist, y=zd, mode="lines", name="Topografi DTM",
            line=dict(color="#38bdf8", width=3),
        ))

        # Lingkaran kandidat sekunder (top 5)
        for tc_idx, tc in enumerate(active_2d.get("top_circles", [])):
            zs_t = tc["z_slip"]
            act_t = ~np.isnan(zs_t) & (zs_t < zd)
            if np.any(act_t):
                fig2d.add_trace(go.Scatter(
                    x=dist[act_t], y=zs_t[act_t], mode="lines",
                    line=dict(color="rgba(251, 191, 36, 0.45)", width=1.4, dash="dot"),
                    name="Kandidat Lingkaran" if tc_idx == 0 else None,
                    showlegend=(tc_idx == 0),
                ))

        act2 = ~np.isnan(zs) & (zs < zd)
        if np.any(act2):
            fig2d.add_trace(go.Scatter(
                x=np.concatenate([dist[act2], dist[act2][::-1]]),
                y=np.concatenate([zd[act2], zs[act2][::-1]]),
                fill="toself", fillcolor="rgba(239, 68, 68, 0.30)",
                line=dict(color="rgba(239,68,68,0)"),
                name="Massa Potensi Longsor",
            ))
            fig2d.add_trace(go.Scatter(
                x=dist[act2], y=zs[act2], mode="lines",
                name=f"Bidang Kritis (SF={active_2d['sf_bishop_2d']:.3f})",
                line=dict(color="#ef4444", width=3.5),
            ))

        # Garis Muka Air Tanah (Water Table) jika aktif
        if gw_mode == "depth":
            fig2d.add_trace(go.Scatter(
                x=dist, y=zd - gw_depth_m, mode="lines",
                name=f"Muka Air Tanah (-{gw_depth_m:.0f}m)",
                line=dict(color="#0ea5e9", width=2, dash="dashdot"),
            ))
        elif gw_mode == "elev":
            fig2d.add_trace(go.Scatter(
                x=dist, y=np.full_like(dist, gw_elev_m), mode="lines",
                name=f"Muka Air Tanah (Z={gw_elev_m:.1f}m)",
                line=dict(color="#0ea5e9", width=2, dash="dashdot"),
            ))

        # Penanda Beban Luar (Surcharge Load) jika > 0
        if surcharge_kpa > 0.0:
            m_q = zd >= surcharge_elev_min
            if np.any(m_q):
                fig2d.add_trace(go.Scatter(
                    x=dist[m_q], y=zd[m_q] + 1.5, mode="markers",
                    marker=dict(color="#f97316", size=8, symbol="triangle-down"),
                    name=f"Surcharge Load ({surcharge_kpa:.0f} kPa)",
                ))

        # Garis Ground Support (Rock Bolt / Soil Nail) jika aktif
        if support_enabled and np.any(act2):
            d_act2 = dist[act2]
            z_act2 = zd[act2]
            step_b = max(1, len(d_act2) // 6)
            bx_l, bz_l = [], []
            th_b = math.radians(bolt_angle_deg)
            for bi in range(0, len(d_act2), step_b):
                d0, z0_b = float(d_act2[bi]), float(z_act2[bi])
                # Arah masuk ke dalam lereng (berlawanan kemiringan lokal)
                slope_dir = -1.0 if (len(zd) > 2 and zd[-1] < zd[0]) else 1.0
                d1 = d0 + slope_dir * bolt_length_m * math.cos(th_b)
                z1_b = z0_b - bolt_length_m * math.sin(th_b)
                bx_l.extend([d0, d1, None])
                bz_l.extend([z0_b, z1_b, None])
            fig2d.add_trace(go.Scatter(
                x=bx_l, y=bz_l, mode="lines",
                line=dict(color="#22c55e", width=2.5),
                name=f"Ground Support ({bolt_cap_kn:.0f} kN, L={bolt_length_m:.0f}m)",
            ))

        if active_2d.get("center_2d") is not None:
            dc_c, zc_c = active_2d["center_2d"]
            fig2d.add_trace(go.Scatter(
                x=[dc_c], y=[zc_c], mode="markers+text",
                marker=dict(color="#ef4444", size=11, symbol="cross"),
                text=[f"Pusat Kritis (SF={active_2d['sf_bishop_2d']:.2f})"],
                textposition="top center",
                name="Pusat Lingkaran Kritis",
            ))

        fig2d.update_layout(
            height=430,
            xaxis_title="Jarak Sepanjang Section A–A' (m)",
            yaxis_title="Elevasi (m)",
            template="plotly_dark",
            yaxis=dict(scaleanchor="x", scaleratio=1.0),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig2d, use_container_width=True)

        if len(active_2d["slices_df"]) > 0:
            with st.expander("📋 Detail Irisan (Slices) Cross-Section 2D"):
                st.dataframe(active_2d["slices_df"], use_container_width=True, height=220)

    with col_pol:
        # Mini Denah Lokasi Garis Section A-A'
        st.subheader("Denah Garis Section A–A' & Polar SF")
        fig_plan = go.Figure()
        fig_plan.add_trace(go.Contour(
            x=roi_m["xs"], y=roi_m["ys"], z=roi_m["z_dtm"],
            colorscale="Earth", showscale=False, opacity=0.75,
            contours=dict(showlabels=True, labelfont=dict(size=9, color="white")),
        ))
        fig_plan.add_trace(go.Scatter(
            x=active_2d["xs"], y=active_2d["ys"], mode="lines",
            line=dict(color="#cbd5e1", width=2, dash="dot"), name="Garis Section A–A'",
        ))
        if np.any(act2):
            xs_fail = active_2d["xs"][act2]
            ys_fail = active_2d["ys"][act2]
            zs_fail_dtm = active_2d["z_dtm"][act2]
            fig_plan.add_trace(go.Scatter(
                x=xs_fail, y=ys_fail, mode="lines",
                line=dict(color="#ef4444", width=8),
                name=f"Zona Longsor (Z {zs_fail_dtm.max():.0f}–{zs_fail_dtm.min():.0f}m)",
            ))
            i_mid = len(xs_fail) // 2
            fig_plan.add_trace(go.Scatter(
                x=[xs_fail[0], xs_fail[-1]], y=[ys_fail[0], ys_fail[-1]],
                mode="markers",
                marker=dict(color="#facc15", size=10, symbol="diamond", line=dict(color="#000", width=1)),
                name="Batas Crest/Toe Longsor",
                hovertemplate="X: %{x:.1f}<br>Y: %{y:.1f}<extra></extra>",
            ))
            fig_plan.add_trace(go.Scatter(
                x=[xs_fail[i_mid]], y=[ys_fail[i_mid]],
                mode="markers+text",
                marker=dict(color="#facc15", size=12, symbol="star"),
                text=[f"Kritis Z:{zs_fail_dtm.max():.0f}→{zs_fail_dtm.min():.0f}m"],
                textposition="middle right",
                textfont=dict(color="#fef08a", size=11),
                showlegend=False,
            ))
        fig_plan.add_trace(go.Scatter(
            x=[active_2d["xs"][0], active_2d["xs"][-1]],
            y=[active_2d["ys"][0], active_2d["ys"][-1]],
            mode="markers+text", text=["A", "A'"], textposition="top center",
            marker=dict(color="#38bdf8", size=8), showlegend=False,
        ))
        fig_plan.update_layout(
            height=260, template="plotly_dark",
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="East (X)", yaxis_title="North (Y)",
            yaxis=dict(scaleanchor="x", scaleratio=1.0),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, font=dict(size=10)),
        )
        st.plotly_chart(fig_plan, use_container_width=True)
        if np.any(act2):
            xs_fail = active_2d["xs"][act2]
            ys_fail = active_2d["ys"][act2]
            zs_fail_dtm = active_2d["z_dtm"][act2]
            st.caption(
                f"📍 **Lokasi Longsoran pada Peta:** `X: {xs_fail.min():.1f}–{xs_fail.max():.1f}`, "
                f"`Y: {ys_fail.min():.1f}–{ys_fail.max():.1f}`, "
                f"`Elevasi Jenjang Z: {zs_fail_dtm.min():.1f}m – {zs_fail_dtm.max():.1f}m`"
            )

        pol_valid = polar_df.dropna(subset=["SF_Bishop_3D"]).copy()
        fig_pol = go.Figure()
        if len(pol_valid) > 0:
            theta_c = list(pol_valid["Azimuth_deg"]) + [pol_valid["Azimuth_deg"].iloc[0]]
            r_bishop = list(pol_valid["SF_Bishop_3D"]) + [pol_valid["SF_Bishop_3D"].iloc[0]]
            r_janbu = list(pol_valid["SF_Janbu_3D"]) + [pol_valid["SF_Janbu_3D"].iloc[0]]

            fig_pol.add_trace(go.Scatterpolar(
                r=r_bishop, theta=theta_c, mode="lines+markers",
                name="3D Bishop SF", line=dict(color="#38bdf8", width=2.5),
            ))
            fig_pol.add_trace(go.Scatterpolar(
                r=r_janbu, theta=theta_c, mode="lines+markers",
                name="3D Janbu SF", line=dict(color="#f59e0b", width=2, dash="dot"),
            ))
            # Batas aman SF = 1.2 & 1.5
            th_ring = list(range(0, 365, 5))
            fig_pol.add_trace(go.Scatterpolar(
                r=[1.2] * len(th_ring), theta=th_ring, mode="lines",
                name="Batas Kritis (1.2)", line=dict(color="#ef4444", width=1.5, dash="dash"),
            ))
            fig_pol.add_trace(go.Scatterpolar(
                r=[1.5] * len(th_ring), theta=th_ring, mode="lines",
                name="Batas Aman (1.5)", line=dict(color="#22c55e", width=1.5, dash="dash"),
            ))
            fig_pol.add_trace(go.Scatterpolar(
                r=[crit["sf_bishop"]], theta=[crit["azimuth_deg"]],
                mode="markers", marker=dict(color="#ef4444", size=13, symbol="star"),
                name=f"Kritis ({crit['azimuth_deg']:.0f}°)",
            ))

        fig_pol.update_layout(
            height=450,
            template="plotly_dark",
            polar=dict(
                angularaxis=dict(direction="clockwise", rotation=90),
                radialaxis=dict(range=[0, max(2.5, float(pol_valid["SF_Bishop_3D"].max()) + 0.3) if len(pol_valid) else 2.5]),
            ),
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="top", y=-0.08),
        )
        st.plotly_chart(fig_pol, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: PROTOTIPE FEM 2D
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Desain Lereng Pit Berjenjang & FEM 2D (Mesh Halus + Litologi & RMR89)")
    fem_prof_mode = st.radio(
        "Pilih Profil Penampang FEM 2D:",
        ["Desain Pit Berjenjang (Single Bench ~60° / Overall ~45°)", "Potongan Peta Section A–A'"],
        horizontal=True,
    )

    rb3 = roi_m["roi_box"]
    cx3 = float(locals().get("off_x", 0.5 * (rb3["x_min"] + rb3["x_max"])))
    cy3 = float(locals().get("off_y", 0.5 * (rb3["y_min"] + rb3["y_max"])))
    az3 = float(locals().get("az_2d", crit["azimuth_deg"]))

    if fem_prof_mode.startswith("Desain Pit"):
        b1, b2, b3, b4 = st.columns(4)
        n_benches = b1.slider("Jumlah Jenjang:", 2, 6, 4, 1)
        b_height = b2.slider("Tinggi Jenjang (m):", 5.0, 15.0, 10.0, 1.0)
        b_angle = b3.slider("Sudut Single Bench (°):", 45.0, 75.0, 60.0, 1.0)
        b_berm = b4.slider("Lebar Berm (m):", 2.0, 10.0, 4.2, 0.2)

        sec_disp, fem_disp, ov_ang = build_benched_pit_slope(
            roi_m, n_benches=n_benches, bench_height=b_height,
            bench_angle=b_angle, berm_width=b_berm,
            center_x=cx3, center_y=cy3, azimuth_deg=az3,
            ru=ru_val, kh=kh_val, cond=cond_dict,
        )
        card_title = f"Pit {b_angle:.0f}° / Overall {ov_ang:.1f}°"
    else:
        sec_disp = active_2d
        fem_disp = fem_2d
        ov_ang = None
        card_title = f"Section A-A' (Az {az3:.0f}°)"

    f1, f2, f3, f4, f5 = st.columns([1.1, 0.8, 0.8, 0.8, 0.8])
    fem_mode = f1.radio("Inspeksi Interaktif:", ["Deformasi Total (mm)", "Mohr-Coulomb Stress Ratio"], horizontal=True)
    f2.metric("SF 2D Bishop", f"{sec_disp['sf_bishop_2d']:.3f}", f"Overall {ov_ang}°" if ov_ang else None)
    f3.metric("Critical SRF (FEM)", f"{fem_disp.get('critical_srf', sec_disp['sf_bishop_2d']):.2f}")
    f4.metric("Deformasi Maksimum", f"{fem_disp['max_disp_mm']:.2f} mm")
    f5.metric("Max Stress Ratio (τ/τ_allow)", f"{float(fem_disp['stress_ratio'].max()):.2f}")

    pts_f = fem_disp["pts"]
    tc = fem_disp["tri_centers"]
    fig_fem = go.Figure()

    if fem_mode.startswith("Deformasi"):
        fig_fem.add_trace(go.Scatter(
            x=pts_f[:, 0], y=pts_f[:, 1], mode="markers",
            marker=dict(
                size=8, color=fem_disp["u_tot_mm"], colorscale="Turbo",
                colorbar=dict(title="Disp (mm)"), showscale=True,
            ),
            name="Deformasi Nodal (mm)",
            hovertemplate="Dist: %{x:.1f}m<br>Elev: %{y:.1f}m<br>Disp: %{marker.color:.2f} mm<extra></extra>",
        ))
    else:
        fig_fem.add_trace(go.Scatter(
            x=tc[:, 0], y=tc[:, 1], mode="markers",
            marker=dict(
                size=9, symbol="square", color=fem_disp["stress_ratio"],
                colorscale="YlOrRd", cmin=0.0, cmax=1.5,
                colorbar=dict(title="Stress Ratio"), showscale=True,
            ),
            name="Mohr-Coulomb Stress Ratio",
            hovertemplate="Dist: %{x:.1f}m<br>Elev: %{y:.1f}m<br>Ratio: %{marker.color:.2f}<extra></extra>",
        ))

    fig_fem.add_trace(go.Scatter(
        x=fem_disp["d_grid"], y=fem_disp["z_top_grid"], mode="lines",
        line=dict(color="#38bdf8", width=3), name="Profil Lereng DTM",
    ))
    fig_fem.update_layout(
        height=440, template="plotly_dark",
        xaxis_title="Jarak Cross-Section (m)", yaxis_title="Elevasi (m)",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    fem_card_svg = _svg_fem_card(
        fem_disp, sec_disp, cond=cond_dict,
        title=card_title,
        sf_val=sec_disp["sf_bishop_2d"],
    )
    st.markdown("**Kartu Kontur Pita Geser FEM 2D Halus (SSR Shear Band + Litologi & RMR89):**")
    st.components.v1.html(f'<div style="background:#fff;padding:6px;border-radius:8px;">{fem_card_svg}</div>', height=475)

    show_grid12 = st.checkbox("Tampilkan Matriks Grid 12 Model (3 Sudut Bench × 4 Skenario, seperti Figure 2 Publikasi)", value=True)
    if show_grid12:
        if fem_prof_mode.startswith("Desain Pit"):
            fem_12_tab3 = build_benched_12_grid_html(
                roi_m, n_benches=n_benches, bench_height=b_height, berm_width=b_berm,
                center_x=cx3, center_y=cy3, azimuth_deg=az3, ru=ru_val, kh=kh_val, cond=cond_dict,
            )
        else:
            fem_12_tab3 = build_fem_12_grid_html(roi_m, cx3, cy3, az3, ru_val, kh_val, cond=cond_dict)
        st.components.v1.html(f'<div style="background:#fff;padding:8px;border-radius:8px;">{fem_12_tab3}</div>', height=820, scrolling=True)

    with st.expander("🔍 Inspeksi Interaktif Titik & Elemen FEM 2D", expanded=False):
        st.plotly_chart(fig_fem, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: EKSPOR MESH, CSV & LAPORAN
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Ekspor Hasil Analisa Geoteknik Open Pit 2D & 3D")
    rb4 = roi_m["roi_box"]
    sec_cx = float(locals().get("off_x", 0.5 * (rb4["x_min"] + rb4["x_max"])))
    sec_cy = float(locals().get("off_y", 0.5 * (rb4["y_min"] + rb4["y_max"])))
    sec_az = float(locals().get("az_2d", crit["azimuth_deg"]))

    rep_scope = st.radio(
        "Cakupan Laporan Geoteknik:",
        [
            "Lengkap (Single Bench + Inter-Ramp + Overall Slope + 3D)",
            "Khusus Single Bench & Section 2D",
            "Khusus Overall Slope 3D",
        ],
        horizontal=True,
    )
    multi_scale_df = build_multi_scale_summary(
        roi_m, center_x=sec_cx, center_y=sec_cy, azimuth_deg=sec_az,
        ru=ru_val, kh=kh_val, cond=cond_dict,
    )
    sens_df = build_sensitivity_matrix(
        roi_m, center_x=sec_cx, center_y=sec_cy, azimuth_deg=sec_az,
        ru=ru_val, kh=kh_val, cond=cond_dict,
    )

    st.markdown("### Rekapitulasi Stabilitas Multi-Skala (Single Bench / Inter-Ramp / Overall)")
    st.dataframe(multi_scale_df, use_container_width=True)

    obj_bytes = export_slip_obj(roi_m, crit)
    dxf_bytes = export_slip_dxf(roi_m, crit)
    polar_csv = polar_df.to_csv(index=False).encode("utf-8")
    slices_csv = sec_2d["slices_df"].to_csv(index=False).encode("utf-8")
    ms_csv = multi_scale_df.to_csv(index=False).encode("utf-8")
    fig3d_rep = go.Figure(fig3d)
    fig3d_rep.update_layout(height=400, margin=dict(l=0, r=0, t=6, b=0))
    fig3d_rep_html = fig3d_rep.to_html(full_html=False, include_plotlyjs="cdn", config={"displayModeBar": True, "scrollZoom": True})

    fig2d_rep = go.Figure(fig2d)
    fig2d_rep.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    fig2d_rep_html = fig2d_rep.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True, "scrollZoom": True})

    fig_plan_rep = go.Figure(fig_plan)
    fig_plan_rep.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    fig_plan_rep_html = fig_plan_rep.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True, "scrollZoom": True})

    if fem_prof_mode.startswith("Desain Pit"):
        fem_12_rep_html = build_benched_12_grid_html(
            roi_m, n_benches=n_benches, bench_height=b_height, berm_width=b_berm,
            center_x=sec_cx, center_y=sec_cy, azimuth_deg=sec_az, ru=ru_val, kh=kh_val, cond=cond_dict,
        )
    else:
        fem_12_rep_html = build_fem_12_grid_html(roi_m, sec_cx, sec_cy, sec_az, ru_val, kh_val, cond=cond_dict)

    report_html_str = build_geotech_report_html(
        lem_3d, sec_disp, fem_disp, ru_val, kh_val,
        cond=cond_dict,
        multi_scale_df=multi_scale_df if not rep_scope.endswith("3D") else None,
        report_scope=rep_scope,
        roi=roi_m,
        sens_df=sens_df,
        fig3d_html=fig3d_rep_html,
        fig_2d_html=fig2d_rep_html,
        fig_plan_html=fig_plan_rep_html,
        fem_12_html=fem_12_rep_html,
    )
    report_html = report_html_str.encode("utf-8")

    e1, e2, e3 = st.columns(3)
    e1.download_button(
        "🧊 Download 3D Slip Mesh (.OBJ)", data=obj_bytes,
        file_name="Critical_Slip_3D_Modul21.obj", mime="text/plain", use_container_width=True,
    )
    e2.download_button(
        "📐 Download 3D Slip Mesh (.DXF)", data=dxf_bytes,
        file_name="Critical_Slip_3D_Modul21.dxf", mime="application/dxf", use_container_width=True,
    )
    e3.download_button(
        "📄 Download Laporan Lengkap (.HTML / Print PDF)", data=report_html,
        file_name="Laporan_Geotech_OpenPit_Modul21.html", mime="text/html", use_container_width=True,
    )

    e4, e5, e6 = st.columns(3)
    e4.download_button(
        "🧭 Download Tabel Polar SF 0°–360° (.CSV)", data=polar_csv,
        file_name="Polar_SF_0_360_Modul21.csv", mime="text/csv", use_container_width=True,
    )
    e5.download_button(
        "📊 Download Tabel Irisan 2D (.CSV)", data=slices_csv,
        file_name="CrossSection_2D_Slices_Modul21.csv", mime="text/csv", use_container_width=True,
    )
    e6.download_button(
        "📑 Download Rekap Multi-Skala (.CSV)", data=ms_csv,
        file_name="Rekap_MultiSkala_Modul21.csv", mime="text/csv", use_container_width=True,
    )

    st.markdown("### Ringkasan Tabel Multi-Arah (0°–360°)")
    st.dataframe(polar_df, use_container_width=True, height=240)

    with st.expander("👁️ Preview Laporan Teknis Bergambar (3D Isometric + 2D + Polar + Sensitivitas)", expanded=True):
        st.components.v1.html(report_html_str, height=780, scrolling=True)

# ---------------------------------------------------------------------------
# TAB 5: STEREONET, ANISOTROPI & TABEL HOEK-BROWN
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Struktur Diskontinuitas, Stereonet (Schmidt Net) & Parameter Hoek-Brown")
    if anisotropy_enabled:
        st.success("⚡ **Kekuatan Anisotropik AKTIF:** Bidang gelincir 3D & 2D yang sejajar dengan set struktur aktif otomatis mengalami reduksi kuat geser menuju `c_joint` & `phi_joint`.")
    else:
        st.info("ℹ️ Kekuatan Anisotropik sedang **Nonaktif** (mode Isotropik). Centang **Aktifkan Kekuatan Anisotropik** di sidebar bagian 5 untuk menguji pengaruh foliasi/sesar terhadap SF.")

    c_st1, c_st2 = st.columns([1.25, 1.0])
    with c_st1:
        st.markdown("**1. Editor Set Diskontinuitas & Kuat Geser Anisotropik (`Table 2`):**")
        edited_disc = st.data_editor(
            st.session_state["disc_sets_df"],
            num_rows="dynamic",
            use_container_width=True,
            key="disc_editor_main",
        )
        if not edited_disc.equals(st.session_state["disc_sets_df"]):
            st.session_state["disc_sets_df"] = edited_disc.copy()
            st.rerun()

        st.markdown("**2. Tabel Parameter Kekuatan Massa Batuan Hoek-Brown (`Table 1`):**")
        hb_tbl = build_hoek_brown_table(roi_m)
        st.dataframe(hb_tbl, use_container_width=True)

    with c_st2:
        st.markdown("**3. Proyeksi Stereonet Equal-Area (`Figure 2`):**")
        slope_dip_ref = float(locals().get("ov_ang", 48.0) or 48.0)
        stereo_svg = build_stereonet_svg(
            st.session_state["disc_sets_df"],
            crit_azimuth_deg=float(crit["azimuth_deg"]),
            slope_dip_deg=slope_dip_ref,
        )
        st.components.v1.html(f'<div style="background:#fff;padding:8px;border-radius:8px;">{stereo_svg}</div>', height=435)
        st.caption("Garis putus-putus hijau = bidang lereng pit kritis; kurva & titik berwarna = Great Circle & Pole tiap set struktur aktif.")

# ---------------------------------------------------------------------------
# TAB 6: STUDIO 2D MANUAL (GEOMETRI POLIGON, GRID & RADIUS, ENTRY-EXIT, NON-CIRCULAR)
# ---------------------------------------------------------------------------
with tab6:
    @st.fragment
    def _render_tab6_studio_2d():
        import base64
        st.subheader("Studio 2D Manual — Geometri Lapisan, Grid & Radius, Entry–Exit, & Non-Circular")

        if "m2d_state" not in st.session_state:
            st.session_state["m2d_state"] = default_manual_2d_model()

        # Toolbar sumber data
        tb1, tb2, tb3 = st.columns([1.15, 0.9, 1.35])
        if tb1.button("📥 Salin dari Section Aktif Modul 21", use_container_width=True):
            st.session_state["m2d_state"] = extract_manual_model_from_section(roi_m, active_2d, cond=cond_dict)
            st.rerun()
        if tb2.button("🔄 Reset Contoh 3-Lapis", use_container_width=True):
            st.session_state["m2d_state"] = default_manual_2d_model()
            st.rerun()
        up_2d_geom = tb3.file_uploader("Impor Garis Lereng (.DXF / .CSV)", type=["dxf", "csv"], key="m2d_up_geom", label_visibility="collapsed")
        if up_2d_geom is not None:
            try:
                imp_surf = parse_2d_dxf_or_csv(up_2d_geom.getvalue(), up_2d_geom.name)
                st.session_state["m2d_state"]["surface_df"] = imp_surf
                st.success(f"Garis lereng diimpor ({len(imp_surf)} titik) dari {up_2d_geom.name}")
            except Exception as exc:
                st.error(f"Gagal impor DXF/CSV 2D: {exc}")

        m2d = st.session_state["m2d_state"]
        col_ed, col_vis = st.columns([1.0, 1.55])

        with col_ed:
            with st.expander("1. Koordinat Permukaan Lereng (X, Z)", expanded=False):
                surf_ed = st.data_editor(m2d["surface_df"], num_rows="dynamic", use_container_width=True, key="m2d_surf_ed")
                m2d["surface_df"] = surf_ed.sort_values("X").reset_index(drop=True)

            with st.expander("2. Material & Lapisan Poligon (Regions)", expanded=False):
                mat_ed = st.data_editor(
                    m2d["materials_df"],
                    column_order=["Material", "c_kPa", "phi_deg", "gamma_kNm3"],
                    num_rows="dynamic",
                    use_container_width=True,
                    key="m2d_mat_ed",
                )
                if "Color" not in mat_ed.columns:
                    mat_ed["Color"] = "#64748b"
                mat_ed["Color"] = mat_ed["Color"].apply(
                    lambda c: c if isinstance(c, str) and c.startswith("#") and len(c) == 7 else "#64748b"
                )
                if len(mat_ed) > 0:
                    st.caption("🎨 Klik kotak warna untuk membuka pop-up pilihan warna lapisan:")
                    n_mat = len(mat_ed)
                    cp_cols = st.columns(min(3, n_mat))
                    for m_i, (r_idx, m_row) in enumerate(mat_ed.iterrows()):
                        mat_lbl = str(m_row.get("Material") or f"Material {m_i + 1}")
                        cur_hex = str(m_row["Color"])
                        picked = cp_cols[m_i % min(3, n_mat)].color_picker(
                            mat_lbl, value=cur_hex, key=f"m2d_cp_{r_idx}"
                        )
                        mat_ed.at[r_idx, "Color"] = picked
                lay_ed = st.data_editor(m2d["layers_df"], num_rows="dynamic", use_container_width=True, key="m2d_lay_ed")
                m2d["materials_df"] = mat_ed
                m2d["layers_df"] = lay_ed

            with st.expander("3. Air Tanah, Tension Crack, Beban & Seismik", expanded=False):
                wat_ed = st.data_editor(m2d["water_df"], num_rows="dynamic", use_container_width=True, key="m2d_wat_ed")
                m2d["water_df"] = wat_ed.sort_values("X").reset_index(drop=True)
                sx_all = m2d["surface_df"]["X"].values.astype(float)
                x_lo_m, x_hi_m = float(sx_all.min()), float(sx_all.max())
                kh_m = st.slider("Seismik kh (g):", 0.0, 0.30, 0.0, 0.02, key="m2d_kh")
                tc_d = st.slider("Kedalaman Tension Crack (m):", 0.0, 10.0, 0.0, 0.5, key="m2d_tcd")
                tc_w = st.slider("Isi Air Tension Crack (%):", 0.0, 100.0, 0.0, 10.0, key="m2d_tcw") if tc_d > 0 else 0.0
                sur_kpa = st.slider("Beban Merata / Surcharge (kPa, Truk/Stockpile):", 0.0, 200.0, 0.0, 10.0, key="m2d_sur_kpa")
                sur_x = (
                    st.slider(
                        "Rentang X Beban Merata (m):",
                        x_lo_m, x_hi_m,
                        (float(x_lo_m + 0.68 * (x_hi_m - x_lo_m)), float(x_lo_m + 0.92 * (x_hi_m - x_lo_m))),
                        key="m2d_sur_x",
                    )
                    if sur_kpa > 0 else None
                )
                pt_load = st.slider("Point Load (kN/m):", 0.0, 300.0, 0.0, 10.0, key="m2d_ptl")
                pt_x = st.slider("Posisi X Point Load (m):", x_lo_m, x_hi_m, float(0.75 * x_hi_m + 0.25 * x_lo_m), key="m2d_ptx") if pt_load > 0 else 0.0

            with st.expander("4. Opsional: Background Image Trace (.PNG/.JPG)", expanded=False):
                bg_img = st.file_uploader("Upload Gambar Penampang (.PNG/.JPG)", type=["png", "jpg", "jpeg"], key="m2d_bg_img")
                bg_c = st.session_state.get("m21_bg_cache")
                if bg_img is not None:
                    sx_v = m2d["surface_df"]["X"].values.astype(float)
                    sz_v = m2d["surface_df"]["Z"].values.astype(float)
                    c_bg1, c_bg2 = st.columns(2)
                    bg_x0 = c_bg1.number_input("Bg Xmin", value=float(sx_v.min()), key="m2d_bg_x0")
                    bg_x1 = c_bg2.number_input("Bg Xmax", value=float(sx_v.max()), key="m2d_bg_x1")
                    bg_z0 = c_bg1.number_input("Bg Zmin", value=float(sz_v.min() - 15.0), key="m2d_bg_z0")
                    bg_z1 = c_bg2.number_input("Bg Zmax", value=float(sz_v.max() + 15.0), key="m2d_bg_z1")
                    st.session_state["m21_bg_cache"] = {
                        "bytes": bg_img.getvalue(), "name": bg_img.name,
                        "x0": bg_x0, "x1": bg_x1, "z0": bg_z0, "z1": bg_z1,
                    }
                elif bg_c is not None:
                    c_bg1, c_bg2 = st.columns(2)
                    bg_x0 = c_bg1.number_input("Bg Xmin", value=float(bg_c["x0"]), key="m2d_bg_x0")
                    bg_x1 = c_bg2.number_input("Bg Xmax", value=float(bg_c["x1"]), key="m2d_bg_x1")
                    bg_z0 = c_bg1.number_input("Bg Zmin", value=float(bg_c["z0"]), key="m2d_bg_z0")
                    bg_z1 = c_bg2.number_input("Bg Zmax", value=float(bg_c["z1"]), key="m2d_bg_z1")
                    st.session_state["m21_bg_cache"].update({"x0": bg_x0, "x1": bg_x1, "z0": bg_z0, "z1": bg_z1})

            with st.expander("5. Ground Support (Rock Bolt / Anchor)", expanded=False):
                m2d_sup_en = st.checkbox("Aktifkan Ground Support (Rock Bolt / Soil Nail)", value=False, key="m2d_sup_en")
                m2d_sup_cap, m2d_sup_sp, m2d_sup_len, m2d_sup_ang = 150.0, 2.5, 12.0, 15.0
                if m2d_sup_en:
                    m2d_sup_cap = st.slider("Kapasitas Tarik Baut (kN):", 50.0, 400.0, 150.0, 25.0, key="m2d_sup_cap")
                    m2d_sup_sp = st.slider("Spasi Baut (m):", 1.0, 5.0, 2.5, 0.5, key="m2d_sup_sp")
                    m2d_sup_len = st.slider("Panjang Baut (m):", 4.0, 25.0, 12.0, 1.0, key="m2d_sup_len")
                    m2d_sup_ang = st.slider("Sudut Pasang Baut (°):", 0.0, 45.0, 15.0, 5.0, key="m2d_sup_ang")

            with st.expander("6. Analisis Probabilistik (Monte Carlo PoF)", expanded=False):
                m2d_prob_en = st.checkbox("Hitung Probability of Failure (PoF %)", value=False, key="m2d_prob_en")
                m2d_cov_c, m2d_cov_phi, m2d_nsim = 20.0, 10.0, 300
                if m2d_prob_en:
                    m2d_cov_c = st.slider("Variasi Kohesi CoV c (%):", 5.0, 40.0, 20.0, 5.0, key="m2d_cov_c")
                    m2d_cov_phi = st.slider("Variasi Sudut Geser CoV phi (%):", 2.0, 25.0, 10.0, 2.0, key="m2d_cov_phi")
                    m2d_nsim = st.select_slider("Jumlah Simulasi Monte Carlo:", options=[150, 300, 500, 1000], value=300, key="m2d_nsim")

            slip_mode_2d = st.radio(
                "Metode Penentuan Bidang Gelincir:",
                ["Grid & Radius (+ Kontur FoS)", "Entry & Exit", "Non-Circular / Block Slip (Manual)"],
                key="m2d_slip_mode",
            )

            sx_a = m2d["surface_df"]["X"].values.astype(float)
            sz_a = m2d["surface_df"]["Z"].values.astype(float)
            x_lo, x_hi = float(sx_a.min()), float(sx_a.max())
            z_lo, z_hi = float(sz_a.min()), float(sz_a.max())
            span_x_m = max(10.0, x_hi - x_lo)
            span_z_m = max(5.0, z_hi - z_lo)

            m2d_kw = dict(
                kh=kh_m, tc_depth_m=tc_d, tc_water_pct=tc_w, pt_load_kn_m=pt_load, pt_load_x=pt_x,
                surcharge_kpa=sur_kpa, surcharge_x_range=sur_x,
                support_enabled=m2d_sup_en, bolt_cap_kn=m2d_sup_cap, bolt_spacing_m=m2d_sup_sp,
                bolt_length_m=m2d_sup_len, bolt_angle_deg=m2d_sup_ang,
            )

            gr_res, ee_res, best_m2d = None, None, None
            if slip_mode_2d.startswith("Grid"):
                g_xc = st.slider("Rentang Grid Pusat Xc:", x_lo, x_hi, (x_lo + 0.15 * span_x_m, x_lo + 0.65 * span_x_m), key="m2d_gxc")
                g_zc = st.slider("Rentang Grid Pusat Zc:", z_hi, z_hi + 2.5 * span_z_m, (z_hi + 0.2 * span_z_m, z_hi + 1.4 * span_z_m), key="m2d_gzc")
                g_rr = st.slider("Rentang Radius R (m):", 5.0, 2.5 * span_x_m, (0.5 * span_z_m, 1.8 * span_z_m), key="m2d_grr")
                gr_res = run_manual_grid_radius_search(
                    m2d["surface_df"], m2d["materials_df"], m2d["layers_df"], m2d["water_df"],
                    xc_range=g_xc, zc_range=g_zc, n_grid=6, r_range=g_rr, n_r=5, **m2d_kw,
                )
                best_m2d = gr_res["best"]
            elif slip_mode_2d.startswith("Entry"):
                ee_en = st.slider("Rentang Entry X (Crest):", x_lo, x_hi, (x_lo + 0.55 * span_x_m, x_lo + 0.85 * span_x_m), key="m2d_ee_en")
                ee_ex = st.slider("Rentang Exit X (Toe):", x_lo, x_hi, (x_lo + 0.10 * span_x_m, x_lo + 0.35 * span_x_m), key="m2d_ee_ex")
                ee_res = run_manual_entry_exit_search(
                    m2d["surface_df"], m2d["materials_df"], m2d["layers_df"], m2d["water_df"],
                    entry_x=ee_en, exit_x=ee_ex, n_pts=5, **m2d_kw,
                )
                best_m2d = ee_res["best"]
            else:
                st.markdown("**Titik Patahan Bidang Gelincir Non-Circular (X, Z):**")
                slip_ed = st.data_editor(m2d["manual_slip_df"], num_rows="dynamic", use_container_width=True, key="m2d_slip_ed")
                m2d["manual_slip_df"] = slip_ed.sort_values("X").reset_index(drop=True)
                best_m2d = evaluate_2d_manual_slip(
                    m2d["manual_slip_df"]["X"].values.astype(float),
                    m2d["manual_slip_df"]["Z"].values.astype(float),
                    m2d["surface_df"], m2d["materials_df"], m2d["layers_df"], m2d["water_df"], **m2d_kw,
                )

        with col_vis:
            if best_m2d is not None:
                k_1, k_2, k_3, k_4, k_5 = st.columns(5)
                k_1.metric("Ordinary", f"{best_m2d['sf_ordinary']:.3f}")
                k_2.metric("Bishop", f"{best_m2d['sf_bishop']:.3f}")
                k_3.metric("Janbu", f"{best_m2d['sf_janbu']:.3f}")
                k_4.metric("Spencer", f"{best_m2d['sf_spencer']:.3f}")
                k_5.metric("M-Price", f"{best_m2d['sf_mp']:.3f}")
            else:
                st.warning("Belum ditemukan bidang gelincir valid pada rentang ini. Geser rentang Grid/Entry-Exit atau periksa koordinat Non-Circular.")

            fig_m2d = go.Figure()
            sx_p = m2d["surface_df"]["X"].values.astype(float)
            sz_p = m2d["surface_df"]["Z"].values.astype(float)
            x_p0, x_p1 = float(sx_p.min()), float(sx_p.max())

            # Gambar Poligon Lapisan (Regions)
            mat_col_map = {str(r["Material"]): str(r.get("Color", "#64748b")) for _, r in m2d["materials_df"].iterrows()}
            xs_poly = np.linspace(x_p0, x_p1, 40)
            z_surf_poly = np.interp(xs_poly, sx_p, sz_p)
            z_prev_top = z_surf_poly.copy()
            for _, lr in m2d["layers_df"].iterrows():
                mname = str(lr["Material"])
                zb_l, zb_r = float(lr["Z_Base_Left"]), float(lr["Z_Base_Right"])
                t_p = (xs_poly - x_p0) / max(1.0, x_p1 - x_p0)
                z_bot_poly = np.minimum(z_prev_top, zb_l + t_p * (zb_r - zb_l))
                col_m = mat_col_map.get(mname, "#64748b")
                fig_m2d.add_trace(go.Scatter(
                    x=np.concatenate([xs_poly, xs_poly[::-1]]),
                    y=np.concatenate([z_prev_top, z_bot_poly[::-1]]),
                    fill="toself", fillcolor=col_m, opacity=0.75,
                    line=dict(color=col_m, width=1.2), name=f"Layer: {mname}",
                ))
                z_prev_top = z_bot_poly

            # Garis Permukaan Lereng
            fig_m2d.add_trace(go.Scatter(
                x=sx_p, y=sz_p, mode="lines+markers",
                line=dict(color="#f8fafc", width=3), marker=dict(size=5), name="Permukaan Lereng",
            ))

            # Piezometric Water Line
            if len(m2d["water_df"]) >= 2:
                wdf = m2d["water_df"]
                fig_m2d.add_trace(go.Scatter(
                    x=wdf["X"], y=wdf["Z"], mode="lines",
                    line=dict(color="#38bdf8", width=2.2, dash="dashdot"), name="Muka Air Tanah",
                ))

            # Visualisasi Beban Merata (Surcharge) & Beban Titik (Point Load) di atas lereng
            if sur_kpa > 0.0 and sur_x is not None:
                xs_sur = np.linspace(float(sur_x[0]), float(sur_x[1]), 10)
                zs_sur_base = np.interp(xs_sur, sx_p, sz_p)
                h_bar = max(2.5, min(10.0, 0.05 * sur_kpa))
                zs_sur_top = zs_sur_base + h_bar
                fig_m2d.add_trace(go.Scatter(
                    x=np.concatenate([xs_sur, xs_sur[::-1]]),
                    y=np.concatenate([zs_sur_top, zs_sur_base[::-1]]),
                    fill="toself", fillcolor="rgba(249,115,22,0.42)",
                    line=dict(color="#f97316", width=2),
                    name=f"Surcharge ({sur_kpa:.0f} kPa)",
                ))
                fig_m2d.add_trace(go.Scatter(
                    x=[float(0.5 * (sur_x[0] + sur_x[1]))],
                    y=[float(np.mean(zs_sur_top)) + 2.5],
                    mode="text",
                    text=[f"⬇ {sur_kpa:.0f} kPa"],
                    textfont=dict(color="#fb923c", size=11),
                    showlegend=False,
                ))
            if pt_load > 0.0:
                z_pt_base = float(np.interp(pt_x, sx_p, sz_p))
                fig_m2d.add_trace(go.Scatter(
                    x=[pt_x, pt_x], y=[z_pt_base + 9.0, z_pt_base],
                    mode="lines+markers+text",
                    line=dict(color="#facc15", width=3),
                    marker=dict(size=[4, 10], symbol=["circle", "triangle-down"], color="#facc15"),
                    text=[f"⬇ {pt_load:.0f} kN/m", ""], textposition="top center",
                    textfont=dict(color="#facc15", size=11),
                    name=f"Point Load ({pt_load:.0f} kN/m)",
                ))

            # Grid & Radius FoS Contours
            if gr_res is not None and np.any(~np.isnan(gr_res["fos_grid"])):
                fig_m2d.add_trace(go.Contour(
                    x=gr_res["xcs"], y=gr_res["zcs"], z=gr_res["fos_grid"],
                    colorscale="Jet_r", contours=dict(showlabels=True, labelfont=dict(size=10, color="white")),
                    colorbar=dict(title="FoS Grid", len=0.68, y=0.5, x=1.02), opacity=0.75, name="Kontur FoS",
                ))

            # Entry & Exit secondary arcs
            if ee_res is not None:
                for ti, arc in enumerate(ee_res.get("top_arcs", [])):
                    fig_m2d.add_trace(go.Scatter(
                        x=arc["x_slip"], y=arc["z_slip"], mode="lines",
                        line=dict(color="rgba(251,191,36,0.45)", width=1.3, dash="dot"),
                        name="Kandidat Slip" if ti == 0 else None, showlegend=(ti == 0),
                    ))

            # Critical Slip Surface + Slices
            if best_m2d is not None:
                xs_b, zs_b, zt_b = best_m2d["x_slip"], best_m2d["z_slip"], best_m2d["z_top"]
                fig_m2d.add_trace(go.Scatter(
                    x=np.concatenate([xs_b, xs_b[::-1]]),
                    y=np.concatenate([zt_b, zs_b[::-1]]),
                    fill="toself", fillcolor="rgba(239,68,68,0.28)",
                    line=dict(color="rgba(239,68,68,0)"), name="Massa Longsor",
                ))
                fig_m2d.add_trace(go.Scatter(
                    x=xs_b, y=zs_b, mode="lines",
                    line=dict(color="#ef4444", width=3.5), name=f"Slip Kritis (Bishop={best_m2d['sf_bishop']:.3f})",
                ))
                # Gambar garis batas irisan vertikal tipis
                sl_x, sl_y = [], []
                for k in range(0, len(xs_b), max(1, len(xs_b) // 16)):
                    sl_x.extend([float(xs_b[k]), float(xs_b[k]), None])
                    sl_y.extend([float(zs_b[k]), float(zt_b[k]), None])
                fig_m2d.add_trace(go.Scatter(
                    x=sl_x, y=sl_y, mode="lines", line=dict(color="rgba(255,255,255,0.25)", width=1),
                    showlegend=False,
                ))
                if "xc" in best_m2d and "zc" in best_m2d:
                    fig_m2d.add_trace(go.Scatter(
                        x=[best_m2d["xc"]], y=[best_m2d["zc"]], mode="markers+text",
                        marker=dict(color="#ef4444", size=11, symbol="cross"),
                        text=[f"FoS {best_m2d['sf_bishop']:.3f}"], textposition="top center",
                        name="Pusat Kritis",
                    ))
                if best_m2d.get("bolt_lines"):
                    bx_l, bz_l = [], []
                    for xh, zh, xt, zt in best_m2d["bolt_lines"]:
                        bx_l.extend([xh, xt, None])
                        bz_l.extend([zh, zt, None])
                    fig_m2d.add_trace(go.Scatter(
                        x=bx_l, y=bz_l, mode="lines",
                        line=dict(color="#22d3ee", width=2.5),
                        name="Rock Bolt / Anchor",
                    ))

            bg_draw = st.session_state.get("m21_bg_cache")
            if bg_draw is not None and bg_draw.get("bytes"):
                b64_img = base64.b64encode(bg_draw["bytes"]).decode()
                mime_i = "image/png" if str(bg_draw.get("name", "")).lower().endswith("png") else "image/jpeg"
                fig_m2d.add_layout_image(dict(
                    source=f"data:{mime_i};base64,{b64_img}",
                    xref="x", yref="y", x=bg_draw["x0"], y=bg_draw["z1"],
                    sizex=max(1.0, bg_draw["x1"] - bg_draw["x0"]), sizey=max(1.0, bg_draw["z1"] - bg_draw["z0"]),
                    sizing="stretch", opacity=0.45, layer="below",
                ))

            fig_m2d.update_layout(
                height=560, template="plotly_dark",
                xaxis_title="Jarak X (m)", yaxis_title="Elevasi Z (m)",
                yaxis=dict(scaleanchor="x", scaleratio=1.0),
                legend=dict(
                    orientation="h",
                    yanchor="top", y=-0.18,
                    xanchor="left", x=0.0,
                    bgcolor="rgba(15, 23, 42, 0.75)",
                ),
                margin=dict(l=15, r=85, t=35, b=110),
            )
            st.plotly_chart(fig_m2d, use_container_width=True)

            if m2d_prob_en and best_m2d is not None:
                mc_res = run_manual_probabilistic_mc(
                    best_m2d,
                    m2d["surface_df"], m2d["materials_df"], m2d["layers_df"], m2d["water_df"],
                    cov_c_pct=m2d_cov_c, cov_phi_pct=m2d_cov_phi, n_sim=m2d_nsim, **m2d_kw,
                )
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("PoF (FoS < 1.0)", f"{mc_res['pof_pct']:.1f}%")
                p2.metric("FoS Mean", f"{mc_res['fos_mean']:.3f}")
                p3.metric("FoS P5 (5%)", f"{mc_res['fos_p5']:.3f}")
                p4.metric("Reliability Index", f"{mc_res['ri']:.2f}")
                if len(mc_res["fos_samples"]) > 0:
                    fig_mc = go.Figure(go.Histogram(
                        x=mc_res["fos_samples"], nbinsx=24,
                        marker_color="#38bdf8", opacity=0.85, name="Distribusi FoS",
                    ))
                    fig_mc.add_vline(x=1.0, line_dash="dash", line_color="#ef4444", annotation_text="FoS = 1.0")
                    fig_mc.update_layout(
                        height=220, template="plotly_dark",
                        xaxis_title="FoS (Bishop)", yaxis_title="Frekuensi",
                        margin=dict(l=10, r=10, t=20, b=10), showlegend=False,
                    )
                    st.plotly_chart(fig_mc, use_container_width=True)

            if best_m2d is not None and len(best_m2d["slices_df"]) > 0:
                with st.expander("📋 Detail Irisan (Slices) 2D Manual & Ekspor CSV"):
                    st.dataframe(best_m2d["slices_df"], use_container_width=True, height=210)
                    st.download_button(
                        "📊 Download Slices 2D Manual (.CSV)",
                        data=best_m2d["slices_df"].to_csv(index=False).encode("utf-8"),
                        file_name="Manual_2D_Slices_Modul21.csv", mime="text/csv",
                    )

    _render_tab6_studio_2d()

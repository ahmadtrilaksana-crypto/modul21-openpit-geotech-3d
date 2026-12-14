"""
pit_geotech_sample.py — Built-in Realistic Open Pit DTM & 3D Geotech Block Model Demo
Kompatibel 100% dengan format ekspor Block Model 3D dari Modul 20 (Tahap 1).

Author: Dr. Ir. Ahmad Raymond Trilaksana (ahmad.raymond@trilaksanamining.my.id)
"""

import os
import numpy as np
import pandas as pd


def generate_demo_openpit_data(seed: int = 42) -> dict:
    """
    Menghasilkan DTM Topografi Lereng Open Pit (multi-bench melengkung) +
    Block Model Geoteknik 3D berformat persis ekspor Modul 20:
    XC, YC, ZC, XINC, YINC, ZINC, Litologi, RQD, RMR, GSI, c, phi, density, UCS, E
    """
    rng = np.random.default_rng(seed)

    # Grid koordinat pit (300m x 300m)
    x_min, x_max = 334000.0, 334300.0
    y_min, y_max = 9870000.0, 9870300.0

    # DTM 4m resolution (76 x 76 = 5,776 titik)
    xs_dtm = np.linspace(x_min, x_max, 61)
    ys_dtm = np.linspace(y_min, y_max, 61)
    gx, gy = np.meshgrid(xs_dtm, ys_dtm, indexing="xy")

    # Pusat pit berada di sisi Barat-Selatan (x_min+60, y_min+70) sehingga dinding lereng
    # menghadap ke arah Barat-Daya (~225 deg) dengan kelengkungan realistis + 4 jenjang (bench)
    dx = gx - (x_min + 55.0)
    dy = gy - (y_min + 65.0)
    r = np.sqrt((dx * 0.92) ** 2 + (dy * 1.05) ** 2)

    # Profil lereng berjenjang: pit floor Z=100m (r < 65m), naik 4 bench hingga Z=166m (r > 185m)
    z_floor = 100.0
    z_crest = 166.0
    r_toe = 65.0
    r_crest = 185.0
    t = np.clip((r - r_toe) / (r_crest - r_toe), 0.0, 1.0)

    # 4 bench (stepped slope ~42-48 deg local bench face + berm)
    n_bench = 4.0
    bt = t * n_bench
    b_idx = np.floor(bt)
    b_frac = bt - b_idx
    # 65% face, 35% berm
    local_rise = np.where(b_frac < 0.65, b_frac / 0.65, 1.0)
    z_raw = z_floor + ((b_idx + local_rise) / n_bench) * (z_crest - z_floor)
    z_raw = np.where(t >= 1.0, z_crest, z_raw)
    # Sedikit variasi topografi alami
    z_dtm = z_raw + 0.6 * np.sin((gx - x_min) * 0.04) * np.cos((gy - y_min) * 0.04)

    dtm_df = pd.DataFrame({
        "X": gx.ravel().round(2),
        "Y": gy.ravel().round(2),
        "Z": z_dtm.ravel().round(2),
    })

    # Block Model 3D (XINC=15, YINC=15, ZINC=6 -> 20 x 20 x 14 = 5,600 blok -> dipotong di bawah DTM)
    xinc, yinc, zinc = 15.0, 15.0, 6.0
    bx = np.arange(x_min + xinc / 2.0, x_max, xinc)
    by = np.arange(y_min + yinc / 2.0, y_max, yinc)
    bz = np.arange(88.0, 172.0, zinc)

    mgx, mgy, mgz = np.meshgrid(bx, by, bz, indexing="ij")
    xc = mgx.ravel()
    yc = mgy.ravel()
    zc = mgz.ravel()

    # Hitung jarak radial & elevasi DTM lokal di tiap blok
    bdx = xc - (x_min + 55.0)
    bdy = yc - (y_min + 65.0)
    br = np.sqrt((bdx * 0.92) ** 2 + (bdy * 1.05) ** 2)
    bt_b = np.clip((br - r_toe) / (r_crest - r_toe), 0.0, 1.0)
    b_idx_b = np.floor(bt_b * n_bench)
    b_frac_b = bt_b * n_bench - b_idx_b
    local_rise_b = np.where(b_frac_b < 0.65, b_frac_b / 0.65, 1.0)
    bz_surf = np.where(bt_b >= 1.0, z_crest, z_floor + ((b_idx_b + local_rise_b) / n_bench) * (z_crest - z_floor))

    # Hanya simpan blok yang berada di bawah atau tepat di permukaan DTM (termasuk sedikit buffer atas)
    keep = zc <= (bz_surf + zinc * 0.5)
    xc, yc, zc = xc[keep], yc[keep], zc[keep]
    bz_surf = bz_surf[keep]
    depth_below = np.maximum(0.0, bz_surf - zc)

    # Zona lemah miring (Weak Saprolite / Clay) ke arah SW (~225 deg) yang memicu potensi longsoran realistis
    proj_sw = ((xc - (x_min + 150.0)) * 0.707 + (yc - (y_min + 155.0)) * 0.707)
    weak_band_z = 128.0 + 0.24 * proj_sw

    lith = np.full(len(xc), "Andesit Segar", dtype=object)
    rqd = np.full(len(xc), 82.0)
    rmr = np.full(len(xc), 72.0)
    gsi = np.full(len(xc), 67.0)
    coh = np.full(len(xc), 165.0)      # kPa
    phi = np.full(len(xc), 39.0)       # deg
    dens = np.full(len(xc), 26.2)      # kN/m3
    ucs = np.full(len(xc), 75.0)       # MPa
    emod = np.full(len(xc), 14.5)      # GPa

    # Andesit Lapuk (zona tengah-atas)
    m_lapuk = (depth_below < 26.0) | (zc > 136.0)
    lith[m_lapuk] = "Andesit Lapuk"
    rqd[m_lapuk] = 54.0
    rmr[m_lapuk] = 50.0
    gsi[m_lapuk] = 45.0
    coh[m_lapuk] = 62.0
    phi[m_lapuk] = 30.5
    dens[m_lapuk] = 22.8
    ucs[m_lapuk] = 28.0
    emod[m_lapuk] = 4.8

    # Lapisan lemah Weak Clay / Saprolite miring (daylighting di lereng tengah)
    m_weak = np.abs(zc - weak_band_z) <= 8.5
    lith[m_weak] = "Weak Clay / Saprolite"
    rqd[m_weak] = 22.0
    rmr[m_weak] = 31.0
    gsi[m_weak] = 26.0
    coh[m_weak] = 24.0
    phi[m_weak] = 19.5
    dens[m_weak] = 19.4
    ucs[m_weak] = 6.5
    emod[m_weak] = 0.85

    # Topsoil / Overburden (paling atas dekat crest)
    m_top = (depth_below < 6.5) & (zc > 142.0)
    lith[m_top] = "Topsoil / Overburden"
    rqd[m_top] = 14.0
    rmr[m_top] = 23.0
    gsi[m_top] = 18.0
    coh[m_top] = 18.0
    phi[m_top] = 22.0
    dens[m_top] = 18.2
    ucs[m_top] = 3.0
    emod[m_top] = 0.35

    # Tambahkan noise geologi ringan yang realistis
    rqd = np.clip(rqd + rng.normal(0, 3.0, len(xc)), 5.0, 100.0).round(1)
    rmr = np.clip(rmr + rng.normal(0, 2.0, len(xc)), 10.0, 95.0).round(1)
    gsi = np.clip(rmr - 5.0, 10.0, 90.0).round(1)
    coh = np.clip(coh + rng.normal(0, 1.5, len(xc)), 8.0, 400.0).round(2)
    phi = np.clip(phi + rng.normal(0, 0.8, len(xc)), 12.0, 52.0).round(2)

    bm_df = pd.DataFrame({
        "XC": xc.round(2),
        "YC": yc.round(2),
        "ZC": zc.round(2),
        "XINC": xinc,
        "YINC": yinc,
        "ZINC": zinc,
        "Litologi": lith,
        "RQD": rqd,
        "RMR": rmr,
        "GSI": gsi,
        "c": coh,
        "phi": phi,
        "density": dens.round(2),
        "UCS": ucs.round(2),
        "E": emod.round(3),
    })

    # Default 3D Solid ROI fokus di area lereng kritis (sekitar tengah pit wall)
    default_roi = {
        "x_min": x_min + 70.0,
        "x_max": x_min + 250.0,
        "y_min": y_min + 75.0,
        "y_max": y_min + 255.0,
        "z_min": 94.0,
        "z_max": 170.0,
    }

    return {
        "dtm_df": dtm_df,
        "block_model_df": bm_df,
        "default_roi": default_roi,
    }


from pit_slope_engine import parse_str_lines


def load_integrated_modul20_modul08_data() -> dict:
    """
    Memuat dataset terintegrasi nyata:
    - Block Model Geoteknik 3D dari Modul 20 (Sample_Data_125)
    - String & DTM Desain Jenjang & Ramp Pit 3D dari Modul 08 (Pit_Design_Modul08.str)
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    samp_dir = os.path.join(base_dir, "Sample_Integrated")
    str_path = os.path.join(samp_dir, "Pit_Design_Modul08.str")
    str_df = None
    if os.path.exists(str_path):
        with open(str_path, "rb") as f:
            str_df = parse_str_lines(f.read())
        dtm_df = str_df[["X", "Y", "Z"]].drop_duplicates().reset_index(drop=True)
    else:
        dtm_df = pd.read_csv(os.path.join(samp_dir, "Pit_Design_Modul08_DTM.csv"))
    bm_df = pd.read_csv(os.path.join(samp_dir, "Block_Model_Modul20_125Bor.csv"))
    if float(bm_df["density"].median()) < 5.0:
        bm_df["density"] = (bm_df["density"] * 9.81).round(2)

    # Default ROI difokuskan ke dinding pit sisi Timur-Utara yang memiliki variasi jenjang & zona lemah
    default_roi = {
        "x_min": 334250.0,
        "x_max": 334720.0,
        "y_min": 9722380.0,
        "y_max": 9722740.0,
        "z_min": 785.0,
        "z_max": 860.0,
    }
    return {
        "dtm_df": dtm_df,
        "str_df": str_df,
        "block_model_df": bm_df,
        "default_roi": default_roi,
    }

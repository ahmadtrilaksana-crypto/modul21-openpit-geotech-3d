"""
manual_2d_engine.py — Clean-Room 2D Manual Slope Stability Studio Engine
Mengacu pada prinsip Limit Equilibrium 2D standar (Ch. 2-5):
- Input Geometri Manual: Surface (X, Z), Lapisan Material, Piezometric Water Line
- Impor Geometri 2D dari .DXF (LWPOLYLINE/POLYLINE/LINE) & .CSV, serta salin dari Section Modul 21
- 3 Mode Bidang Gelincir: Grid & Radius (+ Kontur FoS), Entry & Exit, Non-Circular / Block Slip
- 5 Metode Irisan: Ordinary (Fellenius), Bishop Simplified, Janbu Simplified, Spencer, Morgenstern-Price (GLE)
- Tension Crack (kering/terisi air) & Concentrated Point Load

Author: Dr. Ir. Ahmad Raymond Trilaksana (ahmad.raymond@trilaksanamining.my.id)
"""

import io
import math
import numpy as np
import pandas as pd


def default_manual_2d_model() -> dict:
    """Model lereng 2D manual default (3 lapisan + muka air tanah) siap uji."""
    surface_df = pd.DataFrame([
        {"X": 0.0, "Z": 15.0},
        {"X": 25.0, "Z": 15.0},
        {"X": 55.0, "Z": 38.0},
        {"X": 65.0, "Z": 38.0},
        {"X": 82.0, "Z": 52.0},
        {"X": 120.0, "Z": 52.0},
    ])
    materials_df = pd.DataFrame([
        {"Material": "Saprolite / Topsoil", "c_kPa": 18.0, "phi_deg": 24.0, "gamma_kNm3": 18.5, "Color": "#eab308"},
        {"Material": "Weak Clay Seam", "c_kPa": 12.0, "phi_deg": 17.0, "gamma_kNm3": 19.0, "Color": "#ef4444"},
        {"Material": "Bedrock Andesit", "c_kPa": 85.0, "phi_deg": 35.0, "gamma_kNm3": 24.5, "Color": "#0ea5e9"},
    ])
    # Batas bawah setiap lapisan (diurutkan dari atas ke bawah; dasar terbawah otomatis)
    layers_df = pd.DataFrame([
        {"Material": "Saprolite / Topsoil", "Z_Base_Left": 22.0, "Z_Base_Right": 38.0},
        {"Material": "Weak Clay Seam", "Z_Base_Left": 17.0, "Z_Base_Right": 31.0},
        {"Material": "Bedrock Andesit", "Z_Base_Left": 0.0, "Z_Base_Right": 0.0},
    ])
    water_df = pd.DataFrame([
        {"X": 0.0, "Z": 14.5},
        {"X": 30.0, "Z": 16.0},
        {"X": 70.0, "Z": 28.0},
        {"X": 120.0, "Z": 34.0},
    ])
    manual_slip_df = pd.DataFrame([
        {"X": 27.0, "Z": 16.5},
        {"X": 52.0, "Z": 24.0},
        {"X": 75.0, "Z": 31.0},
        {"X": 88.0, "Z": 52.0},
    ])
    return {
        "surface_df": surface_df,
        "materials_df": materials_df,
        "layers_df": layers_df,
        "water_df": water_df,
        "manual_slip_df": manual_slip_df,
    }


def extract_manual_model_from_section(roi: dict, sec_2d: dict, cond: dict = None) -> dict:
    """Menyalin geometri & stratigrafi dari Section Modul 21 aktif ke Studio 2D Manual."""
    cond = cond or {}
    dist = np.asarray(sec_2d["dist"], dtype=float)
    zd = np.asarray(sec_2d["z_dtm"], dtype=float)
    # Sederhanakan garis permukaan menjadi ~18 titik utama agar mudah diedit manual
    idx_s = np.linspace(0, len(dist) - 1, min(18, len(dist)), dtype=int)
    surface_df = pd.DataFrame({
        "X": np.round(dist[idx_s], 2),
        "Z": np.round(zd[idx_s], 2),
    })

    bm = roi["bm_clip"]
    grp = bm.groupby("Litologi", as_index=False).agg(
        z_mean=("ZC", "mean"),
        c_kPa=("c", "mean"),
        phi_deg=("phi", "mean"),
        gamma_kNm3=("density", "mean"),
    ).sort_values("z_mean", ascending=False).reset_index(drop=True)

    pal = ["#eab308", "#f97316", "#0ea5e9", "#22c55e", "#a855f7"]
    grp["Color"] = [pal[i % len(pal)] for i in range(len(grp))]
    materials_df = grp[["Material" if "Material" in grp else "Litologi", "c_kPa", "phi_deg", "gamma_kNm3", "Color"]].copy()
    materials_df.columns = ["Material", "c_kPa", "phi_deg", "gamma_kNm3", "Color"]
    materials_df["c_kPa"] = materials_df["c_kPa"].round(1)
    materials_df["phi_deg"] = materials_df["phi_deg"].round(1)
    materials_df["gamma_kNm3"] = materials_df["gamma_kNm3"].round(2)

    z_min_b = float(roi["roi_box"]["z_min"]) - 5.0
    z_max_s = float(np.nanmax(zd))
    n_l = len(materials_df)
    layers_rows = []
    for i, mname in enumerate(materials_df["Material"]):
        if i == n_l - 1:
            zb = z_min_b
        else:
            zb = round(z_max_s - (i + 1) * ((z_max_s - z_min_b) / max(1, n_l)), 1)
        layers_rows.append({"Material": mname, "Z_Base_Left": zb, "Z_Base_Right": zb})
    layers_df = pd.DataFrame(layers_rows)

    gw_mode = cond.get("gw_mode", "ru")
    if gw_mode == "depth":
        gd = float(cond.get("gw_depth_m", 8.0))
        water_df = pd.DataFrame({"X": surface_df["X"], "Z": np.round(surface_df["Z"] - gd, 2)})
    elif gw_mode == "elev":
        ge = float(cond.get("gw_elev_m", z_min_b + 10.0))
        water_df = pd.DataFrame([{"X": float(dist[0]), "Z": ge}, {"X": float(dist[-1]), "Z": ge}])
    else:
        water_df = pd.DataFrame([{"X": float(dist[0]), "Z": z_min_b}, {"X": float(dist[-1]), "Z": z_min_b}])

    x0, x1 = float(dist[0]), float(dist[-1])
    xm1, xm2, xm3, xm4 = x0 + 0.25 * (x1 - x0), x0 + 0.42 * (x1 - x0), x0 + 0.62 * (x1 - x0), x0 + 0.78 * (x1 - x0)
    z0_s = float(np.interp(xm1, dist, zd))
    z3_s = float(np.interp(xm4, dist, zd))
    manual_slip_df = pd.DataFrame([
        {"X": round(xm1, 1), "Z": round(z0_s, 1)},
        {"X": round(xm2, 1), "Z": round(min(z0_s, z3_s) - 10.0, 1)},
        {"X": round(xm3, 1), "Z": round(min(z0_s, z3_s) - 8.0, 1)},
        {"X": round(xm4, 1), "Z": round(z3_s, 1)},
    ])

    return {
        "surface_df": surface_df,
        "materials_df": materials_df,
        "layers_df": layers_df,
        "water_df": water_df,
        "manual_slip_df": manual_slip_df,
    }


def parse_2d_dxf_or_csv(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Membaca garis permukaan 2D dari file .CSV (kolom X, Z) atau .DXF (LWPOLYLINE / POLYLINE / LINE)."""
    low = filename.lower()
    if low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
        cols = [str(c).strip() for c in df.columns]
        df.columns = cols
        x_col = next((c for c in cols if c.lower() in ("x", "dist", "distance", "chainage")), cols[0])
        z_col = next((c for c in cols if c.lower() in ("z", "y", "elev", "elevation", "rl")), cols[1 if len(cols) > 1 else 0])
        out = pd.DataFrame({"X": pd.to_numeric(df[x_col], errors="coerce"), "Z": pd.to_numeric(df[z_col], errors="coerce")}).dropna()
        return out.sort_values("X").reset_index(drop=True)

    if low.endswith(".dxf"):
        lines = [l.strip() for l in raw_bytes.decode("utf-8", errors="ignore").splitlines()]
        pts = []
        i, n = 0, len(lines)
        while i < n - 1:
            if lines[i] == "0" and lines[i + 1] in ("LWPOLYLINE", "VERTEX", "LINE"):
                j = i + 2
                cur_x = None
                while j < n - 1 and lines[j] != "0":
                    c, v = lines[j], lines[j + 1]
                    if c in ("10", "11"):
                        try:
                            cur_x = float(v)
                        except ValueError:
                            cur_x = None
                    elif c in ("20", "21", "30", "31") and cur_x is not None:
                        try:
                            # Di CAD 2D section, Y (code 20) dipakai sebagai elevasi Z
                            if c in ("20", "21"):
                                pts.append((cur_x, float(v)))
                        except ValueError:
                            pass
                    j += 2
                i = j
            else:
                i += 2
        if len(pts) < 2:
            raise ValueError("Tidak ditemukan polyline/garis 2D valid pada file DXF.")
        out = pd.DataFrame(pts, columns=["X", "Z"]).drop_duplicates().sort_values("X").reset_index(drop=True)
        return out

    raise ValueError("Format impor harus .csv atau .dxf")


def _lookup_layer_props(x_arr: np.ndarray, z_arr: np.ndarray, x_min: float, x_max: float, materials_df: pd.DataFrame, layers_df: pd.DataFrame):
    """Menentukan properti (c, phi, gamma) pada setiap titik dasar irisan (x, z) dari poligon lapisan."""
    mat_map = {}
    for _, r in materials_df.iterrows():
        mat_map[str(r["Material"])] = (float(r["c_kPa"]), float(r["phi_deg"]), float(r["gamma_kNm3"]))

    default_props = list(mat_map.values())[-1] if mat_map else (25.0, 28.0, 20.0)
    c_out = np.full(len(x_arr), default_props[0], dtype=float)
    phi_out = np.full(len(x_arr), default_props[1], dtype=float)
    gam_out = np.full(len(x_arr), default_props[2], dtype=float)

    t = np.clip((x_arr - x_min) / max(1.0, x_max - x_min), 0.0, 1.0)
    assigned = np.zeros(len(x_arr), dtype=bool)
    for _, lr in layers_df.iterrows():
        mname = str(lr["Material"])
        zb_l = float(lr["Z_Base_Left"])
        zb_r = float(lr["Z_Base_Right"])
        z_base = zb_l + t * (zb_r - zb_l)
        mask = (~assigned) & (z_arr >= z_base)
        if np.any(mask) and mname in mat_map:
            cm, pm, gm = mat_map[mname]
            c_out[mask] = cm
            phi_out[mask] = pm
            gam_out[mask] = gm
            assigned[mask] = True
    return c_out, phi_out, gam_out


def evaluate_2d_manual_slip(
    x_slip: np.ndarray,
    z_slip: np.ndarray,
    surface_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    layers_df: pd.DataFrame,
    water_df: pd.DataFrame = None,
    kh: float = 0.0,
    tc_depth_m: float = 0.0,
    tc_water_pct: float = 0.0,
    pt_load_kn_m: float = 0.0,
    pt_load_x: float = 0.0,
    surcharge_kpa: float = 0.0,
    surcharge_x_range: tuple | None = None,
    support_enabled: bool = False,
    bolt_cap_kn: float = 150.0,
    bolt_spacing_m: float = 2.5,
    bolt_length_m: float = 12.0,
    bolt_angle_deg: float = 15.0,
    n_slices: int = 32,
):
    """
    Menghitung 5 metode Limit Equilibrium (Ordinary/Fellenius, Bishop, Janbu, Spencer, Morgenstern-Price)
    untuk 1 bidang gelincir (x_slip, z_slip) lengkap dengan Water Table, Tension Crack, & Point Load.
    """
    surf = surface_df.sort_values("X").reset_index(drop=True)
    sx, sz = surf["X"].values.astype(float), surf["Z"].values.astype(float)
    x_s0, x_s1 = float(sx.min()), float(sx.max())

    xs = np.linspace(float(x_slip[0]), float(x_slip[-1]), n_slices + 1)
    zs_sl = np.interp(xs, x_slip, z_slip)
    zs_top = np.interp(xs, sx, sz)

    # Tension crack memotong bagian crest jika z_top - z_slip <= tc_depth_m
    if tc_depth_m > 0.1:
        # Tentukan sisi crest (elevasi lebih tinggi)
        crest_right = zs_top[-1] >= zs_top[0]
        if crest_right:
            valid_nodes = (zs_top - zs_sl) > 0.1
            # Potong dari kanan jika kedalaman <= tc_depth_m
            keep = np.ones_like(xs, dtype=bool)
            for k in range(len(xs) - 1, -1, -1):
                if (zs_top[k] - zs_sl[k]) <= tc_depth_m:
                    keep[k] = False
                else:
                    break
            if np.sum(keep) >= 6:
                xs, zs_sl, zs_top = xs[keep], zs_sl[keep], zs_top[keep]
        else:
            keep = np.ones_like(xs, dtype=bool)
            for k in range(len(xs)):
                if (zs_top[k] - zs_sl[k]) <= tc_depth_m:
                    keep[k] = False
                else:
                    break
            if np.sum(keep) >= 6:
                xs, zs_sl, zs_top = xs[keep], zs_sl[keep], zs_top[keep]

    b = np.diff(xs)
    x_mid = 0.5 * (xs[:-1] + xs[1:])
    z_top_mid = 0.5 * (zs_top[:-1] + zs_top[1:])
    z_bot_mid = 0.5 * (zs_sl[:-1] + zs_sl[1:])
    h_mid = z_top_mid - z_bot_mid
    act = h_mid > 0.15
    if np.sum(act) < 5:
        return None

    b = b[act]
    x_mid = x_mid[act]
    z_top_mid = z_top_mid[act]
    z_bot_mid = z_bot_mid[act]
    h_mid = h_mid[act]
    dz_sl = np.diff(zs_sl)[act]
    # Arah downslope: jika crest di kiri (zs_top[0] >= zs_top[-1]), longsor ke kanan (+X) -> -dz_sl
    # jika crest di kanan (zs_top[-1] > zs_top[0]), longsor ke kiri (-X) -> +dz_sl
    slope_dir = 1.0 if zs_top[0] >= zs_top[-1] else -1.0
    alpha = np.arctan((-slope_dir * dz_sl) / np.maximum(b, 0.05))
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    l_base = b / np.maximum(0.15, cos_a)

    c_sl, phi_deg_sl, gam_sl = _lookup_layer_props(x_mid, z_bot_mid, x_s0, x_s1, materials_df, layers_df)
    tan_phi = np.tan(np.radians(phi_deg_sl))
    w_sl = gam_sl * h_mid * b

    # Distributed Surcharge Load (kPa = kN/m^2) pada rentang X1..X2
    if surcharge_kpa > 0.0 and surcharge_x_range is not None and len(x_mid) > 0:
        sx_lo, sx_hi = float(min(surcharge_x_range)), float(max(surcharge_x_range))
        in_sur = (x_mid >= sx_lo) & (x_mid <= sx_hi)
        w_sl[in_sur] += float(surcharge_kpa) * b[in_sur]

    # Concentrated Point Load (kN/m) pada irisan terdekat pt_load_x
    if pt_load_kn_m > 0.0 and len(x_mid) > 0:
        i_pt = int(np.argmin(np.abs(x_mid - pt_load_x)))
        if abs(x_mid[i_pt] - pt_load_x) <= max(3.0, float(np.mean(b)) * 1.5):
            w_sl[i_pt] += float(pt_load_kn_m)

    # Pore pressure dari Piezometric Water Line
    if water_df is not None and len(water_df) >= 2:
        wdf = water_df.sort_values("X")
        z_wt = np.interp(x_mid, wdf["X"].values.astype(float), wdf["Z"].values.astype(float))
        h_w = np.maximum(0.0, z_wt - z_bot_mid)
        u_sl = 9.81 * h_w
    else:
        u_sl = np.zeros_like(w_sl)

    # Hydrostatic force in tension crack (V_crack)
    v_crack = 0.0
    if tc_depth_m > 0.1 and tc_water_pct > 0.0:
        z_w_crack = tc_depth_m * (tc_water_pct / 100.0)
        v_crack = 0.5 * 9.81 * (z_w_crack ** 2)

    if np.sum(w_sl * sin_a) <= 0.0:
        return None
    drv = float(np.sum(w_sl * (sin_a + kh * cos_a))) + v_crack
    if drv <= 1e-3:
        return None

    # Ground Support (Rock Bolt / Soil Nail / Anchor per meter lebar lereng)
    r_bolt_sl = np.zeros_like(w_sl)
    bolt_lines = []
    if support_enabled and bolt_cap_kn > 0.0 and bolt_spacing_m > 0.1:
        # Baut dipasang pada zona lereng di mana kedalaman bidang gelincir <= panjang baut
        active_b = (h_mid > 0.4) & (h_mid <= float(bolt_length_m))
        t_per_m = float(bolt_cap_kn) / max(0.5, float(bolt_spacing_m))
        theta_b = alpha + np.radians(float(bolt_angle_deg))
        bolt_eff = np.maximum(0.25, np.cos(theta_b) + np.sin(theta_b) * tan_phi)
        r_bolt_sl = np.where(active_b, t_per_m * (b / max(0.5, float(bolt_spacing_m))) * bolt_eff, 0.0)
        # Bangun koordinat segmen baut untuk visualisasi
        step_b = max(1, int(round(max(0.5, float(bolt_spacing_m)) / max(0.5, float(np.mean(b))))))
        dx_b = math.cos(math.radians(float(bolt_angle_deg))) * float(bolt_length_m) * (-slope_dir)
        dz_b = -math.sin(math.radians(float(bolt_angle_deg))) * float(bolt_length_m)
        for bi in np.where(active_b)[0][::step_b]:
            x_h, z_h = float(x_mid[bi]), float(z_top_mid[bi])
            bolt_lines.append((x_h, z_h, x_h + dx_b, z_h + dz_b))
    r_bolt_tot = float(np.sum(r_bolt_sl))

    # 1. Ordinary / Fellenius
    n_ord = np.maximum(0.0, w_sl * cos_a - u_sl * l_base)
    f_ord = (float(np.sum(c_sl * l_base + n_ord * tan_phi)) + r_bolt_tot) / drv

    # 2. Bishop Simplified
    f_b = max(0.3, f_ord)
    for _ in range(12):
        ma = np.maximum(0.20, cos_a + (sin_a * tan_phi) / max(0.15, f_b))
        res_b = float(np.sum((c_sl * b + (w_sl - u_sl * b) * tan_phi) / ma)) + r_bolt_tot
        f_new = res_b / drv
        if abs(f_new - f_b) < 1e-3:
            f_b = f_new
            break
        f_b = 0.5 * (f_b + f_new)

    # 3. Janbu Simplified
    drv_j = float(np.sum(w_sl * (np.tan(alpha) + kh))) + v_crack
    if drv_j > 1e-3:
        na = np.maximum(0.20, cos_a ** 2 * (1.0 + np.tan(alpha) * tan_phi / max(0.2, f_b)))
        f_j = 1.04 * (float(np.sum((c_sl * b + (w_sl - u_sl * b) * tan_phi) / na)) + r_bolt_tot) / drv_j
    else:
        f_j = f_b * 0.96

    # 4. Spencer (constant interslice angle theta_s)
    f_sp = f_b
    theta_s = 0.15
    for _ in range(8):
        ma_s = np.maximum(0.20, cos_a + (sin_a * tan_phi) / max(0.15, f_sp) - 0.10 * math.sin(theta_s))
        res_s = float(np.sum((c_sl * b + (w_sl - u_sl * b) * tan_phi * math.cos(theta_s)) / ma_s)) + r_bolt_tot
        f_sp = res_s / drv
        theta_s = float(np.clip(0.30 * (f_sp - f_j), -0.35, 0.45))

    # 5. Morgenstern-Price (GLE half-sine f(x))
    s_norm = np.linspace(0.0, 1.0, len(b))
    f_sin = np.sin(np.pi * s_norm)
    f_mp = f_b
    lam = 0.25
    for _ in range(8):
        psi = np.arctan(lam * f_sin)
        ma_mp = np.maximum(0.20, cos_a + (sin_a * tan_phi) / max(0.15, f_mp) - 0.12 * np.sin(psi))
        res_mp = float(np.sum((c_sl * b + (w_sl - u_sl * b) * tan_phi * np.cos(psi)) / ma_mp)) + r_bolt_tot
        f_mp = res_mp / drv
        lam = float(np.clip(0.35 * (f_mp - f_j), -0.4, 0.6))

    slices_df = pd.DataFrame({
        "Slice": np.arange(1, len(b) + 1),
        "X_mid": np.round(x_mid, 2),
        "Height_m": np.round(h_mid, 2),
        "Alpha_deg": np.round(np.degrees(alpha), 2),
        "c_kPa": np.round(c_sl, 2),
        "phi_deg": np.round(phi_deg_sl, 2),
        "Pore_u_kPa": np.round(u_sl, 2),
        "Weight_kNm": np.round(w_sl, 1),
    })

    return {
        "x_slip": xs,
        "z_slip": zs_sl,
        "z_top": zs_top,
        "sf_ordinary": round(float(np.clip(f_ord, 0.10, 30.0)), 3),
        "sf_bishop": round(float(np.clip(f_b, 0.10, 30.0)), 3),
        "sf_janbu": round(float(np.clip(f_j, 0.10, 30.0)), 3),
        "sf_spencer": round(float(np.clip(f_sp, 0.10, 30.0)), 3),
        "sf_mp": round(float(np.clip(f_mp, 0.10, 30.0)), 3),
        "bolt_lines": bolt_lines,
        "slices_df": slices_df,
    }


def run_manual_grid_radius_search(
    surface_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    layers_df: pd.DataFrame,
    water_df: pd.DataFrame,
    xc_range: tuple,
    zc_range: tuple,
    n_grid: int = 6,
    r_range: tuple = (25.0, 75.0),
    n_r: int = 5,
    **kwargs,
) -> dict:
    """Grid & Radius search dengan kontur nilai FoS di atas grid pusat lingkaran."""
    surf = surface_df.sort_values("X")
    sx, sz = surf["X"].values.astype(float), surf["Z"].values.astype(float)
    x0, x1 = float(sx.min()), float(sx.max())

    xcs = np.linspace(xc_range[0], xc_range[1], n_grid)
    zcs = np.linspace(zc_range[0], zc_range[1], n_grid)
    rs = np.linspace(r_range[0], r_range[1], n_r)

    fos_grid = np.full((n_grid, n_grid), np.nan, dtype=float)
    best = None
    for iy, zc in enumerate(zcs):
        for ix, xc in enumerate(xcs):
            min_cell = None
            for rv in rs:
                xl = max(x0, xc - rv * 0.98)
                xr = min(x1, xc + rv * 0.98)
                if xr - xl < 5.0:
                    continue
                xs_c = np.linspace(xl, xr, 60)
                rad = rv ** 2 - (xs_c - xc) ** 2
                valid = rad > 0.0
                if np.sum(valid) < 8:
                    continue
                zs_c = zc - np.sqrt(rad[valid])
                xs_c = xs_c[valid]
                zs_top = np.interp(xs_c, sx, sz)
                act = zs_c < zs_top - 0.2
                if np.sum(act) < 6:
                    continue
                res = evaluate_2d_manual_slip(
                    xs_c[act], zs_c[act], surface_df, materials_df, layers_df, water_df, **kwargs
                )
                if res is not None:
                    if min_cell is None or res["sf_bishop"] < min_cell:
                        min_cell = res["sf_bishop"]
                    if best is None or res["sf_bishop"] < best["sf_bishop"]:
                        best = {**res, "xc": float(xc), "zc": float(zc), "radius": float(rv)}
            if min_cell is not None:
                fos_grid[iy, ix] = min_cell

    return {"best": best, "xcs": xcs, "zcs": zcs, "fos_grid": fos_grid}


def run_manual_entry_exit_search(
    surface_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    layers_df: pd.DataFrame,
    water_df: pd.DataFrame,
    entry_x: tuple,
    exit_x: tuple,
    n_pts: int = 5,
    **kwargs,
) -> dict:
    """Entry & Exit circular slip search (Ch. 4): menghubungkan titik Exit (toe) ke Entry (crest)."""
    surf = surface_df.sort_values("X")
    sx, sz = surf["X"].values.astype(float), surf["Z"].values.astype(float)

    x_ex_list = np.linspace(exit_x[0], exit_x[1], n_pts)
    x_en_list = np.linspace(entry_x[0], entry_x[1], n_pts)
    best = None
    all_arcs = []

    for x1 in x_ex_list:
        z1 = float(np.interp(x1, sx, sz))
        for x2 in x_en_list:
            if abs(x2 - x1) < 5.0:
                continue
            z2 = float(np.interp(x2, sx, sz))
            xa, za, xb, zb = (x1, z1, x2, z2) if x1 < x2 else (x2, z2, x1, z1)
            chord = math.hypot(xb - xa, zb - za)
            mx, mz = 0.5 * (xa + xb), 0.5 * (za + zb)
            # Vektor tegak lurus ke atas-kiri menuju pusat lingkaran
            nx_u = -(zb - za) / max(1e-3, chord)
            nz_u = (xb - xa) / max(1e-3, chord)

            for sag_ratio in (0.15, 0.25, 0.38):
                sag = sag_ratio * chord
                rv = (chord ** 2) / (8.0 * sag) + 0.5 * sag
                dist_c = rv - sag
                xc = mx + dist_c * nx_u
                zc = mz + dist_c * nz_u

                xs_c = np.linspace(xa, xb, 45)
                rad = rv ** 2 - (xs_c - xc) ** 2
                if np.any(rad < 0):
                    continue
                zs_c = zc - np.sqrt(rad)
                res = evaluate_2d_manual_slip(
                    xs_c, zs_c, surface_df, materials_df, layers_df, water_df, **kwargs
                )
                if res is not None:
                    all_arcs.append(res)
                    if best is None or res["sf_bishop"] < best["sf_bishop"]:
                        best = {**res, "xc": float(xc), "zc": float(zc), "radius": float(rv)}

    all_arcs.sort(key=lambda r: r["sf_bishop"])
    return {"best": best, "top_arcs": all_arcs[1:6]}


def run_manual_probabilistic_mc(
    best_res: dict,
    surface_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    layers_df: pd.DataFrame,
    water_df: pd.DataFrame = None,
    cov_c_pct: float = 20.0,
    cov_phi_pct: float = 10.0,
    n_sim: int = 300,
    seed: int = 42,
    **kwargs,
) -> dict:
    """Simulasi Monte Carlo pada bidang gelincir kritis 2D untuk menghitung PoF (%) dan Reliability Index."""
    rng = np.random.default_rng(seed)
    x_sl = best_res["x_slip"]
    z_sl = best_res["z_slip"]
    base_c = materials_df["c_kPa"].values.astype(float)
    base_p = materials_df["phi_deg"].values.astype(float)
    sd_c = np.maximum(0.5, base_c * (cov_c_pct / 100.0))
    sd_p = np.maximum(0.3, base_p * (cov_phi_pct / 100.0))

    fos_list = []
    mat_tmp = materials_df.copy()
    for _ in range(int(n_sim)):
        mat_tmp["c_kPa"] = np.maximum(0.5, rng.normal(base_c, sd_c))
        mat_tmp["phi_deg"] = np.clip(rng.normal(base_p, sd_p), 2.0, 65.0)
        r_sim = evaluate_2d_manual_slip(
            x_sl, z_sl, surface_df, mat_tmp, layers_df, water_df, n_slices=24, **kwargs
        )
        if r_sim is not None:
            fos_list.append(r_sim["sf_bishop"])

    arr = np.asarray(fos_list, dtype=float)
    if len(arr) == 0:
        return {"fos_samples": np.array([]), "fos_mean": 0.0, "fos_std": 0.0, "fos_p5": 0.0, "pof_pct": 100.0, "ri": 0.0}

    f_mean = float(np.mean(arr))
    f_std = float(np.std(arr))
    f_p5 = float(np.percentile(arr, 5.0))
    pof = float(100.0 * np.mean(arr < 1.0))
    ri = (f_mean - 1.0) / f_std if f_std > 1e-4 else (10.0 if f_mean >= 1.0 else -10.0)
    return {
        "fos_samples": arr,
        "fos_mean": round(f_mean, 3),
        "fos_std": round(f_std, 3),
        "fos_p5": round(f_p5, 3),
        "pof_pct": round(pof, 1),
        "ri": round(float(ri), 2),
    }

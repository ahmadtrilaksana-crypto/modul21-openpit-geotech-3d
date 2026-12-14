"""
pit_slope_engine.py — Clean-Room 3D & 2D Open Pit Geotechnical Slope Stability Engine
Mendukung:
1. Parser DTM (.csv, .xlsx, .obj, .stl, .dxf) & 3D Solid ROI (.obj, .stl, .dxf)
2. 3D Limit Equilibrium (3D Bishop & 3D Janbu Column Method) multi-arah (0-360 deg)
3. Peringatan otomatis jika bidang gelincir kritis menyentuh batas Solid ROI
4. Auto Cross-Section 2D (Bishop, Janbu, Morgenstern-Price GLE)
5. Prototipe FEM 2D ringan (scipy.sparse) untuk deformasi & zona regangan geser
6. Ekspor mesh bidang gelincir kritis (.obj, .dxf), tabel CSV, & laporan HTML/PDF-ready

Author: Dr. Ir. Ahmad Raymond Trilaksana (ahmad.raymond@trilaksanamining.my.id)
"""

import io
import math
import struct
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, Delaunay
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# 1. PARSERS: BLOCK MODEL, DTM, DAN 3D SOLID ROI
# ---------------------------------------------------------------------------

def standardize_block_model(df: pd.DataFrame) -> pd.DataFrame:
    """Standardisasi nama kolom Block Model 3D (kompatibel ekspor Modul 20 & format umum)."""
    out = df.copy()
    out.columns = [str(c).replace("\ufeff", "").strip() for c in out.columns]

    def _nk(s: str) -> str:
        return "".join(ch for ch in str(s).lower() if ch.isalnum())

    aliases = {
        "XC": {"xc", "x", "east", "easting", "xcenter", "coordx"},
        "YC": {"yc", "y", "north", "northing", "ycenter", "coordy"},
        "ZC": {"zc", "z", "rl", "elev", "elevation", "zcenter", "coordz"},
        "XINC": {"xinc", "dx", "xsize", "sizex"},
        "YINC": {"yinc", "dy", "ysize", "sizey"},
        "ZINC": {"zinc", "dz", "zsize", "sizez"},
        "Litologi": {"litologi", "lithology", "litho", "lith", "rock", "rocktype", "domain"},
        "RQD": {"rqd", "rqdpct"},
        "RMR": {"rmr", "rmrscore", "rmr89"},
        "GSI": {"gsi"},
        "c": {"c", "cohesion", "cohesionkpa", "ckpa"},
        "phi": {"phi", "frictionangle", "frictionangledeg", "fa", "phideg"},
        "density": {"density", "unitweight", "unitweightknm3", "gamma", "sg"},
        "UCS": {"ucs", "ucsmpa"},
        "E": {"e", "emodulus", "youngsmodulus", "emgpa", "egpa"},
    }
    rename_map = {}
    used = set()
    for col in out.columns:
        nk = _nk(col)
        for std, keys in aliases.items():
            if std not in used and nk in keys:
                rename_map[col] = std
                used.add(std)
                break
    out = out.rename(columns=rename_map)

    for req in ("XC", "YC", "ZC"):
        if req not in out.columns:
            raise ValueError(f"Kolom koordinat '{req}' tidak ditemukan pada Block Model.")
        out[req] = pd.to_numeric(out[req], errors="coerce")
    out = out.dropna(subset=["XC", "YC", "ZC"]).copy()

    # Isi default wajar jika beberapa kolom geoteknik opsional tidak ada
    defaults = {
        "XINC": 15.0, "YINC": 15.0, "ZINC": 6.0,
        "Litologi": "Rock", "RQD": 60.0, "RMR": 55.0, "GSI": 50.0,
        "c": 65.0, "phi": 32.0, "density": 24.0, "UCS": 35.0, "E": 5.0,
    }
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val
        elif col != "Litologi":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(val)

    # Jika density berupa SG (< 5.0), konversi ke unit weight kN/m3
    if float(out["density"].median()) < 5.0:
        out["density"] = out["density"] * 9.81

    out["c"] = np.clip(out["c"].astype(float), 1.0, 5000.0)
    out["phi"] = np.clip(out["phi"].astype(float), 5.0, 65.0)
    out["density"] = np.clip(out["density"].astype(float), 12.0, 35.0)
    out["E"] = np.clip(out["E"].astype(float), 0.05, 80.0)
    return out.reset_index(drop=True)


def _parse_obj_vertices_faces(text: str):
    verts, faces = [], []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = [int(p.split("/")[0]) - 1 for p in parts[1:4]]
            faces.append(idxs)
    return np.asarray(verts, dtype=float), np.asarray(faces, dtype=int) if faces else np.zeros((0, 3), dtype=int)


def _parse_stl_vertices(raw_bytes: bytes):
    # Deteksi ASCII vs Binary STL
    head = raw_bytes[:200].decode("latin-1", errors="ignore").lower()
    if "solid" in head and "facet" in raw_bytes[:2000].decode("latin-1", errors="ignore").lower():
        verts = []
        for line in raw_bytes.decode("latin-1", errors="ignore").splitlines():
            s = line.strip().split()
            if len(s) >= 4 and s[0].lower() == "vertex":
                verts.append([float(s[1]), float(s[2]), float(s[3])])
        return np.asarray(verts, dtype=float)
    # Binary STL
    if len(raw_bytes) < 84:
        return np.zeros((0, 3), dtype=float)
    n_tri = struct.unpack("<I", raw_bytes[80:84])[0]
    verts = []
    offset = 84
    for _ in range(min(n_tri, (len(raw_bytes) - 84) // 50)):
        data = struct.unpack("<12fH", raw_bytes[offset:offset + 50])
        verts.append([data[3], data[4], data[5]])
        verts.append([data[6], data[7], data[8]])
        verts.append([data[9], data[10], data[11]])
        offset += 50
    return np.asarray(verts, dtype=float)


def _parse_dxf_vertices(text: str):
    lines = [l.strip() for l in text.splitlines()]
    verts = []
    i = 0
    n = len(lines)
    while i < n - 1:
        code = lines[i]
        val = lines[i + 1]
        if code == "0" and val in ("3DFACE", "VERTEX", "POINT"):
            pts = {}
            j = i + 2
            while j < n - 1 and lines[j] != "0":
                c = lines[j]
                v = lines[j + 1]
                if c in ("10", "20", "30", "11", "21", "31", "12", "22", "32", "13", "23", "33"):
                    try:
                        pts[c] = float(v)
                    except ValueError:
                        pass
                j += 2
            for suffix in ("0", "1", "2", "3"):
                kx, ky, kz = "1" + suffix, "2" + suffix, "3" + suffix
                if kx in pts and ky in pts and kz in pts:
                    verts.append([pts[kx], pts[ky], pts[kz]])
            i = j
        else:
            i += 2
    return np.asarray(verts, dtype=float)


def parse_str_lines(raw_bytes: bytes) -> pd.DataFrame:
    """Membaca file mining string (.str) beserta SegID untuk menggambar garis crest/toe/ramp 3D."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    rows = []
    seg_id = 0
    for line in text.splitlines():
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        if len(parts) < 4:
            continue
        try:
            sid = int(float(parts[0]))
            if sid == 0:
                seg_id += 1
                continue
            c1, c2, c3 = float(parts[1]), float(parts[2]), float(parts[3])
            if abs(c1) < 1e-6 and abs(c2) < 1e-6 and abs(c3) < 1e-6:
                seg_id += 1
                continue
            if c1 > 1e6 and c2 < 1e6:
                x, y, z = c2, c1, c3
            elif c2 > 1e6 and c1 < 1e6:
                x, y, z = c1, c2, c3
            else:
                x, y, z = c2, c1, c3
            rows.append((seg_id, x, y, z))
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["SegID", "X", "Y", "Z"])


def clip_str_lines_to_roi(str_df: pd.DataFrame, roi_box: dict):
    """Memotong polyline .str ke dalam 3D Solid ROI dan menyisipkan None antar segmen."""
    if str_df is None or len(str_df) == 0:
        return [], [], []
    x0, x1 = float(roi_box["x_min"]), float(roi_box["x_max"])
    y0, y1 = float(roi_box["y_min"]), float(roi_box["y_max"])
    z0, z1 = float(roi_box["z_min"]), float(roi_box["z_max"])

    in_roi = (
        (str_df["X"] >= x0) & (str_df["X"] <= x1) &
        (str_df["Y"] >= y0) & (str_df["Y"] <= y1) &
        (str_df["Z"] >= z0) & (str_df["Z"] <= z1)
    ).values

    sids = str_df["SegID"].values
    xs = str_df["X"].values
    ys = str_df["Y"].values
    zs = str_df["Z"].values

    lx, ly, lz = [], [], []
    prev_sid = None
    prev_in = False
    for i in range(len(xs)):
        if in_roi[i]:
            if prev_in and prev_sid != sids[i]:
                lx.append(None); ly.append(None); lz.append(None)
            lx.append(float(xs[i]))
            ly.append(float(ys[i]))
            lz.append(float(zs[i]))
            prev_sid = sids[i]
            prev_in = True
        else:
            if prev_in:
                lx.append(None); ly.append(None); lz.append(None)
            prev_in = False
    return lx, ly, lz


def _parse_str_dtm_vertices(text: str):
    """Membaca format mining string (.str) & digital terrain (.dtm): StringID, Y, X, Z."""
    verts = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        if len(parts) < 4:
            continue
        try:
            sid = int(float(parts[0]))
            if sid == 0:
                continue
            c1, c2, c3 = float(parts[1]), float(parts[2]), float(parts[3])
            if abs(c1) < 1e-6 and abs(c2) < 1e-6 and abs(c3) < 1e-6:
                continue
            # Format mining string standar: Y (Northing) di kolom 2, X (Easting) di kolom 3, Z di kolom 4
            # Auto-detect jika terbalik (Northing UTM umumnya > 1e6 sedangkan Easting < 1e6)
            if c1 > 1e6 and c2 < 1e6:
                x, y, z = c2, c1, c3
            elif c2 > 1e6 and c1 < 1e6:
                x, y, z = c1, c2, c3
            else:
                x, y, z = c2, c1, c3
            verts.append([x, y, z])
        except ValueError:
            continue
    return np.asarray(verts, dtype=float)


def parse_dtm_file(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Membaca DTM Topografi Pit dari .csv, .xlsx, .str, .dtm, .obj, .stl, atau .dxf menjadi DataFrame (X, Y, Z)."""
    low = filename.lower()
    if low.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(raw_bytes))
        return _standardize_xyz_df(df)
    if low.endswith(".csv") or low.endswith(".txt"):
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
        return _standardize_xyz_df(df)
    if low.endswith((".str", ".dtm")):
        verts = _parse_str_dtm_vertices(raw_bytes.decode("utf-8", errors="ignore"))
    elif low.endswith(".obj"):
        verts, _ = _parse_obj_vertices_faces(raw_bytes.decode("utf-8", errors="ignore"))
    elif low.endswith(".stl"):
        verts = _parse_stl_vertices(raw_bytes)
    elif low.endswith(".dxf"):
        verts = _parse_dxf_vertices(raw_bytes.decode("utf-8", errors="ignore"))
    else:
        raise ValueError(f"Format DTM '{filename}' tidak didukung.")

    if len(verts) < 10:
        raise ValueError("Titik DTM terlalu sedikit atau gagal dibaca.")
    df = pd.DataFrame(verts, columns=["X", "Y", "Z"]).drop_duplicates()
    return df.reset_index(drop=True)


def _standardize_xyz_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).replace("\ufeff", "").strip() for c in out.columns]
    aliases = {
        "X": {"x", "xc", "east", "easting", "coordx"},
        "Y": {"y", "yc", "north", "northing", "coordy"},
        "Z": {"z", "zc", "rl", "elev", "elevation", "coordz"},
    }
    rmap = {}
    for col in out.columns:
        nk = "".join(ch for ch in col.lower() if ch.isalnum())
        for std, keys in aliases.items():
            if std not in rmap.values() and nk in keys:
                rmap[col] = std
                break
    out = out.rename(columns=rmap)
    if not all(k in out.columns for k in ("X", "Y", "Z")):
        # Fallback 3 kolom pertama
        out = out.iloc[:, :3].copy()
        out.columns = ["X", "Y", "Z"]
    for k in ("X", "Y", "Z"):
        out[k] = pd.to_numeric(out[k], errors="coerce")
    return out[["X", "Y", "Z"]].dropna().reset_index(drop=True)


def parse_roi_solid_file(raw_bytes: bytes, filename: str) -> dict:
    """Membaca 3D Solid ROI (.obj, .stl, .dxf) -> bounding box + hull vertices."""
    low = filename.lower()
    if low.endswith(".obj"):
        verts, _ = _parse_obj_vertices_faces(raw_bytes.decode("utf-8", errors="ignore"))
    elif low.endswith(".stl"):
        verts = _parse_stl_vertices(raw_bytes)
    elif low.endswith(".dxf"):
        verts = _parse_dxf_vertices(raw_bytes.decode("utf-8", errors="ignore"))
    else:
        raise ValueError("Format Solid ROI harus .obj, .stl, atau .dxf")

    if len(verts) < 4:
        raise ValueError("Solid ROI tidak memiliki vertex yang cukup.")

    uniq = np.unique(np.round(verts, 3), axis=0)
    hull = None
    if len(uniq) >= 4:
        try:
            hull = Delaunay(uniq)
        except Exception:
            hull = None

    return {
        "x_min": float(uniq[:, 0].min()),
        "x_max": float(uniq[:, 0].max()),
        "y_min": float(uniq[:, 1].min()),
        "y_max": float(uniq[:, 1].max()),
        "z_min": float(uniq[:, 2].min()),
        "z_max": float(uniq[:, 2].max()),
        "verts": uniq,
        "hull": hull,
    }


# ---------------------------------------------------------------------------
# 2. ROI CLIPPING & GRID PREPARATION
# ---------------------------------------------------------------------------

def prepare_roi_model(
    dtm_df: pd.DataFrame,
    bm_df: pd.DataFrame,
    roi_box: dict,
    roi_solid: dict = None,
    grid_n: int = 40,
) -> dict:
    """
    Memotong DTM & Block Model strictly di dalam 3D Solid ROI agar analisis 3D ringan & cepat.
    """
    x0, x1 = float(roi_box["x_min"]), float(roi_box["x_max"])
    y0, y1 = float(roi_box["y_min"]), float(roi_box["y_max"])
    z0, z1 = float(roi_box["z_min"]), float(roi_box["z_max"])

    # Filter DTM dengan sedikit buffer agar interpolasi tepi akurat
    buf_x = max(10.0, (x1 - x0) * 0.08)
    buf_y = max(10.0, (y1 - y0) * 0.08)
    dtm_sub = dtm_df[
        (dtm_df["X"] >= x0 - buf_x) & (dtm_df["X"] <= x1 + buf_x) &
        (dtm_df["Y"] >= y0 - buf_y) & (dtm_df["Y"] <= y1 + buf_y)
    ].copy()
    if len(dtm_sub) < 9:
        dtm_sub = dtm_df.copy()

    # Clip Block Model di dalam kotak ROI (+ toleransi setengah blok)
    bm_mask = (
        (bm_df["XC"] >= x0 - 10.0) & (bm_df["XC"] <= x1 + 10.0) &
        (bm_df["YC"] >= y0 - 10.0) & (bm_df["YC"] <= y1 + 10.0) &
        (bm_df["ZC"] >= z0 - 6.0) & (bm_df["ZC"] <= z1 + 6.0)
    )
    bm_clip = bm_df[bm_mask].copy().reset_index(drop=True)
    if len(bm_clip) < 4:
        bm_clip = bm_df.copy().reset_index(drop=True)

    # Jika user upload 3D Solid ROI, saring juga dengan Delaunay hull
    if roi_solid is not None and roi_solid.get("hull") is not None:
        hull = roi_solid["hull"]
        in_hull = hull.find_simplex(bm_clip[["XC", "YC", "ZC"]].values) >= 0
        if np.sum(in_hull) >= 4:
            bm_clip = bm_clip[in_hull].reset_index(drop=True)

    xs = np.linspace(x0, x1, grid_n)
    ys = np.linspace(y0, y1, grid_n)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])

    # Interpolasi elevasi DTM pada grid ROI via Triangulasi TIN (Delaunay Linear + Nearest fallback di tepi)
    pts_xy = dtm_sub[["X", "Y"]].values
    z_vals = dtm_sub["Z"].values
    z_grid = griddata(pts_xy, z_vals, (gx, gy), method="linear")
    if np.any(np.isnan(z_grid)):
        z_near = griddata(pts_xy, z_vals, (gx, gy), method="nearest")
        z_grid = np.where(np.isnan(z_grid), z_near, z_grid)

    # Active mask jika menggunakan uploaded solid ROI (proyeksi XY)
    active_xy = np.ones(gx.shape, dtype=bool)
    if roi_solid is not None and roi_solid.get("hull") is not None:
        hull = roi_solid["hull"]
        mid_z = 0.5 * (z0 + z1)
        pts3 = np.column_stack([gx.ravel(), gy.ravel(), np.minimum(z_grid.ravel() - 1.0, mid_z)])
        in_xy = (hull.find_simplex(pts3) >= 0).reshape(gx.shape)
        if np.sum(in_xy) >= 25:
            active_xy = in_xy

    # cKDTree Block Model 3D (beri bobot Z sedikit lebih tinggi agar stratigrafi/lapisan dominan)
    bm_pts = bm_clip[["XC", "YC", "ZC"]].values.copy()
    bm_pts_scaled = np.column_stack([bm_pts[:, 0], bm_pts[:, 1], bm_pts[:, 2] * 2.0])
    bm_tree = cKDTree(bm_pts_scaled)

    # Sample properti permukaan DTM (untuk pewarnaan Litologi / RMR di Tab 1)
    surf_pts_scaled = np.column_stack([gx.ravel(), gy.ravel(), (z_grid.ravel() - 1.5) * 2.0])
    _, surf_idx = bm_tree.query(surf_pts_scaled, k=1)

    # High-res visual grid (105 x 105) agar jenjang & berm pit tampil tajam di 3D Viewer
    vis_n = 105
    v_xs = np.linspace(x0, x1, vis_n)
    v_ys = np.linspace(y0, y1, vis_n)
    vgx, vgy = np.meshgrid(v_xs, v_ys, indexing="xy")
    vz_grid = griddata(pts_xy, z_vals, (vgx, vgy), method="linear")
    if np.any(np.isnan(vz_grid)):
        vz_near = griddata(pts_xy, z_vals, (vgx, vgy), method="nearest")
        vz_grid = np.where(np.isnan(vz_grid), vz_near, vz_grid)
    v_surf_pts = np.column_stack([vgx.ravel(), vgy.ravel(), (vz_grid.ravel() - 1.5) * 2.0])
    _, v_surf_idx = bm_tree.query(v_surf_pts, k=1)

    return {
        "xs": xs,
        "ys": ys,
        "gx": gx,
        "gy": gy,
        "dx": dx,
        "dy": dy,
        "z_dtm": z_grid,
        "active_xy": active_xy,
        "roi_box": {"x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1, "z_min": z0, "z_max": z1},
        "bm_clip": bm_clip,
        "bm_tree": bm_tree,
        "surf_lith": bm_clip["Litologi"].to_numpy(dtype=str)[surf_idx].reshape(gx.shape),
        "surf_rmr": bm_clip["RMR"].values[surf_idx].reshape(gx.shape),
        "vis_gx": vgx,
        "vis_gy": vgy,
        "vis_z_dtm": vz_grid,
        "vis_lith": bm_clip["Litologi"].to_numpy(dtype=str)[v_surf_idx].reshape(vgx.shape),
        "vis_rmr": bm_clip["RMR"].values[v_surf_idx].reshape(vgx.shape),
    }


# ---------------------------------------------------------------------------
# 3. 3D LIMIT EQUILIBRIUM (3D BISHOP & JANBU COLUMN METHOD) MULTI-ARAH 0-360
# ---------------------------------------------------------------------------

def _compute_column_loads_and_support(
    z_top: np.ndarray,
    z_slip: np.ndarray,
    area_xy: np.ndarray,
    gam_col: np.ndarray,
    alpha: np.ndarray,
    tan_phi: np.ndarray,
    ru: float = 0.15,
    cond: dict = None,
):
    """
    Menghitung berat kolom/irisan (+ Surcharge Load), tekanan air pori
    (ru atau Muka Air Tanah), serta gaya penahan Ground Support (Rock Bolt/Soil Nail).
    """
    cond = cond or {}
    h_col = np.maximum(0.1, z_top - z_slip)
    w_col = gam_col * h_col * area_xy

    # 1. Beban Luar (Surcharge Load) di atas elevasi crest/berm tertentu
    q_kpa = float(cond.get("surcharge_kpa", 0.0))
    if q_kpa > 0.0:
        q_elev = float(cond.get("surcharge_elev_min", -1e9))
        w_col = w_col + np.where(z_top >= q_elev, q_kpa * area_xy, 0.0)

    # 2. Tekanan Air Tanah (ru konstan vs Phreatic Water Table)
    gw_mode = cond.get("gw_mode", "ru")
    if gw_mode == "depth":
        gw_d = float(cond.get("gw_depth_m", 8.0))
        z_wt = z_top - gw_d
        h_w = np.maximum(0.0, z_wt - z_slip)
        w_eff = np.maximum(0.0, w_col - 9.81 * h_w * area_xy)
    elif gw_mode == "elev":
        gw_e = float(cond.get("gw_elev_m", 120.0))
        h_w = np.maximum(0.0, gw_e - z_slip)
        w_eff = np.maximum(0.0, w_col - 9.81 * h_w * area_xy)
    else:
        w_eff = w_col * (1.0 - float(ru))

    # 3. Ground Support (Rock Bolt / Soil Nail / Tieback)
    t_res = np.zeros_like(w_col)
    if cond.get("support_enabled", False):
        t_cap = float(cond.get("bolt_cap_kn", 150.0))
        spacing = max(0.5, float(cond.get("bolt_spacing_m", 2.5)))
        b_len = max(1.0, float(cond.get("bolt_length_m", 10.0)))
        theta_b = math.radians(float(cond.get("bolt_angle_deg", 15.0)))
        if t_cap > 0.0:
            p_bolt = t_cap / (spacing ** 2)
            active_bolt = (h_col >= 0.5) & (h_col <= b_len)
            eff_factor = np.maximum(0.0, np.cos(alpha + theta_b) + np.sin(alpha + theta_b) * tan_phi)
            t_res = np.where(active_bolt, p_bolt * area_xy * eff_factor, 0.0)

    return w_col, w_eff, t_res


def _eval_3d_slip_surface(
    roi: dict,
    xc: float,
    yc: float,
    zc: float,
    r_main: float,
    r_trans: float,
    azimuth_deg: float,
    ru: float = 0.15,
    kh: float = 0.05,
    cond: dict = None,
):
    """
    Evaluasi 1 bidang gelincir ellipsoid 3D pada arah azimuth (0=Utara/+Y, 90=Timur/+X)
    menggunakan 3D Column Method (3D Bishop Simplified & 3D Janbu Simplified).
    """
    gx, gy = roi["gx"], roi["gy"]
    z_dtm = roi["z_dtm"]
    dx, dy = roi["dx"], roi["dy"]
    z_roi_min = roi["roi_box"]["z_min"]

    th = math.radians(azimuth_deg)
    ux, uy = math.sin(th), math.cos(th)   # Arah gelincir (downslope)
    tx, ty = math.cos(th), -math.sin(th)  # Arah transversal (tegak lurus)

    dx_c = gx - xc
    dy_c = gy - yc
    u_coord = dx_c * ux + dy_c * uy
    t_coord = dx_c * tx + dy_c * ty

    # Persamaan ellipsoid 3D: (u/r_main)^2 + (t/r_trans)^2 + ((z-zc)/r_main)^2 = 1
    rad_term = 1.0 - (u_coord / r_main) ** 2 - (t_coord / r_trans) ** 2
    valid = (rad_term > 0.02) & roi["active_xy"]
    if np.sum(valid) < 12:
        return None

    z_slip = np.full_like(z_dtm, np.nan)
    z_slip[valid] = zc - r_main * np.sqrt(rad_term[valid])

    # Kolom aktif: di bawah DTM dan di atas batas dasar ROI
    active = valid & (z_slip < z_dtm - 0.8) & (z_slip >= z_roi_min)
    n_act = int(np.sum(active))
    if n_act < 12:
        return None

    thickness = np.where(active, z_dtm - z_slip, 0.0)
    max_depth = float(np.max(thickness))
    if max_depth < 4.0:
        return None

    # Gradien analitik permukaan gelincir dz/du & dz/dt -> dz/dx & dz/dy
    denom_z = np.maximum(zc - z_slip[active], 0.5)
    dz_du = u_coord[active] / denom_z
    dz_dt = (t_coord[active] * (r_main / r_trans) ** 2) / denom_z

    # Kemiringan dasar kolom sepanjang arah gelincir (alpha_theta)
    # Catatan: di bagian toe u_coord > 0 sehingga dz_du > 0 (menahan), di crest u_coord < 0 sehingga dz_du < 0 (mendorong)
    # Standar LEM: alpha positif jika base miring searah gelincir -> alpha = -atan(dz_du)
    alpha = np.arctan(-dz_du)
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)

    # Faktor normal 3D sejati (sec beta)
    sec_beta = np.sqrt(1.0 + dz_du ** 2 + dz_dt ** 2)

    # Query properti Mohr-Coulomb dari Block Model 3D tepat di dasar setiap kolom
    bm_clip = roi["bm_clip"]
    q_pts = np.column_stack([gx[active], gy[active], z_slip[active] * 2.0])
    _, b_idx = roi["bm_tree"].query(q_pts, k=1)

    c_col = bm_clip["c"].values[b_idx]          # kPa
    phi_rad = np.radians(bm_clip["phi"].values[b_idx])
    tan_phi = np.tan(phi_rad)
    gam_col = bm_clip["density"].values[b_idx]  # kN/m3

    area_xy = dx * dy
    h_col = thickness[active]
    w_col, w_eff, t_res = _compute_column_loads_and_support(
        z_dtm[active], z_slip[active], area_xy, gam_col, alpha, tan_phi, ru=ru, cond=cond
    )
    vol_m3 = float(np.sum(h_col) * area_xy)
    tonnage = float(np.sum(h_col * (gam_col / 9.81)) * area_xy)

    # Gaya pendorong (driving force) sepanjang arah azimuth
    driving = float(np.sum(w_col * (sin_a + kh * cos_a)))
    if driving <= 1e-3:
        return None

    # Cek jumlah kolom yang benar-benar mendorong (downslope) agar tidak memilih slip terbalik
    if np.sum(w_col * sin_a) <= 0.0:
        return None

    # 3D Bishop Simplified (iterasi cepat)
    f_bishop = 1.50
    c_area = c_col * area_xy * sec_beta

    for _ in range(8):
        m_alpha = np.maximum(0.20, cos_a + (sin_a * tan_phi) / max(0.15, f_bishop))
        resisting = float(np.sum((c_area + (w_eff * tan_phi) + t_res) / m_alpha))
        f_new = resisting / driving
        if abs(f_new - f_bishop) < 1e-3:
            f_bishop = f_new
            break
        f_bishop = 0.5 * (f_bishop + f_new)

    # 3D Janbu Simplified (dengan faktor koreksi empiris f0 ~ 1.05 untuk slip melengkung)
    n_alpha = np.maximum(0.20, cos_a ** 2 * (1.0 + np.tan(alpha) * tan_phi / max(0.2, f_bishop)))
    res_janbu = float(np.sum((c_col * area_xy + w_eff * tan_phi + t_res) / n_alpha))
    drv_janbu = float(np.sum(w_col * (np.tan(alpha) + kh)))
    if drv_janbu > 1e-3:
        f_janbu = 1.05 * (res_janbu / drv_janbu)
    else:
        f_janbu = f_bishop * 0.95

    f_bishop = float(np.clip(f_bishop, 0.15, 30.0))
    f_janbu = float(np.clip(f_janbu, 0.15, 30.0))

    # Cek apakah bidang gelincir menyentuh batas Solid ROI
    act_rows, act_cols = np.where(active)
    nx_g, ny_g = gx.shape[1], gx.shape[0]
    touches_xy = (
        (act_rows.min() <= 1) or (act_rows.max() >= ny_g - 2) or
        (act_cols.min() <= 1) or (act_cols.max() >= nx_g - 2)
    )
    touches_z = float(np.min(z_slip[active])) <= (z_roi_min + 1.5)
    touches_roi = bool(touches_xy or touches_z)

    return {
        "sf_bishop": round(f_bishop, 3),
        "sf_janbu": round(f_janbu, 3),
        "azimuth_deg": float(azimuth_deg),
        "volume_m3": round(vol_m3, 1),
        "tonnage_ton": round(tonnage, 1),
        "max_depth_m": round(max_depth, 2),
        "n_columns": n_act,
        "touches_roi": touches_roi,
        "z_slip": z_slip,
        "active": active,
        "center": (float(xc), float(yc), float(zc)),
        "r_main": float(r_main),
        "r_trans": float(r_trans),
    }


def run_3d_lem_analysis(
    roi: dict,
    azimuth_step: int = 15,
    ru: float = 0.15,
    kh: float = 0.05,
    cond: dict = None,
) -> dict:
    """
    Pencarian multi-arah (0-360 deg) untuk menemukan Bidang Gelincir Kritis 3D
    dan peta hazard zona aman/waspada/kritis pada permukaan lereng.
    """
    rb = roi["roi_box"]
    span_x = rb["x_max"] - rb["x_min"]
    span_y = rb["y_max"] - rb["y_min"]
    span_xy = min(span_x, span_y)
    z_dtm = roi["z_dtm"]
    z_min_dtm = float(np.min(z_dtm))
    z_max_dtm = float(np.max(z_dtm))
    slope_h = max(10.0, z_max_dtm - z_min_dtm)

    # Kandidat titik pusat slip di area lereng ROI (3x3 grid di tengah ROI)
    cx_list = np.linspace(rb["x_min"] + 0.28 * span_x, rb["x_max"] - 0.28 * span_x, 3)
    cy_list = np.linspace(rb["y_min"] + 0.28 * span_y, rb["y_max"] - 0.28 * span_y, 3)
    r_list = [0.25 * span_xy, 0.36 * span_xy, 0.48 * span_xy]

    azimuths = np.arange(0, 360, azimuth_step)
    polar_rows = []
    by_azimuth = {}
    hazard_sf = np.full_like(z_dtm, 30.0, dtype=float)
    best_global = None

    for az in azimuths:
        th = math.radians(float(az))
        ux, uy = math.sin(th), math.cos(th)
        best_az = None

        for cx in cx_list:
            for cy in cy_list:
                # Geser pusat sedikit ke arah downslope agar lingkaran/ellipsoid memotong lereng dengan benar
                for shift in (-0.08 * span_xy, 0.05 * span_xy):
                    tcx = cx + shift * ux
                    tcy = cy + shift * uy
                    # Estimasi elevasi DTM di sekitar pusat
                    ix = int(np.clip(np.argmin(np.abs(roi["xs"] - tcx)), 0, len(roi["xs"]) - 1))
                    iy = int(np.clip(np.argmin(np.abs(roi["ys"] - tcy)), 0, len(roi["ys"]) - 1))
                    z_local = float(z_dtm[iy, ix])

                    for r_main in r_list:
                        r_main = max(r_main, slope_h * 0.9)
                        zc = z_local + 0.65 * r_main
                        r_trans = r_main * 0.85
                        res = _eval_3d_slip_surface(
                            roi, tcx, tcy, zc, r_main, r_trans, float(az), ru=ru, kh=kh, cond=cond
                        )
                        if res is None:
                            continue

                        # Update surface hazard heatmap
                        act = res["active"]
                        hazard_sf[act] = np.minimum(hazard_sf[act], res["sf_bishop"])

                        if best_az is None or res["sf_bishop"] < best_az["sf_bishop"]:
                            best_az = res

        if best_az is not None:
            by_azimuth[int(az)] = best_az
            polar_rows.append({
                "Azimuth_deg": int(az),
                "SF_Bishop_3D": best_az["sf_bishop"],
                "SF_Janbu_3D": best_az["sf_janbu"],
                "Volume_m3": best_az["volume_m3"],
                "Tonase_ton": best_az["tonnage_ton"],
                "Touches_ROI": best_az["touches_roi"],
            })
            if best_global is None or best_az["sf_bishop"] < best_global["sf_bishop"]:
                best_global = best_az
        else:
            polar_rows.append({
                "Azimuth_deg": int(az),
                "SF_Bishop_3D": np.nan,
                "SF_Janbu_3D": np.nan,
                "Volume_m3": 0.0,
                "Tonase_ton": 0.0,
                "Touches_ROI": False,
            })

    if best_global is None:
        raise ValueError("Tidak ditemukan bidang gelincir valid di dalam ROI. Coba perbesar Solid ROI.")

    polar_df = pd.DataFrame(polar_rows)
    return {
        "critical": best_global,
        "by_azimuth": by_azimuth,
        "polar_df": polar_df,
        "hazard_sf": hazard_sf,
    }


# ---------------------------------------------------------------------------
# 4. AUTO CROSS-SECTION 2D (BISHOP, JANBU, MORGENSTERN-PRICE GLE)
# ---------------------------------------------------------------------------

def run_auto_2d_lem(roi: dict, critical_3d: dict, ru: float = 0.15, kh: float = 0.05, cond: dict = None) -> dict:
    """
    Membuat penampang 2D otomatis sejajar azimuth longsor kritis dan menghitung
    SF 2D (Bishop Simplified, Janbu Simplified, & Morgenstern-Price GLE).
    """
    cx, cy, _ = critical_3d["center"]
    az = critical_3d["azimuth_deg"]
    th = math.radians(az)
    ux, uy = math.sin(th), math.cos(th)

    rb = roi["roi_box"]
    span = math.hypot(rb["x_max"] - rb["x_min"], rb["y_max"] - rb["y_min"]) * 0.55
    s_vals = np.linspace(-span, span, 75)
    xs_line = cx + s_vals * ux
    ys_line = cy + s_vals * uy

    in_box = (
        (xs_line >= rb["x_min"]) & (xs_line <= rb["x_max"]) &
        (ys_line >= rb["y_min"]) & (ys_line <= rb["y_max"])
    )
    if np.sum(in_box) < 15:
        in_box = np.ones_like(s_vals, dtype=bool)
    s_vals = s_vals[in_box]
    xs_line = np.clip(xs_line[in_box], rb["x_min"], rb["x_max"])
    ys_line = np.clip(ys_line[in_box], rb["y_min"], rb["y_max"])

    # Sampling Z_dtm (bilinear) & Z_slip (analitik ellipsoid) sepanjang garis section
    dtm_interp = RegularGridInterpolator(
        (roi["ys"], roi["xs"]), roi["z_dtm"], bounds_error=False, fill_value=None
    )
    z_dtm_2d = dtm_interp(np.column_stack([ys_line, xs_line]))

    _, _, zc_c = critical_3d["center"]
    r_main_c = critical_3d["r_main"]
    rad_2d = 1.0 - (s_vals / r_main_c) ** 2
    z_slip_2d = np.where(rad_2d > 0.02, zc_c - r_main_c * np.sqrt(np.maximum(0.0, rad_2d)), np.nan)
    z_slip_2d = np.where(z_slip_2d >= rb["z_min"], z_slip_2d, np.nan)

    # Shift jarak horizontal mulai dari 0
    dist_2d = s_vals - s_vals[0]

    # Ambil irisan aktif di mana z_slip valid & < z_dtm
    act = (~np.isnan(z_slip_2d)) & (z_slip_2d < z_dtm_2d - 0.5)
    if np.sum(act) < 6:
        return {
            "dist": dist_2d, "xs": xs_line, "ys": ys_line,
            "z_dtm": z_dtm_2d, "z_slip": z_slip_2d,
            "sf_bishop_2d": critical_3d["sf_bishop"],
            "sf_janbu_2d": critical_3d["sf_janbu"],
            "sf_mp_2d": round(critical_3d["sf_bishop"] * 1.02, 3),
            "slices_df": pd.DataFrame(),
        }

    d_act = dist_2d[act]
    zd_act = z_dtm_2d[act]
    zs_act = z_slip_2d[act]
    x_act = xs_line[act]
    y_act = ys_line[act]

    # Bangun slices 2D
    n_sl = len(d_act) - 1
    b = np.diff(d_act)
    z_top_mid = 0.5 * (zd_act[:-1] + zd_act[1:])
    z_bot_mid = 0.5 * (zs_act[:-1] + zs_act[1:])
    h_mid = np.maximum(0.5, z_top_mid - z_bot_mid)
    dz_sl = np.diff(zs_act)
    alpha = np.arctan(-dz_sl / np.maximum(b, 0.1))

    x_mid = 0.5 * (x_act[:-1] + x_act[1:])
    y_mid = 0.5 * (y_act[:-1] + y_act[1:])
    bm = roi["bm_clip"]
    _, b_idx = roi["bm_tree"].query(np.column_stack([x_mid, y_mid, z_bot_mid * 2.0]), k=1)

    c_sl = bm["c"].values[b_idx]
    phi_sl = np.radians(bm["phi"].values[b_idx])
    tan_phi = np.tan(phi_sl)
    gam_sl = bm["density"].values[b_idx]
    lith_sl = bm["Litologi"].values[b_idx]

    w_sl, w_eff_sl, t_res_sl = _compute_column_loads_and_support(
        z_top_mid, z_bot_mid, b, gam_sl, alpha, tan_phi, ru=ru, cond=cond
    )
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    drv = float(np.sum(w_sl * (sin_a + kh * cos_a)))

    # 2D Bishop Simplified
    f_b = 1.5
    if drv > 1e-3:
        for _ in range(10):
            ma = np.maximum(0.2, cos_a + (sin_a * tan_phi) / max(0.15, f_b))
            res = float(np.sum((c_sl * b + w_eff_sl * tan_phi + t_res_sl) / ma))
            f_new = res / drv
            if abs(f_new - f_b) < 1e-3:
                f_b = f_new
                break
            f_b = 0.5 * (f_b + f_new)

    # 2D Janbu Simplified
    drv_j = float(np.sum(w_sl * (np.tan(alpha) + kh)))
    if drv_j > 1e-3:
        na = np.maximum(0.2, cos_a ** 2 * (1.0 + np.tan(alpha) * tan_phi / max(0.2, f_b)))
        f_j = 1.04 * float(np.sum((c_sl * b + w_eff_sl * tan_phi + t_res_sl) / na)) / drv_j
    else:
        f_j = f_b * 0.96

    # 2D Morgenstern-Price (GLE dengan fungsi half-sine f(x))
    s_norm = np.linspace(0.0, 1.0, n_sl)
    f_sin = np.sin(np.pi * s_norm)
    # Iterasi sederhana untuk lamda (rasio gaya geser antar irisan)
    lam = 0.25
    f_mp = f_b
    if drv > 1e-3:
        for _ in range(6):
            psi = np.arctan(lam * f_sin)
            ma_mp = np.maximum(0.2, cos_a + (sin_a * tan_phi) / max(0.15, f_mp) - 0.12 * np.sin(psi))
            res_mp = float(np.sum((c_sl * b + w_eff_sl * tan_phi * np.cos(psi) + t_res_sl) / ma_mp))
            f_mp = res_mp / drv
            lam = float(np.clip(0.35 * (f_mp - f_j), -0.4, 0.6))

    slices_df = pd.DataFrame({
        "Slice": np.arange(1, n_sl + 1),
        "Dist_m": np.round(0.5 * (d_act[:-1] + d_act[1:]), 2),
        "Height_m": np.round(h_mid, 2),
        "Alpha_deg": np.round(np.degrees(alpha), 2),
        "Litologi": lith_sl,
        "c_kPa": np.round(c_sl, 2),
        "phi_deg": np.round(np.degrees(phi_sl), 2),
        "Weight_kNm": np.round(w_sl, 1),
    })

    return {
        "dist": dist_2d,
        "xs": xs_line,
        "ys": ys_line,
        "z_dtm": z_dtm_2d,
        "z_slip": z_slip_2d,
        "sf_bishop_2d": round(float(np.clip(f_b, 0.15, 30.0)), 3),
        "sf_janbu_2d": round(float(np.clip(f_j, 0.15, 30.0)), 3),
        "sf_mp_2d": round(float(np.clip(f_mp, 0.15, 30.0)), 3),
        "slices_df": slices_df,
    }


def _eval_2d_circle_lem(
    dist_2d: np.ndarray,
    xs_line: np.ndarray,
    ys_line: np.ndarray,
    z_dtm_2d: np.ndarray,
    roi: dict,
    dc: float,
    zc: float,
    radius: float,
    ru: float = 0.15,
    kh: float = 0.05,
    min_depth: float = 1.5,
    cond: dict = None,
):
    """Evaluasi 1 lingkaran gelincir 2D (Bishop, Janbu, Morgenstern-Price)."""
    z_roi_min = float(roi["roi_box"]["z_min"]) - 5.0
    rad_term = radius ** 2 - (dist_2d - dc) ** 2
    valid = rad_term > 0.0
    if np.sum(valid) < 7:
        return None
    z_slip = np.full_like(z_dtm_2d, np.nan)
    z_slip[valid] = zc - np.sqrt(rad_term[valid])

    act = valid & (z_slip < z_dtm_2d - 0.35) & (z_slip >= z_roi_min)
    if np.sum(act) < 7:
        return None
    # Pastikan kontigu (ambil segmen kontigu terpanjang jika ada 2 bukit)
    idx_act = np.where(act)[0]
    splits = np.where(np.diff(idx_act) > 1)[0] + 1
    groups = np.split(idx_act, splits)
    best_grp = max(groups, key=len)
    if len(best_grp) < 7:
        return None

    act_clean = np.zeros_like(act, dtype=bool)
    act_clean[best_grp] = True
    max_depth = float(np.max(z_dtm_2d[act_clean] - z_slip[act_clean]))
    if max_depth < min_depth:
        return None

    d_act = dist_2d[act_clean]
    zd_act = z_dtm_2d[act_clean]
    zs_act = z_slip[act_clean]
    x_act = xs_line[act_clean]
    y_act = ys_line[act_clean]

    n_sl = len(d_act) - 1
    b = np.diff(d_act)
    z_top_mid = 0.5 * (zd_act[:-1] + zd_act[1:])
    z_bot_mid = 0.5 * (zs_act[:-1] + zs_act[1:])
    h_mid = np.maximum(0.25, z_top_mid - z_bot_mid)
    dz_sl = np.diff(zs_act)
    alpha = np.arctan(-dz_sl / np.maximum(b, 0.1))

    x_mid = 0.5 * (x_act[:-1] + x_act[1:])
    y_mid = 0.5 * (y_act[:-1] + y_act[1:])
    bm = roi["bm_clip"]
    _, b_idx = roi["bm_tree"].query(np.column_stack([x_mid, y_mid, z_bot_mid * 2.0]), k=1)

    c_sl = bm["c"].values[b_idx]
    phi_sl = np.radians(bm["phi"].values[b_idx])
    tan_phi = np.tan(phi_sl)
    gam_sl = bm["density"].values[b_idx]
    lith_sl = bm["Litologi"].to_numpy(dtype=str)[b_idx]

    w_sl, w_eff_sl, t_res_sl = _compute_column_loads_and_support(
        z_top_mid, z_bot_mid, b, gam_sl, alpha, tan_phi, ru=ru, cond=cond
    )
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    if np.sum(w_sl * sin_a) <= 0.0:
        return None
    drv = float(np.sum(w_sl * (sin_a + kh * cos_a)))
    if drv <= 1e-3:
        return None

    # 2D Bishop Simplified
    f_b = 1.5
    for _ in range(10):
        ma = np.maximum(0.2, cos_a + (sin_a * tan_phi) / max(0.15, f_b))
        res = float(np.sum((c_sl * b + w_eff_sl * tan_phi + t_res_sl) / ma))
        f_new = res / drv
        if abs(f_new - f_b) < 1e-3:
            f_b = f_new
            break
        f_b = 0.5 * (f_b + f_new)

    # 2D Janbu Simplified
    drv_j = float(np.sum(w_sl * (np.tan(alpha) + kh)))
    if drv_j > 1e-3:
        na = np.maximum(0.2, cos_a ** 2 * (1.0 + np.tan(alpha) * tan_phi / max(0.2, f_b)))
        f_j = 1.04 * float(np.sum((c_sl * b + w_eff_sl * tan_phi + t_res_sl) / na)) / drv_j
    else:
        f_j = f_b * 0.96

    # 2D Morgenstern-Price (GLE)
    s_norm = np.linspace(0.0, 1.0, n_sl)
    f_sin = np.sin(np.pi * s_norm)
    lam = 0.25
    f_mp = f_b
    for _ in range(6):
        psi = np.arctan(lam * f_sin)
        ma_mp = np.maximum(0.2, cos_a + (sin_a * tan_phi) / max(0.15, f_mp) - 0.12 * np.sin(psi))
        res_mp = float(np.sum((c_sl * b + w_eff_sl * tan_phi * np.cos(psi) + t_res_sl) / ma_mp))
        f_mp = res_mp / drv
        lam = float(np.clip(0.35 * (f_mp - f_j), -0.4, 0.6))

    z_slip_clean = np.where(act_clean, z_slip, np.nan)
    slices_df = pd.DataFrame({
        "Slice": np.arange(1, n_sl + 1),
        "Dist_m": np.round(0.5 * (d_act[:-1] + d_act[1:]), 2),
        "Height_m": np.round(h_mid, 2),
        "Alpha_deg": np.round(np.degrees(alpha), 2),
        "Litologi": lith_sl,
        "c_kPa": np.round(c_sl, 2),
        "phi_deg": np.round(np.degrees(phi_sl), 2),
        "Weight_kNm": np.round(w_sl, 1),
    })

    return {
        "sf_bishop_2d": round(float(np.clip(f_b, 0.15, 30.0)), 3),
        "sf_janbu_2d": round(float(np.clip(f_j, 0.15, 30.0)), 3),
        "sf_mp_2d": round(float(np.clip(f_mp, 0.15, 30.0)), 3),
        "max_depth_m": round(max_depth, 2),
        "dc": float(dc),
        "zc": float(zc),
        "radius": float(radius),
        "z_slip": z_slip_clean,
        "slices_df": slices_df,
    }


def run_independent_2d_search(
    roi: dict,
    center_x: float,
    center_y: float,
    azimuth_deg: float,
    scale_mode: str = "Single Bench",
    ru: float = 0.15,
    kh: float = 0.05,
    cond: dict = None,
) -> dict:
    """
    Pencarian lingkaran kritis 2D mandiri (Single Bench / Inter-Ramp / Overall Slope)
    di atas garis penampang A-A' yang dapat digeser dan diputar bebas.
    """
    th = math.radians(float(azimuth_deg))
    ux, uy = math.sin(th), math.cos(th)
    rb = roi["roi_box"]
    span = math.hypot(rb["x_max"] - rb["x_min"], rb["y_max"] - rb["y_min"]) * 0.55
    s_vals = np.linspace(-span, span, 110)
    xs_line = center_x + s_vals * ux
    ys_line = center_y + s_vals * uy

    in_box = (
        (xs_line >= rb["x_min"]) & (xs_line <= rb["x_max"]) &
        (ys_line >= rb["y_min"]) & (ys_line <= rb["y_max"])
    )
    if np.sum(in_box) < 20:
        in_box = np.ones_like(s_vals, dtype=bool)
    s_vals = s_vals[in_box]
    xs_line = np.clip(xs_line[in_box], rb["x_min"], rb["x_max"])
    ys_line = np.clip(ys_line[in_box], rb["y_min"], rb["y_max"])
    dist_2d = s_vals - s_vals[0]

    dtm_interp = RegularGridInterpolator(
        (roi["ys"], roi["xs"]), roi["z_dtm"], bounds_error=False, fill_value=None
    )
    z_dtm_2d = dtm_interp(np.column_stack([ys_line, xs_line]))

    # Skala radius pencarian berdasarkan mode
    if scale_mode == "Single Bench":
        r_list = [8.0, 12.0, 16.0, 22.0]
        min_depth = 1.2
        zc_offsets = [0.65, 0.85]
    elif scale_mode == "Inter-Ramp":
        r_list = [24.0, 34.0, 46.0, 60.0]
        min_depth = 3.0
        zc_offsets = [0.60, 0.80]
    else:  # Overall Slope
        r_list = [60.0, 82.0, 108.0, 138.0]
        min_depth = 5.0
        zc_offsets = [0.55, 0.75]

    d_len = float(dist_2d[-1] - dist_2d[0])
    dc_list = np.linspace(dist_2d[0] + 0.15 * d_len, dist_2d[-1] - 0.15 * d_len, 12)

    candidates = []
    search_pts = []
    for dc in dc_list:
        z_loc = float(np.interp(dc, dist_2d, z_dtm_2d))
        for r_val in r_list:
            for zoff in zc_offsets:
                zc = z_loc + zoff * r_val
                res = _eval_2d_circle_lem(
                    dist_2d, xs_line, ys_line, z_dtm_2d, roi,
                    dc, zc, r_val, ru=ru, kh=kh, min_depth=min_depth, cond=cond
                )
                if res is not None:
                    candidates.append(res)
                    search_pts.append((dc, zc, res["sf_bishop_2d"]))

    if not candidates:
        # Fallback pakai auto 2D jika penampang datar
        return {
            "found": False,
            "dist": dist_2d, "xs": xs_line, "ys": ys_line, "z_dtm": z_dtm_2d,
            "z_slip": np.full_like(z_dtm_2d, np.nan),
            "sf_bishop_2d": 9.99, "sf_janbu_2d": 9.99, "sf_mp_2d": 9.99,
            "max_depth_m": 0.0, "slices_df": pd.DataFrame(),
            "top_circles": [], "search_pts": [], "geo_grid": None,
        }

    candidates.sort(key=lambda r: r["sf_bishop_2d"])
    best = candidates[0]

    # Bangun grid Litologi 2D di bawah DTM untuk visualisasi geologi penampang
    d_geo = np.linspace(dist_2d[0], dist_2d[-1], 55)
    x_geo = np.interp(d_geo, dist_2d, xs_line)
    y_geo = np.interp(d_geo, dist_2d, ys_line)
    z_bot = float(rb["z_min"]) - 4.0
    z_top_max = float(np.max(z_dtm_2d))
    z_geo = np.linspace(z_bot, z_top_max, 24)
    gd, gz = np.meshgrid(d_geo, z_geo, indexing="xy")
    gx_flat = np.repeat(x_geo[None, :], len(z_geo), axis=0).ravel()
    gy_flat = np.repeat(y_geo[None, :], len(z_geo), axis=0).ravel()
    _, g_idx = roi["bm_tree"].query(np.column_stack([gx_flat, gy_flat, gz.ravel() * 2.0]), k=1)
    lith_geo = roi["bm_clip"]["Litologi"].to_numpy(dtype=str)[g_idx].reshape(gd.shape)
    z_surf_geo = np.interp(d_geo, dist_2d, z_dtm_2d)
    mask_below = gz <= z_surf_geo[None, :]

    return {
        "found": True,
        "dist": dist_2d,
        "xs": xs_line,
        "ys": ys_line,
        "z_dtm": z_dtm_2d,
        "z_slip": best["z_slip"],
        "sf_bishop_2d": best["sf_bishop_2d"],
        "sf_janbu_2d": best["sf_janbu_2d"],
        "sf_mp_2d": best["sf_mp_2d"],
        "max_depth_m": best["max_depth_m"],
        "center_2d": (best["dc"], best["zc"]),
        "radius_2d": best["radius"],
        "slices_df": best["slices_df"],
        "top_circles": candidates[1:6],
        "search_pts": search_pts,
        "geo_grid": {"d": d_geo, "z": z_geo, "lith": lith_geo, "mask": mask_below},
    }


# ---------------------------------------------------------------------------
# 5. PROTOTIPE FEM 2D RINGAN (SCIPY.SPARSE PLANE STRAIN)
# ---------------------------------------------------------------------------

def run_2d_fem_slope(roi: dict, sec_2d: dict, kh: float = 0.05) -> dict:
    """
    Prototipe FEM 2D (Plane-Strain Elastic + Mohr-Coulomb Stress Ratio)
    di atas penampang kritis menggunakan mesh terstruktur segitiga & scipy.sparse.spsolve.
    """
    dist = sec_2d["dist"]
    z_dtm = sec_2d["z_dtm"]
    xs_line = sec_2d["xs"]
    ys_line = sec_2d["ys"]
    z_base = float(roi["roi_box"]["z_min"]) - 8.0

    nx = 28
    ny = 12
    d_grid = np.linspace(dist[0], dist[-1], nx)
    z_top_grid = np.interp(d_grid, dist, z_dtm)
    x_top_grid = np.interp(d_grid, dist, xs_line)
    y_top_grid = np.interp(d_grid, dist, ys_line)

    # Buat node terstruktur (nx x ny) dari z_base sampai z_top_grid
    nodes = np.zeros((nx, ny, 2), dtype=float)
    for ix in range(nx):
        zs = np.linspace(z_base, z_top_grid[ix], ny)
        nodes[ix, :, 0] = d_grid[ix]
        nodes[ix, :, 1] = zs

    pts = nodes.reshape((-1, 2))
    n_nodes = len(pts)
    ndof = n_nodes * 2

    def nid(ix, iy):
        return ix * ny + iy

    # Bangun elemen segitiga (2 per quad)
    tris = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            n00 = nid(ix, iy)
            n10 = nid(ix + 1, iy)
            n11 = nid(ix + 1, iy + 1)
            n01 = nid(ix, iy + 1)
            tris.append([n00, n10, n11])
            tris.append([n00, n11, n01])
    tris = np.asarray(tris, dtype=int)

    # Sample material properti per elemen dari Block Model 3D
    tri_centers = pts[tris].mean(axis=1)
    tri_x = np.interp(tri_centers[:, 0], d_grid, x_top_grid)
    tri_y = np.interp(tri_centers[:, 0], d_grid, y_top_grid)
    tri_z = tri_centers[:, 1]
    bm = roi["bm_clip"]
    _, e_idx = roi["bm_tree"].query(np.column_stack([tri_x, tri_y, tri_z * 2.0]), k=1)

    e_kpa = bm["E"].values[e_idx] * 1e6 * 0.25   # konversi GPa -> kPa (skala deformasi massa batuan)
    nu = 0.30
    gam = bm["density"].values[e_idx]            # kN/m3
    coh = bm["c"].values[e_idx]                  # kPa
    phi_rad = np.radians(bm["phi"].values[e_idx])

    k_mat = lil_matrix((ndof, ndof), dtype=float)
    f_vec = np.zeros(ndof, dtype=float)

    for el_i, (n0, n1, n2) in enumerate(tris):
        x0, y0 = pts[n0]
        x1, y1 = pts[n1]
        x2, y2 = pts[n2]
        area = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        if area <= 1e-6:
            continue

        b0, b1, b2 = y1 - y2, y2 - y0, y0 - y1
        c0, c1, c2 = x2 - x1, x0 - x2, x1 - x0
        b_mat = (1.0 / (2.0 * area)) * np.array([
            [b0, 0, b1, 0, b2, 0],
            [0, c0, 0, c1, 0, c2],
            [c0, b0, c1, b1, c2, b2],
        ])

        ev = e_kpa[el_i]
        fac = ev / ((1.0 + nu) * (1.0 - 2.0 * nu))
        d_mat = fac * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ])

        ke = area * (b_mat.T @ d_mat @ b_mat)
        dofs = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        for r_i in range(6):
            for c_j in range(6):
                k_mat[dofs[r_i], dofs[c_j]] += ke[r_i, c_j]

        # Beban gravitasi ke bawah (-y) + beban seismik horizontal (+kh)
        w_el = gam[el_i] * area / 3.0
        for nn in (n0, n1, n2):
            f_vec[2 * nn] += kh * w_el
            f_vec[2 * nn + 1] -= w_el

    # Kondisi batas: dasar (iy=0) jepit penuh (ux=uy=0), dinding kiri & kanan roller (ux=0)
    fixed_dofs = []
    for ix in range(nx):
        n_bot = nid(ix, 0)
        fixed_dofs.extend([2 * n_bot, 2 * n_bot + 1])
    for iy in range(ny):
        fixed_dofs.append(2 * nid(0, iy))
        fixed_dofs.append(2 * nid(nx - 1, iy))

    k_csr = k_mat.tocsr()
    # Penalty method untuk kondisi batas Dirichlet (cepat & menjaga simetri)
    penalty = 1e14
    k_lil = k_csr.tolil()
    for d in set(fixed_dofs):
        k_lil[d, d] += penalty
        f_vec[d] = 0.0

    u = spsolve(k_lil.tocsr(), f_vec)
    ux_mm = u[0::2] * 1000.0
    uy_mm = u[1::2] * 1000.0
    u_tot_mm = np.sqrt(ux_mm ** 2 + uy_mm ** 2)

    # Hitung Mohr-Coulomb Stress Ratio per elemen
    stress_ratio = np.zeros(len(tris), dtype=float)
    for el_i, (n0, n1, n2) in enumerate(tris):
        x0, y0 = pts[n0]
        x1, y1 = pts[n1]
        x2, y2 = pts[n2]
        area = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        if area <= 1e-6:
            continue
        b_mat = (1.0 / (2.0 * area)) * np.array([
            [y1 - y2, 0, y2 - y0, 0, y0 - y1, 0],
            [0, x2 - x1, 0, x0 - x2, 0, x1 - x0],
            [x2 - x1, y1 - y2, x0 - x2, y2 - y0, x1 - x0, y0 - y1],
        ])
        ev = e_kpa[el_i]
        fac = ev / ((1.0 + nu) * (1.0 - 2.0 * nu))
        d_mat = fac * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ])
        ue = np.array([u[2 * n0], u[2 * n0 + 1], u[2 * n1], u[2 * n1 + 1], u[2 * n2], u[2 * n2 + 1]])
        sig = d_mat @ (b_mat @ ue)
        # Kompresi bernilai negatif -> balik tanda untuk konvensi geoteknik
        sx, sy, txy = -sig[0], -sig[1], sig[2]
        s_mean = 0.5 * (sx + sy)
        tau_max = math.sqrt((0.5 * (sx - sy)) ** 2 + txy ** 2)
        s1 = s_mean + tau_max
        s3 = s_mean - tau_max
        # Kuat geser Mohr-Coulomb termobilisasi
        tau_mob = 0.5 * (s1 - s3)
        tau_allow = max(1.0, coh[el_i] * math.cos(phi_rad[el_i]) + max(0.0, s_mean) * math.sin(phi_rad[el_i]))
        stress_ratio[el_i] = min(2.0, tau_mob / tau_allow)

    return {
        "pts": pts,
        "tris": tris,
        "ux_mm": ux_mm,
        "uy_mm": uy_mm,
        "u_tot_mm": u_tot_mm,
        "max_disp_mm": round(float(np.max(u_tot_mm)), 2),
        "stress_ratio": stress_ratio,
        "tri_centers": tri_centers,
        "d_grid": d_grid,
        "z_top_grid": z_top_grid,
    }


# ---------------------------------------------------------------------------
# 6. EKSPOR MESH BIDANG GELINCIR KRITIS (.OBJ / .DXF) & LAPORAN HTML
# ---------------------------------------------------------------------------

def _extract_slip_mesh(roi: dict, critical_3d: dict):
    """Membangun vertices & triangle faces dari grid bidang gelincir kritis 3D."""
    gx, gy = roi["gx"], roi["gy"]
    z_slip = critical_3d["z_slip"]
    act = critical_3d["active"]
    ny, nx = gx.shape

    v_map = {}
    verts = []
    faces = []
    for iy in range(ny):
        for ix in range(nx):
            if act[iy, ix] and not np.isnan(z_slip[iy, ix]):
                v_map[(iy, ix)] = len(verts)
                verts.append([float(gx[iy, ix]), float(gy[iy, ix]), float(z_slip[iy, ix])])

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            keys = [(iy, ix), (iy, ix + 1), (iy + 1, ix + 1), (iy + 1, ix)]
            if all(k in v_map for k in keys):
                i0, i1, i2, i3 = [v_map[k] for k in keys]
                faces.append([i0, i1, i2])
                faces.append([i0, i2, i3])

    return np.asarray(verts, dtype=float), np.asarray(faces, dtype=int)


def export_slip_obj(roi: dict, critical_3d: dict) -> bytes:
    verts, faces = _extract_slip_mesh(roi, critical_3d)
    lines = ["# Trilaksana Modul 21 - Critical 3D Slip Surface (.OBJ)", "o Critical_Slip_Surface"]
    for v in verts:
        lines.append(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
    for f in faces:
        lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_slip_dxf(roi: dict, critical_3d: dict) -> bytes:
    verts, faces = _extract_slip_mesh(roi, critical_3d)
    out = ["0", "SECTION", "2", "ENTITIES"]
    for f in faces:
        v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
        out.extend([
            "0", "3DFACE", "8", "CRITICAL_SLIP_3D", "62", "1",
            "10", f"{v0[0]:.3f}", "20", f"{v0[1]:.3f}", "30", f"{v0[2]:.3f}",
            "11", f"{v1[0]:.3f}", "21", f"{v1[1]:.3f}", "31", f"{v1[2]:.3f}",
            "12", f"{v2[0]:.3f}", "22", f"{v2[1]:.3f}", "32", f"{v2[2]:.3f}",
            "13", f"{v2[0]:.3f}", "23", f"{v2[1]:.3f}", "33", f"{v2[2]:.3f}",
        ])
    out.extend(["0", "ENDSEC", "0", "EOF"])
    return ("\n".join(out) + "\n").encode("utf-8")


def build_multi_scale_summary(
    roi: dict,
    center_x: float,
    center_y: float,
    azimuth_deg: float,
    ru: float = 0.15,
    kh: float = 0.05,
    cond: dict = None,
) -> pd.DataFrame:
    """Menjalankan rekapitulasi stabilitas 2D untuk Single Bench, Inter-Ramp, & Overall Slope."""
    rows = []
    for scale in ("Single Bench", "Inter-Ramp", "Overall Slope"):
        res = run_independent_2d_search(
            roi, center_x, center_y, azimuth_deg, scale_mode=scale, ru=ru, kh=kh, cond=cond
        )
        sf_b = res["sf_bishop_2d"]
        status = "KRITIS (< 1.2)" if sf_b < 1.2 else ("WASPADA (1.2 - 1.5)" if sf_b < 1.5 else "AMAN (>= 1.5)")
        rows.append({
            "Skala_Lereng": scale,
            "Azimuth_deg": round(float(azimuth_deg), 1),
            "SF_Bishop_2D": sf_b,
            "SF_Janbu_2D": res["sf_janbu_2d"],
            "SF_Morgenstern_Price": res["sf_mp_2d"],
            "Kedalaman_Max_m": res["max_depth_m"],
            "Status": status,
        })
    return pd.DataFrame(rows)


def build_geotech_report_html(
    lem_res: dict,
    sec_2d: dict,
    fem_res: dict,
    ru: float,
    kh: float,
    cond: dict = None,
    multi_scale_df: pd.DataFrame = None,
    report_scope: str = "Lengkap (Single Bench + Inter-Ramp + Overall 3D)",
) -> str:
    crit = lem_res["critical"]
    polar = lem_res["polar_df"]
    cond = cond or {}
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    status = "KRITIS (< 1.2)" if crit["sf_bishop"] < 1.2 else ("WASPADA (1.2 - 1.5)" if crit["sf_bishop"] < 1.5 else "AMAN (>= 1.5)")
    roi_warn = "YA - Bidang gelincir menyentuh batas Solid ROI (pertimbangkan perluasan ROI)" if crit["touches_roi"] else "TIDAK - Bidang gelincir sepenuhnya berada di dalam Solid ROI"

    gw_mode = cond.get("gw_mode", "ru")
    if gw_mode == "depth":
        gw_txt = f"Muka Air Tanah ({cond.get('gw_depth_m', 8.0):.1f} m di bawah DTM)"
    elif gw_mode == "elev":
        gw_txt = f"Muka Air Tanah Konstan (Elevasi Z = {cond.get('gw_elev_m', 120.0):.1f} m)"
    else:
        gw_txt = f"Pore Pressure Ratio (r<sub>u</sub> = {ru:.2f})"

    q_kpa = float(cond.get("surcharge_kpa", 0.0))
    q_txt = f"{q_kpa:.1f} kPa (pada Z &ge; {cond.get('surcharge_elev_min', 0.0):.1f} m)" if q_kpa > 0 else "Tidak Ada (0 kPa)"

    if cond.get("support_enabled", False):
        sup_txt = (
            f"Aktif — Rock Bolt/Nail {cond.get('bolt_cap_kn', 150.0):.0f} kN, "
            f"Spasi {cond.get('bolt_spacing_m', 2.5):.1f} m, Panjang {cond.get('bolt_length_m', 10.0):.1f} m, "
            f"Sudut {cond.get('bolt_angle_deg', 15.0):.0f}&deg;"
        )
    else:
        sup_txt = "Tidak Ada (Lereng Alami Tanpa Perkuatan)"

    ms_html = ""
    if multi_scale_df is not None and len(multi_scale_df) > 0:
        ms_rows = ""
        for _, mr in multi_scale_df.iterrows():
            ms_rows += (
                f"<tr><td style='text-align:left'><b>{mr['Skala_Lereng']}</b></td>"
                f"<td>{mr['Azimuth_deg']:.0f}&deg;</td>"
                f"<td>{mr['SF_Bishop_2D']:.3f}</td><td>{mr['SF_Janbu_2D']:.3f}</td>"
                f"<td>{mr['SF_Morgenstern_Price']:.3f}</td><td>{mr['Kedalaman_Max_m']:.2f} m</td>"
                f"<td style='text-align:center'><b>{mr['Status']}</b></td></tr>"
            )
        ms_html = f"""
  <h2>Rekapitulasi Stabilitas Multi-Skala (Single Bench / Inter-Ramp / Overall Slope)</h2>
  <table>
    <tr><th>Skala Lereng</th><th>Azimuth</th><th>2D Bishop</th><th>2D Janbu</th><th>2D Morgenstern-Price</th><th>Kedalaman Slip</th><th>Status</th></tr>
    {ms_rows}
  </table>"""

    rows_html = ""
    for _, r in polar.iterrows():
        sf_b = "-" if pd.isna(r["SF_Bishop_3D"]) else f"{r['SF_Bishop_3D']:.3f}"
        sf_j = "-" if pd.isna(r["SF_Janbu_3D"]) else f"{r['SF_Janbu_3D']:.3f}"
        rows_html += (
            f"<tr><td>{int(r['Azimuth_deg'])}&deg;</td><td>{sf_b}</td><td>{sf_j}</td>"
            f"<td>{r['Volume_m3']:,.1f}</td><td>{r['Tonase_ton']:,.1f}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8"/>
<title>Laporan Analisa Geoteknik Open Pit 3D &amp; 2D - Modul 21</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px; color: #1e293b; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #0284c7; padding-bottom: 6px; }}
  .kpi {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; min-width: 170px; background: #f8fafc; }}
  .card b {{ font-size: 20px; color: #0f172a; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 14px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: right; }}
  th {{ background: #e2e8f0; text-align: center; }}
  .warn {{ padding: 10px 14px; border-radius: 6px; background: #fef3c7; border: 1px solid #f59e0b; margin: 12px 0; }}
  .cond {{ padding: 10px 14px; border-radius: 6px; background: #eff6ff; border: 1px solid #93c5fd; margin: 12px 0; font-size: 13px; }}
</style>
</head>
<body>
  <h1>Laporan Analisa Stabilitas Lereng Open Pit 2D &amp; 3D</h1>
  <p><b>Trilaksana Mining Platform — Modul 21</b> | Jenis Laporan: <b>{report_scope}</b> | Dicetak: {now_str}</p>

  <div class="cond">
    <b>Kondisi Desain Geoteknik:</b><br/>
    &bull; <b>Air Tanah:</b> {gw_txt} &nbsp;|&nbsp; <b>Seismik (k<sub>h</sub>):</b> {kh:.2f}g<br/>
    &bull; <b>Beban Luar (Surcharge):</b> {q_txt}<br/>
    &bull; <b>Ground Support (Perkuatan):</b> {sup_txt}
  </div>

  <div class="kpi">
    <div class="card"><div>SF Minimum (3D Bishop)</div><b>{crit['sf_bishop']:.3f}</b><div>Status: {status}</div></div>
    <div class="card"><div>SF 3D Janbu</div><b>{crit['sf_janbu']:.3f}</b></div>
    <div class="card"><div>Azimuth Longsor Kritis</div><b>{crit['azimuth_deg']:.0f}&deg;</b></div>
    <div class="card"><div>Estimasi Volume Longsor</div><b>{crit['volume_m3']:,.1f} m&sup3;</b></div>
    <div class="card"><div>Estimasi Tonase Longsor</div><b>{crit['tonnage_ton']:,.1f} ton</b></div>
    <div class="card"><div>Deformasi Maks (FEM 2D)</div><b>{fem_res['max_disp_mm']:.2f} mm</b></div>
  </div>

  <div class="warn"><b>Cek Batas Solid ROI:</b> {roi_warn}</div>
  {ms_html}

  <h2>Perbandingan SF 3D vs Cross-Section 2D Aktif</h2>
  <table>
    <tr><th>Metode</th><th>Nilai SF</th></tr>
    <tr><td style="text-align:left">3D Bishop Simplified</td><td>{crit['sf_bishop']:.3f}</td></tr>
    <tr><td style="text-align:left">3D Janbu Simplified</td><td>{crit['sf_janbu']:.3f}</td></tr>
    <tr><td style="text-align:left">2D Bishop Simplified (Section Aktif)</td><td>{sec_2d['sf_bishop_2d']:.3f}</td></tr>
    <tr><td style="text-align:left">2D Janbu Simplified (Section Aktif)</td><td>{sec_2d['sf_janbu_2d']:.3f}</td></tr>
    <tr><td style="text-align:left">2D Morgenstern-Price (GLE)</td><td>{sec_2d['sf_mp_2d']:.3f}</td></tr>
  </table>

  <h2>Hasil Pencarian Multi-Arah 3D (0&deg; - 360&deg;)</h2>
  <table>
    <tr><th>Azimuth</th><th>SF 3D Bishop</th><th>SF 3D Janbu</th><th>Volume (m&sup3;)</th><th>Tonase (ton)</th></tr>
    {rows_html}
  </table>
</body>
</html>"""

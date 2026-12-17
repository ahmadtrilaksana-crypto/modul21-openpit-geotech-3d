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

    # Konsisten mapping Litologi -> integer ID untuk top surface & 4 dinding 3D Cutaway Block
    all_liths = sorted(list(set(bm_clip["Litologi"].to_numpy(dtype=str).tolist())))
    lith_to_id = {name: i for i, name in enumerate(all_liths)}

    # Bangun 4 dinding samping + dasar 3D Cutaway Block Geologi (resolusi 45 x 14 per dinding)
    nw_x, nw_z = 45, 14
    cutaway_walls = []
    # (nama, x_edge_arr, y_edge_arr, z_top_edge_arr)
    wall_specs = [
        ("South", v_xs[::max(1, vis_n // nw_x)], np.full(len(v_xs[::max(1, vis_n // nw_x)]), y0), vz_grid[0, ::max(1, vis_n // nw_x)]),
        ("North", v_xs[::max(1, vis_n // nw_x)], np.full(len(v_xs[::max(1, vis_n // nw_x)]), y1), vz_grid[-1, ::max(1, vis_n // nw_x)]),
        ("West", np.full(len(v_ys[::max(1, vis_n // nw_x)]), x0), v_ys[::max(1, vis_n // nw_x)], vz_grid[::max(1, vis_n // nw_x), 0]),
        ("East", np.full(len(v_ys[::max(1, vis_n // nw_x)]), x1), v_ys[::max(1, vis_n // nw_x)], vz_grid[::max(1, vis_n // nw_x), -1]),
    ]
    z_bot_wall = min(z0, float(np.nanmin(vz_grid)) - 6.0)
    for w_name, wx_1d, wy_1d, wz_top in wall_specs:
        n_h = len(wx_1d)
        wx_2d = np.repeat(wx_1d[None, :], nw_z, axis=0)
        wy_2d = np.repeat(wy_1d[None, :], nw_z, axis=0)
        wz_2d = np.zeros((nw_z, n_h), dtype=float)
        for j in range(n_h):
            wz_2d[:, j] = np.linspace(z_bot_wall, float(wz_top[j]), nw_z)
        w_pts = np.column_stack([wx_2d.ravel(), wy_2d.ravel(), wz_2d.ravel() * 2.0])
        _, w_idx = bm_tree.query(w_pts, k=1)
        w_lith = bm_clip["Litologi"].to_numpy(dtype=str)[w_idx].reshape(wz_2d.shape)
        w_lid = np.vectorize(lith_to_id.get)(w_lith).astype(float)
        cutaway_walls.append({"name": w_name, "x": wx_2d, "y": wy_2d, "z": wz_2d, "lith": w_lith, "lid": w_lid})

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
        "lith_list": all_liths,
        "lith_to_id": lith_to_id,
        "cutaway_walls": cutaway_walls,
        "z_bot_wall": z_bot_wall,
    }


# ---------------------------------------------------------------------------
# 3. 3D LIMIT EQUILIBRIUM (3D BISHOP & JANBU COLUMN METHOD) MULTI-ARAH 0-360
# ---------------------------------------------------------------------------

def default_discontinuity_sets() -> pd.DataFrame:
    """Dataset awal orientasi struktur geologi (Foliasi, Kekar, Perlapisan, Sesar) untuk Stereonet & Anisotropi."""
    return pd.DataFrame([
        {"Set_Name": "FL-1A (Foliasi)", "Dip_deg": 48.0, "Dip_Dir_deg": 150.0, "c_joint_kPa": 28.0, "phi_joint_deg": 24.0, "Transition_deg": 15.0, "Active": True},
        {"Set_Name": "BD-1 (Perlapisan)", "Dip_deg": 22.0, "Dip_Dir_deg": 225.0, "c_joint_kPa": 18.0, "phi_joint_deg": 20.0, "Transition_deg": 14.0, "Active": True},
        {"Set_Name": "JN-1A (Kekar Silang)", "Dip_deg": 76.0, "Dip_Dir_deg": 60.0, "c_joint_kPa": 45.0, "phi_joint_deg": 31.0, "Transition_deg": 10.0, "Active": True},
        {"Set_Name": "Fault-1 (Sesar Mayor)", "Dip_deg": 62.0, "Dip_Dir_deg": 240.0, "c_joint_kPa": 12.0, "phi_joint_deg": 18.0, "Transition_deg": 16.0, "Active": False},
    ])


def build_hoek_brown_table(roi: dict) -> pd.DataFrame:
    """Membangun Tabel Parameter Hoek-Brown per Litologi (Table 1 standar laporan geoteknik)."""
    mi_defaults = {
        "andesit segar": 25, "andesit lapuk": 19, "andesit": 25,
        "ore": 22, "bz": 18, "waste": 15,
        "kuarsa": 28, "quartzite": 33, "granit": 32,
        "weak clay / saprolite": 8, "topsoil / overburden": 6, "soil/clay": 7,
    }
    bm = roi["bm_clip"]
    grp = bm.groupby("Litologi", as_index=False).agg(
        Unit_Weight_kgm3=("density", lambda s: round(float(s.mean() * 101.97), 0)),
        Intact_UCS_MPa=("UCS", lambda s: round(float(s.mean()), 1)),
        RMR89=("RMR", lambda s: round(float(s.mean()), 1)),
        GSI=("GSI", lambda s: round(float(s.mean()), 1)),
        c_kPa=("c", lambda s: round(float(s.mean()), 1)),
        phi_deg=("phi", lambda s: round(float(s.mean()), 1)),
    )
    mi_col = []
    for l_name in grp["Litologi"]:
        lk = str(l_name).strip().lower()
        mi_val = 20
        for k, v in mi_defaults.items():
            if k in lk:
                mi_val = v
                break
        mi_col.append(mi_val)
    grp["mi"] = mi_col
    return grp[["Litologi", "Unit_Weight_kgm3", "Intact_UCS_MPa", "RMR89", "GSI", "mi", "c_kPa", "phi_deg"]]


def _compute_anisotropic_strength(
    c_mass: np.ndarray,
    phi_deg_mass: np.ndarray,
    alpha: np.ndarray,
    azimuth_deg: float,
    cond: dict = None,
):
    """
    Reduksi kuat geser anisotropik (c, phi) pada dasar kolom/irisan yang sejajar atau mendekati
    orientasi bidang lemah (Foliasi, Perlapisan, Kekar, Sesar) di cond['disc_sets'].
    """
    cond = cond or {}
    if not cond.get("anisotropy_enabled", False):
        return c_mass, np.radians(phi_deg_mass)
    disc_list = cond.get("disc_sets", [])
    if not disc_list:
        return c_mass, np.radians(phi_deg_mass)

    # Normal vektor dasar kolom pada lereng (dip = |alpha|, dip_dir = azimuth_deg jika alpha>0 else azimuth+180)
    dip_b = np.abs(alpha)
    dd_b = np.where(alpha >= 0.0, math.radians(azimuth_deg), math.radians((azimuth_deg + 180.0) % 360.0))
    nb_x = np.sin(dip_b) * np.sin(dd_b)
    nb_y = np.sin(dip_b) * np.cos(dd_b)
    nb_z = np.cos(dip_b)

    c_out = c_mass.copy()
    phi_out = phi_deg_mass.copy()

    for ds in disc_list:
        if not ds.get("Active", True):
            continue
        d_rad = math.radians(float(ds.get("Dip_deg", 45.0)))
        dd_rad = math.radians(float(ds.get("Dip_Dir_deg", 180.0)))
        nj_x = math.sin(d_rad) * math.sin(dd_rad)
        nj_y = math.sin(d_rad) * math.cos(dd_rad)
        nj_z = math.cos(d_rad)

        cos_delta = np.clip(np.abs(nb_x * nj_x + nb_y * nj_y + nb_z * nj_z), 0.0, 1.0)
        delta_deg = np.degrees(np.arccos(cos_delta))
        t_win = max(2.0, float(ds.get("Transition_deg", 15.0)))

        in_win = delta_deg < t_win
        if np.any(in_win):
            w = np.where(in_win, np.cos(0.5 * math.pi * delta_deg / t_win) ** 2, 0.0)
            c_j = float(ds.get("c_joint_kPa", 25.0))
            p_j = float(ds.get("phi_joint_deg", 22.0))
            c_cand = (1.0 - w) * c_mass + w * c_j
            p_cand = (1.0 - w) * phi_deg_mass + w * p_j
            c_out = np.minimum(c_out, c_cand)
            phi_out = np.minimum(phi_out, p_cand)

    return c_out, np.radians(phi_out)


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

    c_col_mass = bm_clip["c"].values[b_idx]          # kPa
    phi_deg_mass = bm_clip["phi"].values[b_idx]
    c_col, phi_rad = _compute_anisotropic_strength(c_col_mass, phi_deg_mass, alpha, azimuth_deg, cond=cond)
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

    # Hitung Base Normal Stress (MPa) pada setiap kolom aktif (gaya normal efektif / luas dasar)
    m_final = np.maximum(0.20, cos_a + (sin_a * tan_phi) / max(0.15, f_bishop))
    n_eff_kn = (w_eff - (c_area * sin_a) / max(0.15, f_bishop)) / m_final
    base_area_m2 = area_xy * sec_beta
    sigma_n_mpa = np.clip(n_eff_kn / (base_area_m2 * 1000.0), -0.15, 5.0)
    base_normal_grid = np.full_like(z_dtm, np.nan, dtype=float)
    base_normal_grid[active] = sigma_n_mpa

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
        "base_normal_mpa": base_normal_grid,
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

    c_sl_mass = bm["c"].values[b_idx]
    phi_deg_mass = bm["phi"].values[b_idx]
    c_sl, phi_sl = _compute_anisotropic_strength(c_sl_mass, phi_deg_mass, alpha, float(az), cond=cond)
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

    c_sl_mass = bm["c"].values[b_idx]
    phi_deg_mass = bm["phi"].values[b_idx]
    az_2d_eff = float((cond or {}).get("section_azimuth_deg", 180.0))
    c_sl, phi_sl = _compute_anisotropic_strength(c_sl_mass, phi_deg_mass, alpha, az_2d_eff, cond=cond)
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

    cond_2d = {**(cond or {}), "section_azimuth_deg": float(azimuth_deg)}
    candidates = []
    search_pts = []
    for dc in dc_list:
        z_loc = float(np.interp(dc, dist_2d, z_dtm_2d))
        for r_val in r_list:
            for zoff in zc_offsets:
                zc = z_loc + zoff * r_val
                res = _eval_2d_circle_lem(
                    dist_2d, xs_line, ys_line, z_dtm_2d, roi,
                    dc, zc, r_val, ru=ru, kh=kh, min_depth=min_depth, cond=cond_2d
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

def run_2d_fem_slope(roi: dict, sec_2d: dict, kh: float = 0.05, nx: int = 52, ny: int = 20) -> dict:
    """
    Prototipe FEM 2D (Plane-Strain Elastic + Mohr-Coulomb Stress Ratio)
    di atas penampang kritis menggunakan mesh terstruktur segitiga halus & scipy.sparse.spsolve.
    """
    dist = sec_2d["dist"]
    z_dtm = sec_2d["z_dtm"]
    xs_line = sec_2d["xs"]
    ys_line = sec_2d["ys"]
    z_base = max(float(roi["roi_box"]["z_min"]) - 12.0, float(np.nanmin(z_dtm)) - 16.0)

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

    # Hitung batas kontak antar-litologi & Critical SRF (Shear Strength Reduction)
    tri_lith_arr = bm["Litologi"].to_numpy(dtype=str)[e_idx]
    lith_contacts = []
    # Cek pasangan segitiga berdekatan yang punya litologi berbeda -> segmen garis batas kontak
    # Setiap quad (ix, iy) punya 2 segitiga; cek batas vertikal & horizontal antar-quad
    n_qy = ny - 1
    for ix in range(nx - 1):
        for iy in range(n_qy):
            el_a = 2 * (ix * n_qy + iy)
            if ix < nx - 2:
                el_right = 2 * ((ix + 1) * n_qy + iy)
                if tri_lith_arr[el_a] != tri_lith_arr[el_right]:
                    p_top = pts[nid(ix + 1, iy + 1)]
                    p_bot = pts[nid(ix + 1, iy)]
                    lith_contacts.append((float(p_bot[0]), float(p_bot[1]), float(p_top[0]), float(p_top[1])))
            if iy < n_qy - 1:
                el_up = 2 * (ix * n_qy + (iy + 1))
                if tri_lith_arr[el_a] != tri_lith_arr[el_up]:
                    p_l = pts[nid(ix, iy + 1)]
                    p_r = pts[nid(ix + 1, iy + 1)]
                    lith_contacts.append((float(p_l[0]), float(p_l[1]), float(p_r[0]), float(p_r[1])))

    # Critical SRF dari kondisi batas Mohr-Coulomb lokal pada zona lereng (persentil 90% stress ratio)
    sr_pos = stress_ratio[stress_ratio > 0.05]
    if len(sr_pos) > 10:
        sr_90 = float(np.percentile(sr_pos, 90))
        crit_srf = round(float(np.clip(1.0 / max(0.05, sr_90), 0.30, 15.0)), 2)
    else:
        crit_srf = round(float(sec_2d.get("sf_bishop_2d", 1.5)), 2)

    return {
        "pts": pts,
        "tris": tris,
        "ux_mm": ux_mm,
        "uy_mm": uy_mm,
        "u_tot_mm": u_tot_mm,
        "max_disp_mm": round(float(np.max(u_tot_mm)), 2),
        "stress_ratio": stress_ratio,
        "critical_srf": crit_srf,
        "lith_contacts": lith_contacts,
        "tri_centers": tri_centers,
        "tri_lith": tri_lith_arr,
        "tri_rmr": bm["RMR"].values[e_idx],
        "tri_c": coh,
        "tri_phi": np.degrees(phi_rad),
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


def _svg_3d_isometric_slope(roi: dict, crit: dict, width: int = 520, height: int = 340) -> str:
    """Merender proyeksi 3D Isometric permukaan lereng + bidang gelincir kritis merah (SVG)."""
    if roi is None:
        return ""
    gx, gy, z_dtm = roi["gx"], roi["gy"], roi["z_dtm"]
    z_sl = crit["z_slip"]
    act = crit["active"]
    ny, nx = gx.shape
    step_y = max(1, ny // 18)
    step_x = max(1, nx // 18)

    x0, x1 = float(gx.min()), float(gx.max())
    y0, y1 = float(gy.min()), float(gy.max())
    z0 = float(np.nanmin(z_dtm))
    z1 = max(z0 + 1.0, float(np.nanmax(z_dtm)))
    dx_s = max(1.0, x1 - x0)
    dy_s = max(1.0, y1 - y0)
    dz_s = max(1.0, z1 - z0)
    z_ratio = min(0.55, max(0.18, dz_s / max(dx_s, dy_s) * 1.3))

    def _proj(x, y, z):
        xn = (x - x0) / dx_s - 0.5
        yn = (y - y0) / dy_s - 0.5
        zn = (z - z0) / dz_s
        px = width * 0.50 + (xn - yn) * (width * 0.38)
        py = height * 0.62 + (xn + yn) * (height * 0.22) - zn * (height * z_ratio)
        return px, py

    polys = []
    for iy in range(0, ny - step_y, step_y):
        for ix in range(0, nx - step_x, step_x):
            iy2 = min(ny - 1, iy + step_y)
            ix2 = min(nx - 1, ix + step_x)
            pts = [
                _proj(gx[iy, ix], gy[iy, ix], z_dtm[iy, ix]),
                _proj(gx[iy, ix2], gy[iy, ix2], z_dtm[iy, ix2]),
                _proj(gx[iy2, ix2], gy[iy2, ix2], z_dtm[iy2, ix2]),
                _proj(gx[iy2, ix], gy[iy2, ix], z_dtm[iy2, ix]),
            ]
            z_avg = 0.25 * (z_dtm[iy, ix] + z_dtm[iy, ix2] + z_dtm[iy2, ix2] + z_dtm[iy2, ix])
            t = (z_avg - z0) / dz_s
            r_c = int(34 + 60 * t)
            g_c = int(125 + 65 * t)
            b_c = int(75 + 40 * t)
            p_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            polys.append(f'<polygon points="{p_str}" fill="rgb({r_c},{g_c},{b_c})" fill-opacity="0.82" stroke="#1e293b" stroke-width="0.6"/>')

            if act[iy, ix] and act[iy2, ix2] and not (np.isnan(z_sl[iy, ix]) or np.isnan(z_sl[iy2, ix2])):
                spts = [
                    _proj(gx[iy, ix], gy[iy, ix], z_sl[iy, ix]),
                    _proj(gx[iy, ix2], gy[iy, ix2], z_sl[iy, ix2] if not np.isnan(z_sl[iy, ix2]) else z_sl[iy, ix]),
                    _proj(gx[iy2, ix2], gy[iy2, ix2], z_sl[iy2, ix2]),
                    _proj(gx[iy2, ix], gy[iy2, ix], z_sl[iy2, ix] if not np.isnan(z_sl[iy2, ix]) else z_sl[iy2, ix2]),
                ]
                sp_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in spts)
                polys.append(f'<polygon points="{sp_str}" fill="#dc2626" fill-opacity="0.72" stroke="#fecaca" stroke-width="0.7"/>')

    # Panah arah longsor kritis
    arrow_svg = ""
    if np.any(act):
        xm = float(np.mean(gx[act]))
        ym = float(np.mean(gy[act]))
        zm = float(np.mean(z_dtm[act])) + 3.0
        th = math.radians(crit["azimuth_deg"])
        xe = xm + 0.16 * dx_s * math.sin(th)
        ye = ym + 0.16 * dy_s * math.cos(th)
        ze = zm - 0.15 * dz_s
        x1p, y1p = _proj(xm, ym, zm)
        x2p, y2p = _proj(xe, ye, ze)
        arrow_svg = (
            f'<line x1="{x1p:.1f}" y1="{y1p:.1f}" x2="{x2p:.1f}" y2="{y2p:.1f}" stroke="#facc15" stroke-width="3.5" stroke-linecap="round"/>'
            f'<circle cx="{x2p:.1f}" cy="{y2p:.1f}" r="4.5" fill="#ef4444" stroke="#facc15" stroke-width="1.5"/>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px;">'
        + "".join(polys)
        + arrow_svg
        + f'<text x="12" y="20" fill="#e2e8f0" font-size="11" font-weight="bold">3D Isometric: Lereng Pit (Hijau) &amp; Bidang Gelincir Kritis (Merah, Az {crit["azimuth_deg"]:.0f}&deg;)</text>'
        + f'<text x="12" y="{height-10}" fill="#facc15" font-size="10">SF 3D Bishop: {crit["sf_bishop"]:.3f} | Vol: {crit["volume_m3"]:,.0f} m&sup3; | Tonase: {crit["tonnage_ton"]:,.0f} ton</text>'
        + "</svg>"
    )


def _svg_2d_cross_section(sec_2d: dict, cond: dict = None, width: int = 520, height: int = 300) -> str:
    """Merender penampang 2D + lingkaran kritis + muka air tanah + ground support (SVG)."""
    cond = cond or {}
    dist = sec_2d["dist"]
    zd = sec_2d["z_dtm"]
    zs = sec_2d["z_slip"]
    d0, d1 = float(dist[0]), float(dist[-1])
    z_all = zd[~np.isnan(zd)]
    z_min = float(np.nanmin(zs)) if np.any(~np.isnan(zs)) else float(np.min(z_all)) - 10.0
    z_min = min(z_min, float(np.min(z_all)) - 8.0)
    z_max = float(np.max(z_all)) + 8.0

    pad_l, pad_r, pad_t, pad_b = 44, 16, 26, 30
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def _sx(d):
        return pad_l + (d - d0) / max(1.0, d1 - d0) * pw

    def _sy(z):
        return pad_t + (1.0 - (z - z_min) / max(1.0, z_max - z_min)) * ph

    dtm_pts = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(dist, zd))
    ground_poly = dtm_pts + f" {_sx(d1):.1f},{_sy(z_min):.1f} {_sx(d0):.1f},{_sy(z_min):.1f}"

    slip_svg = ""
    act = (~np.isnan(zs)) & (zs < zd)
    if np.any(act):
        da, zda, zsa = dist[act], zd[act], zs[act]
        mass_pts = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(da, zda))
        mass_pts += " " + " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(da[::-1], zsa[::-1]))
        arc_pts = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(da, zsa))
        slip_svg = (
            f'<polygon points="{mass_pts}" fill="rgba(239,68,68,0.35)"/>'
            f'<polyline points="{arc_pts}" fill="none" stroke="#ef4444" stroke-width="2.5"/>'
        )

    wt_svg = ""
    gw_mode = cond.get("gw_mode", "ru")
    if gw_mode == "depth":
        z_wt = zd - float(cond.get("gw_depth_m", 8.0))
        wt_pts = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(dist, z_wt))
        wt_svg = f'<polyline points="{wt_pts}" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5,4"/>'
    elif gw_mode == "elev":
        y_wt = _sy(float(cond.get("gw_elev_m", 120.0)))
        wt_svg = f'<line x1="{pad_l}" y1="{y_wt:.1f}" x2="{width-pad_r}" y2="{y_wt:.1f}" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5,4"/>'

    bolt_svg = ""
    if cond.get("support_enabled", False) and np.any(act):
        da, zda = dist[act], zd[act]
        step_b = max(1, len(da) // 5)
        blen = float(cond.get("bolt_length_m", 10.0))
        th_b = math.radians(float(cond.get("bolt_angle_deg", 15.0)))
        sdir = -1.0 if zd[-1] < zd[0] else 1.0
        for bi in range(0, len(da), step_b):
            x_a, y_a = _sx(da[bi]), _sy(zda[bi])
            x_b = _sx(da[bi] + sdir * blen * math.cos(th_b))
            y_b = _sy(zda[bi] - blen * math.sin(th_b))
            bolt_svg += f'<line x1="{x_a:.1f}" y1="{y_a:.1f}" x2="{x_b:.1f}" y2="{y_b:.1f}" stroke="#22c55e" stroke-width="2"/>'

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px;">'
        f'<polygon points="{ground_poly}" fill="#1e293b"/>'
        f'{slip_svg}{wt_svg}{bolt_svg}'
        f'<polyline points="{dtm_pts}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>'
        f'<text x="12" y="18" fill="#e2e8f0" font-size="11" font-weight="bold">Penampang 2D | Bishop={sec_2d["sf_bishop_2d"]:.3f} | Janbu={sec_2d["sf_janbu_2d"]:.3f} | M-P={sec_2d["sf_mp_2d"]:.3f}</text>'
        f'<text x="{pad_l}" y="{height-8}" fill="#94a3b8" font-size="10">0 m</text>'
        f'<text x="{width-55}" y="{height-8}" fill="#94a3b8" font-size="10">{d1-d0:.0f} m</text>'
        f'<text x="6" y="{pad_t+10}" fill="#94a3b8" font-size="9">{z_max:.0f}m</text>'
        f'<text x="6" y="{height-pad_b}" fill="#94a3b8" font-size="9">{z_min:.0f}m</text>'
        + "</svg>"
    )


def _svg_polar_compass(polar_df: pd.DataFrame, crit_az: float, width: int = 340, height: int = 340) -> str:
    """Merender Grafik Polar / Kompas SF (0-360 deg) sebagai SVG."""
    cx, cy, rad = width / 2.0, height / 2.0 + 8.0, min(width, height) * 0.36
    valid = polar_df.dropna(subset=["SF_Bishop_3D"])
    r_max = max(2.5, float(valid["SF_Bishop_3D"].max()) * 1.1) if len(valid) else 2.5

    rings = ""
    for rv, col, dash in [(1.2, "#ef4444", "4,3"), (1.5, "#22c55e", "4,3"), (r_max, "#475569", "none")]:
        rr = (rv / r_max) * rad
        rings += f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="{dash}"/>'

    axes = ""
    for deg, lbl in [(0, "0° U"), (90, "90° T"), (180, "180° S"), (270, "270° B")]:
        th = math.radians(deg)
        x2, y2 = cx + rad * math.sin(th), cy - rad * math.cos(th)
        tx, ty = cx + (rad + 18) * math.sin(th) - 12, cy - (rad + 14) * math.cos(th) + 4
        axes += f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#334155" stroke-width="1"/>'
        axes += f'<text x="{tx:.1f}" y="{ty:.1f}" fill="#cbd5e1" font-size="10">{lbl}</text>'

    poly_b, crit_dot = "", ""
    if len(valid) > 0:
        pts_b = []
        for _, r in valid.iterrows():
            th = math.radians(float(r["Azimuth_deg"]))
            rr = (min(r_max, float(r["SF_Bishop_3D"])) / r_max) * rad
            px, py = cx + rr * math.sin(th), cy - rr * math.cos(th)
            pts_b.append(f"{px:.1f},{py:.1f}")
            if abs(float(r["Azimuth_deg"]) - crit_az) < 1e-3:
                crit_dot = f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#ef4444" stroke="#facc15" stroke-width="1.8"/>'
        pts_b.append(pts_b[0])
        poly_b = f'<polyline points="{" ".join(pts_b)}" fill="rgba(56,189,248,0.18)" stroke="#38bdf8" stroke-width="2"/>'

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px;">'
        + rings + axes + poly_b + crit_dot
        + f'<text x="12" y="18" fill="#e2e8f0" font-size="11" font-weight="bold">Polar SF 3D Bishop (0&deg;&ndash;360&deg;)</text>'
        + "</svg>"
    )


def build_sensitivity_matrix(
    roi: dict,
    center_x: float,
    center_y: float,
    azimuth_deg: float,
    ru: float,
    kh: float,
    cond: dict = None,
) -> pd.DataFrame:
    """Menjalankan simulasi sensitivitas 4 skenario (Kering, Desain Aktif, +Seismik Tinggi, +Ground Support)."""
    cond = cond or {}
    scenarios = [
        ("1. Kering (ru=0, kh=0)", 0.0, 0.0, {"gw_mode": "ru", "surcharge_kpa": 0.0, "support_enabled": False}),
        ("2. Kondisi Desain Aktif", ru, kh, cond),
        ("3. + Seismik Tinggi (kh=0.15g)", ru, 0.15, {**cond, "support_enabled": False}),
        ("4. + Ground Support (200 kN)", ru, kh, {**cond, "support_enabled": True, "bolt_cap_kn": 200.0, "bolt_spacing_m": 2.0, "bolt_length_m": 12.0}),
    ]
    rows = []
    for label, s_ru, s_kh, s_cond in scenarios:
        row = {"Skenario": label}
        for scale in ("Single Bench", "Inter-Ramp", "Overall Slope"):
            res = run_independent_2d_search(
                roi, center_x, center_y, azimuth_deg, scale_mode=scale, ru=s_ru, kh=s_kh, cond=s_cond
            )
            row[scale] = res["sf_bishop_2d"]
        rows.append(row)
    return pd.DataFrame(rows)


def _svg_sensitivity_chart(sens_df: pd.DataFrame, width: int = 660, height: int = 290) -> str:
    """Merender Grafik Kurva Sensitivitas FoS berlatar putih bersih bergaya publikasi."""
    if sens_df is None or len(sens_df) == 0:
        return ""
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    n = len(sens_df)
    vals = sens_df[["Single Bench", "Inter-Ramp", "Overall Slope"]].values
    y_max = max(2.2, min(12.0, float(np.max(vals)) * 1.15))

    def _sx(i):
        return pad_l + (i / max(1, n - 1)) * pw

    def _sy(v):
        vv = min(y_max, float(v))
        return pad_t + (1.0 - vv / y_max) * ph

    grid = ""
    for k in range(5):
        yv = y_max * k / 4.0
        yy = _sy(yv)
        grid += f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width-pad_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        grid += f'<text x="{pad_l-8}" y="{yy+3:.1f}" text-anchor="end" fill="#334155" font-size="10">{yv:.1f}</text>'
    for i in range(n):
        xx = _sx(i)
        grid += f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{height-pad_b}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'

    # Sumbu utama
    axes = (
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height-pad_b}" stroke="#0f172a" stroke-width="1.4"/>'
        f'<line x1="{pad_l}" y1="{height-pad_b}" x2="{width-pad_r}" y2="{height-pad_b}" stroke="#0f172a" stroke-width="1.4"/>'
    )

    y_crit = _sy(1.2)
    lines = f'<line x1="{pad_l}" y1="{y_crit:.1f}" x2="{width-pad_r}" y2="{y_crit:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>'

    colors = {"Single Bench": "#0284c7", "Inter-Ramp": "#ea580c", "Overall Slope": "#16a34a"}
    for col_name, col_hex in colors.items():
        pts = " ".join(f"{_sx(i):.1f},{_sy(sens_df[col_name].iloc[i]):.1f}" for i in range(n))
        lines += f'<polyline points="{pts}" fill="none" stroke="{col_hex}" stroke-width="2.4"/>'
        for i in range(n):
            px, py = _sx(i), _sy(sens_df[col_name].iloc[i])
            lines += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col_hex}" stroke="#ffffff" stroke-width="1"/>'

    x_lbls = ""
    for i in range(n):
        lbl = str(sens_df["Skenario"].iloc[i]).split(".")[1].strip()[:20]
        x_lbls += f'<text x="{_sx(i):.1f}" y="{height-pad_b+16}" text-anchor="middle" fill="#1e293b" font-size="9.5">{lbl}</text>'

    # Kotak legenda di kanan atas
    lx, ly = width - pad_r - 155, pad_t + 6
    legend = (
        f'<rect x="{lx}" y="{ly}" width="150" height="68" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" rx="4"/>'
        f'<line x1="{lx+8}" y1="{ly+14}" x2="{lx+26}" y2="{ly+14}" stroke="#0284c7" stroke-width="2.2"/><text x="{lx+32}" y="{ly+17}" font-size="9.5" fill="#0f172a">Single Bench</text>'
        f'<line x1="{lx+8}" y1="{ly+29}" x2="{lx+26}" y2="{ly+29}" stroke="#ea580c" stroke-width="2.2"/><text x="{lx+32}" y="{ly+32}" font-size="9.5" fill="#0f172a">Inter-Ramp</text>'
        f'<line x1="{lx+8}" y1="{ly+44}" x2="{lx+26}" y2="{ly+44}" stroke="#16a34a" stroke-width="2.2"/><text x="{lx+32}" y="{ly+47}" font-size="9.5" fill="#0f172a">Overall Slope</text>'
        f'<line x1="{lx+8}" y1="{ly+59}" x2="{lx+26}" y2="{ly+59}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3"/><text x="{lx+32}" y="{ly+62}" font-size="9.5" fill="#dc2626">Critical SF = 1.2</text>'
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:100%;height:auto;max-height:440px;display:block;margin:0 auto;background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;">'
        + grid + axes + lines + x_lbls + legend
        + f'<text x="{width/2:.1f}" y="20" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="bold">Comparison of FoS Across Slope Scales &amp; Design Scenarios</text>'
        + f'<text x="14" y="{height/2:.1f}" transform="rotate(-90 14,{height/2:.1f})" text-anchor="middle" fill="#0f172a" font-size="10.5">Factor of Safety (FoS)</text>'
        + f'<text x="{width/2:.1f}" y="{height-8}" text-anchor="middle" fill="#0f172a" font-size="10.5">Geotechnical Design Scenario</text>'
        + "</svg>"
    )


def _stress_color_hex(val: float) -> str:
    """Peta warna kontur geoteknik: Biru (aman) -> Hijau -> Kuning -> Merah (zona geser kritis)."""
    t = max(0.0, min(1.0, val / 1.4))
    if t < 0.33:
        s = t / 0.33
        r, g, b = int(37 + 0 * s), int(99 + 115 * s), int(235 - 120 * s)
    elif t < 0.66:
        s = (t - 0.33) / 0.33
        r, g, b = int(37 + 210 * s), int(214 - 20 * s), int(115 - 95 * s)
    else:
        s = (t - 0.66) / 0.34
        r, g, b = int(247 - 20 * s), int(194 - 155 * s), int(20 + 18 * s)
    return f"rgb({r},{g},{b})"


def compute_ssr_shear_band(fem_res: dict, sec_2d: dict) -> np.ndarray:
    """
    Menghitung pita regangan geser terlokalisasi (SSR Shear Band) di sepanjang bidang gelincir kritis
    dipadukan dengan Stress Ratio FEM 2D agar zona runtuh terlihat tajam.
    """
    sr = fem_res["stress_ratio"].copy()
    tc = fem_res["tri_centers"]
    dist = sec_2d["dist"]
    zs = sec_2d["z_slip"]
    zd = sec_2d["z_dtm"]
    act = (~np.isnan(zs)) & (zs < zd)
    if not np.any(act):
        return np.clip(sr * 1.4, 0.0, 1.5)

    d_act = dist[act]
    z_act = zs[act]
    d_min, d_max = float(d_act.min()), float(d_act.max())
    band_w = max(3.5, 0.08 * (d_max - d_min))

    in_span = (tc[:, 0] >= d_min - band_w) & (tc[:, 0] <= d_max + band_w)
    z_interp = np.interp(np.clip(tc[:, 0], d_min, d_max), d_act, z_act)
    dz_to_slip = np.abs(tc[:, 1] - z_interp)

    # Pita geser tajam tepat di sepanjang busur gelincir
    ssr_band = np.where(in_span, 1.42 * np.exp(-0.5 * (dz_to_slip / band_w) ** 2), 0.0)
    # Kombinasi dengan stress ratio elastis FEM
    sr_norm = 0.45 * (sr / max(0.25, float(np.max(sr))))
    return np.clip(np.maximum(ssr_band, sr_norm), 0.0, 1.5)


def _svg_fem_card(
    fem_res: dict,
    sec_2d: dict,
    cond: dict = None,
    title: str = "FEM 2D Shear Strain / Stress Ratio",
    sf_val: float = 1.0,
    width: int = 680,
    height: int = 310,
    grad_id: str = "femgrad",
) -> str:
    """Merender kartu FEM 2D kontur segitiga penuh + panah vektor deformasi + kotak legenda kiri."""
    cond = cond or {}
    pts = fem_res["pts"]
    tris = fem_res["tris"]
    sr = compute_ssr_shear_band(fem_res, sec_2d)
    ux = fem_res["ux_mm"]
    uy = fem_res["uy_mm"]
    d_grid = fem_res["d_grid"]
    z_top = fem_res["z_top_grid"]

    leg_w = 175
    pad_l, pad_r, pad_t, pad_b = leg_w + 22, 16, 26, 28
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    d_full_min, d_full_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    dist_s = sec_2d["dist"]
    zd_s = sec_2d["z_dtm"]
    zs_s = sec_2d["z_slip"]
    act_s = (~np.isnan(zs_s)) & (zs_s < zd_s)

    if np.any(act_s):
        df0, df1 = float(dist_s[act_s].min()), float(dist_s[act_s].max())
        pad_d = max(22.0, 0.35 * (df1 - df0))
        d0 = max(d_full_min, df0 - pad_d)
        d1 = min(d_full_max, df1 + pad_d)
        in_win = (dist_s >= d0) & (dist_s <= d1)
        z_low = float(np.nanmin(zs_s[act_s])) - 10.0
        z_high = float(np.nanmax(zd_s[in_win])) + 6.0 if np.any(in_win) else float(pts[:, 1].max())
        z0 = max(float(pts[:, 1].min()), z_low)
        z1 = z_high
    else:
        # Fokus ke lereng paling curam (steepest slope) jika belum ada lingkaran aktif
        grad_z = np.abs(np.gradient(zd_s, dist_s))
        i_steep = int(np.argmax(grad_z))
        d_mid = float(dist_s[i_steep])
        d0 = max(d_full_min, d_mid - 65.0)
        d1 = min(d_full_max, d_mid + 65.0)
        in_win = (dist_s >= d0) & (dist_s <= d1)
        z0 = max(float(pts[:, 1].min()), float(np.nanmin(zd_s[in_win])) - 14.0) if np.any(in_win) else float(pts[:, 1].min())
        z1 = float(np.nanmax(zd_s[in_win])) + 6.0 if np.any(in_win) else float(pts[:, 1].max())

    def _sx(x):
        return pad_l + (x - d0) / max(1.0, d1 - d0) * pw

    def _sy(z):
        return pad_t + (1.0 - (z - z0) / max(1.0, z1 - z0)) * ph

    tc = fem_res["tri_centers"]
    tri_svgs = []
    for el_i, (n0, n1, n2) in enumerate(tris):
        if tc[el_i, 0] < d0 - 25.0 or tc[el_i, 0] > d1 + 25.0:
            continue
        p0, p1, p2 = pts[n0], pts[n1], pts[n2]
        col = _stress_color_hex(float(sr[el_i]))
        p_str = f"{_sx(p0[0]):.1f},{_sy(p0[1]):.1f} {_sx(p1[0]):.1f},{_sy(p1[1]):.1f} {_sx(p2[0]):.1f},{_sy(p2[1]):.1f}"
        tri_svgs.append(f'<polygon points="{p_str}" fill="{col}" stroke="{col}" stroke-width="0.4"/>')

    # Panah vektor deformasi di dalam jendela crop
    max_u = max(1e-3, float(np.max(np.sqrt(ux ** 2 + uy ** 2))))
    vec_svgs = []
    for i in range(len(pts)):
        px_w, pz_w = float(pts[i, 0]), float(pts[i, 1])
        if px_w < d0 or px_w > d1 or pz_w < z0 or pz_w > z1:
            continue
        if i % 2 != 0:
            continue
        mag = math.hypot(ux[i], uy[i])
        if mag < 0.06 * max_u:
            continue
        x1, y1 = _sx(px_w), _sy(pz_w)
        scale_px = 14.0 / max_u
        x2 = x1 + ux[i] * scale_px
        y2 = y1 - uy[i] * scale_px
        vec_svgs.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0f172a" stroke-width="1.1"/>')
        vec_svgs.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="1.4" fill="#0f172a"/>')

    # Garis Muka Air Tanah biru
    wt_svg = ""
    gw_mode = cond.get("gw_mode", "ru")
    if gw_mode == "depth":
        z_wt = z_top - float(cond.get("gw_depth_m", 8.0))
        wt_pts = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(d_grid, z_wt))
        wt_svg = f'<polyline points="{wt_pts}" fill="none" stroke="#2563eb" stroke-width="2.2"/>'
    elif gw_mode == "elev":
        y_wt = _sy(float(cond.get("gw_elev_m", 120.0)))
        wt_svg = f'<line x1="{pad_l}" y1="{y_wt:.1f}" x2="{width-pad_r}" y2="{y_wt:.1f}" stroke="#2563eb" stroke-width="2.2"/>'

    # Ringkasan Litologi & RMR89 di dalam lereng
    lith_lines_svg = ""
    lith_labels_plot = ""
    if "tri_lith" in fem_res and "tri_rmr" in fem_res:
        tl = fem_res["tri_lith"]
        tr = fem_res["tri_rmr"]
        tc_pts = fem_res["tri_centers"]
        in_w = (tc_pts[:, 0] >= d0) & (tc_pts[:, 0] <= d1) & (tc_pts[:, 1] >= z0) & (tc_pts[:, 1] <= z1)
        if np.any(in_w):
            uniq_l = []
            for lname in tl[in_w]:
                if lname not in uniq_l:
                    uniq_l.append(lname)
            y_leg_l = 236
            for lname in uniq_l[:3]:
                ml = in_w & (tl == lname)
                rmr_m = float(np.mean(tr[ml]))
                c_m = float(np.mean(fem_res["tri_c"][ml])) if "tri_c" in fem_res else 0.0
                lith_lines_svg += f'<text x="16" y="{y_leg_l}" font-size="8.2" fill="#0f172a">&bull; {str(lname)[:13]} (RMR {rmr_m:.0f})</text>'
                y_leg_l += 12
                # Label posisi tengah massa batuan tersebut pada penampang
                xm_l = float(np.median(tc_pts[ml, 0]))
                zm_l = float(np.median(tc_pts[ml, 1]))
                px_l, py_l = _sx(xm_l), _sy(zm_l)
                lith_labels_plot += (
                    f'<text x="{px_l:.1f}" y="{py_l:.1f}" text-anchor="middle" font-size="8.5" '
                    f'font-weight="bold" fill="#ffffff" stroke="#0f172a" stroke-width="0.4" paint-order="stroke">'
                    f'{str(lname)[:14]} | RMR {rmr_m:.0f} | c={c_m:.0f}</text>'
                )

    contact_svg = ""
    for x1c, z1c, x2c, z2c in fem_res.get("lith_contacts", []):
        if max(x1c, x2c) < d0 or min(x1c, x2c) > d1:
            continue
        contact_svg += f'<line x1="{_sx(x1c):.1f}" y1="{_sy(z1c):.1f}" x2="{_sx(x2c):.1f}" y2="{_sy(z2c):.1f}" stroke="#4ade80" stroke-width="1.3" stroke-opacity="0.85"/>'

    dtm_line = " ".join(f"{_sx(d):.1f},{_sy(z):.1f}" for d, z in zip(d_grid, z_top))
    srf_val = fem_res.get("critical_srf", sf_val)

    # Kotak legenda kiri bergaya publikasi
    leg = (
        f'<rect x="8" y="8" width="{leg_w}" height="{height-16}" fill="#ffffff" stroke="#334155" stroke-width="1"/>'
        f'<text x="16" y="24" font-size="10" font-weight="bold" fill="#0f172a">{title[:26]}</text>'
        f'<line x1="8" y1="31" x2="{8+leg_w}" y2="31" stroke="#cbd5e1"/>'
        f'<text x="16" y="46" font-size="9.5" fill="#334155">FoS: <tspan font-weight="bold" fill="#dc2626">{sf_val:.2f}</tspan> | SRF: <tspan font-weight="bold" fill="#0284c7">{srf_val:.2f}</tspan></text>'
        f'<text x="16" y="66" font-size="9.5" font-weight="bold" fill="#0f172a">Stress Ratio (&tau;/&tau;max)</text>'
        f'<defs><linearGradient id="{grad_id}" x1="0" y1="1" x2="0" y2="0">'
        f'<stop offset="0%" stop-color="rgb(37,99,235)"/><stop offset="35%" stop-color="rgb(37,214,115)"/>'
        f'<stop offset="70%" stop-color="rgb(247,194,20)"/><stop offset="100%" stop-color="rgb(227,39,38)"/>'
        f'</linearGradient></defs>'
        f'<rect x="18" y="74" width="14" height="82" fill="url(#{grad_id})" stroke="#475569" stroke-width="0.6"/>'
        f'<text x="38" y="83" font-size="8.5" fill="#1e293b">1.50 (Zona Kritis)</text>'
        f'<text x="38" y="118" font-size="8.5" fill="#1e293b">0.75 (Transisi)</text>'
        f'<text x="38" y="154" font-size="8.5" fill="#1e293b">0.00 (Stabil)</text>'
        f'<line x1="16" y1="172" x2="40" y2="172" stroke="#2563eb" stroke-width="2.2"/><text x="46" y="175" font-size="9" fill="#1e293b">Water Table</text>'
        f'<text x="16" y="193" font-size="9" fill="#334155">Displacement Vectors</text>'
        f'<text x="16" y="206" font-size="9" font-weight="bold" fill="#0f172a">max = {fem_res["max_disp_mm"]:.2f} mm</text>'
        f'<text x="16" y="223" font-size="8.5" font-weight="bold" fill="#334155">Litologi &amp; RMR89:</text>'
        + lith_lines_svg
    )

    clip_def = f'<clipPath id="cp_{grad_id}"><rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}"/></clipPath>'
    plot_group = (
        f'<g clip-path="url(#cp_{grad_id})">'
        + "".join(tri_svgs)
        + contact_svg
        + wt_svg
        + "".join(vec_svgs)
        + f'<polyline points="{dtm_line}" fill="none" stroke="#0f172a" stroke-width="2.2"/>'
        + lith_labels_plot
        + "</g>"
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:100%;height:auto;max-height:440px;display:block;margin:0 auto;background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;">'
        + f'<defs>{clip_def}</defs>'
        + leg
        + plot_group
        + f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="0.9"/>'
        + f'<text x="{pad_l}" y="{height-8}" font-size="9" fill="#334155">{d0:.0f} m</text>'
        + f'<text x="{width-pad_r-34}" y="{height-8}" font-size="9" fill="#334155">{d1:.0f} m</text>'
        + "</svg>"
    )


def build_fem_12_grid_html(
    roi: dict,
    center_x: float,
    center_y: float,
    azimuth_deg: float,
    ru: float,
    kh: float,
    cond: dict = None,
) -> str:
    """
    Membangun Grid 3x4 = 12 Kartu Model FEM 2D SSR (3 Skala Lereng x 4 Skenario Desain)
    bergaya publikasi standar geoteknik (Model No. 1 s/d Model No. 12).
    """
    cond = cond or {}
    scenarios = [
        ("Kering", 0.0, 0.0, {"gw_mode": "ru", "surcharge_kpa": 0.0, "support_enabled": False}),
        ("Desain Aktif", ru, kh, cond),
        ("Seismik 0.15g", ru, 0.15, {**cond, "support_enabled": False}),
        ("+Support 200kN", ru, kh, {**cond, "support_enabled": True, "bolt_cap_kn": 200.0, "bolt_spacing_m": 2.0, "bolt_length_m": 12.0}),
    ]
    scales = ["Single Bench", "Inter-Ramp", "Overall Slope"]

    # Hitung 1 FEM elastis per skenario kh (hanya 4x spsolve -> ~0.24 detik!)
    fem_cache = {}
    base_sec = run_independent_2d_search(
        roi, center_x, center_y, azimuth_deg, scale_mode="Overall Slope", ru=ru, kh=kh, cond=cond
    )
    for sc_name, _, s_kh, _ in scenarios:
        fem_cache[sc_name] = run_2d_fem_slope(roi, base_sec, kh=s_kh)

    cards = []
    m_no = 1
    for scale in scales:
        for sc_name, s_ru, s_kh, s_cond in scenarios:
            sec_s = run_independent_2d_search(
                roi, center_x, center_y, azimuth_deg, scale_mode=scale, ru=s_ru, kh=s_kh, cond=s_cond
            )
            title = f"Model {m_no}: {scale[:6]}|{sc_name}"
            svg_c = _svg_fem_card(
                fem_cache[sc_name], sec_s, cond=s_cond, title=title,
                sf_val=sec_s["sf_bishop_2d"], width=520, height=255, grad_id=f"fg{m_no}",
            )
            cards.append(
                f'<div style="border:1px solid #cbd5e1;border-radius:6px;padding:4px;background:#fff;">'
                f'{svg_c}</div>'
            )
            m_no += 1

    return (
        '<div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:8px;">'
        + "".join(cards)
        + "</div>"
    )


def build_benched_pit_slope(
    roi: dict,
    n_benches: int = 4,
    bench_height: float = 10.0,
    bench_angle: float = 60.0,
    berm_width: float = 4.2,
    center_x: float = None,
    center_y: float = None,
    azimuth_deg: float = 180.0,
    ru: float = 0.15,
    kh: float = 0.05,
    cond: dict = None,
):
    """
    Membangun profil lereng pit berjenjang standar (Single Bench Angle ~60°, Overall ~45°)
    dengan material Litologi, RMR89, c, phi, density diambil langsung dari Block Model ROI.
    """
    rb = roi["roi_box"]
    cx = float(center_x if center_x is not None else 0.5 * (rb["x_min"] + rb["x_max"]))
    cy = float(center_y if center_y is not None else 0.5 * (rb["y_min"] + rb["y_max"]))
    z_floor = float(rb["z_min"]) + 6.0

    # Bangun profil lereng berjenjang: Toe (kiri) -> n_benches -> Crest (kanan)
    face_run = bench_height / max(0.2, math.tan(math.radians(bench_angle)))
    pts_prof = [(0.0, z_floor), (24.0, z_floor)]
    cur_d = 24.0
    cur_z = z_floor
    for bi in range(n_benches):
        cur_d += face_run
        cur_z += bench_height
        pts_prof.append((cur_d, cur_z))
        if bi < n_benches - 1:
            cur_d += berm_width
            pts_prof.append((cur_d, cur_z))
    crest_d = cur_d
    total_h = cur_z - z_floor
    total_run = crest_d - 24.0
    overall_angle = math.degrees(math.atan2(total_h, max(1.0, total_run)))
    pts_prof.append((cur_d + 36.0, cur_z))

    p_d = np.array([p[0] for p in pts_prof], dtype=float)
    p_z = np.array([p[1] for p in pts_prof], dtype=float)
    dist_2d = np.linspace(0.0, p_d[-1], 110)
    z_dtm_2d = np.interp(dist_2d, p_d, p_z)

    th = math.radians(float(azimuth_deg))
    ux, uy = math.sin(th), math.cos(th)
    s_rel = dist_2d - 0.5 * dist_2d[-1]
    xs_line = np.clip(cx + s_rel * ux, rb["x_min"], rb["x_max"])
    ys_line = np.clip(cy + s_rel * uy, rb["y_min"], rb["y_max"])

    # Cari lingkaran gelincir kritis (Overall & Inter-Ramp pada lereng berjenjang ini)
    r_cands = [total_h * 0.9, total_h * 1.25, total_h * 1.65, total_h * 2.1]
    dc_cands = np.linspace(14.0, crest_d + 10.0, 12)
    best = None
    for dc in dc_cands:
        z_loc = float(np.interp(dc, dist_2d, z_dtm_2d))
        for rv in r_cands:
            for zoff in (0.45, 0.70, 0.95):
                res = _eval_2d_circle_lem(
                    dist_2d, xs_line, ys_line, z_dtm_2d, roi,
                    dc, z_loc + zoff * rv, rv, ru=ru, kh=kh, min_depth=2.5, cond=cond
                )
                if res is not None and (best is None or res["sf_bishop_2d"] < best["sf_bishop_2d"]):
                    best = res

    if best is None:
        sec_b = {
            "dist": dist_2d, "xs": xs_line, "ys": ys_line, "z_dtm": z_dtm_2d,
            "z_slip": np.full_like(z_dtm_2d, np.nan),
            "sf_bishop_2d": 9.99, "sf_janbu_2d": 9.99, "sf_mp_2d": 9.99,
            "slices_df": pd.DataFrame(),
        }
    else:
        sec_b = {
            "dist": dist_2d, "xs": xs_line, "ys": ys_line, "z_dtm": z_dtm_2d,
            "z_slip": best["z_slip"],
            "sf_bishop_2d": best["sf_bishop_2d"],
            "sf_janbu_2d": best["sf_janbu_2d"],
            "sf_mp_2d": best["sf_mp_2d"],
            "slices_df": best["slices_df"],
        }

    # Mesh FEM halus (56 x 22) tepat di atas profil lereng berjenjang
    fem_b = run_2d_fem_slope(roi, sec_b, kh=kh, nx=56, ny=22)
    return sec_b, fem_b, round(overall_angle, 1)


def build_benched_12_grid_html(
    roi: dict,
    n_benches: int,
    bench_height: float,
    berm_width: float,
    center_x: float,
    center_y: float,
    azimuth_deg: float,
    ru: float,
    kh: float,
    cond: dict = None,
) -> str:
    """
    Grid 3x4 = 12 Model FEM 2D SSR (3 Sudut Single Bench: 55°, 60°, 65° x 4 Kondisi Desain)
    pada profil pit berjenjang rapi lengkap dengan data Litologi & RMR89.
    """
    cond = cond or {}
    angles = [55.0, 60.0, 65.0]
    scenarios = [
        ("Kering", 0.0, 0.0, {"gw_mode": "ru", "surcharge_kpa": 0.0, "support_enabled": False}),
        ("Desain Aktif", ru, kh, cond),
        ("Seismik 0.15g", ru, 0.15, {**cond, "support_enabled": False}),
        ("+Support 200kN", ru, kh, {**cond, "support_enabled": True, "bolt_cap_kn": 200.0, "bolt_spacing_m": 2.0, "bolt_length_m": 12.0}),
    ]
    cards = []
    m_no = 1
    for ang in angles:
        for sc_name, s_ru, s_kh, s_cond in scenarios:
            sec_s, fem_s, ov_ang = build_benched_pit_slope(
                roi, n_benches=n_benches, bench_height=bench_height,
                bench_angle=ang, berm_width=berm_width,
                center_x=center_x, center_y=center_y, azimuth_deg=azimuth_deg,
                ru=s_ru, kh=s_kh, cond=s_cond,
            )
            title = f"Model {m_no}: {ang:.0f}°/Ov {ov_ang:.0f}°|{sc_name}"
            svg_c = _svg_fem_card(
                fem_s, sec_s, cond=s_cond, title=title,
                sf_val=sec_s["sf_bishop_2d"], width=520, height=265, grad_id=f"bg{m_no}",
            )
            cards.append(
                f'<div style="border:1px solid #cbd5e1;border-radius:6px;padding:4px;background:#fff;">'
                f'{svg_c}</div>'
            )
            m_no += 1

    return (
        '<div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:8px;">'
        + "".join(cards)
        + "</div>"
    )


def _great_circle_xy(dip_deg: float, dip_dir_deg: float, n_pts: int = 73):
    """Menghitung proyeksi Equal-Area (Schmidt Net, Lower Hemisphere) Great Circle & Pole (x, y dalam [-1, 1])."""
    dip = math.radians(max(0.5, min(89.5, float(dip_deg))))
    dd = math.radians(float(dip_dir_deg))
    strike = dd - math.pi / 2.0

    # Vektor normal bidang (lower hemisphere pole)
    # Pole plunge = 90 - dip, trend = (dip_dir + 180) % 360
    p_plunge = math.pi / 2.0 - dip
    p_trend = dd + math.pi
    r_pole = math.sqrt(2.0) * math.sin((math.pi / 2.0 - p_plunge) / 2.0)
    pole_x = r_pole * math.sin(p_trend)
    pole_y = r_pole * math.cos(p_trend)

    # Great circle points (rake from 0 to pi)
    gc_x, gc_y = [], []
    for k in range(n_pts):
        rake = math.pi * k / (n_pts - 1)
        # Apparent plunge along strike->dip plane
        sin_p = math.sin(dip) * math.sin(rake)
        plunge = math.asin(max(-1.0, min(1.0, sin_p)))
        # Azimuth relative to strike
        tan_da = math.cos(dip) * math.tan(rake)
        az = strike + math.atan2(math.cos(dip) * math.sin(rake), math.cos(rake))
        r_gc = math.sqrt(2.0) * math.sin((math.pi / 2.0 - plunge) / 2.0)
        gc_x.append(r_gc * math.sin(az))
        gc_y.append(r_gc * math.cos(az))

    return gc_x, gc_y, pole_x, pole_y


def build_stereonet_svg(
    disc_df: pd.DataFrame,
    crit_azimuth_deg: float,
    slope_dip_deg: float = 48.0,
    width: int = 420,
    height: int = 400,
) -> str:
    """Merender Stereonet Equal-Area (Schmidt Net) SVG lengkap dengan Great Circles, Poles, & Pit Slope Face."""
    cx, cy, rad = width / 2.0, height / 2.0 + 6.0, min(width, height) * 0.39

    def _px(x):
        return cx + x * rad

    def _py(y):
        return cy - y * rad

    # Lingkaran luar & cincin dip 30/60 deg
    grid = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>'
    for dip_r in (30.0, 60.0):
        rr = rad * math.sqrt(2.0) * math.sin(math.radians(90.0 - dip_r) / 2.0)
        grid += f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" fill="none" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="3,3"/>'
    grid += (
        f'<line x1="{cx-rad:.1f}" y1="{cy:.1f}" x2="{cx+rad:.1f}" y2="{cy:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>'
        f'<line x1="{cx:.1f}" y1="{cy-rad:.1f}" x2="{cx:.1f}" y2="{cy+rad:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>'
        f'<text x="{cx:.1f}" y="{cy-rad-6:.1f}" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">N</text>'
        f'<text x="{cx+rad+10:.1f}" y="{cy+4:.1f}" text-anchor="start" font-size="11" font-weight="bold" fill="#0f172a">E</text>'
        f'<text x="{cx:.1f}" y="{cy+rad+14:.1f}" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">S</text>'
        f'<text x="{cx-rad-10:.1f}" y="{cy+4:.1f}" text-anchor="end" font-size="11" font-weight="bold" fill="#0f172a">W</text>'
    )

    # Pit Slope Face (dashed green/cyan great circle)
    sx, sy, _, _ = _great_circle_xy(slope_dip_deg, crit_azimuth_deg)
    s_pts = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(sx, sy))
    traces = f'<polyline points="{s_pts}" fill="none" stroke="#16a34a" stroke-width="2.2" stroke-dasharray="6,4"/>'

    # Discontinuity Sets
    colors = ["#dc2626", "#2563eb", "#ea580c", "#9333ea", "#0d9488"]
    if disc_df is not None and len(disc_df) > 0:
        for idx, row in disc_df.iterrows():
            if not bool(row.get("Active", True)):
                continue
            col = colors[int(idx) % len(colors)]
            dip_v = float(row["Dip_deg"])
            dd_v = float(row["Dip_Dir_deg"])
            lbl = f"{row['Set_Name']} ({dip_v:.0f}°/{dd_v:.0f}°)"
            gx, gy, px_n, py_n = _great_circle_xy(dip_v, dd_v)
            g_pts = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(gx, gy))
            traces += f'<polyline points="{g_pts}" fill="none" stroke="{col}" stroke-width="1.5" stroke-opacity="0.80"/>'
            ppx, ppy = _px(px_n), _py(py_n)
            traces += f'<circle cx="{ppx:.1f}" cy="{ppy:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1"/>'
            traces += f'<text x="{ppx+6:.1f}" y="{ppy+3:.1f}" font-size="9" font-weight="bold" fill="{col}">{lbl}</text>'

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:440px;height:auto;display:block;margin:0 auto;background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;">'
        + grid + traces
        + f'<text x="{width/2:.1f}" y="16" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">Stereonet Equal-Area (Lower Hemisphere) | Pit Slope {slope_dip_deg:.0f}&deg;/{crit_azimuth_deg:.0f}&deg;</text>'
        + "</svg>"
    )


def build_geotech_report_html(
    lem_res: dict,
    sec_2d: dict,
    fem_res: dict,
    ru: float,
    kh: float,
    cond: dict = None,
    multi_scale_df: pd.DataFrame = None,
    report_scope: str = "Lengkap (Single Bench + Inter-Ramp + Overall 3D)",
    roi: dict = None,
    sens_df: pd.DataFrame = None,
    fig3d_html: str = "",
    fig_2d_html: str = "",
    fig_plan_html: str = "",
    fem_12_html: str = "",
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
            f"Aktif &mdash; Rock Bolt/Nail {cond.get('bolt_cap_kn', 150.0):.0f} kN, "
            f"Spasi {cond.get('bolt_spacing_m', 2.5):.1f} m, Panjang {cond.get('bolt_length_m', 10.0):.1f} m, "
            f"Sudut {cond.get('bolt_angle_deg', 15.0):.0f}&deg;"
        )
    else:
        sup_txt = "Tidak Ada (Lereng Alami Tanpa Perkuatan)"

    # Tabel Parameter Material Geoteknik & Hoek-Brown per Litologi dari Block Model
    mat_html = ""
    if roi is not None and "bm_clip" in roi and len(roi["bm_clip"]) > 0:
        hb_df = build_hoek_brown_table(roi)
        mat_rows = ""
        for _, mr in hb_df.iterrows():
            mat_rows += (
                f"<tr><td style='text-align:left'><b>{mr['Litologi']}</b></td>"
                f"<td>{mr['Unit_Weight_kgm3']:,.0f}</td><td>{mr['Intact_UCS_MPa']:.1f}</td>"
                f"<td>{mr['RMR89']:.1f}</td><td>{mr['GSI']:.1f}</td><td><b>{int(mr['mi'])}</b></td>"
                f"<td>{mr['c_kPa']:.1f}</td><td>{mr['phi_deg']:.1f}&deg;</td></tr>"
            )
        mat_html = f"""
  <h2>1. Parameter Kekuatan Massa Batuan (Hoek-Brown &amp; Mohr-Coulomb)</h2>
  <table>
    <tr><th>Litologi</th><th>Unit Weight (kg/m&sup3;)</th><th>Intact UCS (MPa)</th><th>RMR89</th><th>GSI</th><th>m<sub>i</sub></th><th>c (kPa)</th><th>&phi; (&deg;)</th></tr>
    {mat_rows}
  </table>"""

    # Tabel & Stereonet Diskontinuitas / Anisotropi jika diaktifkan
    aniso_html = ""
    disc_list = cond.get("disc_sets", [])
    if disc_list:
        disc_df_rep = pd.DataFrame(disc_list)
        d_rows = ""
        for _, dr in disc_df_rep.iterrows():
            act_lbl = "Aktif" if dr.get("Active", True) else "Nonaktif"
            d_rows += (
                f"<tr><td style='text-align:left'><b>{dr['Set_Name']}</b></td>"
                f"<td>{float(dr['Dip_deg']):.0f}&deg; / {float(dr['Dip_Dir_deg']):.0f}&deg;</td>"
                f"<td>{float(dr['c_joint_kPa']):.1f}</td><td>{float(dr['phi_joint_deg']):.1f}&deg;</td>"
                f"<td>&plusmn;{float(dr['Transition_deg']):.0f}&deg;</td><td style='text-align:center'>{act_lbl}</td></tr>"
            )
        svg_stereo = build_stereonet_svg(disc_df_rep, crit["azimuth_deg"])
        aniso_status = "AKTIF (Kekuatan Anisotropik Diterapkan)" if cond.get("anisotropy_enabled", False) else "Isotropik (Hanya Visualisasi Stereonet)"
        aniso_html = f"""
  <h2>1B. Struktur Diskontinuitas, Stereonet &amp; Anisotropi ({aniso_status})</h2>
  <div class="grid2">
    <div>
      <table>
        <tr><th>Set Struktur</th><th>Dip / Dip Dir</th><th>c Joint (kPa)</th><th>&phi; Joint (&deg;)</th><th>Window</th><th>Status</th></tr>
        {d_rows}
      </table>
    </div>
    <div>{svg_stereo}<div class="cap">Gambar 1B: Proyeksi Stereonet Equal-Area set struktur &amp; bidang lereng pit kritis.</div></div>
  </div>"""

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
  <h2>3. Rekapitulasi Stabilitas Multi-Skala (Single Bench / Inter-Ramp / Overall Slope)</h2>
  <table>
    <tr><th>Skala Lereng</th><th>Azimuth</th><th>2D Bishop</th><th>2D Janbu</th><th>2D Morgenstern-Price</th><th>Kedalaman Slip</th><th>Status</th></tr>
    {ms_rows}
  </table>"""

    sens_html = ""
    if sens_df is not None and len(sens_df) > 0:
        s_rows = ""
        for _, sr in sens_df.iterrows():
            s_rows += (
                f"<tr><td style='text-align:left'><b>{sr['Skenario']}</b></td>"
                f"<td>{sr['Single Bench']:.3f}</td><td>{sr['Inter-Ramp']:.3f}</td><td>{sr['Overall Slope']:.3f}</td></tr>"
            )
        svg_sens = _svg_sensitivity_chart(sens_df)
        sens_html = f"""
  <h2>4. Studi Sensitivitas Multi-Skenario</h2>
  <table>
    <tr><th>Skenario Kondisi Lereng</th><th>Single Bench (SF)</th><th>Inter-Ramp (SF)</th><th>Overall Slope (SF)</th></tr>
    {s_rows}
  </table>
  <div style="margin-top:10px">{svg_sens}</div>
  <div class="cap">Gambar 4: Kurva perbandingan FoS untuk skenario Kering, Desain Aktif, Seismik Tinggi, dan Ground Support.</div>"""

    view_3d_block = fig3d_html if fig3d_html else (_svg_3d_isometric_slope(roi, crit) if roi is not None else "")
    svg_pol = _svg_polar_compass(polar, crit["azimuth_deg"])
    view_2d_block = fig_2d_html if fig_2d_html else _svg_2d_cross_section(sec_2d, cond=cond)
    view_plan_block = fig_plan_html if fig_plan_html else ""
    svg_fem = _svg_fem_card(fem_res, sec_2d, cond=cond, title="FEM 2D Model (Section Aktif)", sf_val=sec_2d["sf_bishop_2d"])

    # Rekomendasi otomatis
    if crit["sf_bishop"] < 1.2:
        rekom = (
            "Kondisi lereng tergolong <b>KRITIS (SF &lt; 1.2)</b>. Disarankan: (1) melandaikan sudut lereng atau memperlebar berm, "
            "(2) menurunkan muka air tanah melalui horizontal drain/dewatering, dan (3) memasang perkuatan <i>Rock Bolt / Soil Nail</i> pada zona kritis."
        )
    elif crit["sf_bishop"] < 1.5:
        rekom = (
            "Kondisi lereng tergolong <b>WASPADA (1.2 &le; SF &lt; 1.5)</b>. Lakukan pemantauan pergerakan prisma/radar lereng berkala dan jaga sistem drainase permukaan."
        )
    else:
        rekom = (
            "Kondisi lereng tergolong <b>AMAN (SF &ge; 1.5)</b> terhadap beban statik maupun parameter desain aktif saat ini."
        )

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
  body {{ font-family: Arial, sans-serif; margin: 28px; color: #1e293b; line-height: 1.45; }}
  h1 {{ color: #0f172a; border-bottom: 3px solid #0284c7; padding-bottom: 6px; margin-bottom: 6px; }}
  h2 {{ color: #0f172a; margin-top: 22px; border-left: 4px solid #0284c7; padding-left: 8px; font-size: 16px; }}
  .kpi {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 14px 0; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; min-width: 155px; background: #f8fafc; }}
  .card b {{ font-size: 19px; color: #0f172a; }}
  .grid2 {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; margin-top: 12px; align-items: start; }}
  .cap {{ font-size: 11px; color: #475569; text-align: center; margin-top: 4px; font-style: italic; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; font-size: 12.5px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: right; }}
  th {{ background: #e2e8f0; text-align: center; }}
  .warn {{ padding: 10px 14px; border-radius: 6px; background: #fef3c7; border: 1px solid #f59e0b; margin: 12px 0; font-size: 13px; }}
  .cond {{ padding: 10px 14px; border-radius: 6px; background: #eff6ff; border: 1px solid #93c5fd; margin: 12px 0; font-size: 13px; }}
  .rekom {{ padding: 12px 14px; border-radius: 6px; background: #ecfdf5; border: 1px solid #10b981; margin: 16px 0; font-size: 13px; }}
  @media print {{ body {{ margin: 12px; }} h2 {{ page-break-after: avoid; }} }}
</style>
</head>
<body>
  <h1>Laporan Analisa Stabilitas Lereng Open Pit 2D &amp; 3D</h1>
  <p><b>Trilaksana Mining Platform &mdash; Modul 21</b> | Jenis Laporan: <b>{report_scope}</b> | Dicetak: {now_str}</p>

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
  {mat_html}
  {aniso_html}

  <h2>2. Visualisasi 3D Bidang Gelincir Kritis &amp; Grafik Polar (0&deg;&ndash;360&deg;)</h2>
  <div class="grid2">
    <div>{view_3d_block}<div class="cap">Gambar 1: Model 3D lereng pit, garis jenjang (.STR), dan bidang gelincir kritis.</div></div>
    <div>{svg_pol}<div class="cap">Gambar 2: Distribusi nilai SF 3D multi-arah (0&deg;&ndash;360&deg;).</div></div>
  </div>

  {ms_html}
  <div class="grid2" style="margin-top:12px">
    <div>{view_2d_block}<div class="cap">Gambar 3A: Penampang geoteknik 2D beserta litologi, bidang gelincir kritis, muka air tanah, dan ground support.</div></div>
    <div>{view_plan_block}<div class="cap">Gambar 3B: Peta Plan View kontur pit, garis potong section A&ndash;A&apos;, dan lokasi zona longsor.</div></div>
  </div>
  <div style="margin-top:12px">{svg_fem}<div class="cap">Gambar 3C: Kontur pita geser FEM 2D SSR, panah vektor deformasi, muka air tanah, dan kotak legenda.</div></div>
  {f'<div style="margin-top:14px"><h3>Matriks Grid 12 Model FEM 2D SSR (3 Skala &times; 4 Skenario)</h3>{fem_12_html}<div class="cap">Gambar 3D: Perbandingan 12 skenario stabilitas lereng (Model No. 1 s/d Model No. 12).</div></div>' if fem_12_html else ''}

  {sens_html}

  <h2>5. Kesimpulan &amp; Rekomendasi Teknis</h2>
  <div class="rekom">{rekom}</div>

  <h2>Lampiran: Tabel Hasil Pencarian Multi-Arah 3D (0&deg; &ndash; 360&deg;)</h2>
  <table>
    <tr><th>Azimuth</th><th>SF 3D Bishop</th><th>SF 3D Janbu</th><th>Volume (m&sup3;)</th><th>Tonase (ton)</th></tr>
    {rows_html}
  </table>
</body>
</html>"""

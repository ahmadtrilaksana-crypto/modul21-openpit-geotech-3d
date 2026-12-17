"""
project_io.py — Save & Open Project (.m21art) untuk Modul 21 (OpenPitGeotech3D).
Format file resmi: .m21art (ZIP terkompresi berisi manifest.json + CSV/JSON state Tab 1–6).
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from typing import Any

import pandas as pd


M21_FORMAT = "M21ART"
M21_VERSION = "1.0"


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _csv_bytes_to_df(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


def serialize_m21art(
    project_name: str,
    data_src: str,
    sidebar_state: dict[str, Any],
    disc_sets_df: pd.DataFrame,
    m2d_state: dict[str, Any],
    tab6_params: dict[str, Any],
    uploaded_data: dict[str, Any] | None = None,
    bg_cache: dict[str, Any] | None = None,
) -> bytes:
    """Kemas seluruh state Modul 21 (Tab 1–6) menjadi bytes file .m21art."""
    buf = io.BytesIO()
    manifest = {
        "format": M21_FORMAT,
        "version": M21_VERSION,
        "owner": "Ahmad Raymond Trilaksana",
        "project_name": project_name or "Pit_Geotech_M21",
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_src": data_src,
        "sidebar": sidebar_state,
        "tab6_params": tab6_params,
        "has_uploaded_data": bool(uploaded_data),
        "has_bg_image": bool(bg_cache and bg_cache.get("bytes")),
    }

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("tab5/disc_sets_df.csv", _df_to_csv_bytes(disc_sets_df))

        for k in ["surface_df", "materials_df", "layers_df", "water_df", "manual_slip_df"]:
            if k in m2d_state and isinstance(m2d_state[k], pd.DataFrame):
                zf.writestr(f"tab6/{k}.csv", _df_to_csv_bytes(m2d_state[k]))

        if uploaded_data:
            if isinstance(uploaded_data.get("bm_df"), pd.DataFrame):
                zf.writestr("data/bm_df.csv", _df_to_csv_bytes(uploaded_data["bm_df"]))
            if isinstance(uploaded_data.get("dtm_df"), pd.DataFrame):
                zf.writestr("data/dtm_df.csv", _df_to_csv_bytes(uploaded_data["dtm_df"]))
            if isinstance(uploaded_data.get("str_lines_df"), pd.DataFrame):
                zf.writestr("data/str_lines_df.csv", _df_to_csv_bytes(uploaded_data["str_lines_df"]))
            if uploaded_data.get("roi_solid_parsed") is not None:
                zf.writestr("data/roi_solid.json", json.dumps(uploaded_data["roi_solid_parsed"]))

        if bg_cache and bg_cache.get("bytes"):
            zf.writestr("tab6/bg_image.bin", bg_cache["bytes"])
            meta = {k: v for k, v in bg_cache.items() if k != "bytes"}
            zf.writestr("tab6/bg_meta.json", json.dumps(meta))

    return buf.getvalue()


def deserialize_m21art(raw_bytes: bytes) -> dict[str, Any]:
    """Baca dan validasi file .m21art menjadi dict state siap pakai."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError("File bukan format .m21art yang valid (manifest.json tidak ditemukan).")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != M21_FORMAT:
            raise ValueError(f"Format tidak dikenali: {manifest.get('format')}")

        disc_sets_df = (
            _csv_bytes_to_df(zf.read("tab5/disc_sets_df.csv"))
            if "tab5/disc_sets_df.csv" in names
            else None
        )

        m2d_state: dict[str, Any] = {}
        for k in ["surface_df", "materials_df", "layers_df", "water_df", "manual_slip_df"]:
            p = f"tab6/{k}.csv"
            if p in names:
                m2d_state[k] = _csv_bytes_to_df(zf.read(p))

        uploaded_data: dict[str, Any] | None = None
        if "data/bm_df.csv" in names and "data/dtm_df.csv" in names:
            uploaded_data = {
                "bm_df": _csv_bytes_to_df(zf.read("data/bm_df.csv")),
                "dtm_df": _csv_bytes_to_df(zf.read("data/dtm_df.csv")),
                "str_lines_df": (
                    _csv_bytes_to_df(zf.read("data/str_lines_df.csv"))
                    if "data/str_lines_df.csv" in names
                    else None
                ),
                "roi_solid_parsed": (
                    json.loads(zf.read("data/roi_solid.json").decode("utf-8"))
                    if "data/roi_solid.json" in names
                    else None
                ),
            }

        bg_cache: dict[str, Any] | None = None
        if "tab6/bg_image.bin" in names and "tab6/bg_meta.json" in names:
            meta = json.loads(zf.read("tab6/bg_meta.json").decode("utf-8"))
            meta["bytes"] = zf.read("tab6/bg_image.bin")
            bg_cache = meta

    return {
        "manifest": manifest,
        "disc_sets_df": disc_sets_df,
        "m2d_state": m2d_state,
        "uploaded_data": uploaded_data,
        "bg_cache": bg_cache,
    }

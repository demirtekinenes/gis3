import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import predict_grid, spatial_stats, train_models
from src.prepare_dataset import (
    FeatureExtractor, build_dataset, project_lonlat, prohibited_present,
    regression_frame, validate_listings, write_outputs, write_private_appendix,
)

REQUIRED_ARTIFACTS = [C.VALUE_POINTS["csv"], C.BEST_MODEL, C.MODEL_METADATA, C.MORANS_JSON, C.PRICE_INDEX, C.MODEL_COMPARISON]


def attribution_md():
    members = " · ".join(C.GROUP_MEMBERS)
    return (
        f"**{C.PROJECT_TITLE}**  \n{C.COURSE}  \n**Group members:** {members}  \n"
        f"**Supervisor:** {C.SUPERVISOR}"
    )


def attribution_box():
    st.info(attribution_md())


def configure_offline_folium():
    vendor = C.APP_DIR / "static" / "vendor"
    if (vendor / "leaflet.js").exists() and (vendor / "leaflet.css").exists():
        folium.Map.default_js = [("leaflet", "/app/static/vendor/leaflet.js")]
        folium.Map.default_css = [("leaflet_css", "/app/static/vendor/leaflet.css")]
        return True
    return False


def missing_artifacts():
    return [str(p.relative_to(C.ROOT)) for p in REQUIRED_ARTIFACTS if not p.exists()]


def stamp(path):
    return Path(path).stat().st_mtime if Path(path).exists() else 0.0


@st.cache_resource(show_spinner=False)
def get_extractor():
    return FeatureExtractor()


@st.cache_data(show_spinner=False)
def load_points(_stamp):
    return pd.read_csv(C.VALUE_POINTS["csv"])


@st.cache_data(show_spinner=False)
def load_json(path, _stamp):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path, _stamp):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_geo(path, _stamp):
    return gpd.read_file(path).to_crs(C.CRS_GEO)


@st.cache_resource(show_spinner=False)
def load_model(_stamp):
    return joblib.load(C.BEST_MODEL)


def clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()


def study_center():
    west, south, east, north = C.STUDY_BBOX_WGS84
    return (south + north) / 2, (west + east) / 2


def in_study_area(lat, lon):
    west, south, east, north = C.STUDY_BBOX_WGS84
    return west <= lon <= east and south <= lat <= north


def base_map(center=None, zoom=12):
    m = folium.Map(location=center or study_center(), zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OSM basemap (online, optional)", show=False).add_to(m)
    return m


def reference_median(points):
    if C.GRID_META.exists():
        return load_json(C.GRID_META, stamp(C.GRID_META))["median_pred_unit_tl_m2"]
    return float(points[C.TARGET].median())


def feature_row(lat, lon, attrs, overrides=None):
    feats = get_extractor().extract_latlon([lat], [lon])
    base = pd.DataFrame([{
        "m2": attrs["m2"], "emsal": attrs["emsal"], "gabari": attrs["gabari"],
        "imar_code": C.IMAR_CODES.get(attrs["imar_durumu"], -1),
        "tapu_code": C.TAPU_CODES.get(attrs["tapu_durumu"], -1),
        "kimden_code": C.KIMDEN_CODES.get(attrs["kimden"], -1),
    }])
    row = pd.concat([base, feats], axis=1)
    for key, value in (overrides or {}).items():
        row[key] = value
    return row[C.MODEL_FEATURES]


def predict(model, meta, row):
    unit = float(model.predict(row[meta["features"]])[0])
    return {"unit": unit, "low": unit * meta["ratio_q10"], "high": unit * meta["ratio_q90"]}


def sensitivity(model, meta, row, feature, values):
    frame = pd.concat([row] * len(values), ignore_index=True)
    frame[feature] = values
    return pd.Series(model.predict(frame[meta["features"]]), index=pd.Index(values, name=feature), name="Predicted TL/m²")


def parse_upload(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file, encoding="utf-8-sig")
    if name.endswith((".geojson", ".json")):
        collection = json.load(file)
        gdf = gpd.GeoDataFrame.from_features(collection["features"], crs=C.CRS_GEO)
        points = gdf.geometry.representative_point()
        out = pd.DataFrame(gdf.drop(columns="geometry"))
        out["longitude"], out["latitude"] = points.x.to_numpy(), points.y.to_numpy()
        return out
    raise ValueError("Unsupported file type. Upload a CSV or GeoJSON file.")


def validation_summary(df):
    existing = load_points(stamp(C.VALUE_POINTS["csv"]))
    dropped = prohibited_present(df)
    clean, rejects = validate_listings(df, existing)
    unknown = {
        col: sorted(set(clean[col]) - set(codes))
        for col, codes in (("imar_durumu", C.IMAR_CODES), ("tapu_durumu", C.TAPU_CODES), ("kimden", C.KIMDEN_CODES))
    }
    private_found = [c for c in C.PRIVATE_COLUMNS if c in [str(x).strip().lower() for x in df.columns]]
    return clean, rejects, {k: v for k, v in unknown.items() if v}, dropped, private_found


def retrain(new_raw=None, n_iter=C.TUNING_ITERS, models=None, promote="if_better", refresh=True):
    existing = pd.read_csv(C.VALUE_POINTS["csv"])
    combined = existing
    added = 0
    if new_raw is not None:
        public, appendix, _ = build_dataset(new_raw, get_extractor(), row_offset=len(existing), existing=existing)
        added = len(public)
        if added:
            combined = pd.concat([existing, public], ignore_index=True)
            write_outputs(combined)
            write_private_appendix(appendix, append=True)
    frame = regression_frame(combined)
    metadata, comparison, promoted = train_models.run_training(frame, n_iter, models, promote)
    if promoted and refresh:
        spatial_stats.run(combined)
        predict_grid.run(extractor=get_extractor())
    clear_caches()
    return {"metadata": metadata, "comparison": comparison, "promoted": promoted, "added": added}


def list_versions():
    if not C.MODEL_HISTORY.exists():
        return pd.DataFrame()
    return pd.read_csv(C.MODEL_HISTORY).iloc[::-1].reset_index(drop=True)


def rollback(version):
    model_file = C.VERSIONS_DIR / f"{version}.joblib"
    meta_file = C.VERSIONS_DIR / f"{version}.json"
    if not (model_file.exists() and meta_file.exists()):
        raise FileNotFoundError(f"Version {version} not found")
    shutil.copy(model_file, C.BEST_MODEL)
    shutil.copy(meta_file, C.MODEL_METADATA)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    train_models.append_history({
        "version": version, "trained_at": datetime.now().isoformat(timespec="seconds"), "action": "rollback",
        "model": meta["best_model"], "n_samples": meta["n_samples"], "r2": meta["cv"]["r2_oof"],
        "rmse_tl_m2": meta["cv"]["rmse_tl_m2_oof"], "mae_tl_m2": meta["cv"]["mae_tl_m2_oof"], "promoted": True,
    })
    clear_caches()

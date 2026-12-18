import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.crs import CRS
from scipy.spatial import cKDTree

from src import config as C

_TO_PROJ = Transformer.from_crs(C.CRS_GEO, C.CRS_PROJ, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_PROJ, C.CRS_GEO, always_xy=True)


def project_lonlat(lon, lat):
    x, y = _TO_PROJ.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(x), np.asarray(y)


def unproject_xy(x, y):
    lon, lat = _TO_GEO.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.asarray(lon), np.asarray(lat)


class FeatureExtractor:
    def __init__(self, layers_dir=C.LAYERS_DIR):
        self.layers_dir = Path(layers_dir)
        self._grids = {}
        self._trees = {}
        self._polygons = {}
        self._poi_tree = None
        self._load_rasters()
        self._load_vectors()

    def _path(self, fname):
        path = self.layers_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing local layer: {path}")
        return path

    def _load_rasters(self):
        dem = None
        target = CRS.from_string(C.CRS_PROJ)
        for name, fname in C.RASTER_LAYERS.items():
            with rasterio.open(self._path(fname)) as ds:
                if ds.crs != target:
                    raise ValueError(f"{fname} must be stored in {C.CRS_PROJ}")
                arr = ds.read(1, masked=True).astype("float32").filled(np.nan)
                self._grids[name] = (arr, ~ds.transform)
                if name == "elevation_m":
                    dem = (arr, ~ds.transform, ds.res)
        arr, inv, (res_x, res_y) = dem
        gy, gx = np.gradient(arr, res_y, res_x)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        aspect = np.degrees(np.arctan2(-gx, gy)) % 360
        aspect = np.where(slope < 0.5, -1.0, aspect)
        self._grids["slope_deg"] = (slope.astype("float32"), inv)
        self._grids["aspect_deg"] = (aspect.astype("float32"), inv)

    def _load_vectors(self):
        poi_coords = []
        for feature, fname in C.VECTOR_DISTANCE_LAYERS.items():
            gdf = gpd.read_file(self._path(fname))
            gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(C.CRS_PROJ)
            if gdf.empty:
                raise ValueError(f"{fname} contains no geometries")
            geoms = gdf.geometry.to_numpy()
            coords = shapely.get_coordinates(shapely.segmentize(geoms, C.SEGMENT_M))
            self._trees[feature] = cKDTree(coords)
            is_poly = np.isin(shapely.get_type_id(geoms), (3, 6))
            if is_poly.any():
                union = shapely.union_all(geoms[is_poly])
                shapely.prepare(union)
                self._polygons[feature] = union
            if fname in C.POI_COUNT_FILES:
                poi_coords.append(shapely.get_coordinates(geoms))
        self._poi_tree = cKDTree(np.vstack(poi_coords))

    def _sample(self, name, x, y):
        arr, inv = self._grids[name]
        cols = np.floor(inv.a * x + inv.b * y + inv.c).astype(int)
        rows = np.floor(inv.d * x + inv.e * y + inv.f).astype(int)
        out = np.full(len(x), np.nan, dtype="float32")
        ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
        out[ok] = arr[rows[ok], cols[ok]]
        return out

    def extract(self, x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = {name: self._sample(name, x, y) for name in C.RASTER_FEATURES}
        pts = np.column_stack([x, y])
        for name, tree in self._trees.items():
            dist, _ = tree.query(pts)
            poly = self._polygons.get(name)
            if poly is not None:
                dist[shapely.contains_xy(poly, x, y)] = 0.0
            out[name] = dist.astype("float32")
        out["poi_count_1km"] = self._poi_tree.query_ball_point(pts, r=C.POI_RADIUS_M, return_length=True)
        return pd.DataFrame(out)[C.SPATIAL_FEATURES]

    def extract_latlon(self, lat, lon):
        x, y = project_lonlat(lon, lat)
        return self.extract(x, y)


def prohibited_present(df):
    return [c for c in df.columns if str(c).strip().lower() in C.PROHIBITED_COLUMNS]


def validate_listings(df, existing=None):
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d.drop(columns=[c for c in d.columns if c in C.PROHIBITED_COLUMNS])
    missing = [c for c in C.REQUIRED_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in ("latitude", "longitude", "fiyat_tl", "m2", "emsal", "gabari"):
        d[col] = pd.to_numeric(d[col], errors="coerce") if col in d else np.nan
    for col in C.CATEGORICAL_COLUMNS:
        s = d[col] if col in d else pd.Series("Bilinmiyor", index=d.index)
        d[col] = s.astype("string").str.strip().fillna("Bilinmiyor").astype(str).replace({"": "Bilinmiyor"})

    raw_dates = d["ilan_tarihi"].astype("string") if "ilan_tarihi" in d else pd.Series(pd.NA, index=d.index, dtype="string")
    iso = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    tr = pd.to_datetime(raw_dates.where(iso.isna()), format="%d.%m.%Y", errors="coerce")
    d["ilan_tarihi"] = iso.fillna(tr).dt.strftime("%Y-%m-%d").fillna("")

    west, south, east, north = C.STUDY_BBOX_WGS84
    pad = C.BBOX_PAD_DEG
    key_cols = ["latitude", "longitude", "fiyat_tl", "m2"]
    keys = d[key_cols].round(6)
    duplicate = keys.duplicated()
    if existing is not None and len(existing):
        known = set(map(tuple, existing[key_cols].round(6).to_numpy()))
        duplicate |= pd.Series([tuple(r) in known for r in keys.to_numpy()], index=d.index)

    checks = {
        "missing_or_invalid_numeric": d[key_cols].isna().any(axis=1),
        "price_not_positive": d["fiyat_tl"] <= 0,
        "area_out_of_range": ~d["m2"].between(C.MIN_M2, C.MAX_M2),
        "outside_study_area": ~(d["longitude"].between(west - pad, east + pad) & d["latitude"].between(south - pad, north + pad)),
        "duplicate": duplicate,
    }
    reason = pd.Series("", index=d.index)
    for name, mask in checks.items():
        reason = reason.mask((reason == "") & mask, name)

    ok = reason == ""
    if ok.sum() >= C.OUTLIER_MIN_N:
        lu = np.log(d.loc[ok, "fiyat_tl"] / d.loc[ok, "m2"])
        q1, q3 = lu.quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged = lu.index[(lu < q1 - C.OUTLIER_IQR_K * iqr) | (lu > q3 + C.OUTLIER_IQR_K * iqr)]
        reason.loc[flagged] = "unit_price_outlier"

    clean = d[reason == ""].copy()
    rejects = d[reason != ""].assign(reject_reason=reason[reason != ""]).drop(columns=C.PRIVATE_COLUMNS, errors="ignore")
    return clean, rejects


def build_dataset(raw, extractor=None, row_offset=0, existing=None):
    clean, rejects = validate_listings(raw, existing)
    clean = clean.reset_index(drop=True)
    extractor = extractor or FeatureExtractor()
    x, y = project_lonlat(clean["longitude"], clean["latitude"])
    feats = extractor.extract(x, y).round(4)
    public = pd.DataFrame({
        "latitude": clean["latitude"].round(6),
        "longitude": clean["longitude"].round(6),
        "x": np.round(x, 2),
        "y": np.round(y, 2),
        C.TARGET: (clean["fiyat_tl"] / clean["m2"]).round(2),
        "fiyat_tl": clean["fiyat_tl"],
        "m2": clean["m2"],
        "imar_durumu": clean["imar_durumu"],
        "emsal": clean["emsal"].fillna(0),
        "gabari": clean["gabari"].fillna(0),
        "tapu_durumu": clean["tapu_durumu"],
        "kimden": clean["kimden"],
        "ilan_tarihi": clean["ilan_tarihi"],
    })
    public = pd.concat([public, feats], axis=1)
    appendix = pd.DataFrame({"row_number": np.arange(1, len(clean) + 1) + row_offset})
    for col in C.PRIVATE_COLUMNS:
        appendix[col] = clean[col].to_numpy() if col in clean else ""
    return public, appendix, rejects


def encode_categories(df):
    return pd.DataFrame({
        "imar_code": df["imar_durumu"].map(C.IMAR_CODES).fillna(-1).astype(int),
        "tapu_code": df["tapu_durumu"].map(C.TAPU_CODES).fillna(-1).astype(int),
        "kimden_code": df["kimden"].map(C.KIMDEN_CODES).fillna(-1).astype(int),
    })


def regression_frame(public):
    codes = encode_categories(public)
    frame = pd.concat(
        [public[["x", "y", "m2", "emsal", "gabari"]], codes, public[C.SPATIAL_FEATURES], public[[C.TARGET]]],
        axis=1,
    )
    return frame[["x", "y"] + C.MODEL_FEATURES + [C.TARGET]]


def shapefile_columns(columns):
    seen, mapping = set(), {}
    for col in columns:
        name, i = col[:10], 1
        while name in seen:
            suffix = str(i)
            name = col[: 10 - len(suffix)] + suffix
            i += 1
        seen.add(name)
        mapping[col] = name
    return mapping


def write_outputs(public):
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    public.to_csv(C.VALUE_POINTS["csv"], index=False, encoding="utf-8")
    regression_frame(public).to_csv(C.REGRESSION_DATASET, index=False, encoding="utf-8")
    gdf = gpd.GeoDataFrame(public.copy(), geometry=gpd.points_from_xy(public["longitude"], public["latitude"]), crs=C.CRS_GEO)
    C.VALUE_POINTS["geojson"].unlink(missing_ok=True)
    gdf.to_file(C.VALUE_POINTS["geojson"], driver="GeoJSON")
    projected = gdf.to_crs(C.CRS_PROJ)
    C.VALUE_POINTS["gpkg"].unlink(missing_ok=True)
    projected.to_file(C.VALUE_POINTS["gpkg"], driver="GPKG", layer="value_points")
    attrs = [c for c in projected.columns if c != "geometry"]
    mapping = shapefile_columns(attrs)
    projected.rename(columns=mapping).to_file(C.VALUE_POINTS["shp"], driver="ESRI Shapefile", encoding="utf-8")


def write_private_appendix(appendix, append=False):
    C.PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    if append and C.PRIVATE_APPENDIX.exists():
        appendix = pd.concat([pd.read_csv(C.PRIVATE_APPENDIX), appendix], ignore_index=True)
    appendix.to_csv(C.PRIVATE_APPENDIX, index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build the public value-point dataset from manually collected listings.")
    parser.add_argument("--input", type=Path, default=C.RAW_LISTINGS)
    args = parser.parse_args()
    if not args.input.exists():
        raise SystemExit(
            f"No raw listings at {args.input}. Place your manually collected CSV there "
            f"(template columns: {', '.join(C.RAW_COLUMNS)}) or run: python scripts/generate_demo_data.py"
        )
    raw = pd.read_csv(args.input, encoding="utf-8-sig")
    public, appendix, rejects = build_dataset(raw)
    write_outputs(public)
    write_private_appendix(appendix)
    print(f"Accepted {len(public)} of {len(raw)} listings -> {C.PROCESSED_DIR}")
    if len(rejects):
        print("Rejected rows by reason:\n" + rejects["reject_reason"].value_counts().to_string())
    if len(public) < C.MIN_LISTINGS:
        print(f"WARNING: {len(public)} valid listings, below the required minimum of {C.MIN_LISTINGS}.")
    if C.DEMO_FLAG.exists():
        print("NOTE: data/raw/.demo_data exists - the dataset is SYNTHETIC and must not be reported as real.")


if __name__ == "__main__":
    main()

import argparse
import json

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely

from src import config as C
from src.prepare_dataset import FeatureExtractor, encode_categories, project_lonlat


def build_grid(res):
    west, south, east, north = C.STUDY_BBOX_WGS84
    xs, ys = project_lonlat([west, east, west, east], [south, south, north, north])
    gx = np.arange(xs.min() + res / 2, xs.max(), res)
    gy = np.arange(ys.min() + res / 2, ys.max(), res)
    mx, my = np.meshgrid(gx, gy)
    x, y = mx.ravel(), my.ravel()
    boundary = C.LAYERS_DIR / C.STUDY_AREA_FILE
    if boundary.exists():
        area = shapely.union_all(gpd.read_file(boundary).to_crs(C.CRS_PROJ).geometry.to_numpy())
        inside = shapely.contains_xy(area, x, y)
        x, y = x[inside], y[inside]
    return x, y


def reference_parcel(data):
    ref = {}
    for key in ("m2", "emsal", "gabari"):
        ref[key] = C.GRID_REFERENCE[key] if C.GRID_REFERENCE[key] is not None else float(data[key].median())
    for key in ("imar_durumu", "tapu_durumu", "kimden"):
        ref[key] = C.GRID_REFERENCE[key] if C.GRID_REFERENCE[key] is not None else str(data[key].mode().iloc[0])
    return ref


def run(res=C.GRID_RES_M, extractor=None):
    model = joblib.load(C.BEST_MODEL)
    meta = json.loads(C.MODEL_METADATA.read_text(encoding="utf-8"))
    points = pd.read_csv(C.VALUE_POINTS["csv"])
    ref = reference_parcel(points)

    x, y = build_grid(res)
    feats = (extractor or FeatureExtractor()).extract(x, y)
    listing = pd.DataFrame({k: [v] * len(feats) for k, v in ref.items()})
    codes = encode_categories(listing)
    X = pd.concat([listing[["m2", "emsal", "gabari"]], codes, feats], axis=1)[meta["features"]]
    pred = model.predict(X)

    median_pred = float(np.median(pred))
    grid = gpd.GeoDataFrame(
        {"pred_unit_tl_m2": pred.round(2), "price_index": (pred / median_pred * 100).round(2)},
        geometry=gpd.points_from_xy(x, y), crs=C.CRS_PROJ,
    )
    C.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    C.PREDICTION_GRID.unlink(missing_ok=True)
    grid.to_file(C.PREDICTION_GRID, driver="GPKG", layer="prediction_grid")

    cell = C.PRICE_INDEX_CELL_M
    ix, iy = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    agg = pd.DataFrame({"ix": ix, "iy": iy, "pred": pred}).groupby(["ix", "iy"], as_index=False).agg(
        pred_unit_tl_m2=("pred", "mean"), n_cells=("pred", "size")
    )
    agg["price_index"] = agg["pred_unit_tl_m2"] / median_pred * 100
    boxes = shapely.box(agg["ix"] * cell, agg["iy"] * cell, (agg["ix"] + 1) * cell, (agg["iy"] + 1) * cell)
    index = gpd.GeoDataFrame(
        agg[["pred_unit_tl_m2", "price_index", "n_cells"]].round(2), geometry=boxes, crs=C.CRS_PROJ
    )
    C.PRICE_INDEX.unlink(missing_ok=True)
    index.to_file(C.PRICE_INDEX, driver="GPKG", layer="price_index")

    grid_meta = {
        "grid_resolution_m": res,
        "index_cell_m": cell,
        "n_grid_points": int(len(grid)),
        "median_pred_unit_tl_m2": median_pred,
        "index_definition": "price_index = predicted TL/m2 / study-area median predicted TL/m2 x 100",
        "reference_parcel": ref,
        "model_version": meta["version"],
        "model": meta["best_model"],
    }
    C.GRID_META.write_text(json.dumps(grid_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return grid_meta


def main():
    parser = argparse.ArgumentParser(description="Predict TL/m2 on a regular grid and build the Land Price Index.")
    parser.add_argument("--res", type=float, default=C.GRID_RES_M)
    args = parser.parse_args()
    print(json.dumps(run(args.res), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

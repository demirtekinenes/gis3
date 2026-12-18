# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

| | |
|---|---|
| **Course** | CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University |
| **Project title** | A GIS and ML-Based Land Parcel Valuation System for Decision Support |
| **Group members** | [Üye 1 Ad Soyad - Öğrenci No], [Üye 2 Ad Soyad - Öğrenci No], [Üye 3 Ad Soyad - Öğrenci No], [Üye 4 Ad Soyad - Öğrenci No] |
| **Supervisor** | Dr. Öğr. Üyesi Sohaib K. M. Abujayyab |
| **Study area** | [İlçe Adı, İl Adı], Türkiye |
| **Deadline** | December 20, 2026 |
| **Hosted app** | [https://your-app.streamlit.app](https://your-app.streamlit.app) (placeholder) |

> **Disclaimer.** Predictions are decision-support guidance only. They are NOT an official appraisal and do not replace a licensed valuation expert.

## What it does

Manually collected "Satılık Arsa" listings are enriched with GIS features computed locally from raster and vector layers (elevation, slope, aspect, NDVI, NDBI, night lights, 9 distance features, 1 km POI count). The project then runs Global Moran's I and LISA, trains Random Forest, XGBoost and LightGBM with nested hyperparameter tuning under spatial block cross-validation, explains the best model with SHAP, predicts TL/m² on a regular grid and builds a Land Price Index (study-area median = 100). A Streamlit + Folium application exposes everything.

## Compliance summary

- **No scraping.** The ≥300 listings are collected by hand, with collection dates stated in the report. No scraping code exists in this repository.
- **Privacy.** Seller names and phone numbers are never stored. `url` and `ilan_no` go only to `private/raw_listings_appendix.csv` (gitignored). Public files contain only the model variables listed in `data/data_dictionary.md`.
- **Offline runtime.** The app makes no calls to Earth Engine, Google Maps, Overpass or any data API. Features come from `data/layers/` via rasterio, geopandas and `scipy.spatial.cKDTree`.
- **Optional online basemap.** OSM tiles are an off-by-default layer in the layer control.

## Repository layout

```text
data/raw/ (gitignored)  data/layers/  data/processed/  data/outputs/  data/data_dictionary.md
private/ (gitignored)   gee/extract_gee_features.py
src/config.py  prepare_dataset.py  spatial_stats.py  train_models.py  predict_grid.py
scripts/generate_demo_data.py  scripts/vendor_leaflet.py
app/app.py  app/utils.py       models/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. **Edit `src/config.py`:** group members and student IDs, study area name, collection period, `STUDY_BBOX_WGS84`, and `CRS_PROJ` (EPSG:32636 suits roughly 30°E to 36°E; choose the right zone for other districts).
2. **Prepare layers (once, with internet):**
   - Rasters: `python gee/extract_gee_features.py --project YOUR_GCP_PROJECT` (needs `pip install earthengine-api pillow` and `earthengine authenticate`). Download the exported GeoTIFFs from Drive to `data/layers/` as `dem.tif`, `ndvi.tif`, `ndbi.tif`, `nightlights.tif`. The script also writes a Sentinel-2 RGB image annotated with the date window and project attribution.
   - Vectors: export the layers named in `src/config.py` (`main_roads.gpkg`, `schools.gpkg`, ...) from an OSM extract (QGIS QuickOSM or Geofabrik) into `data/layers/`.
3. **Place your manual listings** in `data/raw/listings.csv` (columns as in `data/raw/listings_template.csv`).
   - Without real data yet: `python scripts/generate_demo_data.py` creates **synthetic** layers and listings (flagged by `data/raw/.demo_data`; never report them as real).
4. **Run the pipeline:**

```bash
python -m src.prepare_dataset
python -m src.spatial_stats
python -m src.train_models            # add --quick for a fast test run
python -m src.predict_grid            # --res 60 for a coarser grid
```

5. **Make the map libraries offline-capable (once, with internet):** `python scripts/vendor_leaflet.py`. This downloads Leaflet into `app/static/vendor/`; Streamlit then serves it locally (`.streamlit/config.toml` enables static serving). Without it the maps still work but fetch Leaflet from a CDN.
6. **Run the app:** `streamlit run app/app.py`

## Web app modules

1. Overview 2. Market Map 3. Spatial Statistics 4. Model Performance 5. Parcel Valuation 6. Price Surface & Index 7. Scenario Simulator 8. Data Upload & Validation 9. Model Management (retraining, versioning, rollback). Every tab shows the project title, all group members with student IDs and the supervisor; the valuation disclaimer is pinned at the top and bottom of the page.

## Method notes

- **Spatial block CV:** coordinates are clustered into blocks (KMeans) and folds are split by block (`GroupKFold`). Tuning is nested: inner `GroupKFold` inside each outer training fold, so the reported R² and RMSE (TL/m²) are not tuned on their own test blocks.
- **Target:** models are trained on log1p(TL/m²) and report errors back in TL/m².
- **Prediction interval:** the 10th to 90th percentile of out-of-fold actual/predicted ratios, shown as an indicative range only.
- **Land Price Index:** predictions for a reference parcel (median area, modal zoning and deed) on the grid; index = prediction / study-area median × 100.

## Publishing checklist

- Confirm `git status` shows nothing from `private/` or `data/raw/`.
- `data/outputs/prediction_grid.gpkg` can reach tens of MB at 30 m; use Git LFS, a coarser `--res`, or leave it out of the repository (the app only needs `price_index.gpkg`).
- Archive on Zenodo (`.zenodo.json` carries title, members and supervisor), then replace the DOI placeholder above.

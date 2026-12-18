# Data Dictionary

**Project:** A GIS and ML-Based Land Parcel Valuation System for Decision Support
**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University
**Group members:** [Üye 1 Ad Soyad - Öğrenci No], [Üye 2 Ad Soyad - Öğrenci No], [Üye 3 Ad Soyad - Öğrenci No], [Üye 4 Ad Soyad - Öğrenci No]
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

Listing records (≥300 "Satılık Arsa") were collected manually during **[GG.AA.2026 - GG.AA.2026]**. No scraping was used. Seller names, phone numbers, listing URLs and listing numbers are not part of any public file. Fill the placeholders (collection dates, vector extract date) before submission.

## Public listing table: `data/processed/value_points.*`

| Column | Type | Unit | Description | Source | Date | Spatial resolution |
|---|---|---|---|---|---|---|
| latitude | float | degrees (EPSG:4326) | Parcel location, pin placed manually on the listing map | Manual collection | [collection period] | Point |
| longitude | float | degrees (EPSG:4326) | Parcel location | Manual collection | [collection period] | Point |
| x | float | m (EPSG:32636) | Projected easting | Derived from lon/lat | - | Point |
| y | float | m (EPSG:32636) | Projected northing | Derived from lon/lat | - | Point |
| unit_tl_m2 | float | TL/m² | Target: `fiyat_tl / m2` | Derived | [collection period] | Point |
| fiyat_tl | float | TL | Asking price | Manual collection | [collection period] | Point |
| m2 | float | m² | Parcel area | Manual collection | [collection period] | Point |
| imar_durumu | category | - | Zoning status (Konut, Ticari, Sanayi, Tarla, ...) | Manual collection | [collection period] | Point |
| emsal | float | ratio | Floor-area ratio; 0 if not applicable or missing | Manual collection | [collection period] | Point |
| gabari | float | m | Maximum building height; 0 if not applicable or missing | Manual collection | [collection period] | Point |
| tapu_durumu | category | - | Title-deed type | Manual collection | [collection period] | Point |
| kimden | category | - | Seller type (owner, agency, bank, developer); no personal identity | Manual collection | [collection period] | Point |
| ilan_tarihi | date | YYYY-MM-DD | Listing date | Manual collection | [collection period] | Point |
| elevation_m | float | m a.s.l. | Elevation sampled from DEM | SRTM GL1 via GEE | 2000 | 30 m |
| slope_deg | float | degrees | Slope computed locally from the DEM | Derived from DEM | 2000 | 30 m |
| aspect_deg | float | degrees from north | Downslope aspect; -1 on flat cells (<0.5° slope) | Derived from DEM | 2000 | 30 m |
| ndvi | float | index | Vegetation index (B8, B4) | Sentinel-2 SR via GEE | 2026-06-01 to 2026-09-30 | 30 m export (10 m source) |
| ndbi | float | index | Built-up index (B11, B8) | Sentinel-2 SR via GEE | 2026-06-01 to 2026-09-30 | 30 m export (20 m source) |
| nightlights | float | nW/cm²/sr | Mean night-time radiance | VIIRS DNB monthly via GEE | 2025 | 30 m export (~500 m source) |
| dist_main_road_m | float | m | Distance to nearest main road | OSM extract, offline-prepared | [extract date] | Vector |
| dist_city_center_m | float | m | Distance to city centre | Digitised / OSM | [extract date] | Vector |
| dist_school_m | float | m | Distance to nearest school | OSM extract | [extract date] | Vector |
| dist_hospital_m | float | m | Distance to nearest hospital | OSM extract | [extract date] | Vector |
| dist_market_m | float | m | Distance to nearest market/supermarket | OSM extract | [extract date] | Vector |
| dist_transit_m | float | m | Distance to nearest transit stop | OSM extract | [extract date] | Vector |
| dist_river_m | float | m | Distance to nearest river/stream | OSM extract | [extract date] | Vector |
| dist_park_m | float | m | Distance to nearest park (0 inside) | OSM extract | [extract date] | Vector |
| dist_industrial_m | float | m | Distance to nearest industrial zone (0 inside) | OSM extract | [extract date] | Vector |
| poi_count_1km | int | count | Schools + hospitals + markets + transit stops within 1 km | Derived from the layers above | [extract date] | Vector |

## `data/processed/regression_dataset.csv`

Contains `x`, `y` (used only for spatial block cross-validation, not as model features), the model features and the target.

| Column | Type | Unit | Description |
|---|---|---|---|
| imar_code | int | - | Ordinal encoding of `imar_durumu` (see `src/config.py`, -1 = unknown) |
| tapu_code | int | - | Encoding of `tapu_durumu` (-1 = unknown) |
| kimden_code | int | - | Encoding of `kimden` (-1 = unknown) |
| m2, emsal, gabari, + 16 spatial features | numeric | as above | Model inputs (22 features in total) |
| unit_tl_m2 | float | TL/m² | Target |

## Local layers: `data/layers/`

| File | Type | CRS | Content |
|---|---|---|---|
| dem.tif, ndvi.tif, ndbi.tif, nightlights.tif | GeoTIFF, float32 | EPSG:32636 | Rasters exported from GEE in advance |
| main_roads, city_center, schools, hospitals, markets, transit_stops, rivers, parks, industrial `.gpkg` | GeoPackage | any (reprojected on load) | Vector layers prepared offline |
| study_area.gpkg (optional) | GeoPackage polygon | any | Clips the prediction grid |

## Outputs: `data/outputs/`

| File | Content |
|---|---|
| morans_i.json | Global Moran's I, z-score, p-value, LISA cluster counts |
| lisa_clusters.png, lisa_map.gpkg | LISA cluster map (HH, LL, HL, LH, NS) |
| model_comparison.csv | Spatial block CV R² and RMSE (TL/m²) per model |
| oof_predictions.csv | Out-of-fold actual vs predicted values of the selected model |
| shap_summary.png, shap_importance.csv | SHAP summary plot and mean absolute SHAP per feature |
| prediction_grid.gpkg | Predicted TL/m² on the regular grid (default 30 m) |
| price_index.gpkg | Land Price Index aggregated to 300 m cells (study-area median = 100) |
| grid_meta.json | Grid settings, reference parcel, median prediction, model version |

## Private (never published): `private/raw_listings_appendix.csv`

| Column | Description |
|---|---|
| row_number | Row position in `value_points.csv` (1-based) |
| url | Listing URL, for the report appendix only |
| ilan_no | Listing number, for the report appendix only |

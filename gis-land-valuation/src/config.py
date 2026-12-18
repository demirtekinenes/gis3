from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LAYERS_DIR = DATA_DIR / "layers"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"
PRIVATE_DIR = ROOT / "private"
MODELS_DIR = ROOT / "models"
VERSIONS_DIR = MODELS_DIR / "versions"
APP_DIR = ROOT / "app"

RAW_LISTINGS = RAW_DIR / "listings.csv"
RAW_TEMPLATE = RAW_DIR / "listings_template.csv"
DEMO_FLAG = RAW_DIR / ".demo_data"
PRIVATE_APPENDIX = PRIVATE_DIR / "raw_listings_appendix.csv"

VALUE_POINTS = {ext: PROCESSED_DIR / f"value_points.{ext}" for ext in ("csv", "geojson", "gpkg", "shp")}
REGRESSION_DATASET = PROCESSED_DIR / "regression_dataset.csv"

MORANS_JSON = OUTPUTS_DIR / "morans_i.json"
LISA_PNG = OUTPUTS_DIR / "lisa_clusters.png"
LISA_GPKG = OUTPUTS_DIR / "lisa_map.gpkg"
SHAP_PNG = OUTPUTS_DIR / "shap_summary.png"
SHAP_IMPORTANCE = OUTPUTS_DIR / "shap_importance.csv"
MODEL_COMPARISON = OUTPUTS_DIR / "model_comparison.csv"
OOF_PREDICTIONS = OUTPUTS_DIR / "oof_predictions.csv"
PREDICTION_GRID = OUTPUTS_DIR / "prediction_grid.gpkg"
PRICE_INDEX = OUTPUTS_DIR / "price_index.gpkg"
GRID_META = OUTPUTS_DIR / "grid_meta.json"

BEST_MODEL = MODELS_DIR / "best_model.joblib"
MODEL_METADATA = MODELS_DIR / "model_metadata.json"
MODEL_HISTORY = MODELS_DIR / "model_history.csv"

PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
COURSE = "CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
GROUP_MEMBERS = [
    "[Üye 1 Ad Soyad - Öğrenci No]",
    "[Üye 2 Ad Soyad - Öğrenci No]",
    "[Üye 3 Ad Soyad - Öğrenci No]",
    "[Üye 4 Ad Soyad - Öğrenci No]",
]
STUDY_AREA = "[İlçe Adı, İl Adı], Türkiye"
COLLECTION_PERIOD = "[GG.AA.2026 - GG.AA.2026]"
DEADLINE = "December 20, 2026"
DISCLAIMER = (
    "Decision-support guidance only. Predictions are NOT an official appraisal "
    "and do not replace a licensed valuation expert."
)

CRS_GEO = "EPSG:4326"
CRS_PROJ = "EPSG:32636"
STUDY_BBOX_WGS84 = (32.55, 41.15, 32.70, 41.25)
BBOX_PAD_DEG = 0.01

MIN_LISTINGS = 300
MIN_M2 = 50.0
MAX_M2 = 50000.0
OUTLIER_IQR_K = 3.0
OUTLIER_MIN_N = 30

RAW_COLUMNS = [
    "ilan_tarihi", "fiyat_tl", "m2", "imar_durumu", "emsal", "gabari",
    "tapu_durumu", "kimden", "latitude", "longitude", "url", "ilan_no",
]
REQUIRED_COLUMNS = ["latitude", "longitude", "fiyat_tl", "m2"]
CATEGORICAL_COLUMNS = ["imar_durumu", "tapu_durumu", "kimden"]
PRIVATE_COLUMNS = ["url", "ilan_no"]
PROHIBITED_COLUMNS = [
    "satici", "satici_adi", "ilan_sahibi", "telefon", "tel", "phone", "cep",
    "seller", "seller_name",
]
PUBLIC_BASE_COLUMNS = [
    "latitude", "longitude", "x", "y", "unit_tl_m2", "fiyat_tl", "m2",
    "imar_durumu", "emsal", "gabari", "tapu_durumu", "kimden", "ilan_tarihi",
]

IMAR_CODES = {
    "Tarla": 0, "Zeytinlik": 1, "Bağ & Bahçe": 2, "Konut": 3, "Villa": 4,
    "Turizm": 5, "Ticari + Konut": 6, "Ticari": 7, "Sanayi": 8, "Bilinmiyor": -1,
}
TAPU_CODES = {
    "Müstakil Parsel": 0, "Hisseli Tapu": 1, "Kooperatif Hisseli Tapu": 2,
    "Tahsisli Arsa": 3, "Kat Mülkiyeti": 4, "Bilinmiyor": -1,
}
KIMDEN_CODES = {
    "Sahibinden": 0, "Emlak Ofisinden": 1, "Bankadan": 2,
    "İnşaat Firmasından": 3, "Bilinmiyor": -1,
}

RASTER_LAYERS = {
    "elevation_m": "dem.tif",
    "ndvi": "ndvi.tif",
    "ndbi": "ndbi.tif",
    "nightlights": "nightlights.tif",
}
VECTOR_DISTANCE_LAYERS = {
    "dist_main_road_m": "main_roads.gpkg",
    "dist_city_center_m": "city_center.gpkg",
    "dist_school_m": "schools.gpkg",
    "dist_hospital_m": "hospitals.gpkg",
    "dist_market_m": "markets.gpkg",
    "dist_transit_m": "transit_stops.gpkg",
    "dist_river_m": "rivers.gpkg",
    "dist_park_m": "parks.gpkg",
    "dist_industrial_m": "industrial.gpkg",
}
POI_COUNT_FILES = ["schools.gpkg", "hospitals.gpkg", "markets.gpkg", "transit_stops.gpkg"]
STUDY_AREA_FILE = "study_area.gpkg"
SEGMENT_M = 25.0
POI_RADIUS_M = 1000.0

RASTER_FEATURES = ["elevation_m", "slope_deg", "aspect_deg", "ndvi", "ndbi", "nightlights"]
SPATIAL_FEATURES = RASTER_FEATURES + list(VECTOR_DISTANCE_LAYERS) + ["poi_count_1km"]
LISTING_FEATURES = ["m2", "emsal", "gabari", "imar_code", "tapu_code", "kimden_code"]
MODEL_FEATURES = LISTING_FEATURES + SPATIAL_FEATURES
TARGET = "unit_tl_m2"

RANDOM_STATE = 42
KNN_K = 8
PERMUTATIONS = 999
LISA_ALPHA = 0.05
CV_FOLDS = 5
INNER_FOLDS = 3
CV_BLOCKS = 10
TUNING_ITERS = 15
MODEL_NAMES = ["RandomForest", "XGBoost", "LightGBM"]

GRID_RES_M = 30
PRICE_INDEX_CELL_M = 300
GRID_REFERENCE = {"m2": None, "emsal": None, "gabari": None, "imar_durumu": None, "tapu_durumu": None, "kimden": None}

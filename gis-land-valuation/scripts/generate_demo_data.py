import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Point, box

from src import config as C
from src.prepare_dataset import FeatureExtractor, project_lonlat, unproject_xy

RES = 30.0
IMAR = {
    "Konut": (0.8, 9.5, 0.35), "Ticari": (1.5, 12.5, 0.55), "Ticari + Konut": (1.2, 12.5, 0.50),
    "Sanayi": (0.6, 10.0, 0.10), "Tarla": (0.0, 0.0, -0.70), "Zeytinlik": (0.0, 0.0, -0.60),
    "Bağ & Bahçe": (0.1, 4.0, -0.45), "Villa": (0.3, 6.5, 0.30), "Turizm": (0.4, 9.0, 0.20),
}
IMAR_WEIGHTS = [0.34, 0.08, 0.08, 0.07, 0.12, 0.06, 0.10, 0.10, 0.05]
TAPU = {"Müstakil Parsel": 0.0, "Hisseli Tapu": -0.12, "Kooperatif Hisseli Tapu": -0.15, "Tahsisli Arsa": -0.08}
KIMDEN = {"Sahibinden": -0.04, "Emlak Ofisinden": 0.03, "Bankadan": 0.0, "İnşaat Firmasından": 0.05}


def smooth(rng, shape, sigma):
    field = gaussian_filter(rng.normal(size=shape), sigma)
    return (field - field.mean()) / field.std()


def write_raster(path, array, transform):
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
        dtype="float32", crs=C.CRS_PROJ, transform=transform, nodata=-9999.0, compress="deflate",
    ) as dst:
        dst.write(array.astype("float32"), 1)


def save_vector(geoms, name):
    gpd.GeoDataFrame({"id": range(len(geoms))}, geometry=geoms, crs=C.CRS_PROJ).to_file(
        C.LAYERS_DIR / name, driver="GPKG"
    )


def curve(rng, p0, p1, amplitude, waves):
    t = np.linspace(0, 1, 60)[:, None]
    p0, p1 = np.array(p0), np.array(p1)
    direction = p1 - p0
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    phase = rng.uniform(0, 6.28)
    pts = p0 + direction * t + amplitude * np.sin(2 * np.pi * waves * t + phase) * normal
    return LineString(pts)


def build_layers(rng):
    west, south, east, north = C.STUDY_BBOX_WGS84
    xs, ys = project_lonlat([west, east, west, east], [south, south, north, north])
    xmin, ymax = np.floor(xs.min() / RES) * RES, np.ceil(ys.max() / RES) * RES
    width, height = int(np.ceil((xs.max() - xmin) / RES)), int(np.ceil((ymax - ys.min()) / RES))
    transform = from_origin(xmin, ymax, RES, RES)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    X, Y = xmin + (cols + 0.5) * RES, ymax - (rows + 0.5) * RES
    extent = (xmin, ymax - height * RES, xmin + width * RES, ymax)
    cx, cy = X.mean() + 400, Y.mean() - 300

    dist_c = np.hypot(X - cx, Y - cy)
    hill = 220 * np.exp(-((X - (cx + 3500)) ** 2 + (Y - (cy + 2500)) ** 2) / (2 * 2200**2))
    dem = 480 + 90 * smooth(rng, X.shape, 60) + hill + 0.004 * (Y - Y.min())
    ndvi = np.clip(0.72 - 0.5 * np.exp(-dist_c / 3000) + 0.08 * smooth(rng, X.shape, 15), -0.1, 0.9)
    ndbi = np.clip(-0.2 + 0.6 * np.exp(-dist_c / 3000) + 0.04 * smooth(rng, X.shape, 10), -0.6, 0.6)
    lights = np.clip(45 * np.exp(-dist_c / 2500) + 1.5 * smooth(rng, X.shape, 8) + 2, 0, None)

    C.LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    for name, arr in (("dem.tif", dem), ("ndvi.tif", ndvi), ("ndbi.tif", ndbi), ("nightlights.tif", lights)):
        write_raster(C.LAYERS_DIR / name, arr, transform)

    center = (cx, cy)
    left, bottom, right, top = extent

    def around(n, spread):
        pts = np.column_stack([rng.normal(cx, spread, n), rng.normal(cy, spread, n)])
        pts[:, 0] = np.clip(pts[:, 0], left + 300, right - 300)
        pts[:, 1] = np.clip(pts[:, 1], bottom + 300, top - 300)
        return [Point(p) for p in pts]

    roads = [
        curve(rng, (left, cy), (right, cy + 400), 350, 1.5),
        curve(rng, (cx, bottom), (cx + 300, top), 300, 1.2),
        curve(rng, (left, bottom + 1200), (right, top - 1500), 500, 2.0),
    ]
    rivers = [curve(rng, (left, top - 2500), (right, bottom + 2000), 700, 2.5)]
    parks = [p.buffer(rng.uniform(150, 400)) for p in around(6, 3500)]
    industrial = [box(right - 2500, bottom + 400, right - 800, bottom + 1400),
                  box(left + 500, top - 1500, left + 1900, top - 600),
                  box(cx - 600, bottom + 300, cx + 600, bottom + 1000)]
    save_vector(roads, "main_roads.gpkg")
    save_vector([Point(center)], "city_center.gpkg")
    save_vector(around(12, 3000), "schools.gpkg")
    save_vector(around(4, 2500), "hospitals.gpkg")
    save_vector(around(10, 3000), "markets.gpkg")
    save_vector(around(40, 3500), "transit_stops.gpkg")
    save_vector(rivers, "rivers.gpkg")
    save_vector(parks, "parks.gpkg")
    save_vector(industrial, "industrial.gpkg")
    return (xmin, ymax), smooth(rng, X.shape, 25), (left, bottom, right, top), center


def build_listings(rng, n, origin, field, extent, center):
    left, bottom, right, top = extent
    cx, cy = center
    n_core = int(n * 0.55)
    core = np.column_stack([rng.normal(cx, 3000, n_core), rng.normal(cy, 3000, n_core)])
    rest = np.column_stack([rng.uniform(left + 200, right - 200, n - n_core), rng.uniform(bottom + 200, top - 200, n - n_core)])
    pts = np.vstack([core, rest])
    pts[:, 0] = np.clip(pts[:, 0], left + 200, right - 200)
    pts[:, 1] = np.clip(pts[:, 1], bottom + 200, top - 200)
    pts += rng.normal(0, 3, pts.shape)
    rng.shuffle(pts)
    x, y = pts[:, 0], pts[:, 1]

    imar = rng.choice(list(IMAR), size=n, p=IMAR_WEIGHTS)
    base = np.array([IMAR[i] for i in imar])
    emsal = np.round(base[:, 0] * rng.uniform(0.8, 1.3, n), 2)
    gabari = np.round(base[:, 1] * rng.uniform(0.8, 1.3, n), 1)
    m2 = np.round(np.exp(rng.normal(np.log(650), 0.6, n)).clip(100, 8000))
    tapu = rng.choice(list(TAPU), size=n, p=[0.6, 0.2, 0.1, 0.1])
    kimden = rng.choice(list(KIMDEN), size=n, p=[0.45, 0.4, 0.05, 0.1])

    f = FeatureExtractor().extract(x, y)
    col = np.clip(((x - origin[0]) / RES).astype(int), 0, field.shape[1] - 1)
    row = np.clip(((origin[1] - y) / RES).astype(int), 0, field.shape[0] - 1)
    log_unit = (
        np.log(1400) + base[:, 2]
        + 0.7 * np.exp(-f["dist_city_center_m"] / 3500)
        + 0.12 * np.exp(-f["dist_main_road_m"] / 400)
        - 0.04 * f["slope_deg"] + 0.2 * f["ndbi"] + 0.004 * f["nightlights"]
        + 0.02 * np.sqrt(f["poi_count_1km"]) - 0.12 * np.log(m2 / 650)
        + np.array([TAPU[t] for t in tapu]) + np.array([KIMDEN[k] for k in kimden])
        + 0.12 * field[row, col] + rng.normal(0, 0.10, n)
    )
    price = np.round(np.exp(log_unit) * m2, -3)
    lon, lat = unproject_xy(x, y)
    days = rng.integers(0, 14, n)
    dates = (pd.Timestamp("2026-11-24") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "ilan_tarihi": dates, "fiyat_tl": price.astype(int), "m2": m2.astype(int),
        "imar_durumu": imar, "emsal": emsal, "gabari": gabari, "tapu_durumu": tapu, "kimden": kimden,
        "latitude": np.round(lat, 6), "longitude": np.round(lon, 6),
        "url": [f"https://example.invalid/demo/{i}" for i in range(n)],
        "ilan_no": 900000000 + np.arange(n),
    })[C.RAW_COLUMNS]


def write_template():
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    example = pd.DataFrame([{
        "ilan_tarihi": "2026-12-01", "fiyat_tl": 1500000, "m2": 750, "imar_durumu": "Konut",
        "emsal": 0.8, "gabari": 9.5, "tapu_durumu": "Müstakil Parsel", "kimden": "Sahibinden",
        "latitude": 41.2, "longitude": 32.62, "url": "", "ilan_no": "",
    }])[C.RAW_COLUMNS]
    example.to_csv(C.RAW_TEMPLATE, index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create SYNTHETIC layers and listings for pipeline testing only.")
    parser.add_argument("--n", type=int, default=330)
    parser.add_argument("--seed", type=int, default=C.RANDOM_STATE)
    parser.add_argument("--force", action="store_true", help="overwrite existing layers and listings")
    args = parser.parse_args()

    existing = [p for p in [C.RAW_LISTINGS, *[C.LAYERS_DIR / f for f in [*C.RASTER_LAYERS.values(), *C.VECTOR_DISTANCE_LAYERS.values()]]] if p.exists()]
    if existing and not args.force:
        raise SystemExit(f"Refusing to overwrite existing data ({existing[0]}). Use --force to replace it with synthetic data.")

    rng = np.random.default_rng(args.seed)
    origin, field, extent, center = build_layers(rng)
    listings = build_listings(rng, args.n, origin, field, extent, center)
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    listings.to_csv(C.RAW_LISTINGS, index=False, encoding="utf-8")
    C.DEMO_FLAG.write_text("Synthetic demo data. Never report or publish as real listings.\n", encoding="utf-8")
    write_template()
    print(f"Wrote {len(listings)} synthetic listings and demo layers. Delete data/raw/.demo_data only after replacing them with real data.")


if __name__ == "__main__":
    main()

import argparse
import urllib.request
from pathlib import Path

import ee
from PIL import Image, ImageDraw, ImageFont

PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
GROUP_MEMBERS = [
    "[Üye 1 Ad Soyad - Öğrenci No]", "[Üye 2 Ad Soyad - Öğrenci No]",
    "[Üye 3 Ad Soyad - Öğrenci No]", "[Üye 4 Ad Soyad - Öğrenci No]",
]
BBOX = [32.55, 41.15, 32.70, 41.25]
CRS = "EPSG:32636"
SCALE = 30
START, END = "2026-06-01", "2026-09-30"
DRIVE_FOLDER = "land_valuation_layers"


def sentinel2_composite(region):
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(START, END)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )

    def mask_clouds(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return img.updateMask(clear)

    return collection.map(mask_clouds).median().clip(region), collection


def feature_images(composite, region):
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndbi = composite.normalizedDifference(["B11", "B8"]).rename("ndbi")
    dem = ee.Image("USGS/SRTMGL1_003").rename("elevation_m").clip(region)
    lights = (
        ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
        .filterDate("2025-01-01", "2025-12-31")
        .select("avg_rad").median().rename("nightlights").clip(region)
    )
    return {"dem": dem, "ndvi": ndvi, "ndbi": ndbi, "nightlights": lights}


def export_rasters(images, region):
    for name, image in images.items():
        task = ee.batch.Export.image.toDrive(
            image=image.toFloat(), description=name, folder=DRIVE_FOLDER, fileNamePrefix=name,
            region=region, crs=CRS, scale=SCALE, maxPixels=1e9,
        )
        task.start()
        print(f"Started export: {name}.tif -> Drive/{DRIVE_FOLDER}")


def annotated_rgb(composite, collection, region, out_path):
    millis = collection.aggregate_array("system:time_start").getInfo()
    dates = sorted(ee.Date(m).format("YYYY-MM-dd").getInfo() for m in (millis[0], millis[-1])) if millis else [START, END]
    count = collection.size().getInfo()
    url = composite.select(["B4", "B3", "B2"]).getThumbURL({
        "region": region, "dimensions": 1600, "min": 0, "max": 3000, "gamma": 1.2, "format": "png",
    })
    urllib.request.urlretrieve(url, out_path)
    image = Image.open(out_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    lines = [
        PROJECT_TITLE,
        f"Sentinel-2 SR median composite (RGB B4/B3/B2) | Window: {START} to {END} | Scenes: {count} | Acquired {dates[0]} to {dates[-1]}",
        f"Group: {'; '.join(GROUP_MEMBERS)}",
        f"Supervisor: {SUPERVISOR}",
    ]
    box_h = 34 * len(lines) + 12
    draw.rectangle([0, image.height - box_h, image.width, image.height], fill=(0, 0, 0))
    for i, line in enumerate(lines):
        draw.text((10, image.height - box_h + 8 + 34 * i), line, fill=(255, 255, 255), font=font)
    image.save(out_path)
    print(f"Annotated RGB saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Offline preparation only: export feature rasters from Google Earth Engine.")
    parser.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    parser.add_argument("--rgb-out", type=Path, default=Path("sentinel2_rgb_annotated.png"))
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    region = ee.Geometry.Rectangle(BBOX)
    composite, collection = sentinel2_composite(region)
    annotated_rgb(composite, collection, region, args.rgb_out)
    export_rasters(feature_images(composite, region), region)


if __name__ == "__main__":
    main()

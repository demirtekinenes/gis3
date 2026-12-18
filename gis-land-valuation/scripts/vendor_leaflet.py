import sys
import urllib.request
from pathlib import Path

VERSION = "1.9.4"
BASE = f"https://unpkg.com/leaflet@{VERSION}/dist"
FILES = ["leaflet.js", "leaflet.css", "images/layers.png", "images/layers-2x.png", "images/marker-icon.png", "images/marker-icon-2x.png", "images/marker-shadow.png"]
TARGET = Path(__file__).resolve().parents[1] / "app" / "static" / "vendor"


def main():
    for name in FILES:
        dest = TARGET / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
            dest.write_bytes(response.read())
        print("saved", dest.relative_to(TARGET.parents[2]))
    print("Leaflet vendored. The app now serves it locally via Streamlit static serving.")


if __name__ == "__main__":
    sys.exit(main())

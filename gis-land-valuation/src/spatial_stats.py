import json

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

from src import config as C

CLUSTER_COLORS = {"HH": "#d7191c", "LL": "#2c7bb6", "HL": "#fdae61", "LH": "#abd9e9", "NS": "#d9d9d9"}
QUADRANT_LABELS = np.array(["", "HH", "LH", "LL", "HL"])


def run(points=None):
    df = points if points is not None else pd.read_csv(C.VALUE_POINTS["csv"])
    gdf = gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df["x"], df["y"]), crs=C.CRS_PROJ)
    weights = KNN.from_dataframe(gdf, k=min(C.KNN_K, len(gdf) - 1))
    weights.transform = "r"
    values = gdf[C.TARGET].to_numpy(dtype=float)

    np.random.seed(C.RANDOM_STATE)
    moran = Moran(values, weights, permutations=C.PERMUTATIONS)
    lisa = Moran_Local(values, weights, permutations=C.PERMUTATIONS, seed=C.RANDOM_STATE)

    significant = lisa.p_sim < C.LISA_ALPHA
    gdf["lisa_I"] = lisa.Is
    gdf["lisa_p"] = lisa.p_sim
    gdf["cluster"] = np.where(significant, QUADRANT_LABELS[lisa.q], "NS")
    counts = gdf["cluster"].value_counts().reindex(list(CLUSTER_COLORS), fill_value=0).astype(int).to_dict()

    if moran.p_sim < 0.05 and moran.I > 0:
        reading = "Significant positive spatial autocorrelation: similar unit prices cluster in space."
    elif moran.p_sim < 0.05:
        reading = "Significant negative spatial autocorrelation: dissimilar unit prices neighbour each other."
    else:
        reading = "No statistically significant spatial autocorrelation at the 5% level."

    result = {
        "variable": C.TARGET,
        "n": int(len(gdf)),
        "weights": f"KNN (k={weights.k if hasattr(weights, 'k') else C.KNN_K}), row-standardised",
        "permutations": C.PERMUTATIONS,
        "morans_I": float(moran.I),
        "expected_I": float(moran.EI),
        "z_score": float(moran.z_sim),
        "p_value": float(moran.p_sim),
        "z_score_normal": float(moran.z_norm),
        "p_value_normal": float(moran.p_norm),
        "lisa_alpha": C.LISA_ALPHA,
        "lisa_cluster_counts": counts,
        "interpretation": reading,
        "project": C.PROJECT_TITLE,
        "supervisor": C.SUPERVISOR,
        "group_members": C.GROUP_MEMBERS,
    }
    C.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    C.MORANS_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    C.LISA_GPKG.unlink(missing_ok=True)
    gdf.to_file(C.LISA_GPKG, driver="GPKG", layer="lisa")
    plot_clusters(gdf, counts, moran)
    return result


def plot_clusters(gdf, counts, moran):
    fig, ax = plt.subplots(figsize=(9, 8))
    for label, color in CLUSTER_COLORS.items():
        sub = gdf[gdf["cluster"] == label]
        ax.scatter(
            sub["x"] / 1000, sub["y"] / 1000, c=color, s=26 if label == "NS" else 52,
            edgecolors="none" if label == "NS" else "black", linewidths=0.4,
            label=f"{label} (n={counts[label]})",
        )
    ax.set_aspect("equal")
    ax.set_xlabel(f"Easting (km, {C.CRS_PROJ})")
    ax.set_ylabel("Northing (km)")
    ax.set_title(f"LISA clusters of land unit prices (TL/m²)\nGlobal Moran's I = {moran.I:.3f}, z = {moran.z_sim:.2f}, p = {moran.p_sim:.3f}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.text(0.5, 0.005, f"{C.PROJECT_TITLE} | {C.SUPERVISOR}", ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(C.LISA_PNG, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

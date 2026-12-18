import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import folium
import numpy as np
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap
from streamlit_folium import st_folium

from app import utils as U
from src import config as C

st.set_page_config(page_title="Land Parcel Valuation DSS", page_icon="🗺️", layout="wide")
U.configure_offline_folium()

st.markdown(
    """<style>
    .disclaimer-bar{position:fixed;left:0;right:0;bottom:0;z-index:999;background:#fff3cd;color:#664d03;
    border-top:1px solid #ffe69c;padding:5px 12px;font-size:12px;text-align:center}
    .block-container{padding-bottom:4rem}
    </style>""",
    unsafe_allow_html=True,
)
st.markdown(
    f"<div class='disclaimer-bar'>⚠️ {C.DISCLAIMER} | {C.PROJECT_TITLE} | Supervisor: {C.SUPERVISOR}</div>",
    unsafe_allow_html=True,
)

st.title(C.PROJECT_TITLE)
st.warning(C.DISCLAIMER)

missing = U.missing_artifacts()
if missing:
    U.attribution_box()
    st.error("Required artifacts are missing: " + ", ".join(missing))
    st.code(
        "python scripts/generate_demo_data.py   # only if real data is not in data/raw yet\n"
        "python -m src.prepare_dataset\npython -m src.spatial_stats\n"
        "python -m src.train_models\npython -m src.predict_grid"
    )
    st.stop()

points = U.load_points(U.stamp(C.VALUE_POINTS["csv"]))
meta = U.load_json(C.MODEL_METADATA, U.stamp(C.MODEL_METADATA))
model = U.load_model(U.stamp(C.BEST_MODEL))
median_ref = U.reference_median(points)
lat0, lon0 = U.study_center()

with st.sidebar:
    st.markdown(U.attribution_md())
    st.caption(f"Study area: {C.STUDY_AREA}")
    st.caption(f"Collection period: {C.COLLECTION_PERIOD}")
    st.caption(f"Active model: {meta['best_model']} ({meta['version']})")
    st.caption("Runtime is fully offline: all layers are read from data/layers/.")
    if C.DEMO_FLAG.exists():
        st.error("Synthetic demo data in use. Not real market data.")

tabs = st.tabs([
    "1 Overview", "2 Market Map", "3 Spatial Statistics", "4 Model Performance", "5 Parcel Valuation",
    "6 Price Surface & Index", "7 Scenario Simulator", "8 Data Upload & Validation", "9 Model Management",
])
price_cmap = LinearColormap(
    ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
    vmin=float(points[C.TARGET].quantile(0.02)), vmax=float(points[C.TARGET].quantile(0.98)),
    caption="Unit price (TL/m²)",
)

with tabs[0]:
    U.attribution_box()
    st.subheader("Project overview")
    cv = meta["cv"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{len(points):,}")
    c2.metric("Median unit price", f"{points[C.TARGET].median():,.0f} TL/m²")
    c3.metric("Spatial CV R²", f"{cv['r2_oof']:.3f}")
    c4.metric("Spatial CV RMSE", f"{cv['rmse_tl_m2_oof']:,.0f} TL/m²")
    st.markdown(
        f"- **Study area:** {C.STUDY_AREA}\n- **Collection period:** {C.COLLECTION_PERIOD} (manual collection, no scraping)\n"
        f"- **Best model:** {meta['best_model']}, trained {meta['trained_at']}\n"
        f"- **Features:** {len(meta['features'])} (listing attributes + {len(C.SPATIAL_FEATURES)} local GIS features)\n"
        "- **Privacy:** no seller names or phone numbers; listing URLs and ilan numbers are never part of this dataset."
    )
    hist, edges = np.histogram(points[C.TARGET], bins=25)
    st.bar_chart(pd.DataFrame({"Listings": hist}, index=[f"{e:,.0f}" for e in edges[:-1]]), y_label="Listings", x_label="Unit price (TL/m²)")
    st.dataframe(points.head(50), width="stretch")

with tabs[1]:
    U.attribution_box()
    st.subheader("Market map of listings")
    f1, f2 = st.columns(2)
    zoning = f1.multiselect("Zoning (imar durumu)", sorted(points["imar_durumu"].unique()), default=sorted(points["imar_durumu"].unique()))
    lo, hi = float(points[C.TARGET].min()), float(points[C.TARGET].max())
    price_range = f2.slider("Unit price range (TL/m²)", lo, hi, (lo, hi))
    sub = points[points["imar_durumu"].isin(zoning) & points[C.TARGET].between(*price_range)]
    m = U.base_map()
    layer = folium.FeatureGroup(name="Listings", show=True).add_to(m)
    for r in sub.itertuples():
        folium.CircleMarker(
            [r.latitude, r.longitude], radius=5, weight=0.6, color="#333", fill=True, fill_opacity=0.85,
            fill_color=price_cmap(r.unit_tl_m2),
            tooltip=f"{r.unit_tl_m2:,.0f} TL/m² | {r.m2:,.0f} m² | {r.imar_durumu}",
        ).add_to(layer)
    price_cmap.add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key="market_map")
    st.caption(f"{len(sub)} listings shown.")

with tabs[2]:
    U.attribution_box()
    st.subheader("Global Moran's I and LISA clusters")
    moran = U.load_json(C.MORANS_JSON, U.stamp(C.MORANS_JSON))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Moran's I", f"{moran['morans_I']:.4f}")
    c2.metric("z-score", f"{moran['z_score']:.2f}")
    c3.metric("p-value", f"{moran['p_value']:.4f}")
    c4.metric("Permutations", moran["permutations"])
    st.write(moran["interpretation"])
    st.caption(f"Weights: {moran['weights']}. LISA significance level: {moran['lisa_alpha']}.")
    left, right = st.columns(2)
    left.image(str(C.LISA_PNG), caption="LISA cluster map")
    with right:
        lisa = U.load_geo(C.LISA_GPKG, U.stamp(C.LISA_GPKG))
        colors = {"HH": "#d7191c", "LL": "#2c7bb6", "HL": "#fdae61", "LH": "#abd9e9", "NS": "#bdbdbd"}
        m = U.base_map()
        for r in lisa.itertuples():
            folium.CircleMarker(
                [r.geometry.y, r.geometry.x], radius=5, weight=0.5, color="#333", fill=True,
                fill_color=colors[r.cluster], fill_opacity=0.9, tooltip=f"{r.cluster} | {r.unit_tl_m2:,.0f} TL/m²",
            ).add_to(m)
        folium.LayerControl().add_to(m)
        st_folium(m, height=420, use_container_width=True, returned_objects=[], key="lisa_map")
    st.json(moran["lisa_cluster_counts"])

with tabs[3]:
    U.attribution_box()
    st.subheader("Model comparison under spatial block cross-validation")
    comp = U.load_csv(C.MODEL_COMPARISON, U.stamp(C.MODEL_COMPARISON))
    st.dataframe(comp.drop(columns="best_params"), width="stretch")
    st.bar_chart(comp.set_index("model")[["rmse_tl_m2_oof"]], y_label="RMSE (TL/m²)")
    c1, c2 = st.columns(2)
    c1.image(str(C.SHAP_PNG), caption="SHAP summary (best model)")
    with c2:
        imp = U.load_csv(C.SHAP_IMPORTANCE, U.stamp(C.SHAP_IMPORTANCE)).head(15).set_index("feature")
        st.bar_chart(imp, y_label="mean |SHAP|")
        oof = U.load_csv(C.OOF_PREDICTIONS, U.stamp(C.OOF_PREDICTIONS))
        st.scatter_chart(oof, x="actual_tl_m2", y="predicted_tl_m2", x_label="Actual (TL/m²)", y_label="Out-of-fold prediction (TL/m²)")
    with st.expander("Model metadata"):
        st.json(meta)

with tabs[4]:
    U.attribution_box()
    st.subheader("Parcel valuation")
    st.session_state.setdefault("val_lat", lat0)
    st.session_state.setdefault("val_lng", lon0)
    left, right = st.columns([3, 2])
    with left:
        m = U.base_map([st.session_state["val_lat"], st.session_state["val_lng"]], 13)
        for r in points.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=3, weight=0, fill=True, fill_opacity=0.5,
                                fill_color=price_cmap(r.unit_tl_m2)).add_to(m)
        folium.Marker([st.session_state["val_lat"], st.session_state["val_lng"]], tooltip="Selected parcel").add_to(m)
        folium.LayerControl().add_to(m)
        clicked = st_folium(m, height=480, use_container_width=True, returned_objects=["last_clicked"], key="val_map").get("last_clicked")
        if clicked and clicked != st.session_state.get("applied_click"):
            st.session_state.update(applied_click=clicked, val_lat=clicked["lat"], val_lng=clicked["lng"])
            st.rerun()
    with right:
        st.caption("Click the map or enter coordinates.")
        lat = st.number_input("Latitude", key="val_lat", format="%.6f", step=0.0005)
        lon = st.number_input("Longitude", key="val_lng", format="%.6f", step=0.0005)
        imar_options = [k for k in C.IMAR_CODES if k != "Bilinmiyor"]
        attrs = {
            "m2": st.number_input("Area (m²)", 50.0, 50000.0, float(points["m2"].median()), step=10.0),
            "imar_durumu": st.selectbox("Zoning", imar_options, index=imar_options.index("Konut")),
            "emsal": st.number_input("Emsal (FAR)", 0.0, 5.0, float(points["emsal"].median()), step=0.05),
            "gabari": st.number_input("Gabari (m)", 0.0, 60.0, float(points["gabari"].median()), step=0.5),
            "tapu_durumu": st.selectbox("Title deed", [k for k in C.TAPU_CODES if k != "Bilinmiyor"]),
            "kimden": st.selectbox("Seller type", [k for k in C.KIMDEN_CODES if k != "Bilinmiyor"]),
        }
    st.session_state["val_attrs"] = attrs
    if not U.in_study_area(lat, lon):
        st.error("The selected point is outside the study area; the estimate is an extrapolation and unreliable.")
    row = U.feature_row(lat, lon, attrs)
    res = U.predict(model, meta, row)
    index_value = res["unit"] / median_ref * 100
    pct = float((points[C.TARGET] < res["unit"]).mean() * 100)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimated unit price", f"{res['unit']:,.0f} TL/m²")
    c2.metric("Estimated total", f"{res['unit'] * attrs['m2']:,.0f} TL")
    c3.metric("Land Price Index", f"{index_value:.0f}", help="Study-area median = 100")
    c4.metric("Percentile vs listings", f"{pct:.0f}%")
    st.write(
        f"Indicative 80% range: **{res['low']:,.0f} – {res['high']:,.0f} TL/m²** "
        f"(from out-of-fold spatial CV error ratios). {C.DISCLAIMER}"
    )
    st.dataframe(row.T.rename(columns={0: "value"}), width="stretch")

with tabs[5]:
    U.attribution_box()
    st.subheader("Predicted price surface and Land Price Index")
    gm = U.load_json(C.GRID_META, U.stamp(C.GRID_META))
    idx = U.load_geo(C.PRICE_INDEX, U.stamp(C.PRICE_INDEX))
    c1, c2, c3 = st.columns(3)
    c1.metric("Grid resolution", f"{gm['grid_resolution_m']} m")
    c2.metric("Study-area median", f"{gm['median_pred_unit_tl_m2']:,.0f} TL/m²", help="Index = 100")
    c3.metric("Index range", f"{idx['price_index'].min():.0f} – {idx['price_index'].max():.0f}")
    st.caption(f"{gm['index_definition']}. Reference parcel: {gm['reference_parcel']}. Cells aggregated to {gm['index_cell_m']} m.")
    cmap = LinearColormap(["#2c7bb6", "#ffffbf", "#d7191c"], vmin=float(idx["price_index"].quantile(0.02)),
                          vmax=float(idx["price_index"].quantile(0.98)), caption="Land Price Index (median = 100)")
    m = U.base_map()
    folium.GeoJson(
        idx[["price_index", "pred_unit_tl_m2", "geometry"]], name="Land Price Index",
        style_function=lambda f: {"fillColor": cmap(f["properties"]["price_index"]), "color": "none", "fillOpacity": 0.7},
        tooltip=folium.GeoJsonTooltip(fields=["price_index", "pred_unit_tl_m2"], aliases=["Index", "TL/m²"]),
    ).add_to(m)
    cmap.add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key="index_map")

with tabs[6]:
    U.attribution_box()
    st.subheader("Scenario simulator")
    base_attrs = st.session_state.get("val_attrs") or {
        "m2": float(points["m2"].median()), "imar_durumu": "Konut", "emsal": float(points["emsal"].median()),
        "gabari": float(points["gabari"].median()), "tapu_durumu": "Müstakil Parsel", "kimden": "Sahibinden",
    }
    b_lat, b_lon = st.session_state.get("val_lat", lat0), st.session_state.get("val_lng", lon0)
    st.caption(f"Base parcel from tab 5: {b_lat:.5f}, {b_lon:.5f} | {base_attrs['imar_durumu']} | {base_attrs['m2']:,.0f} m²")
    base_row = U.feature_row(b_lat, b_lon, base_attrs)
    base_res = U.predict(model, meta, base_row)
    tag = f"{b_lat:.5f}_{b_lon:.5f}"
    zoning_opts = [k for k in C.IMAR_CODES if k != "Bilinmiyor"]
    c1, c2 = st.columns(2)
    with c1:
        s_imar = st.selectbox("Rezoning to", zoning_opts, index=zoning_opts.index(base_attrs["imar_durumu"]), key=f"s_imar_{tag}")
        s_m2 = st.number_input("Parcel area (m²)", 50.0, 50000.0, float(base_attrs["m2"]), step=10.0, key=f"s_m2_{tag}")
        s_emsal = st.number_input("Emsal", 0.0, 5.0, float(base_attrs["emsal"]), step=0.05, key=f"s_emsal_{tag}")
        s_gabari = st.number_input("Gabari (m)", 0.0, 60.0, float(base_attrs["gabari"]), step=0.5, key=f"s_gabari_{tag}")
    with c2:
        overrides = {}
        for feat, label, top in (
            ("dist_main_road_m", "Distance to main road (m)", 6000), ("dist_transit_m", "Distance to transit stop (m)", 4000),
            ("dist_school_m", "Distance to school (m)", 6000), ("dist_city_center_m", "Distance to city centre (m)", 10000),
        ):
            current = int(min(base_row[feat].iloc[0], top))
            value = st.slider(label, 0, top, current, key=f"s_{feat}_{tag}")
            if value != current:
                overrides[feat] = float(value)
    scen_attrs = {**base_attrs, "imar_durumu": s_imar, "m2": s_m2, "emsal": s_emsal, "gabari": s_gabari}
    scen_row = U.feature_row(b_lat, b_lon, scen_attrs, overrides)
    scen_res = U.predict(model, meta, scen_row)
    delta = scen_res["unit"] / base_res["unit"] - 1
    m1, m2_, m3 = st.columns(3)
    m1.metric("Baseline", f"{base_res['unit']:,.0f} TL/m²")
    m2_.metric("Scenario", f"{scen_res['unit']:,.0f} TL/m²", f"{delta:+.1%}")
    m3_total = scen_res["unit"] * s_m2 - base_res["unit"] * base_attrs["m2"]
    m3.metric("Total value change", f"{m3_total:+,.0f} TL")
    st.bar_chart(pd.DataFrame({"TL/m²": [base_res["unit"], scen_res["unit"]]}, index=["Baseline", "Scenario"]))
    st.markdown("**One-feature sensitivity sweep (other inputs held at scenario values)**")
    numeric = [f for f in C.MODEL_FEATURES if f not in ("imar_code", "tapu_code", "kimden_code")]
    feature = st.selectbox("Feature to vary", numeric, index=numeric.index("dist_main_road_m"))
    series = pd.read_csv(C.REGRESSION_DATASET)[feature]
    grid = np.linspace(series.quantile(0.05), series.quantile(0.95), 25)
    st.line_chart(U.sensitivity(model, meta, scen_row, feature, grid))
    st.caption(C.DISCLAIMER)

with tabs[7]:
    U.attribution_box()
    st.subheader("Data upload and validation")
    template = pd.DataFrame(columns=C.RAW_COLUMNS).to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV template", template, "listings_template.csv", "text/csv")
    st.markdown(
        "Upload manually collected listings (CSV or GeoJSON with `latitude`, `longitude`, `fiyat_tl`, `m2`). "
        "Seller names and phone numbers are dropped automatically; `url` and `ilan_no` go only to the private appendix, never to public files."
    )
    upload = st.file_uploader("Listings file", type=["csv", "geojson", "json"])
    if upload is not None:
        try:
            raw = U.parse_upload(upload)
            clean, rejects, unknown, dropped, private_found = U.validation_summary(raw)
        except Exception as exc:
            st.error(f"Validation failed: {exc}")
        else:
            a, b, c = st.columns(3)
            a.metric("Rows read", len(raw))
            b.metric("Valid", len(clean))
            c.metric("Rejected", len(rejects))
            if dropped:
                st.warning(f"Removed prohibited personal-data columns: {dropped}")
            if private_found:
                st.info(f"Columns {private_found} will be stored only in the gitignored private appendix.")
            if unknown:
                st.warning(f"Unknown category values (encoded as -1): {unknown}")
            if len(rejects):
                st.dataframe(rejects, width="stretch")
            if len(clean):
                if st.button("Stage valid rows for retraining"):
                    st.session_state["staged"] = raw
                    st.success("Staged. Continue in tab 9.")

with tabs[8]:
    U.attribution_box()
    st.subheader("Retraining and model versioning")
    staged = st.session_state.get("staged")
    st.write(f"Staged upload: **{len(staged) if staged is not None else 0} rows**" if staged is not None else "No staged upload; retraining will use the current dataset.")
    c1, c2, c3 = st.columns(3)
    n_iter = c1.number_input("Tuning iterations per model", 2, 60, 8)
    chosen = c2.multiselect("Models", C.MODEL_NAMES, default=C.MODEL_NAMES)
    policy = c3.selectbox("Promotion policy", ["if_better", "always", "never"])
    refresh = st.checkbox("Refresh Moran/LISA and price grid after promotion", value=True)
    if st.button("Retrain", type="primary"):
        with st.spinner("Training with spatial block cross-validation..."):
            try:
                out = U.retrain(staged, int(n_iter), chosen, policy, refresh)
            except Exception as exc:
                st.error(f"Retraining failed: {exc}")
            else:
                st.session_state.pop("staged", None)
                st.success(f"Version {out['metadata']['version']} trained on {out['metadata']['n_samples']} rows; promoted: {out['promoted']}.")
                st.dataframe(out["comparison"].drop(columns="best_params"), width="stretch")
    history = U.list_versions()
    st.markdown("**Model history**")
    st.dataframe(history, width="stretch")
    if len(history):
        version = st.selectbox("Rollback to version", history["version"].unique())
        if st.button("Activate selected version"):
            U.rollback(version)
            st.success(f"{version} is now the active model.")
            st.rerun()
    st.download_button("Download model_metadata.json", C.MODEL_METADATA.read_bytes(), "model_metadata.json")

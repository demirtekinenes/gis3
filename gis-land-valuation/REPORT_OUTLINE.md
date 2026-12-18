# Report Outline

**Project:** A GIS and ML-Based Land Parcel Valuation System for Decision Support
**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University
**Group members:** [Üye 1 Ad Soyad - Öğrenci No], [Üye 2 Ad Soyad - Öğrenci No], [Üye 3 Ad Soyad - Öğrenci No], [Üye 4 Ad Soyad - Öğrenci No]
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
**Study area:** [İlçe Adı, İl Adı], Türkiye | **Deadline:** December 20, 2026

> Check the course rubric and map each item below to its required section before submission.

## Abstract (150-250 words)
Problem, data, methods, headline results (Moran's I, best model, R² and RMSE in TL/m²), and the decision-support disclaimer.

## 1. Introduction
- Motivation: opaque land markets, need for transparent, reproducible decision support.
- Research questions and objectives.
- Scope and the statement that outputs are not an official appraisal.

## 2. Literature Review
Hedonic pricing, GIS-based land valuation, spatial autocorrelation in property markets, tree-based ML and spatial cross-validation, explainable ML (SHAP).

## 3. Study Area
Location map, administrative context, land-use character, zoning overview, rationale for choosing the area.

## 4. Data
- 4.1 Manual listing collection: ≥300 "Satılık Arsa", collection dates, selection criteria, geocoding by manual pin placement, **no scraping**.
- 4.2 Variables and `data/data_dictionary.md`.
- 4.3 Local GIS layers: DEM, Sentinel-2 (annotated RGB with date), NDVI/NDBI, night lights, OSM vectors; sources, dates, resolutions.
- 4.4 Cleaning: validation rules, outlier rule (log-IQR), counts of rejected records by reason.
- 4.5 Privacy and ethics: excluded fields, private appendix, public-repo safety.

## 5. Methodology
- 5.1 Feature engineering (22 model features, 16 spatial) and offline extraction with rasterio, geopandas, cKDTree.
- 5.2 Spatial statistics: KNN weights, Global Moran's I (permutation inference), LISA (HH, LL, HL, LH, NS).
- 5.3 Models: Random Forest, XGBoost, LightGBM; log target; hyperparameter spaces.
- 5.4 Validation: spatial block CV, nested tuning, metrics (R², RMSE TL/m², MAE).
- 5.5 Explainability: SHAP.
- 5.6 Prediction grid and Land Price Index definition.

## 6. System Architecture
Repository layout, pipeline diagram, offline design, versioned retraining, app modules.

## 7. Results
- 7.1 Descriptive statistics and price distribution.
- 7.2 Moran's I table and LISA map; interpretation of hot and cold spots.
- 7.3 Model comparison table and out-of-fold plot.
- 7.4 SHAP findings: which features drive prices, direction of effects.
- 7.5 Price surface and Land Price Index maps.
- 7.6 Scenario examples (rezoning, new road, transit access).

## 8. Web Application
Screenshots of all 9 modules, user workflow, validation and retraining demo, hosted URL.

## 9. Discussion
Findings vs literature, asking price vs transaction price, spatial generalisation, effect of small sample size.

## 10. Limitations and Risks
Asking prices, short collection window, manual geocoding error, static layers, extrapolation outside the study area, no legal/zoning verification.

## 11. Conclusion and Future Work

## 12. Reproducibility and Archiving
Environment, commands, random seeds, model version and data hash (from `models/model_metadata.json`), Zenodo DOI.

## References

## Appendices
- A. Data dictionary.
- B. Full hyperparameter search spaces and best parameters.
- C. **Private appendix** (listing URLs and ilan numbers from `private/raw_listings_appendix.csv`): include in the submitted report only, never in the repository, Zenodo or the web app.
- D. Contribution table per group member.

# Methodology & Engineering Rationale: 581,012-Row Covtype Hybrid Deep Learning + GBDT Ensemble

## 1. Why Forest Cover Type (`581,012` Rows, 7 Classes) Is Hard
1. **Severe Multi-Class Imbalance:** Class 2 (`Lodgepole Pine`, `283,301` rows) outnumbers Class 4 (`Cottonwood/Willow`, `2,747` rows) by more than **100:1**. Standard accuracy alone hides minority-class collapse, so we evaluate on **Macro-F1** alongside **Accuracy** and **Multi-Class Log-Loss**.
2. **Nonlinear Geospatial Interactions:** Raw elevation, aspect (0–360° wraparound), and separate horizontal/vertical distances to hydrology do not capture physical terrain relationships linearly.

## 2. Domain Geospatial Feature Engineering (`54 -> 64` Features)
- **Euclidean Distance to Water:** `sqrt(hd_hydro^2 + vd_hydro^2)` measures true 3D proximity to water sources.
- **Relative Hydrology Elevation (`elev - vd_hydro`, `elev + vd_hydro`):** Captures watershed drainage and moisture retention better than absolute elevation alone.
- **Cyclical Aspect (`sin(aspect)`, `cos(aspect)`):** Fixes the `359° -> 0°` discontinuity on compass bearings.
- **Composite Access & Solar Exposure (`hydro_road_sum`, `hydro_fire_sum`, `road_fire_sum`, `hs_mean`, `hs_diff_noon_9`):** Captures microclimate & human-access corridors that separate similar tree species.

## 3. Hybrid GPU Architecture (`NVIDIA GeForce RTX 4060 Laptop GPU`)
- **XGBoost (`tree_method="hist"`, `device="cuda"`):** 550 depth-10 trees trained on GPU — **`96.82%` Accuracy**, **`0.1010` Log-Loss**.
- **LightGBM (`num_leaves=95`, 500 trees):** Leaf-wise splits excelling on rare classes — **`0.9511` Macro-F1**.
- **PyTorch TabularResNet (`cuda`):** 384-wide residual MLP with `BatchNorm1d`, `SiLU`, `Dropout(0.15)`, `AdamW`, and `CosineAnnealingLR` over 16 epochs (`0.5617 -> 0.1781` loss) — **`93.75%` Accuracy**, **`0.9135` Macro-F1**.
- **Weighted Hybrid Ensemble (`0.50 XGB + 0.30 LGB + 0.20 PyTorch`):** Achieves the **highest Macro-F1 (`95.12%`)** across all 7 imbalanced classes on the `116,203`-row holdout set.

# 581,012-Row Geospatial ML & Deep Learning Hybrid Ensemble (Kaggle Covtype)

Trained locally on **NVIDIA GeForce RTX 4060 Laptop GPU** (`464,809` train / `116,203` holdout test, 7 imbalanced forest cover classes, 64 engineered geospatial features).

## Holdout Benchmark (`116,203` Rows)
| Model | Accuracy | Macro-F1 | Weighted-F1 | Log-Loss |
|---|---:|---:|---:|---:|
| **XGBoost (RTX 4060 GPU)** | **96.82%** | 0.9498 | **0.9681** | **0.1010** |
| **LightGBM** | 96.58% | 0.9511 | 0.9657 | 0.1128 |
| **PyTorch TabularResNet (GPU)** | 93.75% | 0.9135 | 0.9375 | 0.1529 |
| **GPU Hybrid Ensemble** | 96.69% | **0.9512** | 0.9669 | 0.1070 |

Full technical rationale: [METHODOLOGY-AND-WHY.md](METHODOLOGY-AND-WHY.md).

![Covtype Hybrid GPU Ensemble](charts/01-Covtype-581k-GPU-Ensemble.png)

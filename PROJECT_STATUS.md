# Project Status

**Project**: Machine Learning-Based Particle Collision Classification Using ATLAS Higgs Dataset  
**Target Portfolio**: CERN Short-Term Internship 2027 – Data Science, AI & Analytics  
**Current Phase**: Complete (Phases 0–10 Executed & Verified)  

## Phase Checklist

| Phase | Description | Status | Notes |
|---|---|---|---|
| Phase 0 | Environment & Project Architecture | Done | Directory structure initialized; `.venv` and `requirements.txt` ready |
| Phase 1 | Dataset Acquisition & Understanding | Done | Official CERN dataset (818,238 events) verified; `01_dataset_exploration.ipynb` executed; `dataset_documentation.md` created |
| Phase 2 | Exploratory Data Analysis (EDA) | Done | `02_exploratory_data_analysis.ipynb` executed; 8 figures (`01_`..`08_`) & summary CSVs saved |
| Phase 3 | Data Preprocessing Pipeline | Done | `03_data_preprocessing.ipynb` executed; 60/20/20 stratified splits & leak-free preprocessor verified |
| Phase 4 | Feature Engineering | Done | `04_feature_engineering.ipynb` executed; 13 physics features verified & `09_` figure saved |
| Phase 5 | Machine Learning Model Development | Done | `05_model_training.ipynb` executed; validation ablation & LR/RF/XGBoost models trained & persisted |
| Phase 6 | Model Evaluation & AMS Analysis | Done | `06_model_evaluation.ipynb` executed; ROC/PR/CM/AMS/feature importance figures (`11_`..`15_`) saved |
| Phase 7 | Model Interpretability (SHAP) | Done | `07_model_interpretation.ipynb` executed; TreeSHAP & LinearSHAP figures (`16_`..`20_`) saved |
| Phase 8 | Scientific Report | Done | 15-section research report written in `results/reports/scientific_report.md` |
| Phase 9 | Code Quality & Testing | Done | Modular `src/` with type hints & docstrings; `pytest` suite (18 tests) passing; zero hardcoded paths |
| Phase 10 | GitHub Preparation | Done | `README.md`, `LICENSE` (MIT), `.gitignore`, `.gitkeep` markers, and CERN CC0-1.0 / DOI attribution complete |

## Key Experimental Summary

- **Best Model**: XGBoost (`max_depth=8`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5.0`, `best_iteration=275`)
- **Held-Out Weighted ROC-AUC**: `0.9369` (Unweighted ROC-AUC: `0.9037`, PR-AUC: `0.8392`)
- **Held-Out Peak AMS**: `3.6485` at validation-selected threshold $\tau^* = 0.94$ ($s = 228.65$, $b = 3,842.02$)
- **Baseline Comparisons (Held-Out AMS)**: Random Forest `3.4747` ($\tau^*=0.90$); Logistic Regression `2.3567` ($\tau^*=0.84$)

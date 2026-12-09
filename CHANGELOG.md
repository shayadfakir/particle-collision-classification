# Changelog

All notable changes to this project are documented in this file.

## [1.1.0] - 2026-12-09

### Changed & Cleaned
- Audited entire repository, removed cache directories (`__pycache__`, `.pytest_cache`, `.ipynb_checkpoints`), and eliminated unused imports in `src/preprocessing.py`.
- Updated `src/train.py` with portable relative `artifact_path` serialization and a `--nrows`/`--no-engineered` CLI runner; added engineered feature units to `src/visualization.py`.
- Sanitized all absolute local paths out of `results/metrics/`, `results/reports/scientific_report.md`, and executed notebook outputs.
- Expanded test suite to 18 passing tests across `tests/test_data_loader.py`, `tests/test_preprocessing.py`, `tests/test_feature_engineering.py`, `tests/test_evaluation.py`, and `tests/test_pipeline_smoke.py`.
- Added `LICENSE` (MIT) and finalized comprehensive GitHub `README.md`.

## [1.0.0] - 2026-12-09

### Added
- **Phase 1 (Dataset Acquisition & Understanding)**: Downloaded and verified `atlas-higgs-challenge-2014-v2.csv.gz` (`818,238` events x `35` columns, `adler32:e4717bbe`) and `atlas-higgs-challenge-2014.pdf` (`adler32:da03684c`) via `download_data.py`. Executed `01_dataset_exploration.ipynb` and documented schema/missingness in `results/reports/dataset_documentation.md`.
- **Phase 2 (Exploratory Data Analysis)**: Executed `02_exploratory_data_analysis.ipynb`; generated publication-quality plots `01_` through `08_` in `results/figures/` and statistical summaries in `results/metrics/`.
- **Phase 3 (Data Preprocessing)**: Implemented `src/preprocessing.py` (`create_stratified_splits`, `AtlasPhysicsPreprocessor`, `compute_balanced_physics_weights`) and executed `03_data_preprocessing.ipynb`.
- **Phase 4 (Feature Engineering)**: Implemented 13 strictly row-wise physics features in `src/feature_engineering.py` and executed `04_feature_engineering.ipynb` (`09_` figure).
- **Phase 5 (Model Development)**: Implemented `src/train.py` and executed `05_model_training.ipynb` including validation-only ablation and hyperparameter tuning for Logistic Regression, Random Forest, and XGBoost (`10_` figure).
- **Phase 6 (Model Evaluation)**: Implemented `src/evaluate.py` (including exact AMS metric and threshold sweeps) and executed `06_model_evaluation.ipynb` (`11_` through `15_` figures).
- **Phase 7 (Model Interpretability)**: Executed `07_model_interpretation.ipynb` using TreeSHAP and LinearSHAP (`16_` through `20_` figures).
- **Phase 8–10 (Reporting, QA, GitHub Prep)**: Authored 15-section `results/reports/scientific_report.md`, `README.md`, unit/smoke test suite (`tests/`), and `.gitignore`.

## [0.1.0] - 2026-12-09

### Added
- Initialized project directory structure (`data/`, `notebooks/`, `src/`, `models/`, `results/`, `tests/`).
- Added `.gitignore`, `PROJECT_STATUS.md`, `CHANGELOG.md`, `download_data.py`, `data/README.md`, and `requirements.txt`.
- Created isolated `.venv` with Python 3.13 and verified ML/scientific stack installation.

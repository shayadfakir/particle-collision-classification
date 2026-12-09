# Particle Collision Classification Using the ATLAS Higgs Dataset

A reproducible, research-oriented machine learning project for classifying simulated proton–proton collision events ($H \to \tau^+\tau^-$ signal vs. Standard Model backgrounds) using the official **CERN Open Data ATLAS Higgs Boson Machine Learning Challenge** dataset.

Developed as a scientific computing portfolio project for the **CERN Openlab / Short-Term Internship 2027 – Data Science, AI & Analytics**.

---

## 1. Scientific Motivation

Detecting Higgs boson decays into pairs of tau leptons ($H(125\text{ GeV}) \to \tau^+\tau^-$) at the Large Hadron Collider (LHC) is substantially harder than bosonic channels ($H \to \gamma\gamma$, $H \to ZZ^*$) because neutrinos from $\tau$ decays escape detection, leaving overlapping invariant mass distributions with $Z \to \tau^+\tau^-$ ($91.2\text{ GeV}$), $t\bar{t}$, and $W$+jets backgrounds.

In experimental high-energy physics, standard unweighted accuracy does not reflect discovery sensitivity. Instead, evaluation uses the **Approximate Median Significance (AMS)** computed over luminosity-weighted expected event yields:

$$\text{AMS} = \sqrt{2\left((s + b + b_r)\ln\left(1 + \frac{s}{b + b_r}\right) - s\right)}, \quad b_r = 10$$

where $s$ and $b$ are the weighted true-positive signal and false-positive background yields normalized to 2012 ATLAS Run-1 integrated luminosity ($\sim 20\text{ fb}^{-1}$).

---

## 2. Official Dataset Source & DOI

- **Dataset**: Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014 (`atlas-higgs-challenge-2014-v2.csv.gz`)
- **CERN Open Data Record**: [Record 328](https://opendata.cern.ch/record/328) | **DOI**: `10.7483/OPENDATA.ATLAS.ZBP2.M5T8`
- **Official Documentation**: [Record 329 (`atlas-higgs-challenge-2014.pdf`)](https://opendata.cern.ch/record/329) | **DOI**: `10.7483/OPENDATA.ATLAS.MQ5J.GHXA`
- **Portal Overview**: [ATLAS Higgs Machine Learning Challenge](https://opendata.cern.ch/docs/atlas-higgs-machine-learning-challenge)

---

## 3. Dataset Description & Features

- **Dimensions**: `818,238` simulated collision events × `35` columns (`0` true `NaN` values).
- **Target (`Label`)**:
  - **Signal (`s`)**: `279,560` events (`34.17%`), weighted yield `691.99` (`Weight` $\in [0.000461, 0.005721]$).
  - **Background (`b`)**: `538,678` events (`65.83%`), weighted yield `410,999.85` (`Weight` $\in [0.019533, 2.386316]$), combining $Z \to \tau^+\tau^-$, $t\bar{t}$, and $W$+jets.
- **Physics Features (`30`)**:
  - `13` derived kinematic features (`DER_*`), including Missing Mass Calculator invariant mass (`DER_mass_MMC`), transverse mass (`DER_mass_transverse_met_lep`), visible mass (`DER_mass_vis`), di-jet kinematics, and angular centralities.
  - `17` primitive detector measurements (`PRI_*`): $\tau_h$ and lepton $(p_T, \eta, \phi)$, missing transverse energy ($\vec{E}_T^{\text{miss}}, \sum E_T$), and jet multiplicity/kinematics (`PRI_jet_num` $\in \{0, 1, 2, 3\}$).
- **Structural Missingness (`-999.0`)**: `11` features encode undefined quantities as `-999.0` (`DER_mass_MMC`: `15.23%` overall, `3.29%` signal vs. `21.43%` background; leading jet: `40.01%` when `PRI_jet_num == 0`; subleading/2-jet observables: `70.91%` when `PRI_jet_num <= 1`).
- **Simulation Note**: All events are generated from ATLAS full-detector Monte Carlo simulation rather than real collision data taking.

See [`results/reports/dataset_documentation.md`](results/reports/dataset_documentation.md) for the complete 30-feature catalog.

---

## 4. Technologies Used

- **Language & Environment**: Python 3.11+ (executed and verified on Python 3.13.6), Jupyter Notebook
- **Data Processing**: NumPy, Pandas, SciPy
- **Machine Learning**: Scikit-learn (`LogisticRegression`, `RandomForestClassifier`), XGBoost (`XGBClassifier`)
- **Visualization & Interpretability**: Matplotlib, Seaborn, SHAP (`TreeExplainer`, `LinearExplainer`)
- **Testing & Reproducibility**: Pytest, Adler-32 dataset verification

---

## 5. Repository Structure

```text
particle-collision-classification/
│
├── data/
│   ├── raw/                      # Unmodified CERN files (gitignored)
│   ├── processed/                # Split metadata & gitignored processed arrays
│   └── README.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_interpretation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Official schema definitions & gzipped CSV loader
│   ├── preprocessing.py          # Leakage-free stratified splits, -999.0 handling, scaling
│   ├── feature_engineering.py    # 13 strictly row-wise physics features (ENG_*)
│   ├── train.py                  # Validation tuning, model persistence & CLI runner
│   ├── evaluate.py               # AMS metric, threshold sweeps & weighted evaluation
│   └── visualization.py          # Publication-quality scientific plotting utilities
│
├── models/                       # Persisted trained models (gitignored *.joblib)
├── results/
│   ├── figures/                  # 20 reproducible figures (01_..20_)
│   ├── metrics/                  # CSV & JSON evaluation summaries
│   └── reports/
│       ├── dataset_documentation.md
│       └── scientific_report.md
│
├── tests/
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_evaluation.py
│   └── test_pipeline_smoke.py
│
├── download_data.py              # Reproducible CERN Open Data downloader + Adler-32 check
├── requirements.txt
├── LICENSE
├── README.md
├── PROJECT_STATUS.md
├── CHANGELOG.md
└── .gitignore
```

---

## 6. Installation

```bash
git clone https://github.com/shayadfakir/particle-collision-classification.git
cd particle-collision-classification

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 7. Dataset Download & Verification

Raw CERN files (`~66 MB`) are excluded from Git tracking. Download and verify them locally with:

```bash
python download_data.py
```

The script checks disk space (`>= 500 MB` free), downloads `atlas-higgs-challenge-2014-v2.csv.gz` and `atlas-higgs-challenge-2014.pdf` into `data/raw/`, refuses to overwrite intact files, and validates byte sizes and Adler-32 checksums (`e4717bbe` and `da03684c`). To verify existing files without network access:

```bash
python download_data.py --verify-only
```

---

## 8. Running Notebooks & Training Pipeline

1. **Run the unit and pipeline smoke tests**:
   ```bash
   pytest tests -v
   ```
2. **Train and evaluate all models from the repository root**:
   ```bash
   python -m src.train
   ```
3. **Execute the notebooks sequentially (`01` through `07`)** using JupyterLab or `nbconvert`:
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/01_dataset_exploration.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/02_exploratory_data_analysis.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/03_data_preprocessing.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/04_feature_engineering.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/05_model_training.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/06_model_evaluation.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/07_model_interpretation.ipynb
   ```

---

## 9. Experimental Methodology & Leakage Prevention

- **Strict Feature Exclusion**: `EventId`, `Weight`, `KaggleWeight`, and `KaggleSet` are separated from feature matrices. Because raw signal weights (`<= 0.005721`) and background weights (`>= 0.019533`) have completely disjoint ranges, including `Weight` as an input would leak the ground-truth label.
- **Stratified 60/20/20 Split**: `490,942` training / `163,648` validation / `163,648` held-out test events (`random_state=42`), stratified jointly by `Label` and `PRI_jet_num`. Subset weights are scaled by `5.0` (`1 / 0.20`) during AMS evaluation to preserve 2012 integrated luminosity normalization.
- **Fit/Transform Isolation**: `-999.0` sentinels are replaced with `NaN` alongside three non-redundant missingness flags (`IND_mass_MMC_missing`, `IND_jet_leading_missing`, `IND_jet_subleading_missing`). Median imputation and `StandardScaler` are fit strictly on `X_train`.
- **Domain Feature Engineering**: `13` strictly row-wise features (`ENG_*`), including wrapped azimuthal separations $\Delta\phi \in [0, \pi]$ (yielding Spearman $\rho = -0.3570$ for `ENG_dphi_met_lep` vs. $|\rho| < 0.008$ for raw $\phi$), transverse momentum asymmetry, visible-to-MMC mass ratio, MET significance proxy ($E_T^{\text{miss}} / \sqrt{\sum E_T}$), and `log1p` transverse scale compression.
- **Physics-Balanced Training Weights**: `compute_balanced_physics_weights` normalizes signal and background training weights to equal total gradient mass while preserving within-class importance-sampling weights. Hyperparameters and AMS probability thresholds $\tau^*$ are selected strictly on the validation set.

---

## 10. Actual Held-Out Experimental Results

Evaluated strictly once on the 20% held-out test split (`163,648` events, `weight_scale=5.0`):

| Model | Threshold Policy ($\tau$) | Accuracy | Precision | Recall | F1 | ROC-AUC | Weighted ROC-AUC | Signal $s$ | Background $b$ | **AMS** | Train Time (s) | Inference (ms / 1k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Default (`0.50`) | 0.7191 | 0.5580 | 0.8548 | 0.6752 | 0.8203 | 0.9041 | 592.93 | 81,445.25 | 2.0750 | 4.25 | 0.341 |
| Logistic Regression | Val-Opt (`0.84`) | 0.7508 | 0.6801 | 0.5108 | 0.5834 | 0.8203 | 0.9041 | 328.60 | 19,323.13 | 2.3567 | 4.25 | 0.341 |
| Random Forest | Default (`0.50`) | 0.8038 | 0.6671 | 0.8497 | 0.7474 | 0.8972 | 0.9336 | 581.64 | 54,838.14 | 2.4792 | 63.55 | 5.305 |
| Random Forest | Val-Opt (`0.90`) | 0.7807 | 0.9004 | 0.4026 | 0.5564 | 0.8972 | 0.9336 | 255.74 | 5,322.65 | 3.4747 | 63.55 | 5.305 |
| XGBoost | Default (`0.50`) | 0.7987 | 0.6532 | 0.8755 | 0.7482 | **0.9037** | **0.9369** | 605.13 | 63,038.17 | 2.4061 | 19.53 | 1.179 |
| **XGBoost** | **Val-Opt (`0.94`)** | **0.7838** | **0.9110** | **0.4070** | **0.5626** | **0.9037** | **0.9369** | **228.65** | **3,842.02** | **3.6485** | **19.53** | **1.179** |

Notice why unweighted metrics and physics-weighted AMS diverge: raising XGBoost's decision threshold from `0.50` to `0.94` reduces unweighted recall (`0.8755` $\to$ `0.4070`), but rejects `97.9%` of unweighted background and shrinks weighted background $b$ by `16.4x` (`63,038` $\to$ `3,842`), increasing AMS by **`+51.6%`** (`2.4061` $\to$ `3.6485`).

Validation-only ablation (`results/metrics/validation_ablation.csv`) also verified that adding the `13` engineered physics features improved 250-tree XGBoost validation peak AMS from `3.7130` to `3.8077`, whereas unweighted training (`3.6521`) and raw unnormalized weights (`3.6983`) underperformed balanced physics weighting.

---

## 11. Key Visualizations

All 20 publication-quality figures are stored under `results/figures/` and detailed in [`results/reports/scientific_report.md`](results/reports/scientific_report.md).

| Class Balance vs. Luminosity Yields | Weighted ROC Curves |
| :---: | :---: |
| ![Class and Weight Distribution](results/figures/01_class_and_weight_distribution.png) | ![Weighted ROC Curves](results/figures/11_roc_curves_comparison.png) |

| AMS vs. Probability Threshold | XGBoost Global SHAP Summary |
| :---: | :---: |
| ![AMS Threshold Curves](results/figures/14_ams_threshold_curves.png) | ![SHAP Summary Beeswarm](results/figures/16_shap_summary_beeswarm.png) |

---

## 12. SHAP Explainability

TreeSHAP analysis (`07_model_interpretation.ipynb`, `n=5,000` stratified held-out subsample) confirms that XGBoost relies on physically meaningful decay kinematics:
- **Top Global Features (Mean `|SHAP|`)**: `DER_mass_transverse_met_lep` (`0.8696`), `DER_mass_MMC` (`0.5672`), `PRI_tau_pt` (`0.3495`), `DER_mass_vis` (`0.3099`), and `ENG_dphi_tau_lep` (`0.2152`).
- **Missingness Signal**: `IND_mass_MMC_missing` ranks 13th (`0.1307`), strongly shifting log-odds toward background when MMC integration fails—consistent with misreconstructed $W$+jets events.
- **Individual Predictions**: Local waterfall plots (`results/figures/19_shap_individual_waterfall.png`) explain a Vector-Boson Fusion-like signal candidate ($\hat{p} = 0.9987$, $\Delta\eta_{jj} = 5.95$, $m_{jj} = 971.18\text{ GeV}$) and a $W$+jets-like background event ($\hat{p} = 0.0010$, $m_T = 71.65\text{ GeV}$, `IND_mass_MMC_missing = 1`).
- **Causality Caveat**: High SHAP importance reflects predictive kinematic separation in detector observables, not causal generation of Higgs bosons.

---

## 13. Limitations & Future Improvements

- **Simulated vs. Real Detector Data**: Events are ATLAS full-detector Monte Carlo simulations covering $Z \to \tau^+\tau^-$, $t\bar{t}$, and $W$+jets backgrounds; QCD multijet backgrounds and detector systematic nuisance variations (e.g., jet energy scale, tau ID uncertainty) are not included.
- **Single-Split & Non-Ensembled Baselines**: Models are trained on a single 60/20/20 split (`seed=42`) without neural networks, multi-seed bagging ensembles, or custom smooth-AMS loss functions.
- **Future Directions**: Implementing neural architectures with direct differentiable AMS surrogates, k-fold out-of-fold probability calibration, and profile-likelihood systematic uncertainty profiling.

---

## 14. References & Acknowledgements

1. ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*. CERN Open Data Portal. DOI: `10.7483/OPENDATA.ATLAS.ZBP2.M5T8`.
2. Adam-Bourdarios, C., Cowan, G., Germain, C., Guyon, I., Kégl, B., & Rousseau, D. (2014). *Learning to discover: the Higgs boson machine learning challenge - Documentation*. CERN Open Data Portal (Record 329). DOI: `10.7483/OPENDATA.ATLAS.MQ5J.GHXA`.
3. Adam-Bourdarios, C. et al. (2015). *The Higgs Boson Machine Learning Challenge*. NIPS 2014 Workshop on High-Energy Physics and Machine Learning, PMLR 42:19–55.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM SIGKDD.
5. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 30.

---

## 15. Licensing & Disclaimer

- **Code License**: Released under the [MIT License](LICENSE).
- **Dataset License**: The ATLAS Higgs Boson Machine Learning Challenge dataset is released by the ATLAS Collaboration under the **Creative Commons Zero v1.0 Universal (`CC0-1.0`)** license.
- **Non-Endorsement Disclaimer**: This is an independent portfolio and research project. *Neither the ATLAS Collaboration nor CERN endorse any works, scientific or otherwise, produced using these data.*

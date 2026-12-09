# Machine Learning-Based Particle Collision Classification for $H \to \tau^+\tau^-$ Detection Using the ATLAS Higgs Dataset

## 1. Abstract

We present a reproducible, leakage-free scientific machine learning study on the official CERN Open Data ATLAS Higgs Boson Machine Learning Challenge dataset (`atlas-higgs-challenge-2014-v2.csv.gz`, 818,238 simulated proton–proton collision events). The classification task separates Higgs boson decays ($H \to \tau^+\tau^-$, $m_H = 125\text{ GeV}$) from dominant Standard Model backgrounds ($Z \to \tau^+\tau^-$, $t\bar{t}$, and $W$+jets) in the semi-leptonic final state. After investigating detector kinematics, `-999.0` structural missingness, and importance-sampling event weights, we construct a leakage-free preprocessing pipeline and 13 domain-informed physics features (`ENG_*`) capturing azimuthal periodicity, transverse momentum balance, and missing transverse energy significance. Using a stratified 60%/20%/20% split (490,942 train / 163,648 validation / 163,648 held-out test), we compare Logistic Regression, Random Forest, and XGBoost trained with class-balanced physics weights and tuned exclusively on validation data. On the held-out evaluation split, XGBoost achieves the highest weighted ROC-AUC (`0.9369`) and Approximate Median Significance (**AMS = `3.6485`** at validation-optimal threshold $\tau^* = 0.94$), outperforming Random Forest (weighted ROC-AUC `0.9336`, AMS `3.4747`) and Logistic Regression (weighted ROC-AUC `0.9041`, AMS `2.3567`). SHAP interpretability confirms that non-linear resonance structure in `DER_mass_transverse_met_lep`, `DER_mass_MMC`, `PRI_tau_pt`, `DER_mass_vis`, and engineered angular variables drive predictions, while highlighting the essential distinction between predictive kinematic signatures and causal production mechanisms.

---

## 2. Introduction

In experimental high-energy physics (HEP) at the CERN Large Hadron Collider (LHC), discovering rare scalar decays requires isolating faint signal topologies buried under orders-of-magnitude larger Standard Model backgrounds. Although the Higgs boson was discovered in bosonic decay channels ($H \to \gamma\gamma$, $H \to ZZ^*$) in 2012, establishing its Yukawa coupling to fermions—particularly via $H \to \tau^+\tau^-$—is substantially harder because neutrinos produced in $\tau$ decays escape the detector unseen, smearing invariant mass reconstruction.

This study develops an end-to-end, reproducible scientific computing pipeline on the complete 818,238-event ATLAS Higgs Machine Learning Challenge dataset hosted on the CERN Open Data Portal. Rather than treating collision events as generic tabular rows, we anchor every preprocessing, feature engineering, weighting, threshold-selection, and interpretability decision in detector physics and statistical rigor.

---

## 3. Scientific Background

Simulated proton–proton collisions at $\sqrt{s} = 8\text{ TeV}$ (corresponding to 2012 ATLAS Run-1 luminosity $\sim 20\text{ fb}^{-1}$) are filtered to contain one identified electron or muon ($\ell \in \{e, \mu\}$), one hadronic tau decay ($\tau_h$), and zero $b$-tagged jets. The signal ($s$) consists of $H(125\text{ GeV}) \to \tau^+\tau^-$ produced predominantly via gluon–gluon fusion and vector-boson fusion (VBF). Three Standard Model backgrounds ($b$) mimic this final state:

1. **$Z \to \tau^+\tau^-$** ($m_Z = 91.2\text{ GeV}$): Irreducible resonant background with identical final-state particles, separated mainly by invariant mass (`DER_mass_MMC`) and higher Higgs daughter $p_T$.
2. **$t\bar{t}$ pair production**: High jet multiplicity and large scalar transverse momentum (`DER_sum_pt`), partially suppressed by the $b$-jet veto.
3. **$W$+jets**: A real lepton plus a jet misidentified as $\tau_h$; characterized by large transverse mass $m_T(\vec{E}_T^{\text{miss}}, \ell)$ near the $W$ Jacobian edge ($m_W \approx 80.4\text{ GeV}$) and higher convergence failure rates in the Missing Mass Calculator (`DER_mass_MMC = -999.0`).

Because the Monte Carlo simulator uses importance sampling, each event $i$ carries a luminosity weight $w_i$ (`Weight`) normalized such that $\sum_{i \in R} w_i$ estimates the expected real-data event yield in phase-space region $R$ during 2012 data taking. Discovery sensitivity is quantified by the **Approximate Median Significance (AMS)**:

$$\text{AMS} = \sqrt{2 \left( (s + b + b_r) \ln\left(1 + \frac{s}{b + b_r}\right) - s \right)}, \quad b_r = 10$$

where $s = \sum_i w_i \mathbb{I}(y_i=1)\mathbb{I}(\hat{y}_i=1)$ and $b = \sum_i w_i \mathbb{I}(y_i=0)\mathbb{I}(\hat{y}_i=1)$ are weighted true-positive and false-positive yields.

---

## 4. Dataset Description

- **Official Source**: CERN Open Data Portal, Record `328` (`DOI: 10.7483/OPENDATA.ATLAS.ZBP2.M5T8`, `CC0-1.0`).
- **Official Documentation**: Record `329` (`atlas-higgs-challenge-2014.pdf`, `DOI: 10.7483/OPENDATA.ATLAS.MQ5J.GHXA`).
- **Dimensions**: `818,238` events $\times$ `35` columns (`284.04 MB` in memory; `65,630,848` bytes gzipped).
- **Columns**: `EventId` (`int64`, 818,238 unique), `30` continuous/discrete physics features (`13 DER_*` derived, `17 PRI_*` primitive), `Weight`, `Label` (`'s'` or `'b'`), `KaggleSet` (`v`: 450,000; `t`: 250,000; `b`: 100,000; `u`: 18,238), and `KaggleWeight`.
- **Class Distribution**:
  - Unweighted: `279,560` Signal (`34.17%`) vs. `538,678` Background (`65.83%`).
  - Luminosity-Weighted (`Weight`): `691.99` expected Signal events (`Weight` $\in [0.000461, 0.005721]$) vs. `410,999.85` expected Background events (`Weight` $\in [0.019533, 2.386316]$).

See [dataset_documentation.md](dataset_documentation.md) for the complete 30-feature catalog.

---

## 5. Methodology

To guarantee zero data leakage and strict reproducibility (`RANDOM_SEED = 42`):

1. **Stratified 3-Way Partition**: The full 818,238-event dataset is partitioned 60% / 20% / 20% into training (`490,942`), validation (`163,648`), and held-out test (`163,648`) sets, stratified jointly by `Label` and `PRI_jet_num`. Unlike the original 2014 Kaggle leaderboard where test labels were hidden, CERN Open Data v2 provides ground-truth labels and weights for all events; nonetheless, our held-out 20% test split is strictly sequestered until final evaluation.
2. **Luminosity Weight Scaling**: On 20% evaluation splits, raw `Weight` values are multiplied by `weight_scale = 5.0` so that weighted yields $s$ and $b$ represent full 2012 integrated luminosity ($\sim 692$ total signal and $\sim 411,000$ total background events), keeping the regularization constant $b_r = 10$ properly scaled.
3. **Identifier & Weight Exclusion**: `EventId`, `Weight`, `KaggleWeight`, and `KaggleSet` are excluded from feature matrices $X$. Because signal weights ($\le 0.005721$) and background weights ($\ge 0.019533$) are completely disjoint, including `Weight` as a feature would constitute trivial label leakage.

---

## 6. Exploratory Data Analysis

Executed in [02_exploratory_data_analysis.ipynb](../../notebooks/02_exploratory_data_analysis.ipynb), generating figures `01_` through `08_` in `results/figures/`:

- **Structural Missingness (`-999.0`)**: Zero true `NaN`s exist; instead, 11 features encode undefined measurements as `-999.0`. `DER_mass_MMC` is `-999.0` in `15.23%` of all events (`3.29%` Signal vs. `21.43%` Background). Leading-jet features (`PRI_jet_leading_*`) are `-999.0` in `40.01%` of events (100% when `PRI_jet_num == 0`), and 7 two-jet features (`PRI_jet_subleading_*`, `DER_deltaeta_jet_jet`, `DER_mass_jet_jet`, `DER_prodeta_jet_jet`, `DER_lep_eta_centrality`) are `-999.0` in `70.91%` of events (100% when `PRI_jet_num <= 1`).
- **Kinematic Discriminators**: On valid (`!= -999.0`) measurements, strongest Spearman correlations with `Label` are `DER_mass_transverse_met_lep` ($\rho = -0.3890$), `PRI_tau_pt` ($+0.3155$), `DER_deltaeta_jet_jet` ($+0.2923$), `DER_lep_eta_centrality` ($+0.2902$), `DER_prodeta_jet_jet` ($-0.2812$), `DER_pt_ratio_lep_tau` ($-0.2652$), `DER_mass_jet_jet` ($+0.2585$), and `DER_mass_MMC` ($+0.2295$).
- **Rotational & Parity Symmetry**: Individual azimuthal angles (`PRI_*_phi`) and pseudorapidities (`PRI_*_eta`) exhibit near-zero linear/rank correlation with `Label` ($|\rho| < 0.008$), confirming detector symmetry around the beam axis.
- **Heavy Kinematic Tails**: Positive transverse energies and invariant masses exhibit strong right-skewness (e.g., `DER_pt_h` median `38.47 GeV` vs. 99.9th percentile `461.32 GeV` and max `2835.00 GeV`), motivating logarithmic compression for linear models.

---

## 7. Data Preprocessing

Implemented in [src/preprocessing.py](../../src/preprocessing.py) and executed in [03_data_preprocessing.ipynb](../../notebooks/03_data_preprocessing.ipynb):

1. **Sentinel Conversion & Missingness Indicators**: `-999.0` is converted to `np.nan`, and three non-redundant binary flags are added (`IND_mass_MMC_missing`, `IND_jet_leading_missing`, `IND_jet_subleading_missing`) so models retain the physical signal carried by MMC convergence failure and jet multiplicity thresholds without being distorted by `-999.0` numerical outliers.
2. **Training-Only Imputation & Scaling**: `SimpleImputer(strategy="median")` is fit strictly on `X_train` and applied to `X_val` and `X_test`. For Logistic Regression, `StandardScaler` is likewise fit strictly on `X_train`; tree ensembles consume unscaled physical units.
3. **Physics-Balanced Training Weights**: Raw training `Weight` sums give Signal only `0.168%` of total weight (`414.49` vs. `246,553.95`). Using `compute_balanced_physics_weights` rescales Signal and Background weights separately so each class contributes `50.0%` (`245,471.0`) of total gradient mass while preserving exact within-class importance-sampling ratios.

---

## 8. Feature Engineering

Implemented strictly row-wise in [src/feature_engineering.py](../../src/feature_engineering.py) (`+13` features, yielding `43` physics features + `3` missingness indicators = `46` model inputs):

- **Wrapped Azimuthal Separations ($[0, \pi]$)**: `ENG_dphi_tau_lep`, `ENG_dphi_met_lep`, `ENG_dphi_met_tau`. Wrapping $\Delta\phi$ across the $\pm\pi$ boundary extracts invariant recoil geometry from isotropic raw $\phi$ coordinates—notably, `ENG_dphi_met_lep` achieves a training Spearman correlation of **$\rho = -0.3570$** with `Label`, compared to $|\rho| < 0.008$ for raw $\phi$ angles.
- **Pseudorapidity Gap**: `ENG_deta_tau_lep = |PRI_tau_eta - PRI_lep_eta|` ($\rho = -0.1239$).
- **Momentum Ratios & Energy Sharing**: `ENG_tau_lep_pt_asymmetry` ($\rho = +0.2642$), `ENG_jet_ht_fraction` ($\rho = +0.1638$), `ENG_pt_balance_vis_met` ($\rho = -0.1302$), and `ENG_vis_to_mmc_mass_ratio` ($\rho = -0.2084$, propagating `-999.0` when MMC fails).
- **MET Significance Proxy**: `ENG_met_significance_proxy` $= E_T^{\text{miss}} / \sqrt{\sum E_T}$ ($\rho = -0.1371$).
- **Logarithmic Scale Compression**: `ENG_log1p_tau_pt`, `ENG_log1p_lep_pt`, `ENG_log1p_met`, `ENG_log1p_sum_pt`.

### Validation-Only Ablation Results

Evaluated strictly on `X_val` (250-tree XGBoost baseline probe, `max_depth=6`, `lr=0.08`):

| Configuration | Train Time (s) | Val ROC-AUC (Unweighted) | Val ROC-AUC (Weighted) | Val Opt $\tau^*$ | Val Peak AMS |
|---|---:|---:|---:|---:|---:|
| XGB Baseline 30f (Balanced Weights) | 7.46 | 0.90324 | 0.93653 | 0.95 | 3.7130 |
| **XGB Engineered 43f (Balanced Weights)** | **9.12** | **0.90408** | **0.93731** | **0.95** | **3.8077** |
| XGB Engineered 43f (Unweighted) | 9.47 | 0.91397 | 0.93206 | 0.82 | 3.6521 |
| XGB Engineered 43f (Raw Physics Weights) | 8.97 | 0.89933 | 0.93542 | 0.05 | 3.6983 |

Key finding: Adding the 13 engineered features increases validation peak AMS by **`+0.0947`** (`3.7130 -> 3.8077`). Conversely, unweighted training yields higher unweighted ROC-AUC (`0.91397`) at the cost of lower *weighted* ROC-AUC (`0.93206`) and worse AMS (`3.6521`), while raw unnormalized weights compress optimal thresholds down to `0.05` (`AMS = 3.6983`).

---

## 9. Model Development

Executed in [src/train.py](../../src/train.py) and [05_model_training.ipynb](../../notebooks/05_model_training.ipynb) (`random_state = 42`):

| Model | Selected Hyperparameters (Validation-Tuned) | Train Time (s) | Held-Out Inference (ms / 1k events) | Val Weighted ROC-AUC | Val Opt $\tau^*$ | Val Peak AMS |
|---|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | `C=0.1`, `solver='lbfgs'`, `max_iter=1000`, `scaled=True` | 4.25 | 0.341 | 0.9044 | 0.84 | 2.4166 |
| **Random Forest** | `n_estimators=150`, `max_depth=20`, `min_samples_leaf=5`, `max_features='sqrt'` | 63.55 | 5.305 | 0.9340 | 0.90 | 3.5615 |
| **XGBoost** | `max_depth=8`, `lr=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5.0`, `best_iteration=275` | 19.53 | 1.179 | 0.9376 | 0.94 | 3.8195 |

---

## 10. Experimental Results

All models were evaluated strictly once on the held-out test set (`163,648` events, `test_weight_scale = 5.0`) at both the default probability threshold ($\tau = 0.50$) and the validation-selected AMS threshold ($\tau^*$):

| Model | Threshold Policy ($\tau$) | Accuracy | Precision | Recall | F1 | ROC-AUC | Weighted ROC-AUC | Weighted PR-AUC | Signal $s$ | Background $b$ | **AMS** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Default (`0.50`) | 0.7191 | 0.5580 | 0.8548 | 0.6752 | 0.8203 | 0.9041 | 0.0163 | 592.93 | 81,445.25 | 2.0750 |
| Logistic Regression | Val-Optimal (`0.84`) | 0.7508 | 0.6801 | 0.5108 | 0.5834 | 0.8203 | 0.9041 | 0.0163 | 328.60 | 19,323.13 | 2.3567 |
| Random Forest | Default (`0.50`) | 0.8038 | 0.6671 | 0.8497 | 0.7474 | 0.8972 | 0.9336 | 0.0460 | 581.64 | 54,838.14 | 2.4792 |
| Random Forest | Val-Optimal (`0.90`) | 0.7807 | 0.9004 | 0.4026 | 0.5564 | 0.8972 | 0.9336 | 0.0460 | 255.74 | 5,322.65 | 3.4747 |
| XGBoost | Default (`0.50`) | 0.7987 | 0.6532 | 0.8755 | 0.7482 | **0.9037** | **0.9369** | **0.0656** | 605.13 | 63,038.17 | 2.4061 |
| **XGBoost** | **Val-Optimal (`0.94`)** | **0.7838** | **0.9110** | **0.4070** | **0.5626** | **0.9037** | **0.9369** | **0.0656** | **228.65** | **3,842.02** | **3.6485** |

---

## 11. Model Comparison

1. **Linear vs. Non-Linear Capacity**: Logistic Regression lags behind tree ensembles by $>1.1$ AMS (`2.3567` vs. `3.4747` and `3.6485`) because Higgs vs. $Z$ mass separation ($125\text{ GeV}$ vs. $91.2\text{ GeV}$ peaking inside a two-sided window) and $W$ transverse-mass boundaries are fundamentally non-monotonic in raw feature space.
2. **XGBoost vs. Random Forest**: XGBoost achieves superior ranking discrimination (`0.9369` vs. `0.9336` weighted ROC-AUC; `0.0656` vs. `0.0460` weighted PR-AUC), trains **`3.25x` faster** (`19.53 s` vs. `63.55 s`), and runs **`4.50x` faster** at inference (`1.18 ms` vs. `5.30 ms` per 1k events).
3. **Threshold Physics (Accuracy vs. Discovery Significance)**: At $\tau = 0.50$, XGBoost achieves higher unweighted accuracy (`0.7987`) and F1 (`0.7482`) than at $\tau^* = 0.94$ (`0.7838` accuracy, `0.5626` F1), yet its AMS jumps by **`+51.6%`** (`2.4061 -> 3.6485`). Because physical background outnumbers signal $\sim 600:1$, maximizing discovery significance $\approx s / \sqrt{b + b_r}$ demands an aggressive high-purity cut (`97.9%` background rejection: `105,512 / 107,735` unweighted background rejected, reducing $b$ from `63,038` to `3,842`).

---

## 12. Feature Interpretation

SHAP analysis ([07_model_interpretation.ipynb](../../notebooks/07_model_interpretation.ipynb)) on a 5,000-event stratified held-out subsample reveals strong alignment between XGBoost TreeSHAP attributions and ATLAS experimental physics:

- **Top Global XGBoost Mean `|SHAP|` Features**:
  1. `DER_mass_transverse_met_lep` (`0.8696`): Low transverse mass increases signal log-odds; values approaching the $W$-boson mass peak strongly reject $W$+jets background.
  2. `DER_mass_MMC` (`0.5672`): Separates the $125\text{ GeV}$ Higgs resonance from the $91.2\text{ GeV}$ $Z \to \tau\tau$ peak.
  3. `PRI_tau_pt` (`0.3495`) & `DER_mass_vis` (`0.3099`): Harder $\tau_h$ transverse momentum and bounded visible invariant mass distinguish Higgs decays from $Z$ and continuum $t\bar{t}$.
  4. **Engineered Features in Top 15**: `ENG_dphi_tau_lep` (`#5`, `0.2152`), `ENG_dphi_met_tau` (`#7`, `0.1667`), `ENG_deta_tau_lep` (`#8`, `0.1453`), `ENG_met_significance_proxy` (`#11`, `0.1386`), `ENG_dphi_met_lep` (`#12`, `0.1353`), `IND_mass_MMC_missing` (`#13`, `0.1307`), and `ENG_vis_to_mmc_mass_ratio` (`#15`, `0.1107`).
- **Local Event Explanations**: A high-confidence signal event ($\hat{p} = 0.9987$) exhibits low $m_T = 8.28\text{ GeV}$ (`+0.97`), $m_{\text{MMC}} = 141.24\text{ GeV}$ (`+0.97`), and classic VBF di-jet topology ($\Delta\eta_{jj} = 5.95$, $m_{jj} = 971.18\text{ GeV}$). Conversely, a high-confidence background event ($\hat{p} = 0.0010$) exhibits $m_T = 71.65\text{ GeV}$ (`-1.63`) and failed MMC convergence (`IND_mass_MMC_missing = 1`, `-0.82`).
- **Predictive Importance vs. Causal Conclusions**: High SHAP attribution does **not** imply that a reconstructed variable *causes* Higgs boson production. Reconstructed observables (`DER_mass_MMC`, `DER_mass_transverse_met_lep`, `ENG_dphi_tau_lep`) are downstream kinematic consequences of the underlying quantum-mechanical decay and detector acceptance. Likewise, `IND_mass_MMC_missing` does not cause background events; rather, background topologies with misidentified taus and inconsistent neutrino kinematics frequently fail MMC phase-space integration.

---

## 13. Limitations

1. **Simulation vs. Real Detector Data**: All events come from ATLAS full-detector Monte Carlo simulation without data-driven background corrections or systematic detector nuisance variations (jet energy scale, tau ID efficiency uncertainties).
2. **Three-Background Scope**: Only $Z \to \tau\tau$, $t\bar{t}$, and $W$+jets backgrounds are included in this benchmark sample; QCD multijet backgrounds with non-prompt leptons are omitted.
3. **Single-Seed & Non-Ensembled Models**: Results reflect a single stratified 60/20/20 split (`seed=42`) across three individual model families without neural networks, multi-seed bagging ensembles, or direct smooth-AMS loss optimization (which top 2014 Kaggle entries used to reach $\sim 3.80$–$3.82$ on private test sets).
4. **Statistical Variance at High Thresholds**: At $\tau^* = 0.94$, AMS depends on a compact high-purity tail (`228.65` signal vs. `3,842.02` weighted background), making threshold optimization sensitive to finite Monte Carlo sample fluctuations if evaluated without a validation holdout.

---

## 14. Conclusion

This project demonstrates a complete, reproducible, physics-informed machine learning pipeline on the official 818,238-event CERN ATLAS Higgs dataset. Respecting `-999.0` structural missingness via explicit indicators, enforcing zero-leakage preprocessing, engineering rotationally invariant angular and MET significance features, and balancing importance-sampling training weights substantially improved discovery significance. XGBoost (`max_depth=8`, `best_iteration=275`) achieved a held-out weighted ROC-AUC of `0.9369` and AMS of `3.6485`, while SHAP interpretability verified that learned decision boundaries align with $H \to \tau^+\tau^-$ resonance and VBF kinematics without conflating predictive attribution with physical causation.

---

## 15. References

1. ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*. CERN Open Data Portal. DOI: `10.7483/OPENDATA.ATLAS.ZBP2.M5T8`.
2. Adam-Bourdarios, C., Cowan, G., Germain, C., Guyon, I., Kégl, B., & Rousseau, D. (2014). *Learning to discover: the Higgs boson machine learning challenge - Documentation*. CERN Open Data Portal (Record 329). DOI: `10.7483/OPENDATA.ATLAS.MQ5J.GHXA`.
3. Adam-Bourdarios, C., Cowan, G., Germain, C., Guyon, I., Kégl, B., & Rousseau, D. (2015). *The Higgs Boson Machine Learning Challenge*. Proceedings of the NIPS 2014 Workshop on High-Energy Physics and Machine Learning, PMLR 42:19–55.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
5. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS 30).

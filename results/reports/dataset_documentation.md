# Dataset Documentation Report: ATLAS Higgs Boson Machine Learning Challenge (2014)

## 1. Provenance, Licensing, and Integrity

- **Dataset Title**: Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014
- **Official Source**: CERN Open Data Portal, Record `328` (`https://opendata.cern.ch/record/328`)
- **Dataset DOI**: `10.7483/OPENDATA.ATLAS.ZBP2.M5T8`
- **Official Documentation**: Record `329` (`atlas-higgs-challenge-2014.pdf`, `DOI: 10.7483/OPENDATA.ATLAS.MQ5J.GHXA`)
- **File Verified**: `data/raw/atlas-higgs-challenge-2014-v2.csv.gz` (65,630,848 bytes compressed; Adler-32: `e4717bbe`)
- **License**: Creative Commons Zero v1.0 Universal (`CC0-1.0`). Neither ATLAS nor CERN endorse works produced using these data.

## 2. Dataset Dimensions and Target Structure

- **Observations**: `818,238` simulated proton-proton collision events (`EventId` uniquely identifies every row).
- **Columns**: `35` total (`1` identifier, `30` physics features, `2` simulation weights, `1` target label, `1` original Kaggle partition tag).
- **True `NaN` values**: `0` (all unavailable measurements are encoded as `-999.0`).
- **Target Variable (`Label`)**:
  - **Signal (`s`)**: `279,560` simulated events (`34.17%`), corresponding to $H \to \tau^+\tau^-$ ($m_H = 125\text{ GeV}$). Luminosity-weighted expected yield for 2012 ATLAS data ($\sim 20\text{ fb}^{-1}$): `691.99` events (`Weight` range: `0.000461` to `0.005721`).
  - **Background (`b`)**: `538,678` simulated events (`65.83%`), combining three dominant Standard Model backgrounds mimicking the $\tau_{\text{had}}\ell$ final state: $Z \to \tau^+\tau^-$ ($m_Z = 91.2\text{ GeV}$), $t\bar{t}$ pair production, and $W$+jets with fake hadronic $\tau$ identification. Luminosity-weighted expected yield: `410,999.85` events (`Weight` range: `0.019533` to `2.386316`).

## 3. Event Identifiers, Weights, and Leakage Controls

- **`EventId`**: Unique `int64` collision identifier; must be excluded from model inputs.
- **`Weight` & `KaggleWeight`**: Simulation importance-sampling weights normalized to 2012 integrated luminosity (`KaggleWeight` is normalized separately within each `KaggleSet` partition `t`, `b`, `v`, `u`). Because signal weights (`<= 0.005721`) and background weights (`>= 0.019533`) have **completely disjoint numerical ranges**, weights must **never** be supplied as predictive features.
- **`KaggleSet`**: Original Kaggle split markers (`v`: 450,000; `t`: 250,000; `b`: 100,000; `u`: 18,238). Unlike the 2014 competition test set, the CERN Open Data v2 release includes ground-truth `Label` and `Weight` for all 818,238 events.

## 4. Structural Missingness (`-999.0` Sentinels)

Exactly `11` of the `30` physics features contain `-999.0` sentinels representing physically undefined or non-convergent quantities rather than ordinary numerical measurements:

| Feature Group | Features Affected | Missing Count (%) | Signal Missing (%) | Background Missing (%) | Physical Cause |
|---|---|---:|---:|---:|---|
| Missing Mass Calculator | `DER_mass_MMC` | 124,602 (15.23%) | 3.29% | 21.43% | Kinematic phase-space integration failed to converge (common in $W$+jets) |
| Leading Jet Kinematics | `PRI_jet_leading_pt/eta/phi` (3 cols) | 327,371 (40.01%) | 29.64% | 45.39% | Undefined when `PRI_jet_num == 0` |
| Two-Jet / Subleading | `PRI_jet_subleading_pt/eta/phi`, `DER_deltaeta_jet_jet`, `DER_mass_jet_jet`, `DER_prodeta_jet_jet`, `DER_lep_eta_centrality` (7 cols) | 580,253 (70.91%) | 61.90% | 75.59% | Undefined when `PRI_jet_num <= 1` |

## 5. Physics Feature Catalog (30 Features)

### Derived Features (`DER_*`, 13 features)
- `DER_mass_MMC`: Estimated invariant mass $m_H$ of the Higgs candidate via Missing Mass Calculator [GeV].
- `DER_mass_transverse_met_lep`: Transverse mass $m_T(\vec{E}_T^{\text{miss}}, \ell)$ [GeV].
- `DER_mass_vis`: Visible invariant mass $m_{\text{vis}}(\tau_h, \ell)$ [GeV].
- `DER_pt_h`: Modulus of vector transverse momentum sum $|\vec{p}_T(\tau_h) + \vec{p}_T(\ell) + \vec{E}_T^{\text{miss}}|$ [GeV].
- `DER_deltaeta_jet_jet`: $|\Delta\eta|$ between leading and subleading jets (undefined if `PRI_jet_num <= 1`).
- `DER_mass_jet_jet`: Di-jet invariant mass $m_{jj}$ [GeV] (undefined if `PRI_jet_num <= 1`; large in vector-boson fusion Higgs production).
- `DER_prodeta_jet_jet`: $\eta_{j1} \cdot \eta_{j2}$ (negative values signal opposite-hemisphere VBF forward jets; undefined if `PRI_jet_num <= 1`).
- `DER_deltar_tau_lep`: Angular separation $\Delta R(\tau_h, \ell) = \sqrt{\Delta\eta^2 + \Delta\phi^2}$.
- `DER_pt_tot`: Modulus of vector sum of $\vec{E}_T^{\text{miss}}$ and $\vec{p}_T$ of $\tau_h$, $\ell$, and up to two leading jets [GeV].
- `DER_sum_pt`: Scalar sum of transverse momenta $p_T(\tau_h) + p_T(\ell) + \sum p_T(\text{jets})$ [GeV].
- `DER_pt_ratio_lep_tau`: Ratio $p_T(\ell) / p_T(\tau_h)$.
- `DER_met_phi_centrality`: Centrality of $\phi(\vec{E}_T^{\text{miss}})$ relative to $\tau_h$ and $\ell$ in $[-\sqrt{2}, \sqrt{2}]$.
- `DER_lep_eta_centrality`: Centrality of $\eta(\ell)$ relative to the two leading jets in $[0, 1]$ (undefined if `PRI_jet_num <= 1`).

### Primitive Features (`PRI_*`, 17 features)
- Hadronic tau 3-momentum: `PRI_tau_pt` [GeV], `PRI_tau_eta`, `PRI_tau_phi` [rad].
- Lepton ($e$ or $\mu$) 3-momentum: `PRI_lep_pt` [GeV], `PRI_lep_eta`, `PRI_lep_phi` [rad].
- Missing transverse energy: `PRI_met` [GeV], `PRI_met_phi` [rad], `PRI_met_sumet` [GeV].
- Hadronic jet multiplicity and kinematics: `PRI_jet_num` ($\{0, 1, 2, 3\}$ capped at 3), `PRI_jet_leading_pt/eta/phi`, `PRI_jet_subleading_pt/eta/phi`, `PRI_jet_all_pt` [GeV].

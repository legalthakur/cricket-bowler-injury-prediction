# Cricket Bowler Injury Risk Prediction Using Match Workload Data

End-to-end machine learning, sequence modelling, and survival analysis study on **10,704 longitudinal match observations across 61 international cricket bowlers (1997–2025)** with severe class imbalance (**238 injury-labelled matches, 2.22%**).

Developed as the MSc Computing (Artificial Intelligence) Research Practicum at **Dublin City University (DCU)**.

![Model Validation Comparison](figures/model_validation_comparison.png)

## Problem & Motivation

Sports-injury datasets suffer from three pitfalls that inflate headline numbers in naive ML studies:
1. **Temporal & player leakage** when rolling workload features include current-match exposure or random train/test splits leak athlete identity.
2. **Severe class imbalance (2.22% positive rate)** where accuracy and ROC-AUC alone hide low precision.
3. **Distribution shift across eras** as match schedules (ODI, Test, T20) and injury reporting evolve over time.

This repository builds a strictly **pre-match, leakage-controlled feature pipeline** and evaluates five classical tabular classifiers, a **PyTorch LSTM** sequence model, **Cox Proportional Hazards** episode-level survival analysis, **SHAP** explainability, and **cost-sensitive threshold calibration**.

## Pipeline & Repository Structure

```text
├── data/
│   ├── raw/updated_final_injury_data_with_scores.csv      # 10,704 match records (61 bowlers, 1997–2025)
│   └── processed/enriched_injury_data.csv                 # Leakage-free engineered workload features
├── notebooks/
│   ├── 01_data_exploration.ipynb                          # Dataset audit, class imbalance, hypothesis tests
│   ├── 02_feature_engineering.ipynb                       # Pre-match ACWR, EWMA, monotony, strain, recovery
│   ├── 03_model_training.ipynb                            # Temporal holdout & GroupKFold CV (5 tabular models)
│   ├── 04_lstm_model.ipynb                                # PyTorch LSTM over 5-match rolling player sequences
│   ├── 05_survival_analysis.ipynb                         # Kaplan–Meier & clustered Cox PH survival modelling
│   └── 06_model_interpretation.ipynb                      # SHAP beeswarm importance & cost-threshold analysis
├── figures/                                               # Generated plots from notebooks 01–06
├── results/                                               # Saved metrics, CV predictions, survival & SHAP outputs
├── paper/
│   ├── Practicum_Final_Paper.pdf                          # Full IEEE-format research paper
│   └── research_paper.tex                                 # LaTeX source
├── CONTRIBUTIONS.md
└── requirements.txt
```

## Feature Engineering (Strictly Pre-Match)

All workload variables for match $t$ are computed exclusively from matches $< t$ within each bowler's timeline:
- **Acute & Chronic Workload:** 7-day acute load, 28-day weekly chronic average, coupled **ACWR**, and exponentially weighted **EWMA ACWR**.
- **Short-Window Rolling Exposure:** 3-match and 5-match rolling overs, workload monotony, and workload strain.
- **Recovery & History:** Rest days since last match, cumulative prior matches, historical prior injury rate, match format (`Test`, `ODI`, `T20`), bowler role (`pacer` vs. non-pacer), and cyclical seasonality (`month_sin`, `month_cos`).

## Key Results

### 1. Unseen-Player Generalisation (`GroupKFold` by Player)

| Model | ROC-AUC | PR-AUC | Recall | F1-Score | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | **0.684** | 0.049 | 0.155 | **0.105** | 0.557 |
| **XGBoost** | 0.683 | 0.045 | **0.349** | **0.105** | **0.614** |
| **Logistic Regression** | 0.678 | **0.049** | 0.273 | 0.105 | 0.592 |
| **Random Forest** | 0.675 | 0.045 | 0.235 | 0.102 | 0.579 |
| **LightGBM** | 0.648 | 0.045 | 0.256 | 0.098 | 0.583 |

### 2. Future Temporal Holdout & PyTorch LSTM

On chronological future-season testing (training on earlier seasons, validating on intermediate matches, testing on the final chronological holdout):
- **PyTorch LSTM (sequence length = 5):** Validation ROC-AUC **0.611**, Test ROC-AUC **0.590**, Test PR-AUC **0.093**, Recall **0.323**, F1 **0.138**.
- **LightGBM / Random Forest:** Test PR-AUC **0.095 / 0.087**, confirming that with coarse match-level exposure alone, sequence models do not outperform well-regularised tabular baselines.

### 3. Episode-Level Survival Analysis (257 Injury-Free Spells, 238 Events)

- **Kaplan–Meier Log-Rank Test:** Fast bowlers experience significantly shorter injury-free match spells than non-pacers (**median 22 vs. 27 matches**, $\chi^2 = 5.73, p = 0.0167$).
- **Clustered Cox Proportional Hazards:**
  - `pacer`: **Hazard Ratio = 1.49** (95% CI: 1.04–2.14, $p = 0.0286$)
  - `coupled_acwr`: **Hazard Ratio = 1.23** (95% CI: 1.05–1.43, $p = 0.0099$)

| Survival Analysis | SHAP Feature Importance |
| :---: | :---: |
| ![Kaplan-Meier Curve](figures/kaplan_meier_bowler_type.png) | ![SHAP Beeswarm](figures/shap_beeswarm_random_forest.png) |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Execute notebooks in order (01 -> 06) or open in Jupyter / VS Code
jupyter lab notebooks/
```

## Authors

- **Prashant Kumar Sengar** & **Ajay Kumar Singh** — MSc Computing (Artificial Intelligence), Dublin City University. See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for detailed individual contributions.

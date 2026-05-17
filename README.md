# Loan Approval Prediction — End-to-End Binary Classification Pipeline

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![NumPy](https://img.shields.io/badge/numpy-1.24+-013243.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A from-scratch implementation and benchmarking of three binary classifiers — binary logistic regression, L2-regularised logistic regression, and a linear support-vector machine — applied to predicting loan-approval decisions on a dataset of 4,269 applications. Includes full EDA, multicollinearity analysis, K-fold cross-validation, ROC analysis, and model interpretation via odds ratios.

> **MTH786P Machine Learning with Python — Queen Mary University of London, January 2026**

---

## Results

All three models exceed 90% on every evaluation metric. The linear SVM achieves the highest accuracy and **precision**; the L2-regularised logistic regression has the highest **recall**.

| Model | Accuracy | ROC-AUC | Precision (Approved) | Recall (Approved) |
|---|---:|---:|---:|---:|
| Binary logistic regression | 0.9154 | **0.9677** | 0.9322 | 0.9319 |
| L2-regularised logistic (α⋆ = 0.002) | 0.9157 | 0.9675 | 0.9293 | **0.9356** |
| **Linear SVM** | **0.9262** | 0.9676 | **0.9476** | 0.9330 |

Metrics are out-of-sample averages over 5-fold cross-validation.

---

## Key findings

- **CIBIL credit score dominates.** A one-standard-deviation increase in CIBIL score multiplies the odds of approval by ~73× in the unregularised logistic model. After L2 regularisation this shrinks to ~38×, but it remains by far the strongest predictor.
- **Strong multicollinearity among financial features.** `income_annum`, `loan_amount`, `luxury_assets_value` and `bank_asset_value` are pairwise correlated above 0.79, with `luxury_assets_value` and `income_annum` reaching 0.93. Ridge regularisation cleanly stabilises these coefficients.
- **The decision boundary is nearly linear.** The three models' ROC-AUCs agree to within 0.0002. The Linear SVM's small edge in accuracy and precision comes from harder margin maximisation rather than a fundamentally different boundary shape.
- **Counter-intuitive negative income coefficient** is a textbook multicollinearity artefact — income is splitting work with loan amount and asset values. Ridge halves its magnitude, as expected.

---

## Visualisations

### Multicollinearity in the financial features

![Correlation heatmap](figures/correlation_heatmap.png)

CIBIL score correlates 0.77 with the target — by far the strongest signal. The block of highly correlated monetary features (top-right) is exactly what motivates the L2-regularised model.

### Confusion matrices (averaged over 5 folds)

| Binary logistic | L2-regularised logistic | Linear SVM |
|:---:|:---:|:---:|
| ![](figures/cm_binary_logistic.png) | ![](figures/cm_ridge_logistic.png) | ![](figures/cm_linear_svm.png) |

### ROC stability across folds

| Binary logistic regression | Linear SVM |
|:---:|:---:|
| ![](figures/roc_binary_logistic.png) | ![](figures/roc_linear_svm.png) |

The SVM curves are visibly tighter — lower fold-to-fold variation, indicating more stable generalisation.

---

## Methodology

```
Data loading
    │
    ▼
Cleaning  ──►  Whitespace stripping, drop ID column
    │
    ▼
EDA      ──►  Class balance, feature distributions, correlation analysis
    │
    ▼
Encoding ──►  Binary encoding for education / self_employed / loan_status
    │
    ▼
Standardisation (μ = 0, σ = 1) per feature column
    │
    ├──► Model 1: Binary logistic regression (NumPy, from scratch)
    │        ├─ Cost: log-likelihood
    │        ├─ Optimisation: gradient descent (5,000 iterations, τ = 0.01)
    │        └─ Evaluation: 5-fold CV
    │
    ├──► Model 2: L2-regularised logistic regression (NumPy, from scratch)
    │        ├─ Cost: log-likelihood + (α/2)‖w‖²  (bias excluded)
    │        ├─ Optimisation: gradient descent
    │        ├─ Hyperparameter: grid search over 8 log-spaced α values
    │        └─ Best α⋆ = 0.002065 (5-fold CV mean accuracy)
    │
    └──► Model 3: Linear SVM (scikit-learn LinearSVC + StandardScaler pipeline)
             ├─ Loss: hinge
             └─ Evaluation: 5-fold CV, ROC from decision-function scores
```

The logistic and ridge logistic models are implemented end-to-end in NumPy — cost, analytic gradient, gradient descent, K-fold split, and CV loop. Only the SVM relies on scikit-learn, used as a robust baseline.

---

## Repository structure

```
loan-approval-prediction/
├── LoanApproval_Classification_Pipeline.ipynb   # main notebook
├── data/
│   └── README.md                                # how to obtain the dataset
├── figures/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── cm_binary_logistic.png
│   ├── cm_ridge_logistic.png
│   ├── cm_linear_svm.png
│   ├── roc_binary_logistic.png
│   └── roc_linear_svm.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Getting started

### Prerequisites

- Python 3.10 or newer
- pip

### Installation

```bash
git clone https://github.com/<your-username>/loan-approval-prediction.git
cd loan-approval-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Dataset

The dataset is included in this repository at [`data/loan_approval_dataset.csv`](data/loan_approval_dataset.csv). It is also publicly available on Kaggle: [Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset). See [`data/README.md`](data/README.md) for the schema.

### Run

```bash
jupyter notebook LoanApproval_Classification_Pipeline.ipynb
```

Then `Kernel → Restart & Run All`. End-to-end runtime is approximately 2–3 minutes on a laptop CPU; no GPU required.

---

## Tech stack

| Layer | Tools |
|---|---|
| Numerical computing | NumPy, pandas |
| Visualisation | matplotlib, seaborn |
| Machine learning | scikit-learn (LinearSVC, KFold, roc_curve, roc_auc_score) |
| Notebook environment | Jupyter |

---

## Limitations and next steps

This project deliberately stays within the scope of linear models so the focus is on solid evaluation, interpretation, and the engineering of the pipeline itself. Natural extensions would be:

- **Non-linear baselines** — gradient-boosted trees (XGBoost / LightGBM) with SHAP for interpretability
- **Probability calibration** — Platt scaling or isotonic regression on the SVM outputs for risk-pricing use cases
- **Cost-sensitive thresholding** — replacing the default 0.5 threshold with one tuned against the asymmetric costs of false approval vs. false rejection
- **Fairness audit** — testing for disparate impact across protected groups before any production deployment
- **Drift monitoring** — input-feature and outcome-drift detection for a real deployment

---

## Author

**Randolph Nkonda Angwah**
MSc Financial Mathematics, Queen Mary University of London


## License

This project is released under the [MIT License](LICENSE).

# Dataset

The dataset (`loan_approval_dataset.csv`) is bundled in this directory for convenience.

**Original source (canonical):**
[Loan Approval Prediction Dataset — Kaggle (Archit Sharma)](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)

## Schema

| Column | Type | Description |
|---|---|---|
| `loan_id` | int | Application identifier (dropped during preprocessing) |
| `no_of_dependents` | int | Number of financial dependents |
| `education` | str | `Graduate` or `Not Graduate` |
| `self_employed` | str | `Yes` or `No` |
| `income_annum` | int | Applicant's annual income (currency units) |
| `loan_amount` | int | Requested loan amount |
| `loan_term` | int | Loan term in years |
| `cibil_score` | int | Credit score (300–900) |
| `residential_assets_value` | int | Value of residential assets |
| `commercial_assets_value` | int | Value of commercial assets |
| `luxury_assets_value` | int | Value of luxury assets |
| `bank_asset_value` | int | Value of bank-held assets |
| `loan_status` | str | Target — `Approved` or `Rejected` |

**Size:** 4,269 rows, no missing values, no duplicates.

## How the notebook loads it

The notebook reads the file from this `data/` directory directly:

```python
df = pd.read_csv("data/loan_approval_dataset.csv")
```

If you move the CSV elsewhere, update the path in the data-loading cell of `LoanApproval_Classification_Pipeline.ipynb` accordingly.

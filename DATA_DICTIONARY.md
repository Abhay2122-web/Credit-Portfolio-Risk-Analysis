# Data Dictionary

The GUVI/HCL brief describes a Lending Club loan dataset with annual income, debt-to-income ratio, loan amount, FICO score, employment length, loan purpose, home ownership, geographic information, loan issue date and default status.

| Standard field | Meaning | Project use |
|---|---|---|
| `id` | Loan / borrower record identifier | Excluded from clustering |
| `issue_d` | Loan issue date | Converted to date; `issue_year` derived |
| `revenue` | Annual income | Numeric clustering feature |
| `dti_n` | Debt-to-income ratio | Numeric clustering feature |
| `loan_amnt` | Loan amount | Numeric clustering feature |
| `fico_n` | FICO / credit score | Numeric clustering feature |
| `experience_c` | Numeric employment/experience field | Optional numeric feature |
| `emp_length` | Employment length | Optional categorical feature |
| `purpose` | Loan purpose | Optional categorical feature |
| `home_ownership_n` | Home ownership | Optional categorical feature |
| `addr_state` | State / geographic area | Optional categorical feature and geography summary |
| `zip_code` | Partial postal code | Excluded from baseline model |
| `Default` | Historical default outcome | Excluded from clustering; post-cluster comparison only |
| `title`, `desc` | Loan title and description | Excluded from baseline model |

## Required fields
The four core fields are annual income, DTI, loan amount and FICO. The loader recognizes common aliases for these names.

## Default coding
The code maps common binary labels and assumes `1=default`, `0=non-default`. Confirm the actual dataset definition before presenting default percentages. If the source uses another coding scheme, update the mapping in `analysis_core.py`.

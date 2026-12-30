# LendingClub credit risk analysis

How well can eight variables available at loan origination distinguish charge-offs from fully paid loans? On 864 test loans, both models achieved 85.9% accuracy by predicting every loan would be fully paid. The more informative result was what happened when the classification cutoff changed.

## Results

| Model | Cutoff | ROC-AUC | Recall | Precision | False positives |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.50 | 0.593 | 0% | Undefined | 0 |
| Random forest | 0.50 | 0.596 | 0% | Undefined | 0 |
| Logistic regression | 0.15 | 0.593 | 52.5% | 16.8% | 316 |

Lowering the cutoff identified 64 of 122 charge-offs. Of 380 loans flagged, 316 were fully paid. The cutoff changed the classifications while preserving the ranking. Precision is undefined when no loans are flagged. The script displays zero in that case.

![ROC curves nearly overlap above the diagonal](roc_comparison.png)

## Sample and methods

The 2014 sample contains 6,305 funded loans. Filtering to resolved 36-month loans left 4,319 records, including 611 charge-offs. A stratified 80/20 split with seed 42 assigned 3,455 loans to training and 864 to testing.

The features were loan amount, annual income, debt-to-income ratio (DTI), revolving utilization, recent delinquencies, open accounts, recent credit inquiries and the midpoint of the original FICO range. The target records whether LendingClub charged off the loan. Payment and recovery data were excluded.

I standardized the inputs for logistic regression and compared it with a 200-tree random forest with a maximum depth of six and at least ten samples per leaf. Five-fold cross-validation generated out-of-fold training probabilities, fitting the scaler separately inside each fold. Of the six cutoffs tested (0.10, 0.15, 0.20, 0.25, 0.30 and 0.50), 0.15 produced the highest pooled validation F1 (0.296). Test F1 was 0.255.

## Training data patterns

Charge-offs fell from 18.8% in the lowest FICO band to 3.1% in the highest. The highest band had just five charge-offs among 161 loans.

![Charge-off rates across FICO bands](fico_default_rate.png)

Charge-offs rose from 10.5% for DTI below 10% to 20.7% for DTI from 30% to under 40%. A SQLite query using CASE and GROUP BY reproduced the pandas counts and rates.

![Charge-off rates across DTI bands](dti_default_rate.png)

## Limitations

Both models showed limited discrimination. The sample excludes rejected applications and covers one historical cohort. The test results were reviewed during development. A fresh, later cohort would help evaluate generalization. F1 does not account for the cost of unnecessary reviews or missed charge-offs.

## Reproduce the analysis

1. Download [LC_Loan_sample_2014.csv from DePaul University](https://bigblue.depaul.edu/jlee141/econdata/LendingClub_LoanData/LC_Loan_sample_2014.csv) and place it beside analysis.py. The repository excludes raw loan data.
2. In a Python environment, run the commands below from the project folder. Tested with Python 3.14.7. SQLite is included with Python.

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script prints the SQL summaries, model metrics and threshold comparison, then saves the three figures shown above.

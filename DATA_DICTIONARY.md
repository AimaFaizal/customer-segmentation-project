# Data Dictionary and Source Notes

This document describes the columns in `customer_segmentation_dataset.csv` based on the supplied file. Where the source does not define units or provenance, that uncertainty is stated rather than inferred.

| Column | Observed type | Description / notes |
|---|---|---|
| `CustomerID` | Integer | Record identifier; expected to be unique in this file |
| `Age` | Integer | Age value; observed range 18–80 |
| `Gender` | Text | Two values appear in the file: Male and Female |
| `Tenure` | Integer | Tenure measure; unit is not specified in the source file |
| `Annual_Income` | Numeric | Annual income value; currency and generation method are not specified |
| `Spending_Score` | Numeric | Score observed on a 1–100 scale |
| `Credit_Score` | Integer | Score observed on a 300–850 scale; provenance and scoring model are not specified |
| `Online_Activity` | Numeric | Score observed on a 1–5 scale |
| `True_Segment` | Text | Supplied synthetic segment label; excluded from clustering inputs |

## Observations from the supplied file

- 5,000 records and 9 columns.
- No missing values were found in the supplied file during the initial review.
- CustomerID is unique in the supplied file.
- The four supplied labels each occur 1,250 times.
- 49.6% of `Spending_Score` values are at 1 and 43.7% are at 100.
- 30.3% of `Credit_Score` values are at 300.
- 55.4% of `Online_Activity` values are at 5.
- `Annual_Income` ranges from approximately 20.47 to 131,334.05; the unusually low minimum should be investigated because the currency and generation method are undocumented.

These are observations about the supplied CSV, not claims about a real customer population. Boundary concentration may materially affect distance-based clustering and should be included in interpretation.

## Analytical handling

The maintained script uses only `Annual_Income`, `Spending_Score`, `Credit_Score` and `Online_Activity` as clustering features. The supplied label is excluded from fitting and used only for post-hoc comparison. Identifier and demographic columns are not included in the feature matrix.

# Customer Segmentation Analysis

An exploratory Python project that examines a supplied **synthetic customer dataset**, applies K-Means clustering to selected numerical features, profiles the resulting groups, and compares clustering results with the dataset's supplied segment labels.

> **Important:** This is a learning and portfolio project using synthetic data. It is not a validated customer segmentation system, credit-risk model, lookalike advertising model, or production decision tool. No real campaign outcomes, customer lifetime value, retention lift, conversion rates, or return on ad spend are measured in this repository.

## Project objectives

1. Inspect the dataset's structure, feature ranges and quality.
2. Explore distributions in the selected customer attributes.
3. Standardise numerical features before distance-based clustering.
4. Compare candidate K-Means solutions using inertia and silhouette score.
5. Profile clusters and compare them with the supplied synthetic labels as a post-hoc exercise.
6. Explore nearest-centroid similarity as a limited demonstration, while documenting why it is not a predictive lookalike model.

## Dataset

The repository contains `customer_segmentation_dataset.csv` at its root.

- 5,000 rows and 9 columns.
- 5,000 unique CustomerID values.
- Four supplied segment labels with 1,250 rows each.
- The data includes demographic, tenure, income, spending, credit-score and online-activity fields.

The `True_Segment` column is a supplied label in the synthetic dataset. It is **not used as an input feature** when fitting K-Means. It is used only after fitting for an external comparison with the clustering output.

### Features used for clustering

| Feature | Description in the dataset |
|---|---|
| `Annual_Income` | Annual income value; currency is not specified in the source file |
| `Spending_Score` | Spending score on the dataset's 1–100 scale |
| `Credit_Score` | Credit score on the dataset's observed 300–850 scale |
| `Online_Activity` | Online activity score on the dataset's 1–5 scale |

`CustomerID`, `Age`, `Gender`, `Tenure` and `True_Segment` are not included in the clustering feature matrix. This keeps identifiers, demographic fields and the supplied label out of the selected model inputs.

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for additional notes.

## Repository structure

```text
customer-segmentation-project/
├── customer_segmentation_dataset.csv
├── src/
│   └── customer_segmentation.py
├── outputs/                       # generated when the script is run
├── Customer_Segmentation_Analysis.ipynb  # original exploratory notebook
├── customer_segmentation_walkthrough.ipynb # structured analytical walkthrough
├── README.md
├── DATA_DICTIONARY.md
└── requirements.txt
```

The original notebook is retained as an earlier exploratory artefact. The maintained workflow is the Python script in `src/`.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the analysis

From the repository root:

```bash
python src/customer_segmentation.py
```

To change the number of clusters:

```bash
python src/customer_segmentation.py --n-clusters 3
```

To change the number of nearest reference candidates:

```bash
python src/customer_segmentation.py --n-clusters 4 --lookalikes 100
```

The script uses a fixed random seed and multiple K-Means initialisations for reproducibility. Basic input checks reject missing required values, duplicate customer IDs, non-numeric or non-finite feature values, and values outside the observed bounded-score ranges. The default of four clusters is retained to make comparison with the original project possible; it should not be interpreted as proof that four is the uniquely correct solution.

## Generated outputs

The script creates an `outputs/` directory containing:

| Output | Purpose |
|---|---|
| `cluster_count_evaluation.csv` | Inertia and silhouette scores for k = 2–8 |
| `segmented_customers.csv` | Original records with assigned cluster IDs |
| `cluster_profiles.csv` | Cluster-level feature counts and summary statistics |
| `cluster_sizes.csv` | Number and share of records assigned to each cluster |
| `synthetic_label_cluster_comparison.csv` | Row-normalised comparison of supplied labels with fitted clusters, when labels are present |
| `nearest_reference_candidates.csv` | Nearest non-reference records to the supplied Premium-Loyalists centroid, when labels are available |
| `run_summary.csv` | Key run settings and evaluation metrics |
| `feature_audit.csv` | Quantiles, unique-value counts and boundary concentration by feature |
| `scaling_sensitivity.csv` | StandardScaler versus RobustScaler diagnostics and partition agreement |
| `feature_distributions.png` | Feature distribution charts |
| `cluster_count_comparison.png` | Inertia and silhouette comparison |
| `cluster_scatter.png` | Income versus spending score, coloured by cluster |

Cluster IDs are arbitrary and can change between different model configurations. Interpret clusters using their feature profiles, not their numeric IDs.

## Methodology and limitations

### 1. Data checks

The workflow checks required columns, empty data, duplicate customer identifiers, missing values and the observed ranges of selected bounded features. The checks describe this particular supplied dataset; they are not general industry standards.

### 2. Feature scaling

K-Means uses distance calculations, so the selected numerical features are standardised before model fitting. The scaler is fitted to the selected feature matrix.

### 3. Choosing k

The script compares k values from 2 to 8 using inertia and silhouette score. It also compares StandardScaler with RobustScaler and records cluster-size differences and partition agreement. Silhouette scores measure how close observations are to their own cluster compared with the nearest alternative cluster. They are one diagnostic, not a complete test of business usefulness or statistical validity.

### 4. Post-hoc label comparison

The supplied `True_Segment` field is kept outside the model inputs. Adjusted Rand Index and Normalized Mutual Information are calculated after clustering to compare the unsupervised assignments with the synthetic labels. Agreement with generated labels does not establish that the segments represent real customer behaviour.

### 5. Stability and scaling sensitivity

The workflow compares StandardScaler and RobustScaler at the selected k and records their silhouette scores, cluster sizes and Adjusted Rand Index (ARI) agreement. It also repeats K-Means across five fixed random seeds and reports mean and minimum pairwise ARI. These are sensitivity diagnostics, not proof of a uniquely correct solution.

### 6. Nearest-centroid illustration

The optional candidate export calculates distance to the centroid of records labelled `Premium-Loyalists`, then selects the nearest records outside that reference group. This is a simple similarity demonstration only. It is not trained on campaign response data, does not estimate conversion probability, and should not be used to activate advertising audiences.

## Key interpretation cautions

- The supplied data is synthetic and contains exactly equal counts across the four provided labels.
- Boundary concentration is substantial: 49.6% of Spending_Score values are 1, 43.7% are 100, 30.3% of Credit_Score values are 300, and 55.4% of Online_Activity values are 5. This can influence distance-based clustering and segment interpretation.
- Annual_Income ranges from approximately 20.47 to 131,334.05, but its currency and generation method are unknown; the unusually low minimum warrants investigation.
- The source file does not specify the currency for annual income or the provenance of the credit-score values.
- No real customer, transaction, media-cost, impression, click, conversion or revenue records are included.
- Any marketing recommendations should be treated as hypotheses for further research, not measured outcomes.

## Further development

- Investigate the data-generation process and feature distributions in more depth.
- Compare K-Means with alternative clustering methods and scaling choices.
- Assess cluster stability across random seeds and samples.
- Use a clearly documented real or independently sourced dataset for a separate applied project.
- If campaign response data becomes available, design a separate supervised modelling task with appropriate outcome definitions and validation.

## Analytical walkthrough

`customer_segmentation_walkthrough.ipynb` presents the analysis step by step: data checks, feature audit, distribution review, scaling sensitivity, candidate-k comparison, seed stability, cluster profiling and post-hoc comparison with supplied labels. It contains no precomputed results; run the notebook from the repository root after installing the dependencies.

## Automated checks

A GitHub Actions workflow runs the Python test suite on pushes to `main` and the portfolio review branches, and on pull requests targeting `main`. The tests cover key input-validation behaviour, cluster-count evaluation, scaling-sensitivity diagnostics and seed-stability calculations.

Run the tests locally from the repository root with:

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
```

## References

- [Scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn: K-Means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [Scikit-learn: Silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)

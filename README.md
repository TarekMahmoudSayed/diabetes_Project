# Predicting Diabetes with K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)

[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat-square)](https://matplotlib.org/)

[![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN%20Classification-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)

[![Task](https://img.shields.io/badge/Task-Binary%20Classification-2E7D32?style=flat-square)](#model-and-evaluation) 

An end-to-end data analysis and machine learning classification project using the **Pima Indians Diabetes Dataset** Kaggle  to support clinical triage decisions for diabetes confirmatory testing.

## Table of Contents


1. [Problem Statement](#problem-statement)

2. [Repository Structure](#repository-structure)

3. [Dataset and Data Cleaning](#dataset-and-data-cleaning)

4. [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)

5. [Model and Evaluation](#model-and-evaluation)

6. [Recommendation and Limitations](#recommendation-and-limitations)

7. [How to Run Locally](#how-to-run-locally)

8. [Deliverables](#deliverables)

9. [Team Members](#team-members)
  

## Problem Statement

*  **Data Question:** Can routine clinical measurements (`Glucose`, `BMI`, `BloodPressure`, `SkinThickness`, `Insulin`, `Age`, `Pregnancies`, and `DiabetesPedigreeFunction`) predict whether a female patient aged 21+ has diabetes?

*  **Decision Supported:** Prioritizing which patients should be called in first for a confirmatory diagnostic test when clinic testing capacity is limited.

*  **Target Variable:**  `Outcome` (`0` = No Diabetes, `1` = Diabetes) — a binary categorical target with 500 non-diabetic cases (65.1%) and 268 diabetic cases (34.9%).
  

## Repository Structure
  

```text

diabetes-prediction-knn/

├── Data/

│ ├── diabetes_raw.csv # Original raw dataset (768 rows, 9 columns)

│ └── diabetes_clean.csv # Cleaned dataset after outlier capping & imputation

├── Docs/

│ ├── Report.pdf # Project report (~5 pages)

│ └── Presentation.pptx # Presentation slides

├── diabetes_analysis.ipynb # Main Jupyter Notebook (full reproducible workflow)

├── .gitignore # Ignored cache and checkpoint files

└── README.md # Project documentation

```

## Dataset and Data Cleaning

The raw dataset contains **768 patient records** and **9 columns** with `0` explicit `NaN` values and `0` duplicate rows. However, inspection revealed medically impossible `0` entries representing **hidden missing values**:
  

| Column | Hidden Zeros (`0`) | Missing Share | Cleaning Action |
| :--- | :---: | :---: | :--- |
| `Insulin` | 374 | 48.7% | Replace `0` with `NaN`, cap upper IQR outliers (`360.625`), impute with median (`125.0`) |
| `SkinThickness` | 227 | 29.6% | Replace `0` with `NaN`, cap IQR outliers, impute with median (`29.0`) |
| `BloodPressure` | 35 | 4.6% | Replace `0` with `NaN`, cap IQR outliers, impute with median (`72.0`) |
| `BMI` | 11 | 1.4% | Replace `0` with `NaN`, cap IQR outliers, impute with median (`32.3`) |
| `Glucose` | 5 | 0.7% | Replace `0` with `NaN`, cap IQR outliers, impute with median (`117.0`) |
| `DiabetesPedigreeFunction` | 0 | 0.0% | Cap IQR outliers (`1.200`) |
<br>

All cleaned records (768 rows, 0 missing values) are exported to `data/diabetes_clean.csv`.

## Exploratory Data Analysis (EDA)

Comparing diabetic and non-diabetic patients revealed three primary risk signals:
  

1.  **Glucose is the strongest predictor** (`r = 0.493`): Diabetes prevalence rises sharply from **7.3%** (`<100 mg/dL`) to **28.0%** (`100–125 mg/dL`) and **59.3%** (`126+ mg/dL`).

2.  **Higher BMI strongly correlates with diabetes** (`r = 0.313`): Diabetes rate increases from **6.6%** in Normal BMI (`<25`) to **22.3%** in Overweight (`25–30`) and **45.8%** in Obese (`30+`).

3.  **Risk rises substantially after age 30** (`r = 0.238`): Prevalence increases from **21.6%** in ages `21–30` to **48.4%** in `31–40` and **56.6%** in `41–50` (`46.9%` for `51+`).

## Model and Evaluation

### Pipeline Configuration

*  **Train / Test Split:** 75% Training (576 rows) / 25% Testing (192 rows), stratified on `Outcome` (`random_state=42`).

*  **Feature Scaling:** Z-score standardization computed strictly from training set `mean` and `std` to prevent data leakage.

*  **Algorithm:** K-Nearest Neighbors (`KNeighborsClassifier(n_neighbors=5, metric="euclidean")`).

### Performance Summary

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Majority-Class Baseline** | `65.1%` | Always predicting `0` (no diabetes) |
| **KNN Accuracy (Unscaled)** | `67.7%` | Distance dominated by large-scale features |
| **KNN Accuracy (Scaled, k = 5)** | **`71.9%`** | `+6.8` percentage points above baseline |
| **Recall (Sensitivity)** | `55.2%` | Caught 37 of 67 diabetic patients |
| **Precision** | `60.7%` | 37 of 61 positive predictions were diabetic |
| **Specificity** | `80.8%` | Correctly cleared 101 of 125 healthy patients |


### Confusion Matrix (Test Set, n = 192) 

| | Predicted: No Diabetes (`0`) | Predicted: Diabetes (`1`) |
| :--- | :---: | :---: |
| **Actual: No Diabetes (`0`)** | **101** (TN) | 24 (FP) |
| **Actual: Diabetes (`1`)** | 30 (FN) | **37** (TP) |

  <br>

Sensitivity testing across `k ∈ {1, 3, 5, 7, 9, 11, 15, 21}` produced test accuracies between `69.8%` and `74.5%`, consistent with sampling variance on 192 test cases.

## Recommendation and Limitations

>  **Clinical Recommendation:** Use this KNN model strictly as a **first-pass triage tool** to prioritize patients for confirmatory lab testing—never as a standalone diagnosis. Patients with **Glucose >= 126 mg/dL** should be prioritized for confirmatory testing regardless of the model's prediction.

**Key Limitations:**

*  **Small, single-population sample:** 768 records from one population limits external generalizability.

*  **Heavy imputation:**  `Insulin` (48.7%) and `SkinThickness` (29.6%) required extensive median imputation, adding noise.

*  **Minor preprocessing leakage:** Median imputation and IQR capping bounds were computed prior to the train/test split.

*  **Single split variance:** With 192 test samples, accuracy carries roughly +/- 3 percentage points of uncertainty.

## How to Run Locally

### 1. Prerequisites

*  **Python 3.10+**

*  **VS Code** with the **Python** and **Jupyter** extensions (or JupyterLab / Jupyter Notebook)

*  **Git**

### 2. Clone the Repository

```bash

git  clone  https://github.com/YOUR-USERNAME/diabetes-prediction-knn.git

cd  diabetes-prediction-knn

```

### 3. Install Required Packages

```bash

pip  install  pandas  numpy  matplotlib  scikit-learn  ipykernel

```

*(Optional: create and activate a virtual environment first using `python -m venv .venv`.)*
  

### 4. Run the Notebook

1. Open the project folder in **VS Code**.

2. Open `diabetes_analysis.ipynb` and select your Python environment via **Select Kernel**.

3. Ensure `data/diabetes_raw.csv` exists in the `data/` directory.

4. Click **Restart** and **Run All** to reproduce the entire analysis, charts, metrics, and regenerate `data/diabetes_clean.csv` without errors.

## Deliverables

| Deliverable | Path | Description |
| :--- | :--- | :--- |
| **Jupyter Notebook** | [`diabetes_analysis.ipynb`](./diabetes_analysis.ipynb) | Complete code, visualizations, and commentary (runs end-to-end) |
| **Raw Dataset** | [`Data/diabetes_raw.csv`](./data/diabetes_raw.csv) | Original Pima Indians Diabetes CSV |
| **Cleaned Dataset** | [`Data/diabetes_clean.csv`](./data/diabetes_clean.csv) | Output dataset with hidden zeros imputed and outliers capped |
| **Short Report** | [`Docs/Report.pdf`](./docs/report.pdf) | ~5-page written report covering findings, model results, limitations, and recommendations |
| **Presentation Slides** | [`Docs/Presentation.pptx`](./docs/presentation.pptx) | Slide deck summarizing the problem, model evaluation, and recommended clinical decision |

## Team Members

| Name |
| :--- |
| Abdelrahman Ramadan |
| Tarek Mahmoud |
| Ziad Ahmed |
| Sloma Adel |
| Abdelrahman Sherif |
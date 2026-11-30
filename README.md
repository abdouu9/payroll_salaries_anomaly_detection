# Payroll Anomaly Detection & Audit Decision-Support System

A machine-learning solution designed to assist HR and payroll-audit teams in identifying payslips that may require further investigation. The system combines **regression residual analysis** and **unsupervised anomaly detection**, explains flagged observations with **SHAP**, and provides an interactive **Streamlit** interface for reviewing alerts and monitoring the models.

> **Important:** This project is a decision-support tool, not an automated payroll approval or fraud-detection system. An alert indicates an unusual pattern or potential inconsistency; final assessment must be performed by qualified payroll or audit professionals.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Solution Architecture](#solution-architecture)
- [Methodology](#methodology)
- [Model Evaluation](#model-evaluation)
- [Explainability](#explainability)
- [Streamlit Application](#streamlit-application)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Data Privacy](#data-privacy)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Detailed Report](#detailed-report)

## Project Overview

Payroll records contain many interacting components, including base salary, overtime, bonuses, allowances, deductions, and exceptional adjustments. A payslip can therefore be unusual for several reasons: an atypical combination of salary components, an inconsistency in the net-pay calculation, or a legitimate exceptional business situation.

Static rules and manual checks can be time-consuming and may not capture complex relationships between payroll variables. This project addresses that challenge with a hybrid machine-learning approach that identifies potentially unusual payslips and helps auditors understand why they were flagged.

The solution was developed as a final-year project in collaboration with **IBS Informatique**.

## Objectives

- Prepare and structure historical payroll data for analysis.
- Identify and remove uninformative, duplicated, highly correlated, and derived variables.
- Predict the expected net amount payable from payroll components.
- Detect inconsistencies between actual and predicted net pay.
- Identify unusual combinations of payroll variables without requiring pre-labelled anomalies.
- Explain model outputs to support investigation and review.
- Provide an interface for alert exploration, business validation, and model monitoring.

## Dataset

The source data was extracted from **Sage Paie** and initially contained approximately **1,048,575 rows** in a transaction-oriented format. Each row represented a payroll item associated with an employee and a payroll period.

After cleaning, transformation, and restructuring, the analytical dataset contained:

| Dataset characteristic | Value |
|---|---:|
| Payroll records | 15,019 |
| Employees | 906 |
| Observation period | August 2023 – December 2025 |
| Historical coverage | 29 months |
| Initial variables per payslip | 96 |

The payroll amounts in the study are expressed in **Guinean francs (GNF)**.

### Data preparation

The preparation workflow included:

1. Cleaning and harmonizing payroll-item labels, including differences in capitalization and formatting.
2. Handling missing, invalid, and inconsistent values.
3. Restructuring the transaction-level extraction into one record per payslip, with payroll items represented as columns.
4. Removing constant, uninformative, duplicated, and highly correlated columns.
5. Identifying potentially calculated variables using regression-based reconstruction.
6. Applying an iterative feature-removal procedure using `LassoLarsIC` and the Bayesian Information Criterion (BIC).
7. Reviewing potential non-linear dependencies while retaining variables that carry distinct business meaning.

The final feature set was designed to preserve the underlying payroll components needed for anomaly detection and interpretation.

## Solution Architecture

The solution follows two complementary detection paths:

```text
                         Sage Paie extraction
                                  |
                                  v
                     Data cleaning and preparation
                                  |
                                  v
                    Payroll records restructuring
                                  |
                                  v
                     Feature selection and reduction
                                  |
                    +-------------+-------------+
                    |                           |
                    v                           v
          Net-pay regression             Payroll profile
          (Gradient Boosting)             (Isolation Forest)
                    |                           |
                    v                           |
           Predicted net pay                    |
                    |                           |
                    v                           |
           Residual calculation                 |
                    |                           |
                    v                           |
          Robust modified Z-score               |
                    |                           |
                    +-------------+-------------+
                                  |
                                  v
                       Combine detection results
                                  |
                                  v
                       Risk prioritization
                                  |
                                  v
                       SHAP explanations
                                  |
                                  v
                       Streamlit application
                                  |
                                  v
                   HR / payroll expert review
                                  |
                                  v
                    Validation and monitoring
```

The two detection methods target different types of issues:

- **Residual analysis** focuses on inconsistencies between the actual net pay and the amount expected from the other payroll components.
- **Isolation Forest** focuses on unusual combinations of payroll variables within the employee population.

A payslip flagged by both methods is treated as a **critical alert**, because it combines an unusual payroll profile with a significant net-pay discrepancy.

## Methodology

### 1. Net-pay prediction and residual analysis

Several regression algorithms were evaluated to predict the net amount payable, including:

- Elastic Net
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost
- LightGBM
- CatBoost

**Gradient Boosting Regressor** was selected based on its predictive performance, generalization, and residual stability.

The residual is calculated as:

\[
e_i = y_i - \hat{y}_i
\]

where:

- \(y_i\) is the actual net pay.
- \(\hat{y}_i\) is the predicted net pay.

To make deviations more comparable across different salary levels, the residual is normalized relative to the actual net pay:

\[
r_i = \frac{y_i - \hat{y}_i}{y_i}
\]

A robust modified Z-score based on the median and median absolute deviation (MAD) is then applied:

\[
Z_i = 0.6745 \times \frac{r_i - \operatorname{Med}(r)}{\operatorname{MAD}(r)}
\]

A payslip is flagged by this approach when:

\[
|Z_i| > 4.25
\]

The threshold was selected to focus on significant deviations and limit false positives.

### 2. Unsupervised detection with Isolation Forest

Isolation Forest identifies observations that can be isolated more easily than the majority of the population. It is used to detect atypical payroll profiles without requiring a pre-labelled anomaly dataset.

The model analyses payroll-component variables and the relative residual. The base salary and net-pay target are excluded from its feature inputs so that the detection is not driven simply by differences in employees' salary levels.

Key configuration choices documented in the report include:

- `n_estimators = 500`
- `max_samples = "auto"`
- `max_features = 1.0`
- `contamination = "auto"`

### 3. Combining detection results

The outputs of the two approaches are combined to distinguish:

- Payslips flagged by residual analysis.
- Payslips flagged by Isolation Forest.
- Payslips flagged by both approaches (**critical alerts**).

This combination helps prioritize records for review while preserving the distinction between calculation inconsistencies and unusual payroll profiles.

### 4. Special handling of end-of-contract payslips

End-of-contract payslips can contain exceptional components such as leave balances, termination indemnities, back payments, and other adjustments. These records follow different payroll logic and may be poorly represented in the historical data.

They are therefore excluded from the training of the standard-payslip detection models, but retained and presented separately in the application for manual review.

## Model Evaluation

### Gradient Boosting Regressor

Models were evaluated using **GroupKFold cross-validation**, grouping observations by employee so that the same employee would not appear in both the training and validation folds.

The selected Gradient Boosting model achieved the following validation results:

| Metric | Validation result |
|---|---:|
| R² | **0.9615** |
| MAE | **294,454 GNF** |
| MAPE | **5.03%** |
| Median Absolute Error | **74,104 GNF** |

The results indicate that the model captures the relationships between payroll components and net pay effectively. Residual stability and generalization were also considered when selecting the model, since the residuals are subsequently used for anomaly detection.

### Hyperparameter optimization

`Optuna` was used to optimize the Gradient Boosting model. The selected configuration reported in the study was:

| Hyperparameter | Selected value |
|---|---:|
| `n_estimators` | 446 |
| `max_depth` | 3 |
| `min_samples_leaf` | 29 |
| `learning_rate` | 0.0722 |
| `subsample` | 0.751 |

The optimized cross-validation results were **R² = 0.9629** and **MAE = 284,618 GNF**.

> These figures refer to the regression model's net-pay prediction performance. They should not be interpreted as anomaly-detection accuracy: the project does not rely on a complete ground-truth set of labelled payroll anomalies.

## Explainability

The project uses **SHAP (SHapley Additive exPlanations)** to make model outputs easier to investigate.

- For Isolation Forest, SHAP explanations identify the variables contributing to an observation's unusual isolation behaviour.
- For residual-based alerts, a surrogate Random Forest classifier is trained using the residual-based anomaly labels. SHAP is then applied to the surrogate model to identify variables associated with those classifications.

The explanations are intended to guide investigation, not to establish the definitive cause of an anomaly. They must be interpreted alongside payroll rules and expert knowledge.

## Streamlit Application

A Streamlit application brings the analytical workflow into an interface intended for HR and payroll-audit users.

The application supports the operational review process, including:

- Importing payroll data for analysis.
- Running the anomaly-detection workflow.
- Viewing and filtering flagged payslips.
- Distinguishing residual-based, Isolation Forest, and critical alerts.
- Reviewing explanations for detected anomalies.
- Validating alerts from a business perspective.
- Monitoring model performance and maintaining training history.
- Supporting model retraining as additional payroll data and validation feedback become available.

The application is designed to support human review; it does not automatically approve, reject, or modify payroll records.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Data preparation and storage | Microsoft SQL Server |
| Regression and anomaly detection | Scikit-learn, Gradient Boosting, Isolation Forest |
| Additional model experimentation | XGBoost, LightGBM, CatBoost |
| Hyperparameter optimization | Optuna |
| Explainable AI | SHAP |
| Interactive application | Streamlit |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Development | Jupyter Notebook, VS Code |

## Repository Structure

The exact folder names may differ depending on the version of the repository. The main project components are:

```text
payroll_salaries_anomaly_detection/
│
├── notebooks/
│   └── anomaly_detection.ipynb
│
├── data/
│   └── processed data and application data
│
├── saved_models/
│   └── trained model artifacts
│
├── python_scripts/
│   └── training and supporting scripts
│
├── payroll_audit_app.py
├── retrain.py
├── requirements.txt
├── docs/
│   └── Payroll_Anomaly_Detection_Report.pdf
└── README.md
```

Some data and model files may be excluded from the public repository for privacy, size, or reproducibility reasons.

## Installation

### Prerequisites

- Python 3.10 or a compatible version for the project's dependencies.
- Git.
- A local copy of this repository.
- Microsoft SQL Server only if you intend to reproduce the SQL-based data preparation workflow.

### 1. Clone the repository

```bash
git clone https://github.com/abdouu9/payroll_salaries_anomaly_detection.git
cd payroll_salaries_anomaly_detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If a `requirements.txt` file is provided:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the repository does not yet contain a complete `requirements.txt`, install the packages required by the scripts you intend to run. Avoid assuming that every optional model library is required for every part of the project.

### 4. Configure the Jupyter kernel

To execute the notebook using the same virtual environment:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name payroll-anomaly --display-name "Python (payroll-anomaly)"
```

Open `notebooks/anomaly_detection.ipynb` in VS Code and select **Python (payroll-anomaly)** as its kernel.

## Running the Project

### Run the notebook

Open the notebook in VS Code or Jupyter and execute its cells in order. Make sure the required data files and trained model artifacts are available at the paths expected by the notebook.

### Run the Streamlit application

From the project root, run:

```bash
streamlit run payroll_audit_app.py
```

If the application file is stored in a subfolder in your repository, adjust the path accordingly.

### Run the retraining script

If the required input data, model artifacts, and configuration are available:

```bash
python retrain.py
```

Check the script's configuration and expected input paths before running it.

## Data Privacy

Payroll information is highly sensitive. The original data used in this project contains employee-related financial information.

**Do not publish real payroll records, employee identifiers, payslips, confidential company information, or other personally identifiable information in a public repository.** Use anonymized or synthetic examples for demonstrations. Review the repository history as well as the current files before publishing: removing a sensitive file in a later commit does not remove it from earlier Git history.

Large model files and datasets should only be included when you have the necessary authorization and a clear reason to distribute them. Consider Git LFS or an approved private storage location for large, non-sensitive artifacts.

## Limitations and Future Improvements

The project has several limitations:

- The available historical period is relatively limited for learning every employee's normal payroll behaviour.
- Rare payroll components and exceptional situations can lead to false positives.
- Some payroll business rules and contextual information are not fully represented in the available variables.
- SHAP explanations describe model behaviour; they do not prove the actual cause of an anomaly.
- A larger history of expert-validated alerts would make it possible to evaluate detection quality more rigorously and explore more effective supervised models.

Potential improvements include:

- Extending the historical dataset.
- Working more closely with payroll experts to document exceptional cases and business rules.
- Building a structured repository of validated anomalies and legitimate exceptions.
- Improving monitoring and retraining as new payroll periods become available.
- Exploring supervised anomaly-classification models once enough reliable labels have been collected.

## Detailed Report

The complete project report provides the detailed background, data-preparation process, feature-selection approach, model comparisons, anomaly-detection methodology, SHAP explanations, application design, and supporting appendices.

**[Read the complete project report (PDF)](docs/Payroll_Anomaly_Detection_Report.pdf)**

---

## Project Context

**Project:** Final-year engineering project (2025–2026)  
**Host organization:** IBS Informatique  
**Author:** Abdelkader Arras  
**Academic institution:** École Marocaine des Sciences de l’Ingénieur (EMSI)

*This repository documents an academic and professional project developed for payroll-audit decision support. Any use with real payroll data must comply with applicable confidentiality, security, and data-protection requirements.*

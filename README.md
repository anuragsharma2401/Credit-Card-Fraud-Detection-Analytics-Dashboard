# Credit Card Fraud Detection & Analytics Dashboard

An end-to-end machine learning project that explores highly imbalanced
credit card transaction data, compares fraud-classification models, and
presents dataset insights through an interactive Streamlit dashboard.

## 🚀 Live Demo

**[Open the Credit Card Fraud Analytics
Dashboard](https://credit-card-fraud-detection-analytics-dashboard.streamlit.app/)**

## 📌 Project Overview

Credit card fraud detection is an imbalanced binary-classification
problem: fraudulent transactions represent only a very small fraction of
all transactions. This project explores the dataset, applies
preprocessing and class-balancing techniques, evaluates multiple
machine-learning algorithms, and visualizes the findings in a Streamlit
dashboard.

The dashboard is designed for understanding the dataset and model
experiments. It is an analytics application, not a production banking
system or a live transaction-processing service.

## ✨ Dashboard Features

The interactive dashboard contains six sections:

-   **Overview:** transaction totals, legitimate/fraud counts, fraud
    rate, and dataset preview.
-   **Dataset Insights:** feature descriptions, data types, missing
    values, duplicate checks, and descriptive statistics.
-   **Transaction Analysis:** transaction amount and time distributions,
    including comparisons by class.
-   **Fraud Analysis:** comparisons between fraudulent and legitimate
    transactions.
-   **Feature Analysis:** correlation heatmap, features most correlated
    with the target, and feature distributions.
-   **Model Performance:** comparison of four classifiers and the Random
    Forest confusion matrix.

## 🧰 Tech Stack

-   Python
-   Pandas and NumPy
-   Matplotlib and Seaborn
-   Scikit-learn
-   Imbalanced-learn (SMOTE)
-   XGBoost
-   Streamlit
-   Joblib

## 📊 Dataset

The project uses the Credit Card Fraud Detection dataset, which contains
transactions made by European cardholders.

-   Original dataset: **284,807 transactions**
-   Features: **30 input features** and one target column (`Class`)
-   `Class = 0`: legitimate transaction
-   `Class = 1`: fraudulent transaction
-   `Time`: seconds elapsed between a transaction and the first
    transaction in the dataset
-   `Amount`: transaction amount
-   `V1`--`V28`: anonymized features obtained through Principal
    Component Analysis (PCA)

After removing exact duplicate rows, the working dataset contains
**283,726 transactions**, including **473 fraudulent transactions**.

The `V1`--`V28` columns are anonymized PCA components. Their original
business meanings are not provided by the dataset.

## 🔬 Workflow

1.  Load and inspect the dataset.
2.  Check missing values, duplicates, distributions, and correlations.
3.  Remove exact duplicate rows.
4.  Separate features and target.
5.  Split data into training and testing sets using stratification.
6.  Standardize `Time` and `Amount` using a scaler fitted on the
    training data.
7.  Apply SMOTE to the training data to address class imbalance.
8.  Train and evaluate Logistic Regression, Decision Tree, Random
    Forest, and XGBoost.
9.  Compare classification metrics and visualize the results.
10. Build an interactive Streamlit dashboard to communicate dataset and
    model insights.

**Imbalance-handling note:** SMOTE is applied only to the training data.
The test set remains at its original class distribution.

## 📈 Model Results

The following are the recorded test-set results at the default
classification threshold of 0.5.

  ------------------------------------------------------------------------------------------
  Model            Accuracy    Precision       Recall     F1 Score      ROC-AUC       PR-AUC
  ------------ ------------ ------------ ------------ ------------ ------------ ------------
  Logistic           97.37%        5.30%       87.37%       10.00%       96.19%       67.69%
  Regression                                                                    

  Decision           96.59%        3.96%       83.16%        7.55%       93.09%       47.19%
  Tree                                                                          

  Random         **99.86%**   **55.47%**       80.00%   **65.52%**   **97.71%**       78.00%
  Forest                                                                        

  XGBoost            99.59%       26.76%   **84.21%**       40.61%       97.51%   **78.70%**
  ------------------------------------------------------------------------------------------

Random Forest achieved the highest F1 score among the evaluated models
at the 0.5 threshold. XGBoost achieved the highest PR-AUC. The preferred
model depends on the operational trade-off between missed fraud and
false alerts.

### Random Forest Confusion Matrix

                        Predicted Legitimate   Predicted Fraud
  ------------------- ---------------------- -----------------
  Actual Legitimate                   56,590                61
  Actual Fraud                            19                76

Accuracy alone is not sufficient for this highly imbalanced problem.
Precision, recall, F1 score, and PR-AUC provide additional insight into
fraud-detection performance.

**Evaluation note:** The threshold comparisons in the development
notebook were exploratory and included test-set analysis. For a strictly
unbiased final model-selection process, tune the threshold using a
separate validation set and reserve the test set for one final
evaluation.

## 💻 Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/anuragsharma2401/Credit-Card-Fraud-Detection-Analytics-Dashboard.git
cd Credit-Card-Fraud-Detection-Analytics-Dashboard
```

### 2. Create and activate a virtual environment

``` bash
python -m venv venv
```

Windows:

``` bash
venv\Scripts\activate
```

macOS/Linux:

``` bash
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

``` bash
streamlit run app.py
```

The application loads `data/creditcard.csv` when it is available
locally. In the deployed environment, it uses the configured remote
dataset source.

## 📁 Repository Structure

``` text
Credit-Card-Fraud-Detection-Analytics-Dashboard/
├── data/
│   └── (dataset is not committed to Git)
├── models/
│   ├── random_forest.pkl
│   └── scaler.pkl
├── notebooks/
│   └── fraud_detection.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚠️ Limitations

-   `V1`--`V28` are anonymized PCA components; the dataset does not
    provide the original raw features or the PCA transformation pipeline
    needed to recreate these components from ordinary banking
    transaction fields.
-   Consequently, the trained model cannot directly score a typical
    transaction export containing only fields such as merchant,
    location, cardholder, and amount.
-   The dashboard is intended for dataset exploration and model-result
    visualization, not production financial decisions.
-   Model performance on this historical dataset does not guarantee
    performance on new or real-world transactions.

## 👤 Author

**Anurag Sharma**

-   GitHub: [anuragsharma2401](https://github.com/anuragsharma2401)
-   Project Repository: [Credit Card Fraud Detection & Analytics
    Dashboard](https://github.com/anuragsharma2401/Credit-Card-Fraud-Detection-Analytics-Dashboard)
-   Live Dashboard: [Streamlit
    App](https://credit-card-fraud-detection-analytics-dashboard.streamlit.app/)

------------------------------------------------------------------------

If you find this project useful, feel free to explore the repository and
the live dashboard.

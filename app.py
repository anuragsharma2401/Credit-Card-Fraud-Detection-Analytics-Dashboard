import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Credit Card Fraud Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

sns.set_theme(
    style="darkgrid",
    rc={
        "axes.facecolor": "#111827",
        "figure.facecolor": "#111827",
        "axes.edgecolor": "#374151",
        "axes.labelcolor": "#E5E7EB",
        "xtick.color": "#D1D5DB",
        "ytick.color": "#D1D5DB",
        "text.color": "#F9FAFB",
        "grid.color": "#374151",
        "grid.alpha": 0.35
    }
)

# Professional chart color palette
COLORS = {
    "legitimate": "#22C55E",
    "fraud": "#EF4444",
    "primary": "#3B82F6",
    "secondary": "#A78BFA",
    "warning": "#F59E0B"
}

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0B1120;
    color: #F9FAFB;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263247;
}

/* Headings */
h1, h2, h3 {
    color: #F9FAFB !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p, label, .stMarkdown {
    color: #D1D5DB;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #263B57;
    padding: 18px;
    border-radius: 12px;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #9CA3AF !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #60A5FA !important;
    font-weight: 700;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #263247;
    border-radius: 10px;
}

/* Select boxes */
div[data-baseweb="select"] {
    background-color: #172235;
}

/* Buttons */
.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}

/* Dividers */
hr {
    border-color: #263247;
}

/* Info boxes */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")

# =========================================================
# 2. LOAD AND CLEAN DATASET
# =========================================================

DATA_URL = (
    "https://huggingface.co/datasets/"
    "David-Egea/Creditcard-fraud-detection/"
    "resolve/main/creditcard.csv"
)

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        data = pd.read_csv(DATA_PATH)
    else:
        data = pd.read_csv(DATA_URL)

    data = data.drop_duplicates()
    return data

try:
    with st.spinner("Loading transaction dataset..."):
        df = load_data()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()
    
# =========================================================
# 3. SIDEBAR
# =========================================================

st.sidebar.markdown("""
<div style="text-align:center; padding:15px 5px;">
    <h1 style="font-size:28px;">💳</h1>
    <h2 style="font-size:20px; color:#60A5FA;">
        Fraud Analytics
    </h2>
    <p style="font-size:12px; color:#9CA3AF;">
        Credit Card Monitoring Dashboard
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("### NAVIGATION")

page = st.sidebar.radio(
    "Explore Dashboard",
    [
        "Overview",
        "Dataset Insights",
        "Transaction Analysis",
        "Fraud Analysis",
        "Feature Analysis",
        "Model Performance"
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 📁 DATASET")

st.sidebar.metric("Total Records", f"{len(df):,}")
st.sidebar.metric("Total Features", df.shape[1] - 1)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🎯 PROJECT")

st.sidebar.markdown("""
<div style="font-size:13px; color:#9CA3AF; line-height:1.8;">
    <b>Domain:</b> Data Science<br>
    <b>Task:</b> Binary Classification<br>
    <b>Models:</b> 4<br>
    <b>Best F1:</b> 65.52%
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="text-align:center; color:#6B7280; font-size:11px;">
    Built with Python & Streamlit<br>
    Credit Card Fraud Detection
</div>
""", unsafe_allow_html=True)

# =========================================================
# 4. COMMON VARIABLES
# =========================================================

total_transactions = len(df)

legitimate_count = int((df["Class"] == 0).sum())
fraud_count = int((df["Class"] == 1).sum())

fraud_percentage = fraud_count / total_transactions * 100
legitimate_percentage = legitimate_count / total_transactions * 100

average_amount = df["Amount"].mean()
median_amount = df["Amount"].median()

fraud_df = df[df["Class"] == 1]
legitimate_df = df[df["Class"] == 0]

fraud_amount = fraud_df["Amount"].mean()
legitimate_amount = legitimate_df["Amount"].mean()

fraud_features = [
    "V17", "V14", "V12", "V10", "V11", "V4", "V2"
]


# =========================================================
# 5. MAIN HEADER
# =========================================================

st.title("💳 Credit Card Fraud Analytics Dashboard")

st.markdown(
    """
    An interactive exploration of credit card transactions,
    fraud patterns, dataset characteristics and machine
    learning model performance.
    """
)

st.markdown("---")


# =========================================================
# PAGE 1: OVERVIEW
# =========================================================

if page == "Overview":

    st.header("📊 Dataset Overview")

    st.markdown(
        "A high-level summary of the transactions in our dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Transactions",
            value=f"{total_transactions:,}",
            help="Total transactions after duplicate removal"
        )

    with col2:
        st.metric(
            label="Legitimate Transactions",
            value=f"{legitimate_count:,}",
            help="Transactions classified as legitimate in the original dataset"
        )

    with col3:
        st.metric(
            label="Fraudulent Transactions",
            value=f"{fraud_count:,}",
            help="Transactions labelled as fraudulent in the original dataset"
        )

    with col4:
        st.metric(
            label="Fraud Rate",
            value=f"{fraud_percentage:.3f}%",
            help="Percentage of fraudulent transactions"
        )

    st.markdown("---")

    # Class distribution

    st.subheader("Transaction Class Distribution")

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.countplot(
            data=df,
            x="Class",
            hue="Class",
            palette=["#2E8B57", "#DC3545"],
            legend=False,
            ax=ax
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Fraud"])
        ax.set_xlabel("Transaction Type")
        ax.set_ylabel("Number of Transactions")
        ax.set_title("Legitimate vs Fraudulent Transactions")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.bar(
            ["Legitimate", "Fraud"],
            [legitimate_percentage, fraud_percentage],
            color=["#2E8B57", "#DC3545"]
        )

        ax.set_ylabel("Percentage (%)")
        ax.set_title("Transaction Percentage Distribution")

        for i, value in enumerate(
            [legitimate_percentage, fraud_percentage]
        ):
            ax.text(i, value, f"{value:.3f}%", ha="center")

        st.pyplot(fig)
        plt.close(fig)

    st.info(
        f"""
        **Key Observation:** Fraudulent transactions represent only
        {fraud_percentage:.3f}% of the dataset.

        This demonstrates a severe class imbalance problem.
        A model predicting every transaction as legitimate could
        achieve very high accuracy while detecting no fraud.
        """
    )

    st.markdown("---")

    # Summary statistics

    st.subheader("Transaction Amount Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Amount", f"{average_amount:.2f}")
    col2.metric("Median Amount", f"{median_amount:.2f}")
    col3.metric(
        "Maximum Amount",
        f"{df['Amount'].max():.2f}"
    )

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)


# =========================================================
# PAGE 2: DATASET INSIGHTS
# =========================================================

elif page == "Dataset Insights":

    st.header("🔍 Dataset Insights")

    st.markdown(
        """
        Understand the structure, features and data quality
        of the credit card transaction dataset.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", df.shape[1])
    col3.metric(
        "Duplicate Rows Remaining",
        f"{df.duplicated().sum():,}"
    )

    st.markdown("---")

    st.subheader("Feature Description")

    feature_info = pd.DataFrame({
        "Feature": [
            "Time",
            "V1 - V28",
            "Amount",
            "Class"
        ],
        "Description": [
            "Seconds elapsed between this transaction and the first transaction.",
            "28 anonymized features obtained through Principal Component Analysis (PCA).",
            "Transaction amount.",
            "Target variable: 0 = Legitimate, 1 = Fraud."
        ],
        "Type": [
            "Numerical",
            "Numerical",
            "Numerical",
            "Binary"
        ]
    })

    st.dataframe(feature_info, use_container_width=True)

    st.caption(
        "Note: V1–V28 are anonymized PCA components. "
        "Their original underlying feature meanings are not provided."
    )

    st.markdown("---")

    st.subheader("Data Quality Report")

    missing_values = df.isnull().sum()

    quality_df = pd.DataFrame({
        "Feature": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": missing_values.values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(quality_df, use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    col2.metric(
        "Duplicate Rows",
        "0"
    )

    col3.metric(
        "Numerical Features",
        df.select_dtypes(include=np.number).shape[1]
    )

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe().T,
        use_container_width=True
    )


# =========================================================
# PAGE 3: TRANSACTION ANALYSIS
# =========================================================

elif page == "Transaction Analysis":

    st.header("📈 Transaction Analysis")

    st.markdown(
        "Explore transaction amounts and transaction timing."
    )

    st.subheader("Transaction Amount Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        df["Amount"],
        bins=60,
        kde=True,
        color="#3478C8",
        ax=ax
    )

    ax.set_title("Distribution of Transaction Amounts")
    ax.set_xlabel("Transaction Amount")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The distribution helps identify common transaction "
        "amounts and unusually large transactions."
    )

    st.markdown("---")

    st.subheader("Log-Scaled Transaction Amount Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        np.log1p(df["Amount"]),
        bins=60,
        kde=True,
        color="#8E44AD",
        ax=ax
    )

    ax.set_title("Log-Transformed Transaction Amounts")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Transaction Timeline")

    df_time = df.copy()
    df_time["Time_Hours"] = df_time["Time"] / 3600

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        df_time["Time_Hours"],
        bins=48,
        color="#E67E22",
        ax=ax
    )

    ax.set_title("Transaction Distribution Over Time")
    ax.set_xlabel("Elapsed Time (Hours)")
    ax.set_ylabel("Number of Transactions")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Time represents seconds elapsed since the first "
        "transaction in the dataset, not actual clock time."
    )

    st.markdown("---")

    st.subheader("Transaction Amount by Class")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Class",
        y="Amount",
        hue="Class",
        palette=["#2E8B57", "#DC3545"],
        showfliers=False,
        legend=False,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_title("Transaction Amount Comparison")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Transaction Statistics by Class")

    amount_summary = df.groupby("Class")["Amount"].agg(
        ["count", "mean", "median", "min", "max", "std"]
    )

    amount_summary.index = [
        "Legitimate" if x == 0 else "Fraud"
        for x in amount_summary.index
    ]

    st.dataframe(amount_summary, use_container_width=True)


# =========================================================
# PAGE 4: FRAUD ANALYSIS
# =========================================================

elif page == "Fraud Analysis":

    st.header("🚨 Fraud Analysis")

    st.markdown(
        "Explore the differences between legitimate and "
        "fraudulent transactions."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Fraud Amount",
        f"{fraud_amount:.2f}"
    )

    col2.metric(
        "Average Legitimate Amount",
        f"{legitimate_amount:.2f}"
    )

    col3.metric(
        "Fraud Transactions",
        f"{fraud_count:,}"
    )

    st.markdown("---")

    st.subheader("Fraud vs Legitimate Transaction Amounts")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.kdeplot(
        data=legitimate_df,
        x="Amount",
        label="Legitimate",
        fill=True,
        alpha=0.25,
        color="#2E8B57",
        ax=ax
    )

    sns.kdeplot(
        data=fraud_df,
        x="Amount",
        label="Fraud",
        fill=True,
        alpha=0.4,
        color="#DC3545",
        ax=ax
    )

    ax.set_xlim(0, df["Amount"].quantile(0.99))
    ax.set_title("Transaction Amount Distribution by Class")
    ax.set_xlabel("Transaction Amount")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Fraudulent Transactions Over Time")

    fraud_time = fraud_df.copy()
    fraud_time["Time_Hours"] = fraud_time["Time"] / 3600

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        fraud_time["Time_Hours"],
        bins=40,
        color="#DC3545",
        ax=ax
    )

    ax.set_title("Distribution of Fraudulent Transactions Over Time")
    ax.set_xlabel("Elapsed Time (Hours)")
    ax.set_ylabel("Fraud Transactions")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Fraud vs Legitimate Feature Comparison")

    selected_feature = st.selectbox(
        "Select a Feature",
        ["Amount", "Time"] +
        [f"V{i}" for i in range(1, 29)]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="Class",
        y=selected_feature,
        hue="Class",
        palette=["#2E8B57", "#DC3545"],
        showfliers=False,
        legend=False,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_title(
        f"{selected_feature}: Legitimate vs Fraud"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Fraud Feature Statistics")

    st.dataframe(
        df.groupby("Class")[fraud_features].mean().T.rename(
            columns={
                0: "Legitimate Average",
                1: "Fraud Average"
            }
        ),
        use_container_width=True
    )


# =========================================================
# PAGE 5: FEATURE ANALYSIS
# =========================================================

elif page == "Feature Analysis":

    st.header("🧠 Feature Analysis")

    st.markdown(
        """
        Explore relationships between numerical features
        and understand which features show the strongest
        association with fraudulent transactions.
        """
    )

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(16, 12))

    correlation = df.corr()

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        linewidths=0.1,
        ax=ax
    )

    ax.set_title("Feature Correlation Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Features Most Correlated with Fraud")

    target_corr = (
        correlation["Class"]
        .drop("Class")
        .sort_values(key=abs, ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        x=target_corr.values,
        y=target_corr.index,
        hue=target_corr.index,
        palette="coolwarm",
        legend=False,
        ax=ax
    )

    ax.set_title("Top 10 Features Correlated with Class")
    ax.set_xlabel("Correlation with Fraud Class")
    ax.set_ylabel("Feature")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Important Feature Distributions")

    selected_features = st.multiselect(
        "Choose Features",
        [f"V{i}" for i in range(1, 29)],
        default=["V17", "V14", "V12", "V11"]
    )

    if selected_features:

        for feature in selected_features:

            fig, ax = plt.subplots(figsize=(10, 4))

            sns.kdeplot(
                data=legitimate_df,
                x=feature,
                label="Legitimate",
                fill=True,
                alpha=0.25,
                ax=ax
            )

            sns.kdeplot(
                data=fraud_df,
                x=feature,
                label="Fraud",
                fill=True,
                alpha=0.35,
                ax=ax
            )

            ax.set_title(
                f"{feature} Distribution by Transaction Class"
            )

            ax.legend()

            st.pyplot(fig)
            plt.close(fig)

    else:
        st.info("Select at least one feature to display its distribution.")

    st.info(
        """
        **Important:** Correlation does not establish causation.
        PCA features are anonymized mathematical components,
        so their original business meanings cannot be inferred
        directly from their V-names.
        """
    )


# =========================================================
# PAGE 6: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.header("🤖 Machine Learning Model Performance")

    st.markdown(
        """
        Comparison of the four machine learning models
        trained for credit card fraud detection.
        """
    )

    # Previously calculated test-set metrics

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "XGBoost"
        ],

        "Accuracy": [
            0.9737, 0.9659, 0.9986, 0.9959
        ],

        "Precision": [
            0.0530, 0.0396, 0.5547, 0.2676
        ],

        "Recall": [
            0.8737, 0.8316, 0.8000, 0.8421
        ],

        "F1 Score": [
            0.1000, 0.0755, 0.6552, 0.4061
        ],

        "ROC-AUC": [
            0.9619, 0.9309, 0.9771, 0.9751
        ],

        "PR-AUC": [
            0.6769, 0.4719, 0.7800, 0.7870
        ]
    })

    st.subheader("Model Comparison Table")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
            "PR-AUC": "{:.2%}"
        }),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Model Metrics Comparison")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC"
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=results,
        x="Model",
        y=selected_metric,
        hue="Model",
        palette="viridis",
        legend=False,
        ax=ax
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel(selected_metric)
    ax.set_xlabel("Machine Learning Model")
    ax.set_title(f"Model Comparison: {selected_metric}")

    plt.xticks(rotation=15)

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Random Forest Confusion Matrix")

    cm = np.array([
        [56590, 61],
        [19, 76]
    ])

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt=",",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Random Forest Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("True Positives", "76")
    col2.metric("True Negatives", "56,590")
    col3.metric("False Positives", "61")
    col4.metric("False Negatives", "19")

    st.markdown("---")

    st.subheader("Model Evaluation Insights")

    st.success(
        """
        **Random Forest**

        - Highest accuracy: 99.86%
        - Precision: 55.47%
        - Recall: 80.00%
        - F1 Score: 65.52%

        Random Forest currently provides the best F1 score
        among our four models at the default 0.5 threshold.
        """
    )

    st.info(
        """
        **XGBoost**

        XGBoost achieved the highest PR-AUC of 78.70%,
        slightly outperforming Random Forest's 78.00%.

        This indicates strong ranking performance despite
        its lower precision at the default classification threshold.
        """
    )

    st.warning(
        """
        These are the evaluation results from our earlier
        experiments. Threshold and model selection should ideally
        be performed using validation data, with the test set
        reserved for final evaluation.
        """
    )


# =========================================================
# 7. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Credit Card Fraud Detection Dashboard |
        Built with Python, Pandas, Matplotlib,
        Seaborn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
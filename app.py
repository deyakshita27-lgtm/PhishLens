
# ============================================================
# PHISHLENS
# Explainable Machine Learning Framework for Phishing Detection
# Complete Streamlit Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import os

import plotly.express as px
import plotly.graph_objects as go

from urllib.parse import urlparse
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PhishLens | AI Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #38bdf8;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
}

.metric-card {
    background: #172033;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #263449;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #38bdf8;
    font-size: 30px;
    font-weight: bold;
}

.safe-box {
    background: #064e3b;
    border: 1px solid #10b981;
    padding: 20px;
    border-radius: 12px;
}

.danger-box {
    background: #7f1d1d;
    border: 1px solid #ef4444;
    padding: 20px;
    border-radius: 12px;
}

.info-box {
    background: #172033;
    border: 1px solid #334155;
    padding: 16px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD TRAINED MODEL AND DATA
# ============================================================

MODEL_PATH = "phishlens_model.pkl"
FEATURE_PATH = "phishlens_feature_columns.pkl"
DATASET_PATH = "phishlens_synthetic_dataset.csv"
COMPARISON_PATH = "phishlens_model_comparison.csv"
CV_PATH = "phishlens_cross_validation.csv"


@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(FEATURE_PATH, "rb") as file:
        features = pickle.load(file)

    return model, features


@st.cache_data
def load_dataset():

    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)

    return None


@st.cache_data
def load_comparison():

    if os.path.exists(COMPARISON_PATH):
        return pd.read_csv(COMPARISON_PATH)

    return None


@st.cache_data
def load_cv():

    if os.path.exists(CV_PATH):
        return pd.read_csv(CV_PATH)

    return None


try:

    model, feature_columns = load_model()

    model_loaded = True

except Exception as error:

    model_loaded = False
    model = None
    feature_columns = []

    st.error(
        "Model files not found. Place the trained .pkl files "
        "in the same folder as app.py."
    )

    st.stop()


dataset = load_dataset()
comparison = load_comparison()
cv_data = load_cv()


# ============================================================
# 4. FEATURE EXTRACTION
# Must match the original Colab training code
# ============================================================

suspicious_words = [
    "login", "verify", "verification", "secure",
    "update", "account", "confirm", "signin",
    "password", "wallet", "payment", "banking",
    "suspended", "unlock", "recover", "authenticate",
    "support", "free", "bonus", "claim"
]

suspicious_tlds = [
    "xyz", "top", "click", "online", "site",
    "info", "work", "buzz", "live", "tk",
    "ml", "ga", "cf", "gq", "shop"
]

phishing_brands = [
    "paypal", "amazon", "google", "microsoft", "apple",
    "bank", "hdfc", "sbi", "icici", "netflix",
    "instagram", "facebook", "whatsapp", "linkedin",
    "telegram", "github", "flipkart", "phonepe",
    "paytm", "airtel", "coinbase", "binance"
]


def extract_features(url):

    url = str(url).strip()

    parsed = urlparse(
        url if "://" in url else "//" + url
    )

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    full_url = url.lower()

    hostname_parts = (
        hostname.split(".") if hostname else []
    )

    subdomain_count = max(
        len(hostname_parts) - 2, 0
    )

    keyword_count = sum(
        1 for word in suspicious_words
        if word in full_url
    )

    digit_count = sum(
        c.isdigit() for c in full_url
    )

    digit_ratio = (
        digit_count / max(len(full_url), 1)
    )

    special_chars = [
        "@", "-", "_", "=", "?", "%",
        "&", ".", "/", "#", "$"
    ]

    special_count = sum(
        full_url.count(char)
        for char in special_chars
    )

    ip_pattern = (
        r"^(?:\d{1,3}\.){3}\d{1,3}$"
    )

    has_ip = int(
        bool(re.match(ip_pattern, hostname))
    )

    shortener_domains = [
        "bit.ly", "tinyurl.com", "t.co",
        "goo.gl", "ow.ly", "is.gd",
        "buff.ly", "cutt.ly"
    ]

    is_shortener = int(
        any(
            domain in hostname
            for domain in shortener_domains
        )
    )

    tld = (
        hostname.split(".")[-1]
        if hostname else ""
    )

    suspicious_tld = int(
        tld in suspicious_tlds
    )

    hyphen_count = full_url.count("-")

    https = int(
        parsed.scheme.lower() == "https"
    )

    dot_count = hostname.count(".")

    brand_count = sum(
        1 for brand in phishing_brands
        if brand in hostname
    )

    url_length = len(full_url)
    hostname_length = len(hostname)
    path_length = len(path)
    query_length = len(query)

    slash_count = full_url.count("/")

    has_at = int("@" in full_url)

    high_subdomain_count = int(
        subdomain_count >= 3
    )

    http_count = full_url.count("http")

    redirect_indicator = int(
        "redirect" in full_url
        or "return=" in full_url
    )

    repeated_dots = int(
        ".." in full_url
    )

    encoded_chars = full_url.count("%")

    features = {

        "URL_Length": url_length,
        "Hostname_Length": hostname_length,
        "Path_Length": path_length,
        "Query_Length": query_length,
        "Digit_Count": digit_count,
        "Digit_Ratio": digit_ratio,
        "Dot_Count": dot_count,
        "Hyphen_Count": hyphen_count,
        "Special_Char_Count": special_count,
        "Subdomain_Count": subdomain_count,
        "HTTPS": https,
        "Has_IP": has_ip,
        "Has_At": has_at,
        "Suspicious_Keyword_Count": keyword_count,
        "Suspicious_TLD": suspicious_tld,
        "Brand_Count": brand_count,
        "Slash_Count": slash_count,
        "HTTP_Count": http_count,
        "Is_Shortener": is_shortener,
        "High_Subdomain_Count": high_subdomain_count,
        "Redirect_Indicator": redirect_indicator,
        "Repeated_Dots": repeated_dots,
        "Encoded_Char_Count": encoded_chars

    }

    return features


# ============================================================
# 5. EXPLANATION ENGINE
# ============================================================

def explain_url(features):

    explanations = []

    if features["Has_IP"]:
        explanations.append(
            ("IP address used as hostname", "High")
        )

    if features["Has_At"]:
        explanations.append(
            ("Contains @ symbol", "High")
        )

    if features["Suspicious_TLD"]:
        explanations.append(
            ("Uses a potentially suspicious TLD", "Medium")
        )

    if features["Suspicious_Keyword_Count"] >= 2:
        explanations.append(
            ("Multiple security-related keywords", "Medium")
        )

    if features["URL_Length"] > 100:
        explanations.append(
            ("Unusually long URL", "Medium")
        )

    if features["Subdomain_Count"] >= 3:
        explanations.append(
            ("Multiple subdomains detected", "Medium")
        )

    if features["Hyphen_Count"] >= 3:
        explanations.append(
            ("Several hyphens in the URL", "Medium")
        )

    if features["Digit_Ratio"] > 0.25:
        explanations.append(
            ("High proportion of numerical characters", "Medium")
        )

    if features["Is_Shortener"]:
        explanations.append(
            ("URL shortening service detected", "Medium")
        )

    if features["Redirect_Indicator"]:
        explanations.append(
            ("Redirect-related pattern detected", "Medium")
        )

    if features["Repeated_Dots"]:
        explanations.append(
            ("Repeated dots detected", "High")
        )

    if not features["HTTPS"]:
        explanations.append(
            ("URL does not use HTTPS", "Low")
        )

    if not explanations:
        explanations.append(
            ("No predefined suspicious URL patterns detected", "Info")
        )

    return explanations


# ============================================================
# 6. PREDICTION FUNCTION
# ============================================================

def analyse_url(url):

    features = extract_features(url)

    input_df = pd.DataFrame([features])

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = int(
        model.predict(input_df)[0]
    )

    probabilities = model.predict_proba(
        input_df
    )[0]

    # Class 1 represents phishing.
    classes = list(model.classes_)

    phishing_index = classes.index(1)

    phishing_probability = float(
        probabilities[phishing_index]
    )

    result = (
        "PHISHING"
        if prediction == 1
        else "LEGITIMATE"
    )

    return {
        "prediction": result,
        "probability": phishing_probability,
        "features": features,
        "explanations": explain_url(features)
    }


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "# 🛡️ PhishLens"
)

st.sidebar.caption(
    "Explainable AI Security Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(

    "NAVIGATION",

    [
        "Dashboard",
        "URL Scanner",
        "Model Analytics",
        "Dataset Explorer",
        "About Project"
    ]

)

st.sidebar.divider()

st.sidebar.success(
    "ML Model Loaded Successfully"
)

st.sidebar.caption(
    "Machine Learning Powered Detection"
)


# ============================================================
# 8. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">🛡️ PhishLens</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explainable Machine Learning for Phishing URL Detection'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Security Overview")

    if dataset is not None:

        total_urls = len(dataset)

        phishing_urls = int(
            (dataset["Label"] == 1).sum()
        )

        legitimate_urls = int(
            (dataset["Label"] == 0).sum()
        )

    else:

        total_urls = 0
        phishing_urls = 0
        legitimate_urls = 0

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Dataset URLs",
            f"{total_urls:,}"
        )

    with col2:

        st.metric(
            "Phishing Samples",
            f"{phishing_urls:,}"
        )

    with col3:

        st.metric(
            "Legitimate Samples",
            f"{legitimate_urls:,}"
        )

    st.divider()

    st.subheader("Quick URL Analysis")

    quick_url = st.text_input(
        "Enter a website URL",
        placeholder="https://example.com",
        key="dashboard_url"
    )

    if st.button(
        "Analyse Website",
        type="primary",
        key="dashboard_analyse"
    ):

        if quick_url.strip():

            st.session_state["analysed_url"] = quick_url.strip()

            st.session_state["analysis_result"] = analyse_url(
                quick_url.strip()
            )

            st.session_state["analysis_page"] = True

        else:

            st.warning("Please enter a URL.")

    if st.session_state.get("analysis_page", False):

        st.info(
            "Analysis completed. Visit URL Scanner for the full report."
        )

    st.divider()

    st.subheader("How PhishLens Works")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        ### 01. Input

        Enter a website URL for analysis.
        """)

    with col2:
        st.markdown("""
        ### 02. Feature Extraction

        Extract 23 numerical URL characteristics.
        """)

    with col3:
        st.markdown("""
        ### 03. Prediction

        ML model predicts the URL class and probability.
        """)


# ============================================================
# 9. URL SCANNER PAGE
# ============================================================

elif page == "URL Scanner":

    st.title("🔍 URL Security Scanner")

    st.caption(
        "Analyse a URL using the trained machine learning model."
    )

    url = st.text_input(
        "Website URL",
        placeholder="https://example.com"
    )

    analyse_button = st.button(
        "SCAN URL",
        type="primary",
        use_container_width=True
    )

    if analyse_button:

        if not url.strip():

            st.warning("Enter a URL first.")

        else:

            try:

                result = analyse_url(url.strip())

                st.session_state["analysis_result"] = result
                st.session_state["analysed_url"] = url.strip()

            except Exception as error:

                st.error(
                    f"Unable to analyse URL: {error}"
                )

    if "analysis_result" in st.session_state:

        result = st.session_state["analysis_result"]

        st.divider()

        st.subheader("Analysis Result")

        col1, col2 = st.columns(2)

        with col1:

            if result["prediction"] == "PHISHING":

                st.markdown(
                    '<div class="danger-box">'
                    '<h2>⚠️ PHISHING DETECTED</h2>'
                    '<p>The ML model classified this URL as phishing.</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<div class="safe-box">'
                    '<h2>✓ CLASSIFIED AS LEGITIMATE</h2>'
                    '<p>The ML model classified this URL as legitimate.</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

        with col2:

            probability = result["probability"] * 100

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability,
                    title={
                        "text": "Phishing Probability (%)"
                    },
                    number={
                        "suffix": "%"
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100]
                        },
                        "bar": {
                            "color": "#ef4444"
                        },
                        "steps": [
                            {
                                "range": [0, 40],
                                "color": "#166534"
                            },
                            {
                                "range": [40, 70],
                                "color": "#a16207"
                            },
                            {
                                "range": [70, 100],
                                "color": "#7f1d1d"
                            }
                        ]
                    }
                )
            )

            fig.update_layout(
                height=280,
                paper_bgcolor="#0b1120",
                font_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.caption(
            "This percentage is the model's estimated phishing probability, "
            "not a verified security risk score."
        )

        st.divider()

        st.subheader("🔬 Feature Analysis")

        features = result["features"]

        feature_df = pd.DataFrame({

            "Feature": list(features.keys()),

            "Value": list(features.values())

        })

        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("🧠 Why Was This URL Flagged?")

        explanation_data = result["explanations"]

        explanation_df = pd.DataFrame(
            explanation_data,
            columns=["Detected Pattern", "Indicator Level"]
        )

        st.dataframe(
            explanation_df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "These explanations are rule-based indicators. "
            "They are not individual causal explanations of the ML prediction."
        )

        report = pd.DataFrame([{

            "URL": st.session_state["analysed_url"],

            "Prediction": result["prediction"],

            "Phishing_Probability": round(
                result["probability"] * 100, 2
            ),

            "Analysis_Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

        }])

        st.download_button(
            "⬇️ Download Analysis Report",
            data=report.to_csv(index=False),
            file_name="phishlens_analysis.csv",
            mime="text/csv"
        )


# ============================================================
# 10. MODEL ANALYTICS PAGE
# ============================================================

elif page == "Model Analytics":

    st.title("📊 Machine Learning Analytics")

    st.caption(
        "Compare the performance of trained classification algorithms."
    )

    if comparison is not None:

        st.subheader("Model Performance Comparison")

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        available_metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]

        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            available_metrics
        )

        fig = px.bar(
            comparison,
            x="Model",
            y=selected_metric,
            color="Model",
            title=f"Model Comparison - {selected_metric}",
            text_auto=".3f"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            yaxis_range=[0, 1.05]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        best_row = comparison.sort_values(
            "F1 Score",
            ascending=False
        ).iloc[0]

        st.success(
            f"Best model by test F1 score: {best_row['Model']}"
        )

    else:

        st.warning(
            "Model comparison CSV not found."
        )

    st.divider()

    st.subheader("Cross-Validation Results")

    if cv_data is not None:

        st.dataframe(
            cv_data.round(4),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            cv_data,
            x="Model",
            y="Mean_F1",
            error_y="Std_F1",
            title="5-Fold Cross-Validation F1 Scores",
            color="Model"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            yaxis_range=[0, 1.05]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Cross-validation CSV not found."
        )


# ============================================================
# 11. DATASET EXPLORER PAGE
# ============================================================

elif page == "Dataset Explorer":

    st.title("📁 Dataset Explorer")

    if dataset is not None:

        st.write(
            "Explore the synthetic dataset generated for PhishLens."
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            dataset.head(100),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Records",
                len(dataset)
            )

        with col2:

            st.metric(
                "Total Features",
                len(dataset.columns) - 2
            )

        st.divider()

        st.subheader("Class Distribution")

        class_counts = (
            dataset["Label"]
            .map({
                0: "Legitimate",
                1: "Phishing"
            })
            .value_counts()
            .reset_index()
        )

        class_counts.columns = [
            "Class",
            "Count"
        ]

        fig = px.pie(
            class_counts,
            names="Class",
            values="Count",
            hole=0.45,
            title="Legitimate vs Phishing URLs"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        st.subheader("URL Length Distribution")

        if "URL_Length" in dataset.columns:

            fig = px.histogram(
                dataset,
                x="URL_Length",
                color="Label",
                nbins=40,
                title="URL Length Distribution by Class"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "⬇️ Download Dataset",
            data=dataset.to_csv(index=False),
            file_name="phishlens_dataset.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Dataset file not found."
        )


# ============================================================
# 12. ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    st.title("ℹ️ About PhishLens")

    st.markdown("""
    ## Project Overview

    **PhishLens** is an explainable machine learning framework
    developed to identify potentially malicious URLs.

    The project uses URL-based feature extraction and supervised
    machine learning classification.

    ### Project Objectives

    - Identify potentially suspicious URLs.
    - Extract numerical features from URLs.
    - Train and compare multiple ML algorithms.
    - Evaluate model performance.
    - Explain detected URL characteristics.
    - Present results through an interactive dashboard.

    ### Machine Learning Algorithms

    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting
    5. Support Vector Machine

    ### Feature Engineering

    The system extracts 23 numerical features, including:

    - URL length
    - Hostname length
    - Number of subdomains
    - Number of special characters
    - HTTPS usage
    - Suspicious keyword count
    - IP address usage
    - Suspicious TLD
    - Redirect indicators

    ### Technology Stack

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly
    - Streamlit

    ### Dataset Information

    The current training dataset is synthetically generated.
    It is useful for demonstrating the ML pipeline, but does
    not establish real-world phishing detection performance.

    ### Limitations

    - URL-only analysis cannot inspect website content.
    - Synthetic training data may not represent real attacks.
    - A legitimate-looking URL can still be malicious.
    - Model predictions should not be treated as proof of safety.
    """)

    st.divider()

    st.warning(
        "PhishLens is an educational ML prototype. "
        "Do not use its predictions as the sole basis for "
        "deciding whether a website is safe."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b;">
        🛡️ <b>PhishLens</b> |
        Explainable Machine Learning for Phishing Detection
        <br>
        End Semester Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)

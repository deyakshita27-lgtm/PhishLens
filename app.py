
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
import io
import html
import hashlib
import sqlite3
import cv2

import plotly.express as px
import plotly.graph_objects as go

from PIL import Image, ImageOps
from urllib.parse import urlparse
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)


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

.warning-box {
    background: #451a03;
    border: 1px solid #f59e0b;
    padding: 16px;
    border-radius: 10px;
}

.risk-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD TRAINED MODEL AND DATA
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "phishlens_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "phishlens_feature_columns.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "phishlens_synthetic_dataset.csv")
COMPARISON_PATH = os.path.join(BASE_DIR, "phishlens_model_comparison.csv")
CV_PATH = os.path.join(BASE_DIR, "phishlens_cross_validation.csv")
DB_PATH = os.path.join(BASE_DIR, "phishlens_history.db")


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
        "explanations": explain_url(features),
        "risk_assessment": compute_risk_score(url, features),
    }


# ============================================================
# 6B. URL INPUT VALIDATION
# ============================================================

NON_WEB_QR_PREFIXES = (
    "wifi:",
    "begin:vcard",
    "begin:vevent",
    "matmsg:",
    "geo:",
    "mailto:",
    "tel:",
    "sms:",
    "smsto:",
    "javascript:",
    "data:",
    "file:",
    "ftp:",
)


def validate_url_input(raw_text):
    """Validate that user or QR text represents a web URL without opening it."""
    if raw_text is None:
        return False, None, "No URL provided."

    cleaned = str(raw_text).strip()
    if not cleaned:
        return False, None, "URL input cannot be empty."

    if len(cleaned) > 2048:
        return False, None, "URL exceeds maximum supported length (2048 characters)."

    if any(ch.isspace() for ch in cleaned):
        return False, None, "Invalid URL: contains whitespace or line breaks."

    lowered = cleaned.lower()
    if lowered.startswith(NON_WEB_QR_PREFIXES):
        prefix = lowered.split(":", 1)[0]
        return False, None, f"Payload uses unsupported '{prefix}:' format rather than a web URL."

    if "://" in cleaned:
        scheme = cleaned.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            return False, None, f"Unsupported URL scheme '{scheme}'. Only HTTP and HTTPS URLs are supported."
        parsed = urlparse(cleaned)
    else:
        parsed = urlparse("//" + cleaned)

    hostname = parsed.hostname or ""
    if not hostname or len(hostname) > 253:
        return False, None, "Could not extract a valid hostname from the input."

    is_ipv4 = bool(re.match(r"^(?:\d{1,3}\.){3}\d{1,3}$", hostname))
    if is_ipv4:
        octets = [int(part) for part in hostname.split(".")]
        if any(octet > 255 for octet in octets):
            return False, None, "Invalid IPv4 address in URL hostname."
    elif "." not in hostname or hostname.startswith(".") or hostname.endswith("."):
        return False, None, "Input does not appear to be a valid web domain or URL."

    return True, cleaned, None


# ============================================================
# 6C. EXPLAINABLE HEURISTIC RISK SCORE ENGINE (0-100)
# ============================================================

def get_risk_level_meta(score):
    """Map numeric heuristic risk score (0-100) to label and display colors."""
    if score >= 75:
        return "Critical", "#ef4444", "#7f1d1d"
    if score >= 50:
        return "High", "#f97316", "#7c2d12"
    if score >= 25:
        return "Medium", "#eab308", "#713f12"
    return "Low", "#10b981", "#064e3b"


def compute_risk_score(url, features):
    """
    Compute an explainable rule-based heuristic risk score from 0 to 100.
    This score is independent of and distinct from the ML model probability.
    """
    cleaned = str(url).strip()
    lowered = cleaned.lower()
    parsed = urlparse(cleaned if "://" in cleaned else "//" + cleaned)
    hostname = parsed.hostname or ""
    tld = hostname.split(".")[-1] if hostname and "." in hostname else ""

    matched_keywords = [word for word in suspicious_words if word in lowered]

    # Weights across the 9 heuristic indicators sum to 100 max.
    has_ip_pts = 18 if features["Has_IP"] else 0

    kw_count = features["Suspicious_Keyword_Count"]
    if kw_count >= 2:
        keyword_pts = 15
    elif kw_count == 1:
        keyword_pts = 8
    else:
        keyword_pts = 0

    tld_pts = 12 if features["Suspicious_TLD"] else 0

    sub_count = features["Subdomain_Count"]
    if sub_count >= 3:
        subdomain_pts = 10
    elif sub_count == 2:
        subdomain_pts = 5
    else:
        subdomain_pts = 0

    shortener_pts = 12 if features["Is_Shortener"] else 0
    no_https_pts = 10 if not features["HTTPS"] else 0
    has_at_pts = 10 if features["Has_At"] else 0

    url_len = features["URL_Length"]
    if url_len > 100:
        length_pts = 7
    elif url_len > 75:
        length_pts = 4
    else:
        length_pts = 0

    redirect_pts = 6 if features["Redirect_Indicator"] else 0

    breakdown = [
        {
            "indicator": "IP Address in Hostname",
            "triggered": bool(has_ip_pts),
            "status": "Triggered" if has_ip_pts else "Clear",
            "points": has_ip_pts,
            "max_points": 18,
            "explanation": (
                f"Hostname '{hostname}' is a raw IPv4 address instead of a registered domain."
                if has_ip_pts
                else "Uses a domain hostname rather than a raw IP address."
            ),
        },
        {
            "indicator": "Suspicious Keywords",
            "triggered": bool(keyword_pts),
            "status": "Triggered" if keyword_pts else "Clear",
            "points": keyword_pts,
            "max_points": 15,
            "explanation": (
                f"Found {kw_count} sensitive keyword(s): {', '.join(matched_keywords[:6])}."
                if keyword_pts
                else "No common phishing lure keywords detected in URL."
            ),
        },
        {
            "indicator": "Suspicious TLD",
            "triggered": bool(tld_pts),
            "status": "Triggered" if tld_pts else "Clear",
            "points": tld_pts,
            "max_points": 12,
            "explanation": (
                f"Top-level domain '.{tld}' is frequently abused in low-cost phishing domains."
                if tld_pts
                else "Top-level domain is not on the suspicious TLD list."
            ),
        },
        {
            "indicator": "Excessive Subdomains",
            "triggered": bool(subdomain_pts),
            "status": "Triggered" if subdomain_pts else "Clear",
            "points": subdomain_pts,
            "max_points": 10,
            "explanation": (
                f"Detected {sub_count} subdomain levels, which attackers use to mimic trusted brands."
                if subdomain_pts
                else f"Subdomain depth is normal ({sub_count} subdomain(s))."
            ),
        },
        {
            "indicator": "URL Shorteners",
            "triggered": bool(shortener_pts),
            "status": "Triggered" if shortener_pts else "Clear",
            "points": shortener_pts,
            "max_points": 12,
            "explanation": (
                "Domain matches a URL shortening service, masking the final destination."
                if shortener_pts
                else "Not a known URL shortening domain."
            ),
        },
        {
            "indicator": "Missing HTTPS",
            "triggered": bool(no_https_pts),
            "status": "Triggered" if no_https_pts else "Clear",
            "points": no_https_pts,
            "max_points": 10,
            "explanation": (
                "URL does not explicitly use HTTPS encryption/authentication."
                if no_https_pts
                else "Uses HTTPS scheme."
            ),
        },
        {
            "indicator": "@ Symbol in URL",
            "triggered": bool(has_at_pts),
            "status": "Triggered" if has_at_pts else "Clear",
            "points": has_at_pts,
            "max_points": 10,
            "explanation": (
                "Contains '@' symbol, which can obscure the actual target host in userinfo syntax."
                if has_at_pts
                else "No '@' obfuscation symbol present."
            ),
        },
        {
            "indicator": "Excessive URL Length",
            "triggered": bool(length_pts),
            "status": "Triggered" if length_pts else "Clear",
            "points": length_pts,
            "max_points": 7,
            "explanation": (
                f"URL is {url_len} characters long, which can conceal deceptive parameters."
                if length_pts
                else f"URL length ({url_len} characters) is within typical bounds."
            ),
        },
        {
            "indicator": "Redirect Indicators",
            "triggered": bool(redirect_pts),
            "status": "Triggered" if redirect_pts else "Clear",
            "points": redirect_pts,
            "max_points": 6,
            "explanation": (
                "Contains redirect parameter patterns ('redirect' or 'return=')."
                if redirect_pts
                else "No explicit redirect parameter patterns detected."
            ),
        },
    ]

    total_score = min(100, int(sum(item["points"] for item in breakdown)))
    risk_level, risk_color, risk_bg = get_risk_level_meta(total_score)

    triggered_items = [item for item in breakdown if item["triggered"]]
    if triggered_items:
        reasons = "; ".join(
            f"{item['indicator']} (+{item['points']} pts)" for item in triggered_items
        )
        summary = (
            f"This URL triggered {len(triggered_items)} of 9 heuristic risk indicators, "
            f"yielding a heuristic risk score of {total_score}/100 ({risk_level}): {reasons}."
        )
    else:
        summary = (
            "None of the 9 structural heuristic indicators triggered (heuristic risk score: 0/100 - Low). "
            "Always combine heuristic checks with domain verification and the ML model output."
        )

    return {
        "score": total_score,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_bg": risk_bg,
        "triggered_count": len(triggered_items),
        "breakdown": breakdown,
        "summary": summary,
    }


def build_recommendations(result, scan_source="Manual"):
    """Build actionable security recommendations from ML prediction and heuristic risk breakdown."""
    risk = result["risk_assessment"]
    features = result["features"]
    prediction = result["prediction"]
    recs = []

    if prediction == "PHISHING" or risk["score"] >= 50:
        recs.append(
            "Do NOT open this URL, enter login credentials, or submit financial/personal information."
        )
        recs.append(
            "Navigate manually to the official organization website by typing its known address in a browser."
        )
    else:
        recs.append(
            "Verify the exact domain spelling before entering any credentials; URL-only checks cannot inspect live page content."
        )

    if features["Has_IP"]:
        recs.append("Avoid trusting links pointing to raw IP addresses instead of verified domains.")
    if features["Is_Shortener"]:
        recs.append("Treat shortened URLs cautiously until the destination is verified with an offline expander.")
    if not features["HTTPS"]:
        recs.append("Never transmit passwords or sensitive data over unencrypted non-HTTPS URLs.")
    if features["Has_At"]:
        recs.append("Inspect everything after the '@' symbol carefully, as it determines the true host.")
    if features["Redirect_Indicator"]:
        recs.append("Watch for open-redirect parameters that bounce users away from an initial domain.")
    if scan_source == "QR":
        recs.append(
            "For physical or shared QR codes, confirm the sticker or image has not been tampered with before proceeding."
        )

    return recs


# ============================================================
# 6D. QR CODE DECODER (OPENCV)
# ============================================================

def decode_qr_image(image_bytes):
    """
    Decode QR code payload from raw uploaded image bytes using OpenCV.
    Returns (decoded_texts_list, preview_pil_image, error_message).
    """
    if not image_bytes:
        return [], None, "Uploaded file is empty."

    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    except Exception as error:
        return [], None, f"Could not read image file: {error}"

    rgb_array = np.array(pil_image)
    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    detector = cv2.QRCodeDetector()

    def _try_decode(img):
        found = []
        try:
            ok, multi_data, _, _ = detector.detectAndDecodeMulti(img)
            if ok and multi_data:
                found.extend([d.strip() for d in multi_data if d and d.strip()])
        except Exception:
            pass

        if not found:
            data, _, _ = detector.detectAndDecode(img)
            if data and data.strip():
                found.append(data.strip())
        return found

    # Attempt decoding on original, padded, grayscale, thresholded, and upscaled variants.
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    padded_bgr = cv2.copyMakeBorder(
        bgr_image, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=[255, 255, 255]
    )
    padded_gray = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2GRAY)
    _, otsu_thresh = cv2.threshold(padded_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    upscaled = cv2.resize(padded_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    for candidate in (bgr_image, padded_bgr, gray, otsu_thresh, upscaled):
        decoded_list = _try_decode(candidate)
        if decoded_list:
            unique_decoded = list(dict.fromkeys(decoded_list))
            return unique_decoded, pil_image, None

    return [], pil_image, (
        "No readable QR code was detected in this image. "
        "Try a clearer, uncropped image with sufficient contrast and quiet border."
    )


# ============================================================
# 6E. DOWNLOADABLE PDF SECURITY REPORT (REPORTLAB)
# ============================================================

def generate_pdf_report(url, result, scan_timestamp, scan_source="Manual"):
    """Generate a branded PhishLens PDF security report and return raw PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title="PhishLens Security Analysis Report",
        author="PhishLens",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PhishTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.white,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "PhishSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#cbd5e1"),
    )
    section_style = ParagraphStyle(
        "PhishSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PhishBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
    )
    cell_style = ParagraphStyle(
        "PhishCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1e293b"),
        wordWrap="CJK",
    )
    cell_bold_style = ParagraphStyle(
        "PhishCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )
    notice_style = ParagraphStyle(
        "PhishNotice",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )

    risk = result["risk_assessment"]
    ml_prob_pct = result["probability"] * 100.0
    prediction = result["prediction"]
    recommendations = build_recommendations(result, scan_source=scan_source)

    story = []

    # Branded Header Banner
    banner_table = Table(
        [
            [
                Paragraph("PHISHLENS | URL SECURITY REPORT", title_style),
                Paragraph(
                    f"Generated: {html.escape(scan_timestamp)}<br/>Source: {html.escape(scan_source)} Scan",
                    ParagraphStyle(
                        "BannerRight",
                        parent=subtitle_style,
                        alignment=2,
                    ),
                ),
            ],
            [
                Paragraph(
                    "Explainable Machine Learning & Heuristic Phishing Assessment",
                    subtitle_style,
                ),
                "",
            ],
        ],
        colWidths=[4.6 * inch, 2.7 * inch],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("SPAN", (0, 1), (1, 1)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 12))

    # Executive Summary Table
    story.append(Paragraph("Scan Overview", section_style))
    pred_color = "#b91c1c" if prediction == "PHISHING" else "#047857"
    summary_rows = [
        [
            Paragraph("<b>Scanned URL</b>", cell_bold_style),
            Paragraph(html.escape(str(url)), cell_style),
        ],
        [
            Paragraph("<b>Scan Timestamp</b>", cell_bold_style),
            Paragraph(html.escape(scan_timestamp), cell_style),
        ],
        [
            Paragraph("<b>Scan Source</b>", cell_bold_style),
            Paragraph(html.escape(scan_source), cell_style),
        ],
        [
            Paragraph("<b>ML Model Prediction</b>", cell_bold_style),
            Paragraph(
                f"<font color='{pred_color}'><b>{html.escape(prediction)}</b></font>",
                cell_bold_style,
            ),
        ],
        [
            Paragraph("<b>ML Phishing Probability</b>", cell_bold_style),
            Paragraph(
                f"{ml_prob_pct:.2f}% (from trained scikit-learn ML pipeline)",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Heuristic Risk Score</b>", cell_bold_style),
            Paragraph(
                f"{risk['score']} / 100 (Risk Level: <b>{html.escape(risk['risk_level'])}</b>)",
                cell_style,
            ),
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[2.0 * inch, 5.3 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Distinction Notice
    notice_table = Table(
        [
            [
                Paragraph(
                    "<b>Score Distinction Note:</b> The ML Phishing Probability is produced by the "
                    "trained supervised ML model using 23 URL features. The Heuristic Risk Score (0-100) "
                    "is an independent rule-based sum of 9 structural indicators and is NOT the same "
                    "metric as the ML model probability.",
                    notice_style,
                )
            ]
        ],
        colWidths=[7.3 * inch],
    )
    notice_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#93c5fd")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(notice_table)

    # Explanation Summary
    story.append(Paragraph("Risk Assessment Summary", section_style))
    story.append(Paragraph(html.escape(risk["summary"]), body_style))

    # Heuristic Risk Breakdown Table
    story.append(Paragraph("Heuristic Risk Score Breakdown (0-100)", section_style))
    breakdown_rows = [
        [
            Paragraph("<b>Suspicious Indicator</b>", cell_bold_style),
            Paragraph("<b>Status</b>", cell_bold_style),
            Paragraph("<b>Contribution</b>", cell_bold_style),
            Paragraph("<b>Analysis Detail</b>", cell_bold_style),
        ]
    ]
    for item in risk["breakdown"]:
        status_text = (
            "<font color='#b91c1c'><b>Triggered</b></font>"
            if item["triggered"]
            else "<font color='#047857'>Clear</font>"
        )
        breakdown_rows.append(
            [
                Paragraph(html.escape(item["indicator"]), cell_style),
                Paragraph(status_text, cell_style),
                Paragraph(f"{item['points']} / {item['max_points']}", cell_style),
                Paragraph(html.escape(item["explanation"]), cell_style),
            ]
        )

    breakdown_table = Table(
        breakdown_rows,
        colWidths=[1.65 * inch, 0.85 * inch, 0.95 * inch, 3.85 * inch],
        repeatRows=1,
    )
    breakdown_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(breakdown_table)

    # Recommendations
    story.append(Paragraph("Security Recommendations", section_style))
    for idx, rec in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{idx}. {html.escape(rec)}", body_style))
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1")))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "PhishLens Security Report - URL-only ML & heuristic prototype. "
            "Do not treat automated predictions as a sole guarantee of website safety.",
            notice_style,
        )
    )

    def _draw_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(0.6 * inch, 0.35 * inch, "PhishLens | Explainable AI Security Platform")
        canvas.drawRightString(7.9 * inch, 0.35 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# ============================================================
# 6F. SQLITE SCAN HISTORY PERSISTENCE
# ============================================================

def init_db():
    """Initialize SQLite scan_history table if it does not already exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                scan_timestamp TEXT NOT NULL,
                prediction TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                scan_source TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_scan_to_history(
    url,
    scan_timestamp,
    prediction,
    phishing_probability_pct,
    risk_score,
    risk_level,
    scan_source,
):
    """Persist a completed URL or QR scan record into SQLite."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO scan_history (
                url,
                scan_timestamp,
                prediction,
                phishing_probability,
                risk_score,
                risk_level,
                scan_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(url),
                str(scan_timestamp),
                str(prediction),
                round(float(phishing_probability_pct), 2),
                int(risk_score),
                str(risk_level),
                str(scan_source),
            ),
        )
        conn.commit()


def load_scan_history():
    """Fetch all persisted scan records ordered from newest to oldest."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                id AS ID,
                scan_timestamp AS Timestamp,
                scan_source AS Source,
                url AS URL,
                prediction AS Prediction,
                phishing_probability AS "Phishing Probability (%)",
                risk_score AS "Risk Score",
                risk_level AS "Risk Level"
            FROM scan_history
            ORDER BY id DESC
            """,
            conn,
        )
    return df


def clear_scan_history():
    """Delete all stored scan records from SQLite."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM scan_history")
        conn.commit()


init_db()


# ============================================================
# 6G. SHARED ANALYSIS REPORT RENDERER
# ============================================================

def render_analysis_report(url, result, scan_timestamp, scan_source="Manual", key_prefix="url"):
    """Render ML prediction, heuristic risk score breakdown, and PDF/CSV downloads."""
    risk = result["risk_assessment"]
    probability_pct = result["probability"] * 100.0

    st.divider()
    st.subheader("Analysis Result")

    st.markdown("**Scanned URL (displayed safely, never opened automatically):**")
    st.code(url, language="text")
    st.caption(f"Scan Source: {scan_source}  |  Timestamp: {scan_timestamp}")

    col1, col2 = st.columns(2)

    with col1:
        if result["prediction"] == "PHISHING":
            st.markdown(
                '<div class="danger-box">'
                '<h2>⚠️ PHISHING DETECTED</h2>'
                '<p>The ML model classified this URL as phishing.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="safe-box">'
                '<h2>✓ CLASSIFIED AS LEGITIMATE</h2>'
                '<p>The ML model classified this URL as legitimate.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown(
            f'<div style="background:{risk["risk_bg"]}; border:1px solid {risk["risk_color"]}; '
            'padding:20px; border-radius:12px;">'
            f'<h2 style="margin-bottom:4px;">Heuristic Risk Score: {risk["score"]} / 100</h2>'
            f'<p style="margin:0;">Risk Level: '
            f'<span class="risk-badge" style="background:{risk["risk_color"]}; color:#0b1120;">'
            f'{risk["risk_level"].upper()}</span> '
            f'({risk["triggered_count"]} of 9 indicators triggered)</p>'
            '</div>',
            unsafe_allow_html=True,
        )

    gauge_col1, gauge_col2 = st.columns(2)

    with gauge_col1:
        fig_ml = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability_pct,
                title={"text": "ML Phishing Probability (%)"},
                number={"suffix": "%", "valueformat": ".2f"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444"},
                    "steps": [
                        {"range": [0, 40], "color": "#166534"},
                        {"range": [40, 70], "color": "#a16207"},
                        {"range": [70, 100], "color": "#7f1d1d"},
                    ],
                },
            )
        )
        fig_ml.update_layout(
            height=260,
            paper_bgcolor="#0b1120",
            font_color="white",
        )
        st.plotly_chart(fig_ml, use_container_width=True, key=f"{key_prefix}_ml_gauge")

    with gauge_col2:
        fig_risk = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk["score"],
                title={"text": "Heuristic Risk Score (0-100)"},
                number={"suffix": " / 100"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": risk["risk_color"]},
                    "steps": [
                        {"range": [0, 25], "color": "#064e3b"},
                        {"range": [25, 50], "color": "#713f12"},
                        {"range": [50, 75], "color": "#7c2d12"},
                        {"range": [75, 100], "color": "#7f1d1d"},
                    ],
                },
            )
        )
        fig_risk.update_layout(
            height=260,
            paper_bgcolor="#0b1120",
            font_color="white",
        )
        st.plotly_chart(fig_risk, use_container_width=True, key=f"{key_prefix}_risk_gauge")

    st.info(
        "**Important Distinction:** **ML Phishing Probability** is the trained machine learning model's "
        "estimated class probability from 23 URL features. **Heuristic Risk Score (0–100)** is a separate, "
        "rule-based sum of 9 structural URL indicators — they are independent metrics and not the same value."
    )

    st.divider()
    st.subheader("📊 Explainable Risk Score Breakdown (0–100)")
    st.write(risk["summary"])

    breakdown_df = pd.DataFrame(
        [
            {
                "Suspicious Indicator": item["indicator"],
                "Status": item["status"],
                "Points Contributed": item["points"],
                "Max Weight": item["max_points"],
                "Explanation": item["explanation"],
            }
            for item in risk["breakdown"]
        ]
    )

    st.dataframe(
        breakdown_df,
        use_container_width=True,
        hide_index=True,
    )

    fig_breakdown = px.bar(
        breakdown_df,
        x="Points Contributed",
        y="Suspicious Indicator",
        orientation="h",
        color="Status",
        color_discrete_map={"Triggered": "#ef4444", "Clear": "#334155"},
        title="Heuristic Score Contribution by Indicator",
        text="Points Contributed",
    )
    fig_breakdown.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        yaxis={"categoryorder": "total ascending"},
        xaxis_range=[0, 20],
        height=360,
    )
    st.plotly_chart(fig_breakdown, use_container_width=True, key=f"{key_prefix}_breakdown_chart")

    st.divider()
    st.subheader("🔬 Feature Analysis")

    features = result["features"]
    feature_df = pd.DataFrame(
        {
            "Feature": list(features.keys()),
            "Value": list(features.values()),
        }
    )
    st.dataframe(feature_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🧠 Why Was This URL Flagged?")

    explanation_df = pd.DataFrame(
        result["explanations"],
        columns=["Detected Pattern", "Indicator Level"],
    )
    st.dataframe(explanation_df, use_container_width=True, hide_index=True)
    st.caption(
        "These rule-based indicators complement the ML prediction and are not individual causal SHAP/LIME weights."
    )

    st.divider()
    st.subheader("🛡️ Security Recommendations")
    for rec in build_recommendations(result, scan_source=scan_source):
        st.markdown(f"- {rec}")

    st.divider()
    st.subheader("📄 Export Security Report")

    pdf_bytes = generate_pdf_report(
        url=url,
        result=result,
        scan_timestamp=scan_timestamp,
        scan_source=scan_source,
    )
    file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = pd.DataFrame(
        [
            {
                "URL": url,
                "Scan_Source": scan_source,
                "Prediction": result["prediction"],
                "Phishing_Probability": round(probability_pct, 2),
                "Heuristic_Risk_Score": risk["score"],
                "Risk_Level": risk["risk_level"],
                "Analysis_Date": scan_timestamp,
            }
        ]
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "⬇️ Download PDF Security Report",
            data=pdf_bytes,
            file_name=f"phishlens_security_report_{file_stamp}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_download_pdf",
        )
    with dl_col2:
        st.download_button(
            "⬇️ Download CSV Analysis Report",
            data=report.to_csv(index=False),
            file_name=f"phishlens_analysis_{file_stamp}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_download_csv",
        )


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
        "QR Code Scanner",
        "Scan History & Analytics",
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

        is_valid, cleaned_url, err_msg = validate_url_input(quick_url)

        if not is_valid:

            st.warning(err_msg)

        else:

            try:

                scan_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                quick_result = analyse_url(cleaned_url)

                save_scan_to_history(
                    url=cleaned_url,
                    scan_timestamp=scan_ts,
                    prediction=quick_result["prediction"],
                    phishing_probability_pct=quick_result["probability"] * 100.0,
                    risk_score=quick_result["risk_assessment"]["score"],
                    risk_level=quick_result["risk_assessment"]["risk_level"],
                    scan_source="Manual",
                )

                st.session_state["analysed_url"] = cleaned_url
                st.session_state["analysis_result"] = quick_result
                st.session_state["analysis_timestamp"] = scan_ts
                st.session_state["analysis_source"] = "Manual"
                st.session_state["analysis_page"] = True

            except Exception as error:

                st.error(f"Unable to analyse URL: {error}")

    if st.session_state.get("analysis_page", False):

        st.info(
            "Analysis completed and saved to Scan History. Visit URL Scanner for the full report."
        )

    st.divider()

    st.subheader("How PhishLens Works")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        ### 01. Input

        Enter a website URL or upload a QR code image.
        """)

    with col2:
        st.markdown("""
        ### 02. Feature Extraction

        Extract 23 numerical URL characteristics and 9 heuristic indicators.
        """)

    with col3:
        st.markdown("""
        ### 03. Prediction & Report

        ML model predicts class & probability; export a PDF security report.
        """)


# ============================================================
# 9. URL SCANNER PAGE
# ============================================================

elif page == "URL Scanner":

    st.title("🔍 URL Security Scanner")

    st.caption(
        "Analyse a URL using the trained machine learning model and explainable heuristic risk scoring."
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

        is_valid, cleaned_url, err_msg = validate_url_input(url)

        if not is_valid:

            st.warning(err_msg)

        else:

            try:

                scan_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result = analyse_url(cleaned_url)

                save_scan_to_history(
                    url=cleaned_url,
                    scan_timestamp=scan_ts,
                    prediction=result["prediction"],
                    phishing_probability_pct=result["probability"] * 100.0,
                    risk_score=result["risk_assessment"]["score"],
                    risk_level=result["risk_assessment"]["risk_level"],
                    scan_source="Manual",
                )

                st.session_state["analysis_result"] = result
                st.session_state["analysed_url"] = cleaned_url
                st.session_state["analysis_timestamp"] = scan_ts
                st.session_state["analysis_source"] = "Manual"

            except Exception as error:

                st.error(
                    f"Unable to analyse URL: {error}"
                )

    if "analysis_result" in st.session_state:

        render_analysis_report(
            url=st.session_state["analysed_url"],
            result=st.session_state["analysis_result"],
            scan_timestamp=st.session_state.get(
                "analysis_timestamp",
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
            scan_source=st.session_state.get("analysis_source", "Manual"),
            key_prefix="manual",
        )


# ============================================================
# 9B. QR CODE SCANNER PAGE
# ============================================================

elif page == "QR Code Scanner":

    st.title("📷 QR Code Phishing Scanner")

    st.caption(
        "Upload a QR code image (PNG, JPG, JPEG) to safely decode its URL and run it through "
        "PhishLens's ML phishing detection pipeline."
    )

    st.info(
        "Safety Guarantee: Uploaded QR images are decoded locally using OpenCV. "
        "Extracted URLs are displayed as plain text and are NEVER opened or fetched automatically."
    )

    uploaded_qr = st.file_uploader(
        "Upload QR Code Image",
        type=["png", "jpg", "jpeg"],
        help="Supported formats: PNG, JPG, JPEG",
        key="qr_uploader",
    )

    if uploaded_qr is not None:

        image_bytes = uploaded_qr.getvalue()
        file_hash = hashlib.sha256(image_bytes).hexdigest()

        decoded_payloads, preview_image, decode_error = decode_qr_image(image_bytes)

        qr_col1, qr_col2 = st.columns([1, 2])

        with qr_col1:
            if preview_image is not None:
                st.image(preview_image, caption="Uploaded QR Image", width=260)

        with qr_col2:
            if decode_error:
                st.error(decode_error)
            else:
                st.success(
                    f"QR code decoded successfully ({len(decoded_payloads)} payload(s) found)."
                )

                if len(decoded_payloads) > 1:
                    selected_payload = st.selectbox(
                        "Multiple QR payloads detected. Select one to analyse:",
                        decoded_payloads,
                        key="qr_payload_select",
                    )
                else:
                    selected_payload = decoded_payloads[0]

                st.markdown("**Decoded QR Payload (non-clickable):**")
                st.code(selected_payload, language="text")

                is_valid, cleaned_url, validation_err = validate_url_input(selected_payload)

                if not is_valid:
                    st.warning(
                        f"The decoded QR payload is not a valid HTTP/HTTPS web URL: {validation_err}"
                    )
                else:
                    scan_token = f"{file_hash}:{cleaned_url}"

                    if st.session_state.get("qr_scan_token") != scan_token:
                        try:
                            qr_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            qr_result = analyse_url(cleaned_url)

                            save_scan_to_history(
                                url=cleaned_url,
                                scan_timestamp=qr_ts,
                                prediction=qr_result["prediction"],
                                phishing_probability_pct=qr_result["probability"] * 100.0,
                                risk_score=qr_result["risk_assessment"]["score"],
                                risk_level=qr_result["risk_assessment"]["risk_level"],
                                scan_source="QR",
                            )

                            st.session_state["qr_scan_token"] = scan_token
                            st.session_state["qr_analysed_url"] = cleaned_url
                            st.session_state["qr_analysis_result"] = qr_result
                            st.session_state["qr_analysis_timestamp"] = qr_ts
                        except Exception as error:
                            st.error(f"Unable to analyse extracted QR URL: {error}")

        if (
            not decode_error
            and "qr_analysis_result" in st.session_state
            and st.session_state.get("qr_scan_token", "").startswith(file_hash + ":")
        ):
            qr_result = st.session_state["qr_analysis_result"]
            qr_url = st.session_state["qr_analysed_url"]
            qr_ts = st.session_state["qr_analysis_timestamp"]

            render_analysis_report(
                url=qr_url,
                result=qr_result,
                scan_timestamp=qr_ts,
                scan_source="QR",
                key_prefix="qr",
            )


# ============================================================
# 9C. SCAN HISTORY AND ANALYTICS PAGE
# ============================================================

elif page == "Scan History & Analytics":

    st.title("🗂️ Scan History & Security Analytics")

    st.caption(
        "Persistent SQLite log of all manual and QR code URL scans with detection analytics."
    )

    history_df = load_scan_history()

    if history_df.empty:
        st.info(
            "No scans have been recorded yet. Run a scan in URL Scanner, QR Code Scanner, "
            "or Dashboard to populate scan history."
        )
    else:
        total_scans = len(history_df)
        phishing_count = int((history_df["Prediction"] == "PHISHING").sum())
        legitimate_count = int((history_df["Prediction"] == "LEGITIMATE").sum())
        avg_risk_score = float(history_df["Risk Score"].mean())

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Scans", f"{total_scans:,}")
        with m2:
            st.metric("Phishing Detections", f"{phishing_count:,}")
        with m3:
            st.metric("Legitimate Detections", f"{legitimate_count:,}")
        with m4:
            st.metric("Avg Heuristic Risk", f"{avg_risk_score:.1f} / 100")

        st.divider()

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            pred_counts = (
                history_df["Prediction"]
                .value_counts()
                .reindex(["PHISHING", "LEGITIMATE"], fill_value=0)
                .reset_index()
            )
            pred_counts.columns = ["Prediction", "Count"]

            fig_pred = px.pie(
                pred_counts,
                names="Prediction",
                values="Count",
                hole=0.48,
                color="Prediction",
                color_discrete_map={"PHISHING": "#ef4444", "LEGITIMATE": "#10b981"},
                title="Phishing vs Legitimate Detections",
            )
            fig_pred.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
            )
            st.plotly_chart(fig_pred, use_container_width=True)

        with chart_col2:
            risk_order = ["Low", "Medium", "High", "Critical"]
            risk_counts = (
                history_df["Risk Level"]
                .value_counts()
                .reindex(risk_order, fill_value=0)
                .reset_index()
            )
            risk_counts.columns = ["Risk Level", "Count"]

            fig_risk_dist = px.bar(
                risk_counts,
                x="Risk Level",
                y="Count",
                color="Risk Level",
                color_discrete_map={
                    "Low": "#10b981",
                    "Medium": "#eab308",
                    "High": "#f97316",
                    "Critical": "#ef4444",
                },
                title="Heuristic Risk Level Distribution",
                text_auto=True,
            )
            fig_risk_dist.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                showlegend=False,
            )
            st.plotly_chart(fig_risk_dist, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            fig_score_hist = px.histogram(
                history_df,
                x="Risk Score",
                color="Prediction",
                nbins=10,
                range_x=[0, 100],
                color_discrete_map={"PHISHING": "#ef4444", "LEGITIMATE": "#10b981"},
                title="Heuristic Risk Score Distribution (0–100)",
            )
            fig_score_hist.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
            )
            st.plotly_chart(fig_score_hist, use_container_width=True)

        with chart_col4:
            source_counts = (
                history_df.groupby(["Source", "Prediction"])
                .size()
                .reset_index(name="Count")
            )
            fig_source = px.bar(
                source_counts,
                x="Source",
                y="Count",
                color="Prediction",
                barmode="group",
                color_discrete_map={"PHISHING": "#ef4444", "LEGITIMATE": "#10b981"},
                title="Detections by Scan Source (Manual vs QR)",
                text_auto=True,
            )
            fig_source.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
            )
            st.plotly_chart(fig_source, use_container_width=True)

        st.divider()
        st.subheader("Scan History Log")

        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search_query = st.text_input(
                "Filter by URL",
                placeholder="Search scanned URLs...",
                key="history_search",
            )
        with f2:
            pred_filter = st.selectbox(
                "Prediction",
                ["All", "PHISHING", "LEGITIMATE"],
                key="history_pred_filter",
            )
        with f3:
            source_filter = st.selectbox(
                "Source",
                ["All", "Manual", "QR"],
                key="history_source_filter",
            )

        filtered_df = history_df.copy()
        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["URL"].str.contains(search_query.strip(), case=False, na=False)
            ]
        if pred_filter != "All":
            filtered_df = filtered_df[filtered_df["Prediction"] == pred_filter]
        if source_filter != "All":
            filtered_df = filtered_df[filtered_df["Source"] == source_filter]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("Manage Scan History")

        if not st.session_state.get("confirm_clear_history", False):
            if st.button("🗑️ Clear Scan History", key="request_clear_history"):
                st.session_state["confirm_clear_history"] = True
                st.rerun()
        else:
            st.warning(
                f"Are you sure you want to permanently delete all {total_scans} scan record(s)? "
                "This action cannot be undone."
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "✅ Yes, Clear All Scan History",
                    type="primary",
                    key="confirm_clear_history_btn",
                ):
                    clear_scan_history()
                    st.session_state["confirm_clear_history"] = False
                    st.success("Scan history cleared.")
                    st.rerun()
            with c2:
                if st.button("Cancel", key="cancel_clear_history_btn"):
                    st.session_state["confirm_clear_history"] = False
                    st.rerun()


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

    - Identify potentially suspicious URLs (manual input and QR codes).
    - Extract numerical features from URLs.
    - Train and compare multiple ML algorithms.
    - Evaluate model performance.
    - Explain detected URL characteristics and compute a 0–100 heuristic risk breakdown.
    - Export downloadable PDF security reports.
    - Persist scan history and analytics in SQLite.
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
    - OpenCV & Pillow (QR Code Decoding)
    - ReportLab (PDF Security Reports)
    - SQLite (Scan History Persistence)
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

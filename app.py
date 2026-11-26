import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("model/spam_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="wide"
)

# Store prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom styling
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #101827;
    color: #FFFFFF;
}

/* Main headings */
h1, h2, h3 {
    color: #38BDF8 !important;
    font-weight: bold !important;
}

/* Paragraphs and labels */
p, label, span, div {
    color: #F1F5F9;
}

/* Input box */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border: 2px solid #38BDF8 !important;
    border-radius: 10px;
}

/* Buttons */
.stButton button {
    background-color: #0284C7;
    color: white !important;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-weight: bold;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #FFFFFF !important;
}

/* Divider */
hr {
    border-color: #38BDF8;
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("📧 Email Spam Detection System")
st.write("### AI-Powered Email Classification Dashboard")
st.write("Detect whether an email is Spam or Genuine using Machine Learning.")

st.divider()

# Dashboard metrics
total = len(st.session_state.history)
spam_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "Spam"
)
genuine_count = total - spam_count

col1, col2, col3, col4 = st.columns(4)

col1.metric("Model Accuracy", "95.29%")
col2.metric("Emails Checked", total)
col3.metric("Spam Detected", spam_count)
col4.metric("Genuine Emails", genuine_count)

st.divider()

# Email input
st.subheader("🔍 Check Your Email")

email_text = st.text_area(
    "Enter your email message:",
    height=200,
    placeholder="Paste your email message here..."
)

if st.button("Check Email", use_container_width=True):

    if email_text.strip() == "":
        st.warning("Please enter an email message!")

    else:
        prediction = model.predict([email_text])[0]
        probabilities = model.predict_proba([email_text])[0]

        confidence = max(probabilities) * 100

        if prediction == 1:
            result = "Spam"
            st.error("🚨 SPAM EMAIL DETECTED!")
            st.write("This email has been classified as Spam.")

        else:
            result = "Genuine"
            st.success("✅ THIS IS A GENUINE EMAIL!")
            st.write("This email has been classified as Genuine.")

        st.metric(
            "Model Estimated Probability",
            f"{confidence:.2f}%"
        )

        # Save prediction
        st.session_state.history.append({
            "Email": email_text[:100],
            "Prediction": result,
            "Probability": f"{confidence:.2f}%"
        })

st.divider()

# Prediction history
st.subheader("📋 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No emails checked yet. Your prediction history will appear here.")

st.divider()

st.caption(
    "Email Spam Detection using Machine Learning | "
    "TF-IDF + Complement Naive Bayes"
)
"""Streamlit web application for the Email Spam Detection System."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

from src.predict import DEFAULT_MODELS_DIR, load_all_artifacts, predict_email


BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = DEFAULT_MODELS_DIR / "evaluation"

SAMPLE_EMAILS: Dict[str, Dict[str, str]] = {
    "Phishing / Account Alert (Spam)": {
        "category": "Spam",
        "text": (
            "Subject: URGENT: Your Bank Account Has Been Suspended!\n\n"
            "Dear Customer,\n"
            "We detected unauthorized sign-in attempts on your account. "
            "Verify your identity immediately within 24 hours or your account will be "
            "permanently locked. Click here: http://secure-verify-login.example.com/update"
        ),
    },
    "Prize / Cash Offer (Spam)": {
        "category": "Spam",
        "text": (
            "Subject: CONGRATULATIONS! You Won a $1,000,000 Cash Prize!!!\n\n"
            "Claim your FREE reward now! Limited time offer — send your full name, "
            "phone number, and bank details or visit www.claim-free-prize-now.example.org "
            "before midnight to receive your instant payout!"
        ),
    },
    "Project Meeting Update (Not Spam)": {
        "category": "Not Spam",
        "text": (
            "Subject: Q4 Sprint Review & Tomorrow's Agenda\n\n"
            "Hi team,\n"
            "Just a reminder that our sprint review starts tomorrow at 10:00 AM in Conference Room B. "
            "Please share your updated status slides before 9:00 AM so we can finalize the deck. "
            "Thanks, Sarah"
        ),
    },
    "Order Confirmation (Not Spam)": {
        "category": "Not Spam",
        "text": (
            "Subject: Your order #48219 has shipped\n\n"
            "Hello,\n"
            "Thank you for your purchase. Your package containing 2 items has shipped and is "
            "expected to arrive by Thursday. You can review your invoice in your account portal "
            "anytime. Let our support team know if you have any questions."
        ),
    },
}


def _inject_styles() -> None:
    """Apply clean custom styling for prediction cards and layout polish."""
    st.markdown(
        """
        <style>
        .result-card {
            padding: 1.25rem 1.4rem;
            border-radius: 12px;
            border: 1px solid transparent;
            margin: 0.75rem 0 1rem 0;
        }
        .result-spam {
            background-color: rgba(220, 38, 38, 0.10);
            border-color: rgba(220, 38, 38, 0.45);
        }
        .result-ham {
            background-color: rgba(16, 185, 129, 0.10);
            border-color: rgba(16, 185, 129, 0.45);
        }
        .result-badge {
            display: inline-block;
            font-size: 0.80rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .badge-spam {
            background-color: #dc2626;
            color: #ffffff;
        }
        .badge-ham {
            background-color: #059669;
            color: #ffffff;
        }
        .result-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0.1rem 0 0.3rem 0;
        }
        .result-subtitle {
            font-size: 0.95rem;
            opacity: 0.9;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained models and TF-IDF vectorizer...")
def get_cached_artifacts() -> Tuple[Any, Dict[str, Any]]:
    """Load and cache the saved TF-IDF vectorizer and trained models across reruns."""
    return load_all_artifacts(models_dir=DEFAULT_MODELS_DIR)


@st.cache_data(show_spinner=False)
def load_evaluation_artifacts() -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Load saved evaluation comparison table and metrics JSON if available."""
    comparison_df: Optional[pd.DataFrame] = None
    metrics_json: Optional[Dict[str, Any]] = None

    csv_path = EVAL_DIR / "model_comparison.csv"
    json_path = EVAL_DIR / "evaluation_metrics.json"

    if csv_path.exists():
        comparison_df = pd.read_csv(csv_path)
    if json_path.exists():
        metrics_json = json.loads(json_path.read_text(encoding="utf-8"))

    return comparison_df, metrics_json


def _set_sample_email(text: str) -> None:
    """Populate the email text area via Streamlit session state."""
    st.session_state["email_input"] = text


def _clear_email() -> None:
    """Clear the email text area via Streamlit session state."""
    st.session_state["email_input"] = ""


def _render_prediction_result(result: Dict[str, Any]) -> None:
    """Display a visually distinct prediction card and probability breakdown."""
    is_spam = result["label"] == 1
    card_cls = "result-spam" if is_spam else "result-ham"
    badge_cls = "badge-spam" if is_spam else "badge-ham"
    badge_text = "Spam Detected" if is_spam else "Legitimate Email"
    headline = "Prediction: Spam" if is_spam else "Prediction: Not Spam"
    guidance = (
        "This message exhibits patterns commonly associated with spam or phishing."
        if is_spam
        else "This message appears consistent with legitimate (ham) email."
    )

    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <span class="result-badge {badge_cls}">{badge_text}</span>
            <div class="result-title">{headline}</div>
            <p class="result-subtitle">Model used: <strong>{result['model_name']}</strong> — {guidance}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    spam_prob = result.get("spam_probability")
    ham_prob = result.get("ham_probability")
    confidence = result.get("confidence")

    if confidence is not None and spam_prob is not None and ham_prob is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Prediction Confidence", f"{confidence * 100:.2f}%")
        col2.metric("Spam Probability", f"{spam_prob * 100:.2f}%")
        col3.metric("Not Spam Probability", f"{ham_prob * 100:.2f}%")

        st.caption("Class Probability Distribution")
        st.progress(min(max(spam_prob, 0.0), 1.0), text=f"Spam likelihood: {spam_prob * 100:.2f}%")
    else:
        st.info("Probability estimates are not exposed by the selected classifier.")

    with st.expander("View Preprocessed Tokens Used for Vectorization"):
        cleaned = result.get("cleaned_text", "")
        if cleaned:
            st.code(cleaned, language="text")
        else:
            st.caption("No remaining tokens after removing HTML tags, URLs, punctuation, and stopwords.")


def _render_classifier_tab(vectorizer: Any, models: Dict[str, Any]) -> None:
    """Render the live email classification and sample email testing interface."""
    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""

    left_col, right_col = st.columns([2, 1], gap="large")

    with right_col:
        st.subheader("Sample Email Testing")
        st.caption("Load an example email to test how both models respond:")
        for label, sample in SAMPLE_EMAILS.items():
            st.button(
                label,
                key=f"sample_{label}",
                on_click=_set_sample_email,
                args=(sample["text"],),
                width="stretch",
            )

        st.button(
            "Clear Email Input",
            key="clear_email_btn",
            on_click=_clear_email,
            width="stretch",
        )

    with left_col:
        st.subheader("Classify an Email")
        model_choice = st.selectbox(
            "Select Classification Model",
            options=["Naive Bayes", "MLP"],
            help="Choose between Multinomial Naive Bayes and the 2-hidden-layer Multi-Layer Perceptron (MLP).",
        )

        email_text = st.text_area(
            "Paste Email Subject and Body",
            key="email_input",
            height=240,
            placeholder="Paste an email message here (subject, body, links, HTML, etc.)...",
        )

        predict_clicked = st.button(
            "Predict",
            key="predict_btn",
            type="primary",
            width="stretch",
        )

        if predict_clicked:
            if not email_text or not email_text.strip():
                st.warning("Please enter or paste email text before clicking Predict.")
            else:
                try:
                    result = predict_email(
                        text=email_text,
                        model_name=model_choice,
                        vectorizer=vectorizer,
                        model=models[model_choice],
                    )
                    _render_prediction_result(result)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")


def _render_evaluation_tab() -> None:
    """Render model performance comparison table, metric bar chart, and confusion matrices."""
    st.subheader("Model Performance Comparison")

    comparison_df, metrics_json = load_evaluation_artifacts()
    bar_chart_path = EVAL_DIR / "metrics_comparison.png"
    cm_nb_path = EVAL_DIR / "confusion_matrix_naive_bayes.png"
    cm_mlp_path = EVAL_DIR / "confusion_matrix_mlp.png"

    if comparison_df is None:
        st.warning(
            "Saved evaluation results were not found in `models/evaluation/`. "
            "Run `python src/evaluate.py` to generate test-set metrics and visualizations."
        )
        return

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
    )

    if bar_chart_path.exists():
        st.subheader("Evaluation Metrics Comparison")
        st.image(
            str(bar_chart_path),
            caption="Accuracy, Precision, Recall, and F1-Score on the 20% holdout test split.",
            width="stretch",
        )

    st.subheader("Confusion Matrices")
    cm_col1, cm_col2 = st.columns(2, gap="medium")
    with cm_col1:
        if cm_nb_path.exists():
            st.image(
                str(cm_nb_path),
                caption="Multinomial Naive Bayes Confusion Matrix",
                width="stretch",
            )
        else:
            st.info("Naive Bayes confusion matrix image not found.")

    with cm_col2:
        if cm_mlp_path.exists():
            st.image(
                str(cm_mlp_path),
                caption="Multi-Layer Perceptron (MLP) Confusion Matrix",
                width="stretch",
            )
        else:
            st.info("MLP confusion matrix image not found.")

    if metrics_json:
        with st.expander("Error Analysis (False Positives vs. False Negatives) & Model Notes"):
            if "error_analysis" in metrics_json:
                st.text(metrics_json["error_analysis"])
            if "model_comparison_analysis" in metrics_json:
                st.markdown("---")
                st.text(metrics_json["model_comparison_analysis"])


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.set_page_config(
        page_title="Email Spam Detection System",
        page_icon="📧",
        layout="wide",
    )
    _inject_styles()

    st.title("Email Spam Detection System")
    st.markdown(
        "Classify emails as **Spam** or **Not Spam** using NLTK text preprocessing, "
        "TF-IDF feature extraction, and pre-trained **Multinomial Naive Bayes** and "
        "**Multi-Layer Perceptron (MLP)** classifiers."
    )

    with st.sidebar:
        st.header("System Overview")
        st.markdown(
            "- **Datasets:** SpamAssassin + Enron-Spam Corpora\n"
            "- **Split:** 80% Train / 20% Test\n"
            "- **Features:** TF-IDF (8,000 n-grams)\n"
            "- **Models:** Multinomial NB & MLP (ReLU + Adam)"
        )
        st.divider()
        st.caption("Models and TF-IDF vectorizer are loaded once from `models/` and cached in memory.")

    try:
        vectorizer, models = get_cached_artifacts()
    except (FileNotFoundError, RuntimeError, Exception) as exc:
        st.error(
            f"Unable to load trained model artifacts: {exc}\n\n"
            "Please run `python src/train.py` (and `python src/evaluate.py` for charts) "
            "before launching the dashboard."
        )
        return

    tab_classify, tab_evaluate = st.tabs(
        ["Email Classifier", "Model Comparison & Confusion Matrices"]
    )

    with tab_classify:
        _render_classifier_tab(vectorizer=vectorizer, models=models)

    with tab_evaluate:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()

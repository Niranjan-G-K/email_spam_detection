"""Inference utilities for classifying emails using saved TF-IDF and ML models."""

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import joblib

try:
    from src.preprocessing import clean_text, get_english_stopwords
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import clean_text, get_english_stopwords


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"

MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "naive bayes": ("Naive Bayes", "naive_bayes_model.joblib"),
    "multinomial naive bayes": ("Naive Bayes", "naive_bayes_model.joblib"),
    "naive_bayes": ("Naive Bayes", "naive_bayes_model.joblib"),
    "mlp": ("MLP", "mlp_model.joblib"),
    "multi-layer perceptron (mlp)": ("MLP", "mlp_model.joblib"),
}


def resolve_model_spec(model_name: str) -> Tuple[str, str]:
    """Map a model identifier or display label to its canonical name and filename."""
    key = model_name.strip().lower()
    if key not in MODEL_REGISTRY:
        supported = ["Naive Bayes", "MLP"]
        raise ValueError(f"Unsupported model '{model_name}'. Choose one of: {supported}.")
    return MODEL_REGISTRY[key]


def load_all_artifacts(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Tuple[Any, Dict[str, Any]]:
    """Load the saved TF-IDF vectorizer and all trained models from disk."""
    models_dir = Path(models_dir)
    vectorizer_path = models_dir / VECTORIZER_FILENAME

    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer file not found at '{vectorizer_path}'. "
            "Run 'python src/train.py' first to generate model artifacts."
        )

    try:
        vectorizer = joblib.load(vectorizer_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load TF-IDF vectorizer from '{vectorizer_path}': {exc}") from exc

    models: Dict[str, Any] = {}
    for canonical_name, filename in (
        ("Naive Bayes", "naive_bayes_model.joblib"),
        ("MLP", "mlp_model.joblib"),
    ):
        model_path = models_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained {canonical_name} model file not found at '{model_path}'. "
                "Run 'python src/train.py' first to generate model artifacts."
            )
        try:
            models[canonical_name] = joblib.load(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {canonical_name} model from '{model_path}': {exc}"
            ) from exc

    return vectorizer, models


def load_artifacts(
    model_name: str = "Naive Bayes",
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Tuple[Any, Any]:
    """Load the saved TF-IDF vectorizer and a specific trained model."""
    canonical_name, _ = resolve_model_spec(model_name)
    vectorizer, models = load_all_artifacts(models_dir=models_dir)
    return vectorizer, models[canonical_name]


def predict_email(
    text: str,
    model_name: str = "Naive Bayes",
    vectorizer: Optional[Any] = None,
    model: Optional[Any] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Any]:
    """Preprocess an email using the training pipeline and predict Spam vs. Not Spam."""
    if text is None or not str(text).strip():
        raise ValueError("Email text cannot be empty.")

    canonical_name, _ = resolve_model_spec(model_name)

    if vectorizer is None or model is None:
        loaded_vectorizer, loaded_model = load_artifacts(
            model_name=canonical_name,
            models_dir=models_dir,
        )
        vectorizer = vectorizer or loaded_vectorizer
        model = model or loaded_model

    # Apply the exact same NLTK cleaning pipeline used during training
    stop_words = get_english_stopwords()
    cleaned = clean_text(text, stop_words=stop_words)

    features = vectorizer.transform([cleaned])
    predicted_label = int(model.predict(features)[0])
    prediction_text = "Spam" if predicted_label == 1 else "Not Spam"

    spam_prob: Optional[float] = None
    ham_prob: Optional[float] = None
    confidence: Optional[float] = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        ham_idx = classes.index(0) if 0 in classes else 0
        spam_idx = classes.index(1) if 1 in classes else 1
        ham_prob = float(probs[ham_idx])
        spam_prob = float(probs[spam_idx])
        confidence = spam_prob if predicted_label == 1 else ham_prob

    return {
        "label": predicted_label,
        "prediction": prediction_text,
        "model_name": canonical_name,
        "cleaned_text": cleaned,
        "spam_probability": spam_prob,
        "ham_probability": ham_prob,
        "confidence": confidence,
    }

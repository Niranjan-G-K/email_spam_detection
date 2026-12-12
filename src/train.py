"""Model training pipeline for Multinomial Naive Bayes and MLP classifiers.

Trains two Scikit-learn classifiers on identical TF-IDF training features
produced by src/preprocessing.py:
    1. Multinomial Naive Bayes (MultinomialNB)
    2. Multi-Layer Perceptron (MLPClassifier with 2 hidden layers, ReLU, Adam,
       and early stopping)

Persists the fitted TF-IDF vectorizer and both trained models to models/ using
Joblib.
"""

import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier

try:
    from src.preprocessing import PreprocessedData, prepare_data
except ImportError:
    # Allow running directly as `python src/train.py` or `python email-spam-classifier/src/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import PreprocessedData, prepare_data


logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
NB_MODEL_FILENAME = "naive_bayes_model.joblib"
MLP_MODEL_FILENAME = "mlp_model.joblib"


def _validate_training_inputs(X_train: Any, y_train: np.ndarray) -> None:
    """Validate that feature matrix and label array are non-empty and aligned."""
    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train must not be None.")
    if X_train.shape[0] == 0 or len(y_train) == 0:
        raise ValueError("Training set must contain at least one sample.")
    if X_train.shape[0] != len(y_train):
        raise ValueError(
            f"Sample count mismatch: X_train has {X_train.shape[0]} rows, "
            f"y_train has {len(y_train)} labels."
        )


def train_naive_bayes(
    X_train: Any,
    y_train: np.ndarray,
    alpha: float = 1.0,
    fit_prior: bool = True,
    **kwargs: Any,
) -> MultinomialNB:
    """Train a Multinomial Naive Bayes classifier on TF-IDF features.

    Args:
        X_train: Sparse TF-IDF training feature matrix.
        y_train: Binary training labels (1 = Spam, 0 = Ham).
        alpha: Additive (Laplace/Lidstone) smoothing parameter.
        fit_prior: Whether to learn class prior probabilities.
        **kwargs: Additional keyword arguments passed to MultinomialNB.

    Returns:
        Fitted MultinomialNB model.
    """
    _validate_training_inputs(X_train, y_train)

    print("\n" + "=" * 60)
    print("Training Model 1: Multinomial Naive Bayes (MultinomialNB)")
    print("=" * 60)
    print(f"Input features: {X_train.shape[1]} TF-IDF features")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Hyperparameters: alpha={alpha}, fit_prior={fit_prior}")

    start_time = time.perf_counter()
    model = MultinomialNB(alpha=alpha, fit_prior=fit_prior, **kwargs)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    print(f"Classes learned: {model.classes_.tolist()} (0=Ham, 1=Spam)")
    print(f"Class sample counts: {model.class_count_.astype(int).tolist()}")
    print(f"MultinomialNB training completed in {elapsed:.4f}s")
    return model


def train_mlp(
    X_train: Any,
    y_train: np.ndarray,
    hidden_layer_sizes: Tuple[int, int] = (128, 64),
    activation: str = "relu",
    solver: str = "adam",
    alpha: float = 1e-4,
    learning_rate_init: float = 1e-3,
    max_iter: int = 50,
    early_stopping: bool = True,
    validation_fraction: float = 0.1,
    n_iter_no_change: int = 5,
    random_state: int = 42,
    verbose: bool = True,
    **kwargs: Any,
) -> MLPClassifier:
    """Train a Multi-Layer Perceptron (MLP) classifier on TF-IDF features.

    Architecture:
        - Input layer:  X_train.shape[1] TF-IDF features
        - Hidden layer 1: hidden_layer_sizes[0] neurons (ReLU)
        - Hidden layer 2: hidden_layer_sizes[1] neurons (ReLU)
        - Output layer: binary Spam/Ham classification (logistic output)

    Args:
        X_train: Sparse TF-IDF training feature matrix.
        y_train: Binary training labels (1 = Spam, 0 = Ham).
        hidden_layer_sizes: Sizes of the two hidden layers.
        activation: Activation function for hidden layers ('relu').
        solver: Weight optimization solver ('adam').
        alpha: L2 regularization strength.
        learning_rate_init: Initial learning rate for Adam.
        max_iter: Maximum number of training epochs.
        early_stopping: Whether to stop training when validation score plateaus.
        validation_fraction: Proportion of training data held out for early stopping.
        n_iter_no_change: Epochs without improvement before early stopping triggers.
        random_state: Random seed for reproducibility.
        verbose: Whether to print epoch-by-epoch training progress.
        **kwargs: Additional keyword arguments passed to MLPClassifier.

    Returns:
        Fitted MLPClassifier model.
    """
    _validate_training_inputs(X_train, y_train)

    if len(hidden_layer_sizes) != 2:
        raise ValueError(
            f"Expected 2 hidden layers for MLPClassifier, got {hidden_layer_sizes}."
        )

    effective_early_stopping = early_stopping
    if early_stopping and X_train.shape[0] < 20:
        logger.warning(
            "Training set has only %d samples; disabling early_stopping to avoid "
            "an empty validation split.",
            X_train.shape[0],
        )
        effective_early_stopping = False

    print("\n" + "=" * 60)
    print("Training Model 2: Multi-Layer Perceptron (MLPClassifier)")
    print("=" * 60)
    print(
        "Architecture: "
        f"Input({X_train.shape[1]}) -> "
        f"Hidden1({hidden_layer_sizes[0]}, {activation}) -> "
        f"Hidden2({hidden_layer_sizes[1]}, {activation}) -> "
        "Output(Spam/Ham)"
    )
    print(
        f"Hyperparameters: solver={solver}, activation={activation}, "
        f"alpha={alpha}, lr={learning_rate_init}, max_iter={max_iter}, "
        f"early_stopping={effective_early_stopping}"
    )

    start_time = time.perf_counter()
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=effective_early_stopping,
        validation_fraction=validation_fraction,
        n_iter_no_change=n_iter_no_change,
        random_state=random_state,
        verbose=verbose,
        **kwargs,
    )
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    print(f"Epochs completed: {model.n_iter_}/{max_iter}")
    print(f"Final training loss: {model.loss_:.6f}")
    if effective_early_stopping and getattr(model, "best_validation_score_", None) is not None:
        print(f"Best validation accuracy (early stopping): {model.best_validation_score_:.4f}")
    print(f"MLPClassifier training completed in {elapsed:.4f}s")
    return model


def predict_labels(model: Any, X: Any) -> np.ndarray:
    """Predict binary email labels (1=Spam, 0=Ham) using a trained model."""
    if model is None:
        raise ValueError("Trained model must not be None.")
    if X is None or X.shape[0] == 0:
        raise ValueError("Input feature matrix must contain at least one sample.")
    return model.predict(X)


def save_artifacts(
    vectorizer: Any,
    models: Dict[str, Any],
    output_dir: Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Path]:
    """Persist the fitted TF-IDF vectorizer and trained models using Joblib."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_map: Dict[str, Tuple[str, Any]] = {
        "vectorizer": (VECTORIZER_FILENAME, vectorizer),
        "naive_bayes": (NB_MODEL_FILENAME, models["naive_bayes"]),
        "mlp": (MLP_MODEL_FILENAME, models["mlp"]),
    }

    saved_paths: Dict[str, Path] = {}
    print("\n" + "=" * 60)
    print("Saving Trained Artifacts with Joblib")
    print("=" * 60)
    for key, (filename, obj) in artifact_map.items():
        if obj is None:
            raise ValueError(f"Cannot save None artifact for '{key}'.")
        target_path = output_dir / filename
        joblib.dump(obj, target_path)
        size_kb = target_path.stat().st_size / 1024.0
        print(f"Saved {key:<12} -> {target_path} ({size_kb:.1f} KB)")
        saved_paths[key] = target_path

    return saved_paths


def train_models(
    data: PreprocessedData,
    output_dir: Path = DEFAULT_MODELS_DIR,
    nb_kwargs: Optional[Dict[str, Any]] = None,
    mlp_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Path]]:
    """Train both classifiers on identical splits, verify predictions, and save artifacts."""
    print("=" * 60)
    print("Dataset Split & Feature Summary (Shared Across Both Models)")
    print("=" * 60)
    print(f"Training samples: {data.X_train.shape[0]} (Spam={int(data.y_train.sum())}, Ham={int((data.y_train == 0).sum())})")
    print(f"Testing samples:  {data.X_test.shape[0]} (Spam={int(data.y_test.sum())}, Ham={int((data.y_test == 0).sum())})")
    print(f"TF-IDF vocab size: {data.X_train.shape[1]}")

    nb_model = train_naive_bayes(data.X_train, data.y_train, **(nb_kwargs or {}))
    mlp_model = train_mlp(data.X_train, data.y_train, **(mlp_kwargs or {}))

    models = {
        "naive_bayes": nb_model,
        "mlp": mlp_model,
    }

    # Generate real test-set predictions using the shared split for sanity check
    print("\n" + "=" * 60)
    print("Test Split Prediction Summary (Shared 20% Holdout)")
    print("=" * 60)
    for name, model in models.items():
        y_pred = predict_labels(model, data.X_test)
        acc = accuracy_score(data.y_test, y_pred)
        pred_spam = int((y_pred == 1).sum())
        pred_ham = int((y_pred == 0).sum())
        print(
            f"{name:<12} -> accuracy={acc:.4f} | "
            f"predicted_spam={pred_spam}, predicted_ham={pred_ham}"
        )

    saved_paths = save_artifacts(data.vectorizer, models, output_dir=output_dir)
    return models, saved_paths


def main(
    data_path: Optional[Path] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[PreprocessedData, Dict[str, Any], Dict[str, Path]]:
    """Run preprocessing, train MultinomialNB and MLPClassifier, and save artifacts."""
    data = prepare_data(
        filepath=data_path,
        test_size=test_size,
        random_state=random_state,
    )
    models, saved_paths = train_models(data=data, output_dir=models_dir)
    return data, models, saved_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Multinomial Naive Bayes and MLP email spam classifiers."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to CSV dataset (defaults to SpamAssassin dataset in data/).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory where Joblib artifacts will be saved (defaults to models/).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for testing (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for the train/test split and MLP training (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    main(
        data_path=args.data_path,
        models_dir=args.models_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )

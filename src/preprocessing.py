"""Dataset loading, text cleaning, and leakage-free TF-IDF preprocessing.

This module implements Step 1 of the Email Spam Detection System pipeline:
1. Downloading/loading a public email spam dataset (SpamAssassin public corpus
   or a compatible CSV dataset) using Pandas, with labels Spam=1 and Ham=0.
2. Handling missing values, invalid labels, and duplicate emails.
3. Cleaning raw email text with NLTK (lowercasing, HTML tag removal, URL
   removal, punctuation/special character removal, tokenization, and stopword
   removal).
4. Splitting the dataset into an 80:20 train/test split before vectorization.
5. Fitting Scikit-learn's TfidfVectorizer exclusively on the training split to
   prevent data leakage.
"""

from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
import html
import logging
from pathlib import Path
import re
import tarfile
from typing import Dict, Iterable, Optional, Set, Tuple
from urllib.error import URLError
from urllib.request import urlretrieve

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import PunktTokenizer, TreebankWordTokenizer
import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV_PATH = DEFAULT_DATA_DIR / "spamassassin_emails.csv"
DEFAULT_ENRON_ZIP_PATH = DEFAULT_DATA_DIR / "enron_spam_data.zip"
ENRON_SPAM_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"

_SENT_TOKENIZER: Optional[PunktTokenizer] = None
_WORD_TOKENIZER = TreebankWordTokenizer()

# SpamAssassin Public Corpus archives (Apache Software Foundation)
SPAMASSASSIN_ARCHIVES: Dict[str, Tuple[str, int]] = {
    "20030228_easy_ham.tar.bz2": (
        "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
        0,
    ),
    "20030228_hard_ham.tar.bz2": (
        "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
        0,
    ),
    "20030228_spam.tar.bz2": (
        "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
        1,
    ),
    "20050311_spam_2.tar.bz2": (
        "https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2",
        1,
    ),
}

# Precompiled regex patterns for email text cleaning
_STYLE_SCRIPT_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

_LABEL_MAP = {
    "spam": 1,
    "1": 1,
    "true": 1,
    "yes": 1,
    "ham": 0,
    "not spam": 0,
    "0": 0,
    "false": 0,
    "no": 0,
}


@dataclass
class PreprocessedData:
    """Container for split, vectorized email datasets and preprocessing artifacts."""

    X_train: spmatrix
    X_test: spmatrix
    y_train: np.ndarray
    y_test: np.ndarray
    vectorizer: TfidfVectorizer
    train_texts: pd.Series
    test_texts: pd.Series


def download_nltk_resources(quiet: bool = True) -> None:
    """Ensure required NLTK tokenizer and stopword corpora are available locally."""
    required_resources = {
        "corpora/stopwords": "stopwords",
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
    }

    for resource_path, package_name in required_resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("Downloading missing NLTK resource '%s'...", package_name)
            try:
                success = nltk.download(package_name, quiet=quiet)
                if not success:
                    raise RuntimeError(f"nltk.download returned False for '{package_name}'.")
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load or download required NLTK resource '{package_name}'. "
                    "Ensure you have internet access or pre-install NLTK data."
                ) from exc


def get_english_stopwords() -> Set[str]:
    """Return the set of English stopwords from NLTK."""
    download_nltk_resources()
    try:
        return set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "NLTK 'stopwords' corpus is unavailable. Run nltk.download('stopwords')."
        ) from exc


def _get_sentence_tokenizer() -> PunktTokenizer:
    """Lazily load and cache the NLTK Punkt English sentence tokenizer."""
    global _SENT_TOKENIZER
    if _SENT_TOKENIZER is None:
        download_nltk_resources()
        _SENT_TOKENIZER = PunktTokenizer("english")
    return _SENT_TOKENIZER


def _tokenize_text(text: str) -> Iterable[str]:
    """Tokenize text identically to nltk.word_tokenize using cached tokenizers."""
    sent_tokenizer = _get_sentence_tokenizer()
    for sentence in sent_tokenizer.tokenize(text):
        for token in _WORD_TOKENIZER.tokenize(sentence):
            yield token


def _extract_email_text(raw_bytes: bytes) -> str:
    """Extract subject and body text from a raw RFC-2822 email message."""
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
        subject = str(msg.get("Subject") or "")

        plain_parts = []
        html_parts = []

        if msg.is_multipart():
            for part in msg.walk():
                content_disposition = str(part.get_content_disposition() or "").lower()
                if content_disposition == "attachment":
                    continue
                content_type = part.get_content_type()
                try:
                    payload = part.get_content()
                except Exception:
                    raw_payload = part.get_payload(decode=True)
                    payload = (
                        raw_payload.decode("utf-8", errors="ignore")
                        if isinstance(raw_payload, (bytes, bytearray))
                        else ""
                    )
                if not isinstance(payload, str):
                    continue
                if content_type == "text/plain":
                    plain_parts.append(payload)
                elif content_type == "text/html":
                    html_parts.append(payload)
        else:
            try:
                payload = msg.get_content()
            except Exception:
                raw_payload = msg.get_payload(decode=True)
                payload = (
                    raw_payload.decode("utf-8", errors="ignore")
                    if isinstance(raw_payload, (bytes, bytearray))
                    else ""
                )
            if isinstance(payload, str):
                if msg.get_content_type() == "text/html":
                    html_parts.append(payload)
                else:
                    plain_parts.append(payload)

        body = "\n".join(plain_parts) if plain_parts else "\n".join(html_parts)
        combined = f"{subject}\n{body}".strip()
        if combined:
            return combined
    except Exception:
        pass

    return raw_bytes.decode("utf-8", errors="ignore").strip()


def _parse_spamassassin_directory(directory: Path, label: int) -> pd.DataFrame:
    """Parse all email files in an extracted SpamAssassin folder into a DataFrame."""
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Expected SpamAssassin folder not found: {directory}")

    records = []
    for file_path in sorted(directory.iterdir()):
        # SpamAssassin archives include an index file named 'cmds' that is not an email
        if not file_path.is_file() or file_path.name == "cmds":
            continue
        try:
            raw_bytes = file_path.read_bytes()
            text = _extract_email_text(raw_bytes)
            if text:
                records.append({"text": text, "label": label})
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", file_path, exc)

    return pd.DataFrame(records, columns=["text", "label"])


def download_spamassassin_corpus(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_csv: Path = DEFAULT_CSV_PATH,
    force_download: bool = False,
) -> Path:
    """Download and extract the SpamAssassin public corpus into a labeled CSV file.

    Labels follow the project convention:
        - Spam = 1
        - Ham (Not Spam) = 0
    """
    data_dir = Path(data_dir)
    output_csv = Path(output_csv)

    if output_csv.exists() and not force_download:
        logger.info("Using existing dataset CSV at %s", output_csv)
        return output_csv

    raw_dir = data_dir / "spamassassin"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for archive_name, (url, label) in SPAMASSASSIN_ARCHIVES.items():
        archive_path = raw_dir / archive_name
        if force_download or not archive_path.exists():
            logger.info("Downloading %s from %s...", archive_name, url)
            try:
                urlretrieve(url, archive_path)
            except (URLError, OSError) as exc:
                if archive_path.exists():
                    archive_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to download SpamAssassin archive '{archive_name}' from {url}. "
                    "Check your internet connection or place a CSV dataset at "
                    f"'{output_csv}'."
                ) from exc

        extract_dir = raw_dir / archive_name.replace(".tar.bz2", "")
        if force_download or not extract_dir.exists():
            logger.info("Extracting %s...", archive_name)
            try:
                with tarfile.open(archive_path, "r:bz2") as tar:
                    tar.extractall(path=extract_dir, filter="data")
            except (tarfile.TarError, OSError) as exc:
                raise RuntimeError(
                    f"Failed to extract SpamAssassin archive '{archive_path}'."
                ) from exc

        # Each archive extracts a single folder (e.g., easy_ham, hard_ham, spam, spam_2)
        subfolders = [p for p in extract_dir.iterdir() if p.is_dir()]
        target_folders = subfolders if subfolders else [extract_dir]
        for folder in target_folders:
            frames.append(_parse_spamassassin_directory(folder, label=label))

    if not frames:
        raise RuntimeError("No email records were parsed from the SpamAssassin corpus.")

    dataset_df = pd.concat(frames, ignore_index=True)
    if dataset_df.empty:
        raise RuntimeError("Parsed SpamAssassin dataset is empty.")

    dataset_df.to_csv(output_csv, index=False, encoding="utf-8")
    logger.info("Saved consolidated SpamAssassin dataset (%d rows) to %s", len(dataset_df), output_csv)
    return output_csv


def _resolve_columns(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> Tuple[str, str]:
    """Identify text and label column names in an input DataFrame."""
    lower_map = {col.lower().strip(): col for col in df.columns}

    if text_col is None:
        for candidate in ("text", "email", "message", "body", "content", "v2"):
            if candidate in lower_map:
                text_col = lower_map[candidate]
                break
    elif text_col not in df.columns:
        raise ValueError(f"Specified text column '{text_col}' not found in dataset columns: {list(df.columns)}")

    if label_col is None:
        for candidate in ("label", "spam", "target", "category", "class", "v1"):
            if candidate in lower_map:
                label_col = lower_map[candidate]
                break
    elif label_col not in df.columns:
        raise ValueError(f"Specified label column '{label_col}' not found in dataset columns: {list(df.columns)}")

    if text_col is None or label_col is None:
        raise ValueError(
            "Could not automatically infer text and label columns. "
            f"Available columns: {list(df.columns)}. Pass text_col and label_col explicitly."
        )

    return text_col, label_col


def _normalize_label(value: object) -> Optional[int]:
    """Map raw label representations to Spam=1 or Ham=0."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value) if int(value) in (0, 1) else None
    if isinstance(value, (float, np.floating)):
        if float(value) in (0.0, 1.0):
            return int(value)
        return None

    normalized = str(value).strip().lower()
    return _LABEL_MAP.get(normalized)


def download_enron_corpus(
    output_zip: Path = DEFAULT_ENRON_ZIP_PATH,
    force_download: bool = False,
) -> Path:
    """Download the public Enron-Spam dataset archive if not already present."""
    output_zip = Path(output_zip)
    if output_zip.exists() and not force_download:
        logger.info("Using existing Enron-Spam archive at %s", output_zip)
        return output_zip

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Enron-Spam corpus from %s...", ENRON_SPAM_URL)
    try:
        urlretrieve(ENRON_SPAM_URL, output_zip)
    except (URLError, OSError) as exc:
        if output_zip.exists():
            output_zip.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download Enron-Spam dataset from {ENRON_SPAM_URL}."
        ) from exc

    return output_zip


def _load_enron_dataframe(zip_path: Path) -> pd.DataFrame:
    """Load and standardize the Enron-Spam archive into ['text', 'label']."""
    df = pd.read_csv(zip_path, compression="zip", encoding="utf-8")
    if "Subject" in df.columns and "Message" in df.columns:
        text_series = (df["Subject"].fillna("") + "\n" + df["Message"].fillna("")).str.strip()
    else:
        raise ValueError(f"Unexpected Enron-Spam columns: {list(df.columns)}")

    label_col = "Spam/Ham" if "Spam/Ham" in df.columns else _resolve_columns(df)[1]
    return pd.DataFrame({"text": text_series, "label": df[label_col]})


def load_dataset(
    filepath: Optional[Path] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load email spam dataset(s) using Pandas and standardize columns to ['text', 'label'].

    When filepath is None, combines the SpamAssassin public corpus and the Enron-Spam
    public corpus so models learn from both mailing-list and corporate/transactional emails.
    """
    if filepath is None:
        sa_path = DEFAULT_CSV_PATH
        enron_path = DEFAULT_ENRON_ZIP_PATH

        if not sa_path.exists():
            if auto_download:
                sa_path = download_spamassassin_corpus(
                    data_dir=sa_path.parent,
                    output_csv=sa_path,
                )
            else:
                raise FileNotFoundError(f"Dataset file not found: {sa_path}")

        if not enron_path.exists():
            if auto_download:
                enron_path = download_enron_corpus(output_zip=enron_path)
            else:
                logger.warning(
                    "Enron-Spam archive not found at %s; loading SpamAssassin dataset only.",
                    enron_path,
                )

        sa_df = pd.read_csv(sa_path, encoding="utf-8")[["text", "label"]]
        if enron_path.exists():
            enron_df = _load_enron_dataframe(enron_path)
            combined = pd.concat([sa_df, enron_df], ignore_index=True)
            logger.info(
                "Loaded combined public corpora: SpamAssassin=%d, Enron-Spam=%d, total=%d",
                len(sa_df),
                len(enron_df),
                len(combined),
            )
            return combined
        return sa_df

    target_path = Path(filepath)
    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {target_path}")

    if target_path.is_dir():
        raise IsADirectoryError(f"Expected a CSV file path, got directory: {target_path}")

    try:
        df = pd.read_csv(target_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(target_path, encoding="latin-1")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: {target_path}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to read dataset CSV '{target_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset loaded from '{target_path}' contains 0 rows.")

    resolved_text_col, resolved_label_col = _resolve_columns(df, text_col=text_col, label_col=label_col)

    standardized = df[[resolved_text_col, resolved_label_col]].rename(
        columns={resolved_text_col: "text", resolved_label_col: "label"}
    )
    return standardized


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove missing/invalid values and duplicate emails from a dataset DataFrame.

    Args:
        df: DataFrame containing 'text' and 'label' columns.

    Returns:
        Cleaned DataFrame with integer labels (0 or 1), non-empty text, and no duplicates.
    """
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("DataFrame must contain 'text' and 'label' columns.")

    cleaned = df.copy()
    initial_count = len(cleaned)

    # 1. Drop rows with missing text or label values
    cleaned = cleaned.dropna(subset=["text", "label"])
    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["text"] != ""]

    # 2. Normalize labels strictly to Spam=1 and Ham=0; drop invalid labels
    cleaned["label"] = cleaned["label"].apply(_normalize_label)
    invalid_labels = int(cleaned["label"].isna().sum())
    if invalid_labels > 0:
        logger.warning("Dropping %d rows with unrecognized label values.", invalid_labels)
    cleaned = cleaned.dropna(subset=["label"])
    cleaned["label"] = cleaned["label"].astype(int)

    # 3. Drop exact duplicate email texts while keeping the first occurrence
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    logger.info(
        "Dataset cleanup complete: initial=%d, removed_missing_or_invalid=%d, removed_duplicates=%d, remaining=%d",
        initial_count,
        initial_count - before_dedup,
        duplicates_removed,
        len(cleaned),
    )

    if cleaned.empty:
        raise ValueError("No valid records remain after handling missing values and duplicates.")

    return cleaned


def clean_text(text: object, stop_words: Optional[Set[str]] = None) -> str:
    """Clean and normalize raw email text using NLTK.

    Steps performed:
        1. Convert text to lowercase.
        2. Remove HTML tags (including <script>/<style> blocks and HTML entities).
        3. Remove URLs (http, https, ftp, www).
        4. Remove punctuation and unnecessary special characters.
        5. Tokenize the text with NLTK word_tokenize.
        6. Remove English stopwords and rejoin tokens into a clean string.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    if not isinstance(text, str):
        text = str(text)

    if stop_words is None:
        stop_words = get_english_stopwords()

    # Step 1: Convert text to lowercase
    normalized = text.lower()

    # Step 2: Remove <script>/<style> blocks, HTML tags, and decode HTML entities
    normalized = _STYLE_SCRIPT_RE.sub(" ", normalized)
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = html.unescape(normalized)
    normalized = _HTML_TAG_RE.sub(" ", normalized)

    # Step 3: Remove URLs
    normalized = _URL_RE.sub(" ", normalized)

    # Step 4: Remove punctuation and unnecessary special characters
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    if not normalized:
        return ""

    # Step 5: Tokenize the text using NLTK
    try:
        tokens = list(_tokenize_text(normalized))
    except LookupError:
        download_nltk_resources()
        tokens = list(_tokenize_text(normalized))

    # Step 6: Remove stopwords
    filtered_tokens = [token for token in tokens if token not in stop_words and token.strip()]

    return " ".join(filtered_tokens)


def preprocess_dataset(
    df: pd.DataFrame,
    text_col: Optional[str] = "text",
    label_col: Optional[str] = "label",
    drop_empty_cleaned: bool = True,
) -> pd.DataFrame:
    """Standardize, deduplicate, and clean all emails in a dataset DataFrame."""
    if text_col != "text" or label_col != "label":
        resolved_text_col, resolved_label_col = _resolve_columns(df, text_col=text_col, label_col=label_col)
        working_df = df[[resolved_text_col, resolved_label_col]].rename(
            columns={resolved_text_col: "text", resolved_label_col: "label"}
        )
    else:
        working_df = df

    cleaned_df = handle_missing_and_duplicates(working_df)
    stop_words = get_english_stopwords()

    cleaned_df["clean_text"] = cleaned_df["text"].apply(lambda msg: clean_text(msg, stop_words=stop_words))

    if drop_empty_cleaned:
        cleaned_df = cleaned_df[cleaned_df["clean_text"].str.strip() != ""]

    # Remove duplicates that became identical after text cleaning
    cleaned_df = cleaned_df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)

    if cleaned_df.empty:
        raise ValueError("All emails became empty after text preprocessing.")

    return cleaned_df


def build_tfidf_vectorizer(
    max_features: int = 8000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
    **kwargs,
) -> TfidfVectorizer:
    """Create and configure a Scikit-learn TfidfVectorizer instance."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        **kwargs,
    )


def split_and_vectorize(
    cleaned_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    vectorizer_kwargs: Optional[Dict] = None,
) -> PreprocessedData:
    """Split cleaned data 80:20 and fit TF-IDF exclusively on training emails.

    Fitting TfidfVectorizer only on X_train ensures test-set vocabulary and IDF
    weights never leak into the training representation.
    """
    if "clean_text" not in cleaned_df.columns or "label" not in cleaned_df.columns:
        raise ValueError("cleaned_df must contain 'clean_text' and 'label' columns.")
    if len(cleaned_df) < 2:
        raise ValueError("At least 2 samples are required to split into training and testing sets.")
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    X = cleaned_df["clean_text"]
    y = cleaned_df["label"].to_numpy(dtype=int)

    class_counts = pd.Series(y).value_counts()
    use_stratify = len(class_counts) >= 2 and int(class_counts.min()) >= 2
    stratify_target = y if use_stratify else None
    if not use_stratify:
        logger.warning("Skipping stratified split because a class has fewer than 2 samples.")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    vectorizer = build_tfidf_vectorizer(**(vectorizer_kwargs or {}))

    # Fit ONLY on training data to prevent data leakage
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    logger.info(
        "Split & vectorized dataset: train_samples=%d, test_samples=%d, tfidf_features=%d",
        X_train_tfidf.shape[0],
        X_test_tfidf.shape[0],
        X_train_tfidf.shape[1],
    )

    return PreprocessedData(
        X_train=X_train_tfidf,
        X_test=X_test_tfidf,
        y_train=y_train,
        y_test=y_test,
        vectorizer=vectorizer,
        train_texts=X_train_text.reset_index(drop=True),
        test_texts=X_test_text.reset_index(drop=True),
    )


def prepare_data(
    filepath: Optional[Path] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    auto_download: bool = True,
    vectorizer_kwargs: Optional[Dict] = None,
) -> PreprocessedData:
    """Run the full dataset loading, cleaning, 80:20 splitting, and TF-IDF pipeline."""
    raw_df = load_dataset(
        filepath=filepath,
        text_col=text_col,
        label_col=label_col,
        auto_download=auto_download,
    )
    cleaned_df = preprocess_dataset(raw_df, text_col="text", label_col="label")
    return split_and_vectorize(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
        vectorizer_kwargs=vectorizer_kwargs,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    data = prepare_data()
    print(f"Training matrix shape: {data.X_train.shape}")
    print(f"Testing matrix shape:  {data.X_test.shape}")
    print(f"Train spam count: {int(data.y_train.sum())} / {len(data.y_train)}")
    print(f"Test spam count:  {int(data.y_test.sum())} / {len(data.y_test)}")
